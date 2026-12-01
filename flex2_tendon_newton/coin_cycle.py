"""Score the full two-round Flex2 route from one uninterrupted Newton recording."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_rl import FLAT_NORMAL, HOLD_FRAMES
from coin_validation import FPS, FINGERS, GROUPS, PINCH_HOLD_SECONDS


ROUTE = ("FF", "MF", "RF", "LF", "RF", "MF", "FF", "MF", "RF", "LF", "RF", "MF", "FF")
RECEIVERS = [GROUPS.index(digit) for digit in ROUTE[1:]]
REQUIRED_CLAMP_FRAMES = round(PINCH_HOLD_SECONDS*FPS)+1


def assess_cycle(record):
    """Report measured progress through the fixed route and all failure gates."""
    rows = record["frames"]
    labels = record["body_labels"]
    if not rows:
        raise ValueError("A cycle recording must contain at least one sampled pose")
    t = np.asarray([r["t"] for r in rows])
    if t[0] != 0. or not np.allclose(np.diff(t),1./FPS,atol=1e-6,rtol=0.):
        raise ValueError("Record every control frame continuously from time zero")

    ids = {label.rsplit("/",1)[-1]:i for i,label in enumerate(labels)}
    poses = np.asarray([r["body_q"] for r in rows])
    if poses.shape != (len(rows),len(labels),7) or not np.isfinite(poses).all():
        raise ValueError("Invalid recorded rigid poses")
    palm = poses[:,ids["WR2_Link"]]
    coin = poses[:,ids["training_coin"]]
    local_frame = Rotation.from_quat(palm[:,3:]).inv()
    local_coin = local_frame.apply(coin[:,:3]-palm[:,:3])
    face = local_frame.apply(Rotation.from_quat(coin[:,3:]).apply((0.,0.,1.)))
    digit_ids = [ids[f"{name}3_Link"] for name in FINGERS]
    conditions = [r["shell_overlap_mm"] for r in rows]
    if any(not row for row in conditions):
        raise ValueError("Record collision-shell overlap at every sample")
    overlap = np.asarray([max(row.values()) for row in conditions])
    load = np.asarray([[r["group_load_N"][g] for g in GROUPS] for r in rows])
    upward = np.asarray([[r["support_N"][g] for g in GROUPS] for r in rows])
    if not np.isfinite(load).all() or not np.isfinite(upward).all() or not np.isfinite(overlap).all():
        raise ValueError("Nonfinite measurements in the cycle recording")

    external = np.max(load[:,len(FINGERS):],axis=1)>=.004
    drop = local_coin[:,2] < local_coin[0,2]-.045
    bad_geometry = overlap>=.25
    wrong_start = np.zeros(len(rows),dtype=bool)
    wrong_start[0] = abs(face[0,2])>=.26
    failure = external | drop | bad_geometry | wrong_start
    cutoff = int(np.flatnonzero(failure)[0]) if failure.any() else len(rows)
    phase = 0
    streak = clamp_frames = 0
    saw_clamp = saw_edge = False
    start = 0
    start_span = poses[0,digit_ids[1],:3]-poses[0,digit_ids[0],:3]
    direction = float(np.sign(local_frame[0].apply(start_span)[1]))
    accepted = []
    for i in range(cutoff):
        if phase>=len(RECEIVERS):
            break
        receiver = RECEIVERS[phase]
        donor = GROUPS.index(ROUTE[phase])
        turn = float(np.degrees(np.arccos(np.clip(face[i]@face[start],-1.,1.))))
        lateral = float(direction*(local_coin[i,1]-local_coin[start,1])*1000.)
        if phase == 0:
            clamp = (abs(face[i,2])<.26 and min(load[i,:2])>.012
                     and np.max(load[i,2:])<.004)
            clamp_frames = clamp_frames+1 if clamp else 0
            saw_clamp |= clamp_frames>=REQUIRED_CLAMP_FRAMES
            moved = saw_clamp
        else:
            pair_support = max(upward[i,donor],upward[i,receiver])>.008
            saw_edge |= pair_support and abs(face[i,2])<=.42
            moved = saw_edge and turn>=150. and lateral>=5.
        other = [g for g in range(len(GROUPS)) if g not in (donor,receiver)]
        held = (moved and abs(face[i,2])>=FLAT_NORMAL and upward[i,receiver]>.012
                and load[i,donor]<.006 and np.max(load[i,other])<.004)
        streak = streak+1 if held else 0
        if streak>=HOLD_FRAMES:
            accepted.append(dict(donor=ROUTE[phase],receiver=ROUTE[phase+1],accepted_s=float(t[i]),
                                 hold_s=(streak-1)/FPS,face_turn_deg=turn,lateral_mm=lateral))
            phase += 1
            start = i
            saw_edge = False
            streak = 0
            if phase<len(RECEIVERS):
                pos = poses[i,digit_ids[RECEIVERS[phase]],:3]-poses[i,digit_ids[receiver],:3]
                direction = float(np.sign(local_frame[i].apply(pos)[1]))

    failure_reasons = [name for name,mask in (("prohibited_contact",external),("drop",drop),
                       ("penetration",bad_geometry),("nonvertical_start",wrong_start))
                       if cutoff<len(rows) and mask[cutoff]]
    return dict(passed=phase==len(RECEIVERS) and not failure.any(),route=list(ROUTE),completed_legs=phase,
                required_legs=len(RECEIVERS),accepted=accepted,saw_initial_clamp=saw_clamp,
                first_failure_s=float(t[cutoff]) if cutoff<len(rows) else None,
                first_failure_reasons=failure_reasons,max_shell_overlap_mm=float(overlap.max()),
                stopped_at=list(ROUTE[phase:phase+2]) if phase<len(RECEIVERS) else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording",type=Path)
    args = parser.parse_args()
    print(json.dumps(assess_cycle(json.loads(args.recording.read_text())),indent=2))


if __name__=="__main__":
    main()
