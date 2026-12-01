"""Test a static MF/RF receiving posture as a component, with a free disk in native Newton."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_roll_loop_verify import CATCH, HOLD, RELEASED
from coin_winch_geometric_stroke import routing_equilibrium
from coin_winch_matched_gpu import MatchedTask
from coin_winch_native_catch import RUNS
from coin_winch_ppo import write
from coin_winch_recovery_seeds import RecoveryPostures


class ReceiverPractice:
    """Training-only seated starts. The independent full-task audit always starts at FF/MF."""
    def __init__(self,task,folder):
        self.postures=RecoveryPostures(task,folder)
        events=json.loads((folder/'audit.json').read_text())['events']
        self.launch=next(e['frame'] for e in events if e['event']=='initial_FF_MF')
        caught=next(e for e in events if e['event']=='out_MF_RF')
        self.postures.ends=np.arange(caught['held_since']-1,caught['frame'])
        rows=json.loads((folder/'frames.json').read_text())
        self.origin=np.array(rows[self.launch-1]['center_palm_mm'])
        self.axis=np.array(rows[self.launch-1]['axis_palm'])

    def reset(self,task,seed):
        picks=np.random.default_rng(seed).integers(len(self.postures.ends),size=task.env.n)
        task.opening_postures=self.postures
        task.opening_laps=picks+1
        try:
            task.reset(seed,.1)
        finally:
            del task.opening_postures,task.opening_laps
        return self.postures.ends[picks]+1

    def stage(self,task,progress,source_frames):
        # The phase clock and pivot were supplied by the source, but no previous loaded frame counts.
        progress.origin[:]=self.origin
        progress.face[:]=self.axis
        progress.floor[:]=self.origin[2]-40.
        progress.parity[:]=1 if self.axis[1]<0 else -1
        progress.count[:]=1
        progress.cross[:]=True
        age=source_frames-self.launch
        progress.last[:]=-age
        if hasattr(getattr(task,'catch_guide',None),'clock'):
            task.catch_guide.clock[:]=source_frames-1
            task.catch_guide.previous_count[:]=1
        return age.astype(float)


def balance_profiles():
    # Wrist and uninvolved digit equilibrium blend, wrist damping time, tilt feedback in mm/rad.
    return np.array([(0,0,0,0),(.5,0,0,0),(1,0,0,0),(0,1,0,0),(1,1,0,0),
                     (.5,1,.02,0),(1,1,.05,0),(.5,0,.05,0),
                     (0,0,0,-6),(0,0,0,6),(1,1,.02,-6),(1,1,.02,6),
                     (.5,1,.02,-12),(.5,1,.02,12)])


def wrist_profiles():
    # Equilibrium blend at upright pose, change per unit normal-z error, derivative time (s).
    return np.array([(g,0.,0.) for g in (.15,.23,.29,.35,.41,.46,.50,.57)] +
                    [(g,k,d) for g in (.28,.42) for k,d in ((.45,0.),(.9,0.),(.6,.018),(.9,.035))])


def best_wrist_case(path,reference,gravity):
    screen=json.loads(path.read_text())
    if screen['reference']!=str(reference.resolve()) or screen['gravity_m_s2']!=gravity:
        raise ValueError('A receiving refinement must use the same reference pose and gravity')
    candidates=[w for w in screen['cases'] if w.get('wrist_feedback') is not None]
    return max(candidates,key=lambda x:x['max_hold_frames'])


def wrist_refinements(best):
    peak=max(best['measurements'],key=lambda x:x['hold_frames'])
    previous=best.get('corrections') or []
    changes=[previous]
    for lead in (1,2):
        start=max(1,peak['frame']-lead)
        # Keep the first measured frames, then adjust either wrist antagonists or the two MCP flexors.
        for a,b,flex in ((.4,0,0),(-.4,0,0),(0,.4,0),(0,-.4,0),(.4,-.4,0),(-.4,.4,0),
                         (0,0,3.),(0,0,-3.)):
            changes.append(previous+[[start,a,b,flex]])
    return np.tile(best['wrist_feedback'],(len(changes),1)),changes


def run(args):
    events = json.loads((args.reference / 'audit.json').read_text())['events']
    catch = next(e for e in events if e['event'] == 'out_MF_RF')
    start, end = catch['held_since'] - 1, catch['frame'] - 1
    frames = [start, (start + end) // 2, end]
    modes = ['frozen', 'continue', 'neutral_0.3N', 'neutral_1.2N']
    indices = np.tile(frames, len(modes))
    balance=balance_profiles() if args.balance else None
    wrist_settings=wrist_profiles() if args.tune_wrist else None
    corrections=None
    parent=None
    damping=None
    if args.refine_wrist:
        parent=best_wrist_case(args.refine_wrist,args.reference,args.gravity)
        wrist_settings,corrections=wrist_refinements(parent)
        if parent['source_frame']!=end+1:raise ValueError('Refine the same source frame')
        if parent.get('reel_damping_s') is not None:
            damping=np.tile(parent['reel_damping_s'],(len(wrist_settings),1))
    if args.damp_hold:
        parent=best_wrist_case(args.damp_hold,args.reference,args.gravity)
        if parent['source_frame']!=end+1:raise ValueError('Apply reel damping at the measured posture')
        damping=np.array([(finger,wrist) for finger in (0,.01,.03,.07,.15) for wrist in (0,.012,.045)])
        wrist_settings=np.tile(parent['wrist_feedback'],(len(damping),1))
        corrections=[parent.get('corrections') or [] for _ in damping]
    if args.validate_hold:
        selected=best_wrist_case(args.validate_hold,args.reference,args.gravity)
        if selected['source_frame']!=end+1:raise ValueError('Validate the selected source frame')
        wrist_settings=np.zeros((16,3))
        wrist_settings[8:]=selected['wrist_feedback']
        corrections=[[] for _ in range(8)]+[selected.get('corrections') or [] for _ in range(8)]
        if selected.get('reel_damping_s') is not None:
            damping=np.zeros((16,2))
            damping[8:]=selected['reel_damping_s']
    if wrist_settings is not None:
        balance=np.zeros((len(wrist_settings),4))
        balance[:,0]=wrist_settings[:,0]
    if balance is not None:
        modes=['balance']*len(balance)
        indices=np.full(len(balance),end)
    task = MatchedTask(args.reference, len(indices), backend='xpbd', substeps=256,
                       xpbd_iterations=16, vbd_convex_contacts=True, spool_ramp_substeps=256,reel_damping=damping,
                       passive_hinge_scale=args.hinge_scale,reflected_rotors=args.reflected_rotors,rotor_drag=args.rotor_drag)
    env = task.env
    pose = RecoveryPostures(task, args.reference)
    # RecoveryPostures accepts one-based indices into this event-frame array.
    pose.ends = indices
    task.opening_postures = pose
    task.opening_laps = np.arange(len(indices)) + 1
    env.set_gravity_m_s2(args.gravity)
    offsets=np.zeros((len(indices),3))
    if args.validate_hold:
        offsets[:8]=np.random.default_rng(args.seed).uniform(-1.,1.,(8,3))*[.2,.2,.05]
        offsets[8:]=offsets[:8]
    task.reset(args.seed,center_mm=offsets)
    env.ramp_duration.fill_(env.substeps)
    palms=pose.expected_hand[indices,dict(pose.bodies)[env.palm],3:]
    delta=Rotation.from_quat(palms).apply(offsets)*.001
    position_error = max(np.linalg.norm(env.q[:, j, :3] - pose.expected_hand[indices, k, :3]
                                        - (delta if j==env.coin else 0.), axis=1).max()
                         for j, k in pose.bodies) * 1000.
    angle_error = max((Rotation.from_quat(env.q[:, j, 3:]).inv() *
                       Rotation.from_quat(pose.expected_hand[indices, k, 3:])).magnitude().max()
                      for j, k in pose.bodies)
    if position_error > .1 or angle_error > .002:
        raise ValueError(f'Seed FK mismatch: {position_error:.3f} mm, {angle_error:.4f} rad')
    rows = json.loads((args.reference / 'frames.json').read_text())
    left_plus = rows[0]['axis_palm'][1] < 0
    sign = 1 if left_plus else -1
    ref_heights = np.asarray([rows[i]['min_height_mm'] for i in indices])
    fingers = np.array([s.startswith(('MF','RF')) for s in env.drive.labels])
    targets = pose.motors[indices].copy()
    if balance is None:
        for k, preload in [(2, .3), (3, 1.2)]:
            chosen = slice(k * len(frames), (k + 1) * len(frames))
            targets[chosen, fingers] = routing_equilibrium(task, pose.q[indices[chosen]], preload)[:, fingers]
    else:
        wrist=np.array([s.startswith('WR') for s in env.drive.labels])
        other=~(fingers|wrist)
        neutral=routing_equilibrium(task,pose.q[indices],.3)
        for mask,gain in ((wrist,balance[:,0]),(other,balance[:,1])):
            targets[:,mask]+=gain[:,None]*(neutral[:,mask]-targets[:,mask])
        wrist_pairs=np.flatnonzero(wrist[::2])
        wrist_axes=[env.drive.pairs.index((name,None)) for name in ('WR1','WR2')]
        if set(wrist_axes)!=set(wrist_pairs):raise ValueError('Expected two independent wrist winch axes')
        flexion_pairs=[env.drive.pairs.index((name,None)) for name in ('MF3','RF3')]
        prior_tilt=np.zeros(len(indices))
        blend=balance[:,0].copy()
    record=args.record_case
    if (record is None)!=(args.record_folder is None) or (record is not None and not 0<=record<len(indices)):
        raise ValueError('Select one existing case and its recording folder')
    frames_for_video=[]
    rows_for_video=[]
    if record is not None:
        from coin_winch_motion import drive_frame,write_drive_rollout
        if env.bearings is not None:task.bearing_loads=[]
    records = [[] for _ in indices]
    dwell = np.zeros(len(indices), int)
    best = dwell.copy()
    valid = np.ones(len(indices), bool)
    tips=[env.ids[d+'1_tip'] for d in ('MF','RF')]
    for f in range(args.frames):
        cmd = targets.copy()
        if balance is None:
            moving = slice(len(frames), 2 * len(frames))
            cmd[moving] = pose.motors[np.minimum(len(pose.motors) - 1, indices[moving] + f + 1)]
        elif f:
            tilt=env.s[:,0,5]-rows[end]['axis_palm'][2]
            if wrist_settings is not None:
                demand=wrist_settings[:,0]+wrist_settings[:,1]*(tilt+30.*wrist_settings[:,2]*(tilt-prior_tilt))
                blend+=(demand.clip(0.,1.)-blend).clip(-.3,.3)
                original=pose.motors[indices][:,wrist]
                cmd[:,wrist]=original+blend[:,None]*(neutral[:,wrist]-original)
                prior_tilt=tilt.copy()
            offsets=np.zeros((env.n,len(env.drive.pairs)))
            offsets[:,wrist_pairs]=(-task.velocity[:,task.pairs[wrist_pairs,0]]*task.radius[wrist_pairs]
                                     *balance[:,2:3]).clip(-.009,.009)
            offsets[:,flexion_pairs]=(tilt*balance[:,3]*.001)[:,None]*[1.,-1.]
            if corrections is not None:
                for w,steps in enumerate(corrections):
                    for start,g1,g2,flex in steps:
                        if f<start:continue
                        for pair,amount in zip(wrist_axes,(g1,g2),strict=True):
                            channels=slice(2*pair,2*pair+2)
                            cmd[w,channels]+=amount*(neutral[w,channels]-pose.motors[indices[w],channels])
                        offsets[w,flexion_pairs]+=.001*flex*np.array([1.,-1.])
            cmd[:,::2]+=offsets
            cmd[:,1::2]-=offsets
            cmd=cmd.clip(-env.drive.params.max_travel,env.drive.params.max_travel)
        task.step_spools(cmd)
        body_speed=env.state.body_qd.numpy().reshape(env.n,env.nb,6)
        palm_rot=Rotation.from_quat(env.q[:,env.palm,3:])
        tip_pos=np.stack([palm_rot.inv().apply(env.q[:,tip,:3]-env.q[:,env.palm,:3])*1000 for tip in tips],axis=1)
        passive=None if env.bearings is None else env.bearings.passive.numpy()
        for w, row in enumerate(env.last_rows):
            left,right = ((row['positive_N'],row['negative_N']) if left_plus else
                          (row['negative_N'],row['positive_N']))
            minimum = min(left[1], right[2])
            clean = max(row['loads'][i] for i in (0,3,4,5,6)) < RELEASED
            upright = sign * row['axis_palm'][1] > .55 and abs(row['axis_palm'][2]) <= .31
            valid[w] &= (row['max_overlap_mm'] < .25 and row['min_height_mm'] >= ref_heights[w] - 40.
                         and max(row['peak_window_N'][3:]) < RELEASED)
            dwell[w] = dwell[w]+1 if valid[w] and upright and clean and minimum >= CATCH else 0
            best[w] = max(dwell[w],best[w])
            records[w].append(dict(frame=f+1,middle_N=left[1],ring_N=right[2],opposed_N=minimum,
                                   palm_omega_world_rad_s=body_speed[w,env.palm,3:].tolist(),
                                   middle_ring_tips_palm_mm=tip_pos[w].tolist(),
                                   hinge_damping_peak_Nm=None if passive is None else float(abs(passive[w]).max()),
                                   axis_palm=row['axis_palm'],center_palm_mm=row['center_palm_mm'],
                                   clean=clean,upright=upright,overlap_mm=row['max_overlap_mm'],
                                   valid=bool(valid[w]),hold_frames=int(dwell[w])))
        if record is not None:
            if env.bearings is not None:task.bearing_loads.append(env.bearings.passive.numpy())
            frames_for_video.append(drive_frame(task,record,np.empty(0),np.array([1])))
            rows_for_video.append(dict(env.last_rows[record],local_grip_frames=int(dwell[record])))
    if record is not None:
        write_drive_rollout(args.record_folder,task,record,frames_for_video,dict(events=[],failure=None,
                            component='initialized_MF_RF',max_local_hold_frames=int(best[record])),rows_for_video)
        write(args.record_folder/'evaluation.json',dict(controller='seated_middle_ring',backend=task.backend,
              physics=env.physics_info,gravity_m_s2=env.gravity_m_s2,recorded_world=record,seed=args.seed,
              source_frame=int(indices[record]+1),zero_initial_velocity=True,initial_offset_mm=task.reset_offsets[record].tolist(),
              max_applied_coin_force=env.coin_input_peak,max_direct_servo_force=env.servo_force_peak,
              solver_resets_per_world=task.initialization_calls,required_hold_frames=HOLD))
    result = [dict(source_frame=int(i+1),mode=modes[w] if balance is not None else modes[w//len(frames)],
                   balance_profile=None if balance is None else balance[w].tolist(),max_hold_frames=int(best[w]),
                   wrist_feedback=None if wrist_settings is None else wrist_settings[w].tolist(),
                   corrections=None if corrections is None else corrections[w],
                   reel_damping_s=None if damping is None else damping[w].tolist(),
                   reached_local_hold=bool(best[w]>=HOLD),measurements=records[w]) for w,i in enumerate(indices)]
    write(args.output,dict(backend=task.backend,physics=env.physics_info,gravity_m_s2=env.gravity_m_s2,seed=args.seed,
          paired_validation_file=str(args.validate_hold) if args.validate_hold else None,initial_offsets_mm=task.reset_offsets.tolist(),
          parent_file=str(args.refine_wrist or args.damp_hold) if parent else None,parent_channel_max_errors=None if parent is None else
          {k:max(abs(a[k]-b[k]) for a,b in zip(records[0],parent['measurements'])) for k in ('middle_N','ring_N','overlap_mm')},
          reference=str(args.reference.resolve()),receiving_pose_initialized=True,zero_initial_velocity=True,
          source_pose_max_position_error_mm=float(position_error),source_pose_max_orientation_error_rad=float(angle_error),
          solver_resets_per_world=task.initialization_calls,max_applied_coin_force=env.coin_input_peak,
          max_direct_servo_force=env.servo_force_peak,cases=result))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--record-case',type=int)
    ap.add_argument('--record-folder',type=Path)
    ap.add_argument('--reference',type=Path,default=RUNS/'two_beat_ppo_41967513/nominal_0002')
    ap.add_argument('--gravity',type=float,default=.5)
    ap.add_argument('--frames',type=int,default=16)
    ap.add_argument('--rotor-drag',action='store_true')
    ap.add_argument('--reflected-rotors',action='store_true')
    ap.add_argument('--hinge-scale',type=float,help='Scale the imported passive hinge damping in native XPBD')
    feedback=ap.add_mutually_exclusive_group()
    feedback.add_argument('--balance',action='store_true',help='From the last seated source frame, unload the wrist and balance disk tilt using only winches')
    feedback.add_argument('--tune-wrist',action='store_true',help='Use measured disk tilt and tilt change to regulate wrist tendon equilibrium blend')
    feedback.add_argument('--refine-wrist',type=Path,help='Preserve a measured early hold and test timed independent WR1/WR2 or digit winch corrections')
    feedback.add_argument('--validate-hold',type=Path,help='Compare the selected hold with frozen winches on eight paired unseen coin offsets')
    feedback.add_argument('--damp-hold',type=Path,help='Use the measured seated grasp to tune substep finger and wrist damping through motor travel')
    ap.add_argument('--seed',type=int,default=97621058)
    ap.add_argument('--output',type=Path,required=True)
    run(ap.parse_args())
