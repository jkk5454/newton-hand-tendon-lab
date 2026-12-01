"""Frame-level PPO on original free-coin starts with Newton's native XPBD dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from coin_first_handoff_ppo import load_torch, save_checkpoint
from coin_roll_loop_verify import anatomy, continuous_solver_sample, evaluate
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_digit_timing import actor_critic
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion import certified_stage_motion, motion_metrics, summarize, write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_task import ROOT, measurements
from coin_winch_sustained_reward import SustainedLoopReward

RUNS = ROOT / "outputs/coin_validation/winch_cycle"
EVENTS = ("initial_FF_MF", "out_MF_RF", "out_RF_LF", "thumb_pickup", "little_release",
          "palmar_carry", "index_receives", "return_FF_MF")
GRAVITY = (.5, 1., 2.5, 5., 7.5, 9.81)
ACTIONS = 21  # 19 differential winches, reference speed, and winch rate limit


def winch_action_layout(saved, saved_width, base_width, enabled):
    """Keep learned channels at their checkpoint indices and append new groups."""
    legacy = {'dorsal_pair_preload': (23, 6), 'pinch_reel_hold': (29, 1),
              'learn_pivot_curl': (30, 2), 'index_range_mm': (23, 6)}
    saved = saved or {}
    if enabled.get('native_free_reels') or saved.get('native_free_reels'):
        legacy['native_free_reels'] = (23, 38)
    if enabled.get('receipt_transport') or saved.get('receipt_transport'):
        legacy['receipt_transport'] = (61, 6)
    if enabled.get('anticipatory_transport') or saved.get('anticipatory_transport'):
        legacy['anticipatory_transport'] = (67, 3)
    if enabled.get('middle_brake') or saved.get('middle_brake'):
        legacy['middle_brake'] = (70,1)
    inherited = saved.get('winch_action_layout')
    if inherited is None:
        inherited = {key: list(range(start, start + size)) for key, (start, size) in legacy.items()
                     if saved.get(key)}
    layout = {}
    width = max(saved_width, base_width, 23 if any(enabled.values()) else 0)
    for key, (_, size) in legacy.items():
        if key in inherited:
            channels = list(inherited[key])
            if (not enabled[key] or len(channels) != size or len(set(channels)) != size
                    or min(channels) < 23 or max(channels) >= saved_width):
                raise ValueError(f'Inconsistent checkpoint action channels for {key}')
            layout[key] = channels
        elif enabled[key]:
            layout[key] = list(range(width, width + size))
            width += size
    return layout, width


def motor_segments(opening, loop, labels):
    segments = []
    for path, start, stop in ((opening, 0, 3), (loop, 3, 8)):
        audit = json.loads((path / "audit.json").read_text())
        events = audit["events"][:stop]
        if tuple(event["event"] for event in events) != EVENTS[:stop]:
            raise ValueError(f"Missing sequence of physical handoffs in {path}")
        with np.load(path / "rollout.npz") as recording:
            if recording["cable_labels"].tolist() != labels:
                raise ValueError("Reference winch channel order differs")
            frames = recording["motor_m"]
            boundaries = [0] + [event["frame"] for event in events]
            segments.extend(frames[boundaries[i]:boundaries[i + 1]].copy() for i in range(start, stop))
    return segments


def distance_from_hand(task):
    # Conservative reach check. The closest digit link or fingertip origin is measured in world space.
    e = task.env
    hand = e.q[:, task.hand_points, :3]
    return 1000. * np.linalg.norm(hand - e.q[:, e.coin:e.coin + 1, :3], axis=-1).min(axis=1)


def unsupported_escape(distance_mm, unloaded_frames):
    return (distance_mm > 75.) & (unloaded_frames >= 3)


def regrasp_measurements(t):
    e=t.env
    gap=t.middle_return_probe.links(e.state.body_q,e.state.body_qd)[:,0,:,0].min(1)
    return np.column_stack((1000.*gap,e.s[:,0,39],e.s[:,0,2]))


def receipt_exploration_gate(progress, pose, depth, loads, positive, negative, late):
    """Begin exploration from live approach geometry or the first correct-face receipt."""
    from coin_winch_supported_transfer import signed_roll
    angle=np.rad2deg(signed_roll(progress.face,pose[:,3:]))
    travel=progress.origin[:,1]-pose[:,1]
    opposed=np.where(progress.parity==1,np.minimum(positive[:,1],negative[:,2]),
                                         np.minimum(negative[:,1],positive[:,2]))
    early=(angle>=30.) & (travel>=4.) & (loads[:,1]>=.012)
    received=(angle>=100.) & (travel>=8.) & (opposed>=.004)
    return (progress.stage==1) & (depth<0.) & np.where(late,received,early)


def commands_for_frame(t, stages, age, segments, raw, residual, progress=None, alive=None):
    action = np.tanh(raw)
    capture = getattr(t,"catch_guide",None) is not None
    stroke_range = np.full((t.env.n,1), .008)
    if capture:
        stroke_range[:,0] *= np.where(stages==0,.2,np.where(stages==1,.2+.8*np.minimum(age/6.,1.),1.))
    demand = stroke_range * action[:, :19]
    if getattr(t,'early_reel_range_mm',None) is not None:
        # Give PPO independent wrist and pinch-aperture authority while retaining small distal movements.
        # Once the nominal range reaches 8 mm at the first transfer, this floor has no effect.
        scale = np.maximum(stroke_range[:,0],np.where(stages<=1,t.early_reel_range_mm*.001,0.))
        demand[:,t.early_reel_pairs] = scale[:,None]*action[:,t.early_reel_pairs]
    residual += .4 * (demand - residual)
    baseline = []
    for stage, sample in zip(stages, age, strict=True):
        tape = segments[stage]
        pos = min(sample, len(tape) - 1)
        left = int(pos)
        baseline.append(tape[left] + (pos - left) * (tape[min(left + 1, len(tape)-1)] - tape[left]))
    adjustment = np.stack((residual, -residual), axis=2).reshape(t.env.n, 38)
    nominal = np.asarray(baseline)
    if np.any(np.asarray(t.opening_wrist_gain) != 1.):
        # Release the calibrated launch limit gradually after a real middle/ring catch.
        blend = np.where(stages < 2, 0., np.where(stages == 2, np.minimum(age / 8., 1.), 1.))
        nominal[:, t.wrist_cables] *= (t.opening_wrist_gain + (1.-t.opening_wrist_gain)*blend)[:, None]
    if getattr(t, "catch_guide", None) is not None:
        guide_worlds = alive
        if hasattr(t, 'donor_dwell'):
            guide_worlds = alive & ((progress.stage != 1) | (t.frame - progress.last >= t.donor_dwell) | progress.cross)
        nominal = t.catch_guide.apply(t,progress,nominal,guide_worlds)
    if getattr(t,'opening_grip',None) is not None:
        nominal=t.opening_grip.apply(t,progress,age,nominal)
    if hasattr(t,'launch_phase'):
        nominal=t.launch_phase.apply(t,progress,age,nominal,alive)
    if getattr(t,'seated_grip',None) is not None:
        nominal=t.seated_grip.apply(t,progress,nominal)
    if getattr(t,'wrist_tracking',None) is not None:nominal=t.wrist_tracking.phase(t,nominal,stages,age)
    if getattr(t,"wrist_gravity",None) is not None:nominal=t.wrist_gravity.apply(t,nominal)
    target = nominal + adjustment
    phase=getattr(t,'launch_phase',None)
    if getattr(phase,'wrist_limit',None) is not None and not phase.auxiliary:
        target=phase.wrist_limit.apply(t,progress,target,alive)
    if raw.shape[1] >= ACTIONS + 2:
        # A differential motor command cannot independently take up slack on both sides.
        # Give MF/RF a common-mode travel command after launch and fade it on capture.
        envelope = np.where(stages==1, np.minimum((age+1.)/3.,1.),
                            np.where(stages==2,np.maximum(1.-age/3.,0.),0.))
        for i,mask in enumerate(t.receiver_cables):
            target[:,mask] += (.008*envelope*action[:,ACTIONS+i])[:,None]
    release=getattr(t,'relative_thumb_release',None)
    if release is not None:
        release.command(progress,alive,t.prev,target,action,age,t.env.load)
    carry=getattr(t,'supported_palmar_carry',None)
    if carry is not None:
        carry.command(progress,alive,t.prev,target)
    # Keep the measured initialization trajectory accessible, then limit abrupt cable reversals.
    slew = np.where(stages == 0, .030, .006) * np.exp(1.3 * action[:, 20])
    if capture:
        # A neutral policy can request the screened winch trajectory; negative actions can slow it down.
        slew = np.where(stages<=1,2*t.env.drive.params.max_travel*np.exp(3.*action[:,20]),slew)
    actual = t.prev + np.clip(target - t.prev, -slew[:, None], slew[:, None])
    if getattr(t,'palmar_reels',None) is not None:
        t.palmar_reels.command(stages,alive,action,t.prev,actual,residual,t.env.drive.params.max_travel)
    return actual.clip(-t.env.drive.params.max_travel, t.env.drive.params.max_travel), np.exp(.7 * action[:, 19])


def observation(task, progress, age, residual, last, distance):
    n = task.env.n
    geometry = sensors(task, progress, True, pivot_unloaded=getattr(task,'pivot_unloaded',None))
    if getattr(task, 'observe_palm_twist', False):
        twist = task.env.palm_relative_twist
        geometry = np.column_stack((twist[:, :3] * 3., twist[:, 3:] * .12, geometry))
    if getattr(task,'native_departure',False):
        from coin_winch_native_reference import ring_arc_fraction
        e=task.env
        arc=ring_arc_fraction(e.q[:,task.ring_links,:3],e.q[:,e.coin,:3])
        clearance=(-e.s[:,0,39] if task.frame else
                   np.array([-anatomy(q,task.ids)['palmar_depth_mm'] for q in e.q]))
        geometry=np.column_stack(((arc-.4)*3.,clearance/20.,geometry))
    if getattr(task, 'opening_trace', None) is not None:
        geometry = np.column_stack((task.opening_trace.read(task, progress.count), geometry))
    if getattr(task,'little_reach',None) is not None:
        geometry = np.column_stack((task.little_reach.read(task).observation,geometry))
    if getattr(task.env,'thumb_support',None) is not None:
        geometry=np.column_stack((task.env.thumb_support.observation(progress.stage,task.frame),geometry))
    if getattr(task,'observe_pivot_crossing',False):
        from coin_winch_supported_transfer import pivot_relative_yz
        # MF and RF coordinates remain in the same order when the supporting finger changes.
        current=progress.stage
        middle=pivot_relative_yz(task.env.q,task.ids,np.ones(n,int))
        ring=pivot_relative_yz(task.env.q,task.ids,np.full(n,2,int))
        relative=np.column_stack((middle,ring))*.05*np.isin(current,(1,2))[:,None]
        geometry=np.column_stack((relative,geometry))
    if getattr(task,'index_probe',None) is not None:
        from coin_winch_native_return import index_geometry
        receiving=np.isin(progress.stage,(4,5,6))
        features=np.zeros((n,6))
        if receiving.any():
            pairs=index_geometry(task)[receiving]
            features[receiving]=np.column_stack((pairs[:,:,0]/.04,pairs[:,:,1]/.25)).clip(-6.,6.)
        geometry=np.column_stack((features,geometry))
    if getattr(task,'middle_return_probe',None) is not None:
        receiving=np.isin(progress.stage,(6,7))
        features=np.zeros((n,8))
        if receiving.any():
            e=task.env
            gaps=task.middle_return_probe.links(e.state.body_q,e.state.body_qd)[receiving,0]
            bits=e.bits[receiving,0,:,0]
            opposed=np.where(e.s[receiving,0,4]<0,
                np.minimum(e.negative[receiving,0],e.positive[receiving,1]),
                np.minimum(e.positive[receiving,0],e.negative[receiving,1]))
            features[receiving]=np.column_stack((gaps[:,:,0]/.04,gaps[:,:,1]/.25,
                ((bits&3)==3).mean(1),opposed/.12)).clip(-6.,6.)
        geometry=np.column_stack((features,geometry))
    if getattr(task, "dorsal_preload", None) is not None:
        geometry = np.column_stack((task.dorsal_preload.observation(progress.stage), geometry))
    if getattr(task, 'pinch_reel_hold', None) is not None:
        geometry = np.column_stack((task.pinch_reel_hold.observe(task.frame, progress.stage, task.prev), geometry))
    if getattr(task,'observe_receiver_faces',False):
        from coin_winch_supported_transfer import receiver_face_coordinates
        geometry=np.column_stack((receiver_face_coordinates(task.env.q,task.ids,progress.stage,progress.parity)/20.,geometry))
    if getattr(task,'pivot_curl',None) is not None:
        geometry=np.column_stack((task.pivot_curl.observe(progress.count,progress.stage,task.prev),geometry))
    if getattr(task,'palm_hull_sensor',None) is not None:
        geometry=np.column_stack((task.palm_hull_sensor.features(task,progress.stage),geometry))
    if getattr(task,'anticipatory_transport',False):
        from coin_winch_supported_transfer import receiver_face_coordinates
        upcoming=receiver_face_coordinates(task.env.q,task.ids,np.full(n,2,int),progress.parity)
        geometry=np.column_stack((upcoming/20.*np.isin(progress.stage,(1,2))[:,None],geometry))
    if getattr(task,'forecast_receiver',False):
        from coin_winch_receipt_transport import landing_coordinates
        landing=landing_coordinates(task.env.q,task.ids,progress.stage,progress.parity,progress.origin,progress.face)
        geometry=np.column_stack((landing/20.,geometry))
    state = np.column_stack((geometry, np.minimum(age / 45., 3.),
                            residual / .008, last * 100., distance / 50.,
                            np.broadcast_to(task.env.gravity_m_s2 / 9.81,(n,)), np.eye(8)[progress.stage])
                           )
    if getattr(task, "sense_contact_slip", False):
        dorsal = np.isin(progress.stage, (1, 2))
        state = np.column_stack((state, task.env.audit.dorsal_features * dorsal[:, None]))
    return state.clip(-10., 10.).astype(np.float32)


def anchor_observation(state, width, appended_features):
    """Select the historical input block, between newer leading and trailing sensors."""
    end = state.shape[1] - appended_features
    if not 0 < width <= end or appended_features < 0:
        raise ValueError("The recorded anchor features must fit in the policy observation")
    return state[:, end-width:end]


def expanded_observation_weights(torch, weights, groups, trailing):
    """Retain the columns of every existing sensor block when inserting newly enabled sensors."""
    blocks=[]
    start=0
    for width, inherited in groups:
        if not width:
            continue
        if inherited:
            blocks.append(weights[:,start:start+width])
            start+=width
        else:
            blocks.append(weights.new_zeros((weights.shape[0],width)))
    blocks.append(weights[:,start:])
    if trailing:
        blocks.append(weights.new_zeros((weights.shape[0],trailing)))
    return torch.cat(blocks,dim=1)


def receiver_face_score(positive, negative, parity, origin, face, pose, stage=1):
    """Score the two opposing disk faces required by the physical outward handoff verifier."""
    if stage not in (1,2):raise ValueError('Expected the first or second dorsal transfer')
    toward_receiver = np.clip((origin[:, 1]-pose[:, 1])/(12. if stage==1 else 10.), 0., 1.)
    rotation = np.clip(2.*(1.-np.sum(face*pose[:, 3:6], axis=1)), 0., 1.)
    gate = toward_receiver * rotation
    left_plus=(stage==1)==(parity==1)
    pivot = np.where(left_plus, positive[:,stage], negative[:,stage])
    caught = np.where(left_plus, negative[:,stage+1], positive[:,stage+1])
    other = np.where(left_plus, positive[:,stage+1], negative[:,stage+1])
    donor, receiver, same = (np.clip(f/.012, 0., 1.) for f in (pivot, caught, other))
    wrong = gate * same * (1.-receiver)
    return gate*(.7*donor + 1.5*np.minimum(donor, receiver) + .3*receiver) - wrong, wrong


def supported_roll_reward(reward,stages,loads,old_speed,new_speed):
    """Pay positive dorsal shaping while its pivot finger carries load. Keep negative progress."""
    dorsal=(stages==1)|(stages==2)
    pivot=loads[np.arange(len(stages)),np.minimum(stages,2)]
    suppressed=np.where(dorsal&(pivot<.012),np.maximum(reward,0.),0.)
    reversals=(old_speed*new_speed<0)&(np.minimum(abs(old_speed),abs(new_speed))>.15)
    return reward-suppressed-.12*np.mean(reversals,axis=1),suppressed


def initial_flip_support(rows, events, failure=None):
    """Measure advance while the middle finger carries the coin, starting at the audited initial grip."""
    grip = next((e for e in events if e['event']=='initial_FF_MF'), None)
    if grip is None:
        return None
    caught = next((e['frame'] for e in events if e['event']=='out_MF_RF'), len(rows))
    if failure is not None:
        caught = min(caught,failure['frame']-1)
    pose = rows[grip['frame']-1]
    face = np.asarray(pose['axis_palm'])
    after = rows[grip['frame']:caught]
    loaded = [r for r in after if r['loads'][1] >= .012]
    first_ring_touch=next((r['frame'] for r in after if r['loads'][2]>=.004),caught+1)
    solo = [r for r in loaded if r['frame']<first_ring_touch and r['loads'][0]<.004]
    receipt = next((i for i,r in enumerate(after) if r['loads'][2]>=.012),None)
    witness = []
    if receipt is not None and 'loop_measurement' in after[receipt]:
        from coin_winch_supported_transfer import signed_roll
        axes=np.asarray([pose['axis_palm'],*[r['axis_palm'] for r in after]])
        turn=np.rad2deg(np.cumsum(signed_roll(axes[:-1],axes[1:])))
        for j in range(max(0,receipt-2),min(receipt+3,len(after))):
            r=after[j]
            positive,negative=r['positive_N'],r['negative_N']
            opposed=max(min(positive[1],negative[2]),min(negative[1],positive[2]))
            witness.append(dict(frame=r['frame'],ff_mf_rf_N=r['loads'][:3],best_opposing_face_pair_N=opposed,
                                palmar_depth_mm=r['loop_measurement']['palmar_depth_mm'],
                                ringward_travel_mm=pose['center_palm_mm'][1]-r['center_palm_mm'][1],
                                signed_roll_deg=float(turn[j])))
    stats=dict(measured_frames=len(after),middle_loaded_frames=len(loaded),
                middle_only_frames_before_receipt=len(solo),
                first_middle_only_frame=solo[0]['frame'] if solo else None,
                max_middle_supported_turn_deg=max((float(np.degrees(np.arccos(np.clip(face @ r['axis_palm'],-1.,1.))))
                                                    for r in loaded),default=0.),
                first_ring_load_frame=after[receipt]['frame'] if receipt is not None else None,
                first_ring_load_witness=witness)
    if 'loop_measurement' in pose:
        from coin_winch_supported_transfer import dorsal_pivot_runs, ring_arrival_timing, receiver_contact_sequence
        # Grip verification certifies contact, but different incoming states can satisfy it.
        # Report the clearance and its measured approach speed at that same event.
        frame = grip['frame']
        earlier = rows[max(0, frame - 3)]
        clearance = -float(pose['loop_measurement']['palmar_depth_mm'])
        entry = dict(dorsal_clearance_mm=clearance)
        interval = frame - earlier['frame']
        if interval:
            prior_clearance = -float(earlier['loop_measurement']['palmar_depth_mm'])
            entry['inward_speed_prior_mm_s'] = 30. * (prior_clearance - clearance) / interval
        if 'wr1_velocity_rad_s' in pose:
            entry['wr1_velocity_rad_s'] = pose['wr1_velocity_rad_s']
        if len(after) >= 2:
            entry['dorsal_clearance_two_frames_later_mm'] = -float(after[1]['loop_measurement']['palmar_depth_mm'])
        stats['initial_grip_state'] = entry
        stats['dorsal_continuous_support']=dorsal_pivot_runs([pose,*after])
        stats['first_ring_substep']=ring_arrival_timing([pose,*after])
        stats['first_receiver_follow_through']=receiver_contact_sequence([pose,*after])
    return stats


def episode(t, torch, net, segments, seed, worlds_jitter, horizon, loops, *, train, record=None, practice=None,
            paired_offsets=None, component_video=None, native_departure_practice=False, return_practice=None,
            pickup_output=None,hold_after_prelude=False,receiver_seat=None,frozen_policy_seed=None):
    episode_start = perf_counter()
    frozen_rng = None
    if frozen_policy_seed is not None:
        if train or practice is not None or receiver_seat is not None or return_practice is not None:
            raise ValueError('Frozen policy sampling requires an original-start evaluation')
        frozen_rng = torch.Generator(device='cpu').manual_seed(frozen_policy_seed)
    if hold_after_prelude and (train or return_practice is None or pickup_output is not None):
        raise ValueError('Held-spool control applies only to a measured conditional evaluation')
    if receiver_seat is not None and (native_departure_practice or return_practice is not None or practice is not None):
        raise ValueError('The moving MF/RF prelude has its own initial condition')
    direct = None
    anticipatory=None
    if getattr(t,'native_free_reels',False):
        from coin_winch_free_reels import FreeReels
        direct = FreeReels(t.env.n,t.env.drive.labels,t.winch_action_layout['native_free_reels'],
                           learn_tempo=getattr(t,'learn_receipt_tempo',False),transport=getattr(t,'receipt_transport',None))
        if getattr(t,'anticipatory_transport',False):
            from coin_winch_receipt_transport import AnticipatoryTransport
            anticipatory=AnticipatoryTransport(direct.transport,t.winch_action_layout['anticipatory_transport'],t.env.n)
    resets = t.initialization_calls
    variation=getattr(t,'physical_variation',None)
    nominal_receipts = (np.arange(1,t.env.n,4) if native_departure_practice and
                        getattr(t,'balanced_departure_material',False) else np.empty(0,int))
    if hasattr(t,'launch_phase'):t.launch_phase.reset(practice is not None)
    calibration_worlds = 0
    near_worlds = np.zeros(t.env.n,bool)
    nominal_policy = np.zeros(t.env.n,bool)
    early_takeover = np.zeros(t.env.n,bool)
    receipt_prefixes={}
    receipt_origin=(getattr(t,'receipt_exploration_origin_mm',None)
                    if train and practice is None and return_practice is None and receiver_seat is None else None)
    mixed_originals=(variation is not None and direct is not None and receipt_origin is not None
                     and not native_departure_practice and paired_offsets is None and bool(getattr(t,'receipt_prefixes',())))
    episode_material=(variation.set_episode(t.physical_span,seed,nominal_worlds=nominal_receipts)
                      if variation is not None and not mixed_originals else None)
    teacher=getattr(t,'receipt_demonstration',None) if receipt_origin is not None else None
    reference_practice=receipt_origin is not None and getattr(t,'native_reference',None) is not None
    wrist_control=getattr(t,'native_depth_control',None) if practice is None else None
    if wrist_control is not None:
        wrist_control.reset()
        adjusted_wrist_frames=np.zeros(t.env.n,int)
        peak_wrist_mm=np.zeros(t.env.n)
    handover=[]
    if t.catch_guide is not None:
        t.catch_guide.previous_count.fill(-1)
    if return_practice is not None:
        if record is not None or practice is not None or native_departure_practice:
            raise ValueError('A conditional thumb return requires a separate rollout')
        return_practice.reset(t,seed)
    elif receiver_seat is not None:
        receiver_seat.reset(t,seed)
    elif practice is not None:
        if record is not None:
            raise ValueError("Seated component trials have their own reports and cannot be saved as full-task rollouts")
        source_frames=practice.reset(t,seed)
    elif native_departure_practice:
        if not train or not reference_practice:
            raise ValueError('Native departure practice requires a certified native reference, origin and training policy')
        calibration_worlds=t.env.n
        from coin_winch_native_reference import departure_starts
        offsets,perturbed=departure_starts(receipt_origin,t.env.n,t.departure_radius_mm,seed)
        t.reset(seed,center_mm=offsets)
    elif paired_offsets is not None:
        t.reset(seed,center_mm=paired_offsets)
    elif train and (t.capture_origin is not None or receipt_origin is not None):
        offsets = np.random.default_rng(seed).uniform(-1.,1.,(t.env.n,3))*worlds_jitter
        offsets[:,2] *= .25
        calibration_worlds = max(1,t.env.n//3)
        origin=t.capture_origin if receipt_origin is None else np.asarray(receipt_origin)
        offsets[:calibration_worlds] = origin + offsets[:calibration_worlds]*.12
        offsets[0] = origin
        if receipt_origin is not None:
            # Replicas share a real starting pose and explore independently at the threshold.
            offsets[:max(1,calibration_worlds//2)] = origin
        if direct is not None and receipt_origin is not None:
            calibration_worlds = max(1,t.env.n//2)
            nominal_worlds = max(1,calibration_worlds//2)
            offsets[:calibration_worlds] = origin + np.random.default_rng(seed+1).uniform(
                -1.,1.,(calibration_worlds,3))*[.002,.002,.0005]
            offsets[:nominal_worlds] = origin
            # Train some fully on-policy openers near the known feasible start, along with broad draws.
            radius = getattr(t, 'native_free_radius_mm', None)
            if radius is not None:
                near_worlds[calibration_worlds:calibration_worlds+t.env.n//4] = True
                nominal_policy[calibration_worlds:calibration_worlds+t.env.n//8] = True
                near_worlds[nominal_policy] = False
                early_takeover[calibration_worlds-t.env.n//8:calibration_worlds] = True
                offsets[nominal_policy | early_takeover] = origin
                offsets[near_worlds] = origin + np.random.default_rng(seed+2).uniform(
                    -1.,1.,(near_worlds.sum(),3))*[radius,radius,.25*radius]
            if getattr(t,'receipt_prefixes',None) and t.env.gravity_m_s2==9.81:
                from coin_winch_free_reels import assign_receipt_starts
                receipt_prefixes=assign_receipt_starts(offsets,nominal_worlds,nominal_policy,near_worlds,origin,t.receipt_prefixes,
                                                      replicate_intact=getattr(t,'replicate_intact_receipt',False))
            if mixed_originals:
                protected=(np.arange(t.env.n)<calibration_worlds) | nominal_policy | near_worlds
                episode_material=variation.set_episode(t.physical_span,seed,nominal_worlds=np.flatnonzero(protected))
        t.reset(seed,center_mm=offsets)
    else:
        t.reset(seed, worlds_jitter)
    e = t.env
    if getattr(t, 'dorsal_preload', None) is not None:
        t.dorsal_preload.reset()
    if getattr(t, 'pinch_reel_hold', None) is not None:
        t.pinch_reel_hold.reset()
    if getattr(t,'pivot_curl',None) is not None:
        t.pivot_curl.reset()
    if getattr(t, 'sense_contact_slip', False):
        e.audit.dorsal_features.fill(0.)
    if getattr(t,'observe_pivot_duty',False):
        t.pivot_unloaded = None  # This episode has not integrated a control frame yet.
    if getattr(t,'palmar_reels',None) is not None:
        t.palmar_reels.motion.fill(0.)
    if getattr(t,'opening_grip',None) is not None:t.opening_grip.reset(t)
    e.ramp_duration.fill_(e.substeps)
    if record is not None or component_video is not None:
        t.record_all_worlds()
    progress = Progress(t)
    relative_release=getattr(t,'relative_thumb_release',None)
    if relative_release is not None:
        relative_release.reset()
    carry=getattr(t,'supported_palmar_carry',None)
    if carry is not None:
        carry.reset()
    n = e.n
    pickup_recording = None
    if return_practice is not None:
        if pickup_output is not None and return_practice.manifest['initial_phase']=='thumb_pickup':
            from coin_winch_native_return import PickupRecording
            pickup_recording = PickupRecording(t)
        seated = return_practice.acquire(t,progress,pickup_recording)
        valid_policy_frames = np.zeros(n,int)
        repinch_frames=np.zeros(n,int)
        repinch_shared=np.zeros(n,int)
        repinch_opposed=np.zeros(n)
        repinch_hold=np.zeros(n,int)
        repinch_depth=np.full(n,np.inf)
        first_policy_stroke = np.zeros(n)
        window_velocity,window_motors=[t.velocity.copy()],[t.prev.copy()]
        release_peak = np.zeros(n)
        release_credit = np.zeros(n)
        thumb_shared = np.zeros(n,int)
        thumb_loaded = np.zeros(n,int)
        post_release_travel = np.zeros((n,3))
        local_events = [[] for _ in range(n)]
        entry_thumb_gaps = return_practice.gaps_mm(e)
        best_supported_gaps = entry_thumb_gaps.copy()
        nearest_frames = np.full_like(entry_thumb_gaps,t.frame,dtype=int)
    if receiver_seat is not None:
        seated=receiver_seat.acquire(t,progress,len(net.logstd) if record is not None else None)
        seat_events=[[] for _ in range(n)]
        seat_stages=np.zeros((n,8),int)
        longest_second_hold=np.zeros(n,int)
    if native_departure_practice:
        second_policy_frames=np.zeros(n,int)
    exploring=np.ones(n,bool)
    if receipt_origin is not None:
        exploring[:calibration_worlds]=False
    opening_trace = getattr(t, 'opening_trace', None)
    if opening_trace is not None:
        opening_cost = np.zeros(n)
        if native_departure_practice:
            exploring[perturbed] = True
    if train and direct is None and receipt_origin is not None and getattr(t,'sample_from_reset',False):
        exploring.fill(True)
    first_draw=np.where(exploring,1,0)
    ppo_active=exploring
    if teacher is not None or reference_practice:
        suffix_streak=np.zeros((n,2),int)
    sustained = None
    if getattr(t, 'sustained_loop', False):
        full_origin = practice is None and receiver_seat is None and return_practice is None and not native_departure_practice
        sustained = SustainedLoopReward(n, full_origin, reflip_bonus=getattr(t,'reflip_bonus',0.))
    learner = Selector(torch, net, train, gamma=sustained.gamma if sustained else .988,
                       gae_lambda=sustained.gae_lambda if sustained else .96, use_action_masks=direct is not None)
    center, axis = measurements(e)
    initial = [anatomy(pose, t.ids) for pose in e.q]
    age = np.zeros(n) if practice is None else practice.stage(t,progress,source_frames)
    local_hold=np.zeros(n,int)
    residual, last = np.zeros((n, 19)), np.zeros_like(t.prev)
    extended_opening=np.isin(np.arange(n),[w for w,opening in receipt_prefixes.items() if 'through_dorsal_frame' in opening.meta])
    brake_channel=t.winch_action_layout['middle_brake'][0] if getattr(t,'middle_brake',False) else None
    little_tension=None
    if getattr(t,'little_tension_control',False):
        from coin_winch_tension_tracking import LittleFingerTension
        little_tension=LittleFingerTension(e)
    if brake_channel is not None:
        middle_reels=np.flatnonzero([s.startswith('MF') for s in e.drive.labels])
        if len(middle_reels)!=6:raise ValueError('Middle retention requires the six MF physical winches')
        brake_opportunities=np.zeros(n,int)
        brake_frames=np.zeros(n,int)
        brake_peak=np.zeros(n)
    departure_offset=np.zeros_like(t.prev) if getattr(t,'native_departure',False) else None
    if receiver_seat is not None:
        departure_offset[seated]=t.prev[seated]-t.native_entry_strokes
    native_ring_metrics=np.zeros((n,4)) if departure_offset is not None else None
    pivot_shaping = None
    if getattr(t, 'ring_pivot_reward', False):
        from coin_winch_native_reference import RingPivot
        pivot_shaping = RingPivot(n)
    reach_shaping = None
    regrasp_shaping = None
    if getattr(t,'middle_return_probe',None) is not None:
        from coin_winch_native_return import RegraspProgress
        regrasp_shaping=RegraspProgress(n)
    index_shaping = None
    if getattr(t,'index_probe',None) is not None:
        from coin_winch_native_return import IndexApproach, index_geometry
        index_shaping=IndexApproach(n)
        index_credit_total=np.zeros(n)
    if getattr(t,'little_reach',None) is not None and practice is None:
        from coin_winch_little_reach import ReachReward
        reach_shaping = ReachReward(n)
        reach_before = t.little_reach.read(t)
        reach_depth = np.array([g['palmar_depth_mm'] for g in initial])
    distance = distance_from_hand(t)
    unloaded, peak_event, frames = (np.zeros(n, int) for _ in range(3))
    escaped, alive = np.zeros(n, bool), np.ones(n, bool)
    if return_practice is not None or receiver_seat is not None:
        alive &= seated
    previous_face_score = np.zeros(n)
    previous_second_face_score = np.zeros(n)
    previous_entry_quality=np.zeros(n)
    previous = np.zeros(n)
    new_stage = np.ones(n, bool)
    sum_change, returns = np.zeros(n), np.zeros(n)
    discounted_returns=np.zeros(n)
    suppressed_shape=np.zeros(n)
    finger_axes=[i for i,name in enumerate(t.names) if not name.startswith('WR')]
    wrist_axis=t.names.index('WR1')
    old_finger_speed=t.velocity[:,finger_axes].copy()
    load_frames = np.zeros(n, int)
    ring_extra_peak = np.zeros((n, 3))
    surface = None
    side = None
    dorsal_credit=getattr(t,'dorsal_credit_only',False) and practice is None
    second_credit=getattr(t,'released_ring_credit',False) and dorsal_credit
    if second_credit:
        removed_second_credit=np.zeros((n,3))
    pivot_credit=getattr(t,'substep_pivot_credit',False) and practice is None
    continuity=None
    if getattr(t,'handoff_continuity',False) and practice is None and return_practice is None:
        from coin_winch_supported_transfer import HandoffContinuity,pivot_relative_yz,lower_rim_mm
        continuity=HandoffContinuity(n)
        perch_reward=np.zeros(n)
    released_roll = None
    early_wrist_mm = getattr(t,'handoff_wrist_range_mm',0.)
    peak_early_wrist = np.zeros((n,2)) if early_wrist_mm else None
    wide_clock = getattr(t, 'wide_first_clock', False)
    first_clock_rates = [[] for _ in range(n)] if wide_clock else None
    if getattr(t, 'released_middle_roll', False) and practice is None and return_practice is None:
        from coin_winch_supported_transfer import ReleasedMiddleRoll
        from coin_winch_native_reference import ring_arc_fraction
        released_roll = ReleasedMiddleRoll(n, substep_credit=getattr(t, 'substep_middle_roll', False))
    if pivot_credit:
        removed_pivot_credit=np.zeros((n,2))
    if dorsal_credit:
        depth_before=np.array([g['palmar_depth_mm'] for g in initial])
        removed_credit=np.zeros((n,2))
    if getattr(t,'transfer_sensor',None) is not None:
        from coin_winch_supported_transfer import SupportedTransfer
        surface=SupportedTransfer(n,getattr(t,'penalize_loaded_slip',False))
        if getattr(t,'dorsal_side_reward',False) and practice is None:
            from coin_winch_supported_transfer import DorsalSideCost
            side = DorsalSideCost(n)
        surface_pose=np.column_stack((center*1000.,axis))
        surface_load=e.load
        surface_gaps=t.transfer_sensor.readings(e.state.body_q,e.state.body_qd)[:,:,0]
    rows = [[] for _ in range(n)] if not train or record is not None else None
    initial_face_loads=[] if record is not None and getattr(t,'audit_initial_contacts',False) else None
    # Keep the original pinch's short MF pivot available after stochastic training batches.
    # Select the same physical samples as the frozen audit without retaining substep arrays.
    pivot_rows = [[] for _ in range(n)] if train and practice is None else None
    pivot_closed = np.zeros(n, bool)
    policy_inputs=[[] for _ in range(n)] if record is not None or component_video is not None else None
    for _ in range(horizon):
        indices = np.flatnonzero(alive)
        if record is not None and t.frame and t.frame%120==0:
            print(f'Native rollout frame {t.frame}, active worlds {indices.tolist()}, '
                  f'accepted events {progress.count[indices].tolist()}',flush=True)
        if not len(indices):
            break
        stages = progress.stage
        count = progress.count.copy()
        index_before=None
        regrasp_before=None
        if regrasp_shaping is not None:
            if (alive & (stages==7)).any():
                regrasp_before=regrasp_measurements(t)
            else:
                regrasp_shaping.active.fill(False)
        if index_shaping is not None:
            if (alive & np.isin(stages,(4,5,6))).any():
                index_before=1000.*index_geometry(t)[:,:,0].min(axis=1)
            else:
                index_shaping.best.fill(np.inf)
                index_shaping.credited_mm.fill(0.)
        if continuity is not None:
            prior_cross=progress.cross.copy()
            prior_parity=progress.parity.copy()
            prior_dorsal=e.s[:,0,39]<=0. if t.frame else np.array([g['palmar_depth_mm']<=0. for g in initial])
            prior_pivot=pivot_relative_yz(e.q,t.ids,stages)
        if pivot_shaping is not None and (stages==2).any():
            crossed_before = progress.cross.copy()
            previous_depth = e.s[:,0,39].copy()
        if receipt_origin is not None and t.frame:
            ready=receipt_exploration_gate(progress,e.s[:,0,:6],e.s[:,0,39],e.load,e.positive,e.negative,
                                            np.arange(n)%2==1)
            if teacher is not None:
                # Preserve the physical prefix, then collect on-policy suffix transitions only.
                # Two release times expose approach and attempted retention of the same handoff.
                ready=t.frame>=np.where(np.arange(n)%2==0,29,32)
            if reference_practice:
                # Practice both acquisition and departure by physically rolling in to the measured handoff.
                ready=t.frame>=np.where(np.arange(n)%2==0,t.native_catch_frame-8,t.native_catch_frame)
            if native_departure_practice:
                begin=t.native_catch_frame-np.where(np.arange(n)%4==0,4,0)
                ready=t.frame>=begin
                ready[nominal_receipts]=progress.count[nominal_receipts]>=2
            if direct is not None:
                ready=(progress.count>=2) | (early_takeover & (stages==1) &
                                             (progress.hold>=getattr(t,'native_takeover_hold',5)))
                for w,opening in receipt_prefixes.items():
                    if opening.intact:
                        ready[w]=t.frame>=len(opening.strokes)
                    elif anticipatory is not None:
                        ready[w] |= t.frame>=len(opening.strokes)
            start=alive & ~exploring & ready
            if teacher is not None:
                for w in np.flatnonzero(start):
                    handover.append(dict(world=int(w),frame=t.frame,stage=int(stages[w]),
                        center_error_mm=float(np.linalg.norm(e.s[w,0,:3]-teacher['centers'][t.frame-1])),
                        face_error_deg=float(np.rad2deg(np.arccos(np.clip(
                            e.s[w,0,3:6]@teacher['axes'][t.frame-1],-1.,1.)))),
                        mf_rf_N=e.load[w,1:3].tolist()))
            if reference_practice:
                for w in np.flatnonzero(start):
                    handover.append(dict(world=int(w),frame=t.frame,stage=int(stages[w]),
                        mf_rf_N=e.load[w,1:3].tolist(),prior_events=int(count[w])))
            first_draw[start]=t.frame+1
            exploring|=start
        ppo_active=exploring
        if anticipatory is not None:
            prior_face_parity=progress.parity.copy()
            if getattr(t,'forecast_receiver',False):
                grip_origin=progress.origin.copy()
                grip_face=progress.face.copy()
            guided=np.isin(np.arange(n),[w for w,opening in receipt_prefixes.items() if not opening.intact]) & ~exploring
            travel=progress.origin[:,1]-e.s[:,0,1] if t.frame else np.zeros(n)
            prepare=(exploring & (e.s[:,0,39]<=0.) if t.frame and getattr(t,'prepare_first_receiver',False) else None)
            transport_enabled=anticipatory.eligible(stages,e.load,progress.hold,travel,alive & (exploring|guided),prepare=prepare)
            guided &= transport_enabled
            ppo_active=exploring|guided
        x = torch.from_numpy(observation(t, progress, age, residual, last, distance)[indices])
        if brake_channel is not None:
            # The physical contact used for the decision is from the preceding integrated frame.
            brake_enabled=alive & exploring & (count==1) & (e.load[:,1]>=.012) if t.frame else np.zeros(n,bool)
        if policy_inputs is not None:
            for w,sample_input in zip(indices,x.numpy(),strict=True):
                policy_inputs[w].append(sample_input.copy())
        with torch.no_grad():
            dist, value = net(x)
            sample = dist.sample() if train else dist.mean
            if frozen_rng is not None:
                # Keep each world's noise stream unchanged when a different world drops its coin.
                noise = torch.randn((n,dist.mean.shape[1]), generator=frozen_rng)
                sample = dist.mean + dist.base_dist.scale*noise[indices]
            if receipt_origin is not None:
                sample=torch.where(torch.from_numpy(ppo_active[indices,None]),sample,dist.mean)
            mask = None
            if direct is None:
                logp = dist.log_prob(sample)
            else:
                channels=direct.action_mask(count[indices],sample.shape[1],e.load[indices])
                if anticipatory is not None:
                    channels=anticipatory.mask(channels,transport_enabled[indices],stages[indices],guided[indices],
                                               anticipatory.preparing[indices])
                if brake_channel is not None:
                    channels[:,brake_channel]=brake_enabled[indices]
                mask = torch.from_numpy(channels)
                logp = (dist.base_dist.log_prob(sample)*mask).sum(-1)
        raw = np.zeros((n, sample.shape[1]))
        if not (practice is not None and not train and getattr(t,'reference_only_receiver',False)):
            raw[indices] = sample.numpy()
        if anticipatory is not None:transport_draw=raw.copy()
        prefixed=alive & ~exploring
        if native_departure_practice:
            second_policy_frames += alive & exploring & (stages==2)
        if teacher is not None and prefixed.any():
            teaching=teacher['raw'][t.frame]
            raw[prefixed,:len(teaching)]=teaching
        clearance = -e.s[:,0,39] if t.frame and getattr(t,'native_dorsal_replan',False) else None
        deciding = np.ones(n,bool) if direct is None else ((count<2) | direct.choose(count,t.frame,e.load,clearance))
        if train:
            for j, w in enumerate(indices):
                if not ppo_active[w] or not deciding[w]:
                    continue
                learner.records.setdefault(w, []).append([x[j], sample[j], logp[j].item(), value[j].item(),
                                                           0., 0, torch.empty(0) if mask is None else mask[j]])
        hold_reels = getattr(t, 'pinch_reel_hold', None)
        if direct is None:
            applied, speed = commands_for_frame(t, stages, age, segments, raw, residual, progress, alive)
        else:
            applied, speed = t.prev.copy(), np.ones(n)
            # Native first-beat commands below initialize the opening. Later stages have no motion tape.
        if getattr(t,'native_reference',None) is not None and practice is None:
            from coin_winch_native_reference import handoff_command
            with torch.no_grad():
                anchor_state = anchor_observation(x, t.native_anchor_width, t.anchor_trailing_features)
                base = t.native_anchor(anchor_state)[0].mean.numpy()
                delta=np.zeros((n,base.shape[1]))
                delta[indices]=raw[indices,:base.shape[1]]-base
            if reference_practice:
                delta[prefixed]=0.
            reference_stages = np.where(count < 2, stages, -1) if direct is not None else stages
            handoff_command(t.native_reference[:2] if direct is not None else t.native_reference,reference_stages,age,delta,t.prev,e.drive.params.max_travel,
                            t.receiver_cables,residual,applied,speed,departure_offset=departure_offset,
                            wide_clock_worlds=(alive & exploring & (count==1)) if wide_clock else None)
            if wrist_control is not None:
                near_receipt=alive & (((stages==1) & (progress.hold>=2)) | ((stages==2) & (age<14.)))
                wrist_control.gain[:]=3.*np.maximum(np.tanh(delta[:,21]),0.)
                before_wrist=applied
                applied=wrist_control.apply(t,progress,applied,alive,eligible_worlds=near_receipt,clearance_mm=7.)
                np.clip(applied,-e.drive.params.max_travel,e.drive.params.max_travel,out=applied)
                stroke_mm=1000.*abs(applied-before_wrist).max(axis=1)
                peak_wrist_mm=np.maximum(peak_wrist_mm,np.where(alive,stroke_mm,0.))
                adjusted_wrist_frames+=alive & (stroke_mm>.001)
            if getattr(t, 'dorsal_preload', None) is not None:
                t.dorsal_preload.apply(applied, stages, alive & exploring, np.tanh(raw[:,t.winch_action_layout['dorsal_pair_preload']]),
                                       e.drive.params.max_travel)
            if early_wrist_mm:
                from coin_winch_native_reference import early_wrist_reels
                extra=early_wrist_reels(applied,residual,t.handoff_wrist_pairs,delta,age,
                    alive & exploring & (stages==1),early_wrist_mm,e.drive.params.max_travel)
                peak_early_wrist=np.maximum(peak_early_wrist,1000.*abs(extra))
        if hold_reels is not None and t.frame and practice is None and return_practice is None:
            shared = np.mean((e.bits[:,0,:,0] & 3) == 3, axis=1)
            opposed = np.maximum(np.minimum(e.positive[:,0],e.negative[:,1]),
                                 np.minimum(e.negative[:,0],e.positive[:,1]))
            hold_reels.apply(t.frame,stages,alive & exploring,shared,opposed,t.prev,applied,np.tanh(raw[:,t.winch_action_layout['pinch_reel_hold'][0]]))
            if getattr(t,'ring_approach_mm',0.):
                from coin_winch_pinch_hold import ring_approach
                enabled = alive & exploring & (stages <= 1) & (hold_reels.start_frame >= 0)
                shift = ring_approach(applied,t.ring_pairs,delta,t.frame-hold_reels.start_frame,enabled,
                                      .001*t.ring_approach_mm,e.drive.params.max_travel)
                ring_extra_peak = np.maximum(ring_extra_peak, 1000.*abs(shift))
            if getattr(t,'pivot_curl',None) is not None:
                t.pivot_curl.apply(progress.count,stages,alive & exploring,t.prev,applied,raw[:,t.winch_action_layout['learn_pivot_curl']],e.drive.params.max_travel)
        if teacher is not None and prefixed.any():
            applied[prefixed]=teacher['spools'][t.frame]
        for w,opening in receipt_prefixes.items():
            if prefixed[w]: opening.apply(t,w,applied)
        if direct is not None:
            if direct.tempo:
                first=alive & exploring & (count==1) & direct.tempo_available(count,e.load)
                if first.any():
                    speed*=direct.slow(delta[:,19],first,t.prev,applied)
            # A protected training opening may still be replaying the measured donor
            # after MF/RF has caught the coin. Do not advance its direct-reel actor.
            post, stroke = direct.apply(raw,count,t.frame,e.load,t.prev,e.drive.params.max_travel,
                                        alive & ~(prefixed & extended_opening),deciding)
            applied[post] = stroke[post]
            speed[post] = 1.
            residual[post] = .5*((stroke-t.prev)[post,0::2]-(stroke-t.prev)[post,1::2])
            raw[np.ix_(post,direct.channels)] = direct.held[post]
            if direct.transport is not None:
                moving=post & ((count-2)%7==0)
                raw[:,direct.transport.channels]=0.
                raw[np.ix_(moving,direct.transport.channels)]=direct.held_transport[moving]
            if direct.tempo:
                raw[post,19]=direct.held_tempo[post]
        if anticipatory is not None:
            anticipatory.apply(transport_enabled,transport_draw,stages,transport_enabled & deciding,t.frame+1,
                               t.prev,applied,e.drive.params.max_travel,count>=2)
            raw[:,anticipatory.axial]=0.
            raw[np.ix_(transport_enabled,anticipatory.channels)]=anticipatory.held[transport_enabled]
        if brake_channel is not None:
            from coin_winch_pinch_hold import retain_middle_strokes
            raw[~brake_enabled,brake_channel]=0.
            if getattr(t,'disable_middle_brake',False):
                raw[:,brake_channel]=0.
            change_mm=retain_middle_strokes(applied,t.prev,middle_reels,brake_enabled,raw[:,brake_channel])
            brake_opportunities+=brake_enabled
            brake_frames+=change_mm>1.e-5
            brake_peak=np.maximum(brake_peak,change_mm)
        if little_tension is not None:
            little_active=post & ((count-2)%7==0) & (not hold_after_prelude)
            if np.any(little_active):
                pair=little_tension.pair
                ix=np.ix_(little_active,pair)
                before=applied[ix]-t.prev[ix]
                little_tension.apply(applied,direct.held,little_active)
                strokes=applied[ix]-t.prev[ix]
                direct.motion_mm[little_active]+=1000.*(abs(strokes)-abs(before)).sum(axis=1)/applied.shape[1]
                residual[little_active,pair[0]//2]=.5*(strokes[:,0]-strokes[:,1])
        if hold_after_prelude:
            applied=t.prev.copy()
        if wide_clock:
            for w in np.flatnonzero(alive & exploring & (count == 1)):
                first_clock_rates[w].append(float(speed[w]))
        change = applied - t.prev
        if return_practice is not None:
            first=(frames==0)&alive
            first_policy_stroke[first]=1000.*np.max(np.abs(change[first]),axis=1)
        jerk = np.mean(abs(change - last), axis=1) * 1000.
        t.step_spools(applied, active_worlds=indices)
        if little_tension is not None:
            little_tension.measure(little_active)
        if initial_face_loads is not None and t.frame<=8:
            initial_face_loads.append(e.audit.signals.numpy()[:,:,:3,:4].copy())
        if getattr(t,'observe_pivot_duty',False):
            loads_by_step = e.bits[:,0,:,0]
            t.pivot_unloaded = np.column_stack([np.mean((loads_by_step & mask) == 0,axis=1) for mask in (2,4)])
        if hasattr(t,'screen_gap_sensor'):
            gaps=t.screen_gap_sensor.links(e.state.body_q,e.state.body_qd)
            for w in indices:e.last_rows[w]['ring_phalanx_gaps_mm']=(1000.*gaps[w,0,:,0]).tolist()
            for w in indices:e.last_rows[w]['palmar_depth_mm']=float(e.s[w,0,39])
            if hasattr(getattr(t,'launch_phase',None),'proximal'):
                for w in indices:e.last_rows[w]['proximal_command_input']=t.launch_phase.proximal.status[w]
            if hasattr(getattr(t,'launch_phase',None),'depth_wrist'):
                for w in indices:e.last_rows[w]['wrist_depth_input']=t.launch_phase.depth_wrist.status[w]
            if hasattr(getattr(t,'launch_phase',None),'wrist_limit'):
                limiter=t.launch_phase.wrist_limit
                measured=e.drive.tension.numpy()[:,limiter.channel:limiter.channel+2]
                for w in indices:
                    if limiter.status[w] is not None:
                        e.last_rows[w]['wrist_force_input']={**limiter.status[w],'actual_flex_ext_N':measured[w].tolist()}
        if surface is not None:
            new_gaps=t.transfer_sensor.readings(e.state.body_q,e.state.body_qd)[:,:,0]
            receiver=np.clip(stages-1,0,1)
            pivot=np.clip(stages,1,2)
            world=np.arange(n)
            new_pose=e.s[:,0,:6]
            surface_gain=surface.step(count,stages,progress.face,progress.origin,surface_pose,new_pose,
                surface_gaps[world,receiver],new_gaps[world,receiver],surface_load[world,pivot],e.load[world,pivot],alive)
            surface_pose,surface_load,surface_gaps=new_pose,e.load,new_gaps
        if record is not None or component_video is not None:
            t.record_actions(np.tanh(raw), stages)
        if rows is not None:
            for w in indices:
                e.last_rows[w]['wr1_velocity_rad_s']=float(t.velocity[w,wrist_axis])
                rows[w].append(e.last_rows[w])
        if t.receiver_face_reward:
            score, wrong_face = receiver_face_score(e.positive,e.negative,progress.parity,progress.origin,progress.face,e.s[:,0,:6])
            face_reward = np.where(stages==1, 2.5*(score-previous_face_score)-.4*wrong_face, 0.)
            previous_face_score = np.where(stages==1, score, 0.)
            if getattr(t,'native_reference',None) is not None and practice is None:
                score,wrong_face=receiver_face_score(e.positive,e.negative,progress.parity,progress.origin,
                                                     progress.face,e.s[:,0,:6],stage=2)
                face_reward+=np.where(stages==2,2.5*(score-previous_second_face_score)-.4*wrong_face,0.)
                previous_second_face_score=np.where(stages==2,score,0.)
        progress.valid&=np.asarray([continuous_solver_sample(row.get('loop_measurement'),t.frame,e.substeps)
                                    for row in e.last_rows])
        if sustained is not None:
            old_parity = progress.parity.copy()
        potential = progress.step(t).clip(-35., 35.)
        for w,opening in receipt_prefixes.items():
            if prefixed[w] and (anticipatory is None or not anticipatory.before[w]):
                opening.verify(t,w,progress.count[w])
        distance = distance_from_hand(t)
        supported = e.load[:, :6].max(1) >= .004
        unloaded = np.where(supported, 0, unloaded + 1)
        escaped_now = unsupported_escape(distance, unloaded)
        escaped[indices] |= escaped_now[indices]
        event = progress.count > count
        if receiver_seat is not None:
            seat_stages[indices,stages[indices]]+=1
            valid_second=alive & progress.valid & (stages==2)
            longest_second_hold=np.maximum(longest_second_hold,np.where(valid_second,np.where(event,7,progress.hold),0))
            for w in np.flatnonzero(alive & progress.valid & event):
                seat_events[w].append(dict(event=EVENTS[stages[w]],frame=t.frame))
        if return_practice is not None:
            bits=e.bits[:,0,:,0]
            thumb=(bits & 16)!=0
            valid=alive & progress.valid & ~escaped_now
            final=valid & (stages==7)
            if final.any():
                joined=((bits&3)==3).sum(1)
                opposed=np.where(e.s[:,0,4]<0,np.minimum(e.negative[:,0],e.positive[:,1]),
                                 np.minimum(e.positive[:,0],e.negative[:,1]))
                repinch_frames+=final
                repinch_shared[final]=np.maximum(repinch_shared[final],joined[final])
                shared_repinch=final & (joined>=(e.substeps+7)//8)
                repinch_opposed[shared_repinch]=np.maximum(repinch_opposed[shared_repinch],opposed[shared_repinch])
                held=shared_repinch & (opposed>=.012)
                repinch_depth[held]=np.minimum(repinch_depth[held],e.s[held,0,39])
                repinch_hold[final]=np.maximum(repinch_hold[final],np.where(event,7,progress.hold)[final])
            carrying=valid & ((stages==5)|(stages==6))
            if carrying.any():
                free_little=(e.bits[:,0,:,1]&8)==0
                dx=e.dx[:,0]
                post_release_travel[carrying]+=np.column_stack((dx.sum(1),(dx*thumb*free_little).sum(1),
                    (dx*~thumb).sum(1)))[carrying]
            if pickup_recording is not None:
                pickup_recording.sample(t)
            valid_policy_frames += valid
            if len(window_velocity)<=8:
                window_velocity.append(t.velocity.copy())
                window_motors.append(t.prev.copy())
            thumb_shared=np.maximum(thumb_shared,np.where(valid,(thumb & ((bits & 12)!=0)).sum(1),0))
            thumb_loaded=np.maximum(thumb_loaded,np.where(valid,thumb.sum(1),0))
            # Only measure approaches while a donor still supports the disk.
            # Distances are control-frame endpoints, shared loads are simultaneous substeps.
            donor=(bits & 12)!=0
            donor_supported=(stages==3) & valid & (donor.sum(1)>=e.substeps//2)
            gaps=return_practice.gaps_mm(e)
            closer=donor_supported[:,None] & (gaps<best_supported_gaps)
            np.copyto(best_supported_gaps,gaps,where=closer)
            nearest_frames[closer]=t.frame
            for w in np.flatnonzero(valid & event):
                local_events[w].append(dict(event=EVENTS[stages[w]],native_frame=t.frame))
            if return_practice.manifest['initial_phase']=='thumb_pickup':
                from coin_winch_native_return import thumb_release_fraction
                fraction=thumb_release_fraction(bits,e.bits[:,0,:,1])
                next_peak=np.maximum(release_peak,np.where(valid & (stages==4),fraction,0.))
                if relative_release is None:
                    release_credit=2.*(next_peak-release_peak)
                release_peak=next_peak
        if departure_offset is not None:
            enter=event & (stages==1)
            departure_offset[enter]=t.prev[enter]-t.native_entry_strokes
            # Measure the interval before crediting a pivot. Compare dorsal height in the current hand frame.
            ids2=alive & (stages==2) & progress.valid & ~escaped_now & (e.s[:,0,39]<=0.)
            if ids2.any():
                bits=e.bits[:,0,:,0]
                touch=e.bits[:,0,:,1]
                pivot=((bits & 4)!=0) & ((touch & 2)==0)
                weights=ids2[:,None] & pivot
                native_ring_metrics[:,0]+=weights.sum(axis=1)
                native_ring_metrics[:,1]+=(weights*e.audit.pivot_roll.numpy().T).sum(axis=1)
                native_ring_metrics[:,2]+=(weights*e.dx[:,0]).sum(axis=1)
                native_ring_metrics[:,3]+=ids2 & (e.load[:,3]>=.012)
        if teacher is not None or reference_practice:
            for stage in (1,2):
                eligible=alive & exploring & progress.valid & (stages==stage)
                suffix_streak[eligible,stage-1]=np.maximum(suffix_streak[eligible,stage-1],
                    np.where(event[eligible],7,progress.hold[eligible]))
        if pivot_rows is not None:
            first_grip = (count == 0) & event
            eligible = alive & progress.valid & ~escaped_now & ~pivot_closed & (first_grip | (count == 1))
            for w in np.flatnonzero(eligible):
                row = e.last_rows[w]
                if count[w] == 1 and row['loads'][2] >= .004:
                    pivot_closed[w] = True
                    continue
                bits = e.bits[w,0,:,0]
                touch = e.bits[w,0,:,1]
                pivot_rows[w].append(dict(frame=row['frame'], loads=row['loads'][:3],
                    axis_palm=row['axis_palm'], center_palm_mm=row['center_palm_mm'],
                    middle_loaded_substeps=int(np.count_nonzero(bits & 2)),
                    middle_only_substeps=int(np.count_nonzero(((bits & 2) != 0) & ((touch & 1) == 0))),
                    loop_measurement=dict(palmar_depth_mm=row['loop_measurement']['palmar_depth_mm'])))
        # Potential differences only, so a long flight or an idle grip cannot accrue stage reward.
        reward = .35 * np.where(new_stage, 0., potential - previous)
        if continuity is not None:
            pivot=np.clip(stages,1,2)
            worlds=np.arange(n)
            left_positive=(stages==1)==(prior_parity==1)
            oppose=np.minimum(np.where(left_positive,e.positive[worlds,pivot],e.negative[worlds,pivot]),
                              np.where(left_positive,e.negative[worlds,pivot+1],e.positive[worlds,pivot+1]))
            exact_duty=None
            if getattr(e.audit,'track_opposed_faces',False):
                exact_duty=e.audit.opposed_faces[worlds,pivot-1,left_positive.astype(int)] / e.substeps
            reward+=continuity.step(count,stages,alive & progress.valid & ~escaped_now,
                prior_cross|progress.cross|event,prior_dorsal & (e.s[:,0,39]<=0.),
                e.bits[:,0,:,0],e.bits[:,0,:,1],oppose,e.dt,prior_pivot,pivot_relative_yz(e.q,t.ids,stages),
                opposed_fraction=exact_duty)
            if released_roll is not None and (stages == 1).any():
                chain = e.q[:,t.ring_links,:3]
                arc = ring_arc_fraction(chain,e.q[:,e.coin,:3])
                length_mm = 1000. * np.linalg.norm(np.diff(chain,axis=1),axis=2).sum(axis=1)
                room = (1. - arc) * length_mm / t.coin_half_dims_mm[0]
                valid = alive & progress.valid & ~escaped_now & prior_dorsal & (e.s[:,0,39] <= 0.)
                reward += released_roll.step(count,stages,valid,e.bits[:,0,:,0],e.bits[:,0,:,1],
                                             e.audit.pivot_roll.numpy().T,room)
            caught=event & (stages==1) & alive & progress.valid & ~escaped_now
            if caught.any():
                ring=pivot_relative_yz(e.q[caught],t.ids,np.full(caught.sum(),2,int))
                rim=lower_rim_mm(ring[:,1],e.s[caught,0,5],*t.coin_half_dims_mm)
                bonus=2.*np.clip(rim/4.,0.,1.)
                reward[caught]+=bonus
                perch_reward[caught]+=bonus
        if relative_release is not None:
            support=getattr(e,'thumb_support',None)
            reward+=relative_release.credit(count,stages,alive & progress.valid & ~escaped_now,
                e.bits[:,0,:,0],e.bits[:,0,:,1],e.load,lift=support.lift if support is not None else None)
        if return_practice is not None:
            reward += release_credit
        if carry is not None:
            reward+=carry.credit(count,stages,alive & progress.valid & ~escaped_now,e.bits[:,0,:,0],
                e.bits[:,0,:,1],e.dx[:,0],e.s[:,0,40],event=event)
        if index_before is not None:
            index_after=1000.*index_geometry(t)[:,:,0].min(axis=1)
            index_trace=getattr(e.audit,'index_gap_trace',None)
            credit=index_shaping.step(stages,alive & progress.valid & ~escaped_now,e.bits[:,0,:,0],index_before,index_after,
                                      index_trace.gaps_mm() if index_trace is not None else None)
            index_credit_total+=credit
            reward+=credit
        if regrasp_before is not None:
            opposed=np.where(e.s[:,0,4]<0,np.minimum(e.negative[:,0],e.positive[:,1]),
                             np.minimum(e.positive[:,0],e.negative[:,1]))
            reward+=regrasp_shaping.step(alive & (stages==7),progress.valid & ~escaped_now,e.bits[:,0,:,0],
                opposed,regrasp_before,regrasp_measurements(t))
        if reach_shaping is not None:
            reach_now = t.little_reach.read(t)
            reach_credit = reach_shaping.step(count,stages,alive & progress.valid & ~escaped_now,reach_depth<=0.,
                e.s[:,0,39],e.bits[:,0,:,0],e.bits[:,0,:,1],reach_before,reach_now,
                supported_motion=e.audit.little_step_mm.numpy().T)
            reward += reach_credit
            if rows is not None:
                for w in indices:
                    e.last_rows[w]['little_reach']=dict(gaps_mm=reach_now.gaps_mm[w].tolist(),
                        closing_m_s=reach_now.closing_m_s[w].tolist(),supported_travel_mm=reach_shaping.supported_travel_mm[w],
                        net_credit=reach_credit[w])
            reach_before,reach_depth = reach_now,e.s[:,0,39]
        if pivot_shaping is not None and (stages==2).any():
            reward += pivot_shaping.step(count, stages==2, crossed_before, alive & progress.valid & ~escaped_now,
                previous_depth, e.s[:,0,39], e.bits[:,0,:,0], e.bits[:,0,:,1], e.audit.pivot_roll.numpy().T, e.dx[:,0])
        if opening_trace is not None and sustained is None and t.frame <= opening_trace.horizon:
            cost = opening_trace.cost(opening_trace.read(t, progress.count))
            reward -= cost
            opening_cost[indices] += cost[indices]
        if surface is not None:
            accepted=surface_gain*(progress.valid & ~escaped_now)[:,None]
            if dorsal_credit:
                from coin_winch_supported_transfer import remove_palmar_roll_credit
                depth=e.s[:,0,39]
                removed_credit+=remove_palmar_roll_credit(accepted,stages,depth_before,depth)
                if second_credit and np.any(stages==2):
                    from coin_winch_supported_transfer import limit_second_beat_progress
                    removed_second_credit+=limit_second_beat_progress(accepted,stages,depth_before,depth,
                        e.bits[:,0,:,0],e.bits[:,0,:,1],e.dx[:,0],e.audit.pivot_roll.numpy().T)
                depth_before=depth.copy()
            if pivot_credit:
                from coin_winch_supported_transfer import limit_credit_to_pivot_steps
                removed_pivot_credit+=limit_credit_to_pivot_steps(
                    accepted,stages,e.bits[:,0,:,0],e.dx[:,0],e.audit.pivot_roll.numpy().T)
            surface.earned+=accepted
            reward+=accepted.sum(axis=1)
            if side is not None:
                reward -= side.step(count,stages,e.s[:,0,39],surface.angle,alive)
        if departure_offset is not None:
            from coin_winch_native_reference import entry_quality,ring_arc_fraction
            arc=ring_arc_fraction(e.q[:,t.ring_links,:3],e.q[:,e.coin,:3])
            mf=np.where(progress.parity==1,e.positive[:,1],e.negative[:,1])
            rf=np.where(progress.parity==1,e.negative[:,2],e.positive[:,2])
            quality=entry_quality(arc,-e.s[:,0,39])*np.clip(np.minimum(mf,rf)/.012,0.,1.)
            reception=(stages==1)&progress.valid&~escaped_now
            reward+=np.where(reception,1.5*(quality-previous_entry_quality)+quality*event,0.)
            previous_entry_quality=np.where(reception,quality,0.)
        if t.receiver_face_reward:
            reward += face_reward
        if t.supported_roll_reward:
            now=t.velocity[:,finger_axes]
            reward,suppressed=supported_roll_reward(reward,stages,e.load,old_finger_speed,now)
            suppressed_shape[indices]+=suppressed[indices]
            old_finger_speed=now.copy()
        if sustained is None:
            reward += 18. * event + 30. * (event & (stages == 7))
        else:
            pivot = np.clip(stages, 1, 2)
            face_index = ((stages == 1) == (old_parity == 1)).astype(int)
            opposed = e.audit.opposed_faces[np.arange(n), pivot-1, face_index] / e.substeps
            # Legacy dense cues remain available, bounded below the verified handoff and lap bonuses.
            reward = np.clip(reward, -1., 1.) + sustained.step(count, stages, event, alive & progress.valid & ~escaped_now,
                        progress.hold, e.s[:,0,39] <= 0., opposed)
        reward -= .04 + .025 * np.minimum(jerk, 15.) + .35 * ~supported
        reward -= .10 * np.clip((distance - 22.) / 10., 0., 5.)
        reward -= 12. * (escaped_now | ~progress.valid)
        if getattr(t,'palm_hull_sensor',None) is not None:
            t.palm_hull_sensor.read(t)
            reward-=t.palm_hull_sensor.charge(count,stages,alive)
        if anticipatory is not None:
            from coin_winch_supported_transfer import receiver_face_coordinates
            coordinates=receiver_face_coordinates(e.q,t.ids,np.full(n,2,int),prior_face_parity)
            ring_coordinates=coordinates
            ring_support=((e.bits[:,0,:,0]&4)!=0).sum(1)>=(e.substeps+7)//8
            valid_support=transport_enabled & progress.valid & ~escaped_now & (e.s[:,0,39]<=0.) & ring_support
            if getattr(t,'forecast_receiver',False):
                from coin_winch_receipt_transport import landing_coordinates
                coordinates=landing_coordinates(e.q,t.ids,stages,prior_face_parity,grip_origin,grip_face)
                # In the first beat the ring is the receiver. In the second it is the pivot.
                ring_coordinates=coordinates[:,2:]
                valid_support &= stages==2
            reward+=anticipatory.score_face_approach(count,valid_support & ~anticipatory.preparing,coordinates)
            if getattr(t,'prepare_first_receiver',False):
                middle_support=((e.bits[:,0,:,0]&2)!=0).sum(1)>=(e.substeps+7)//8
                valid_middle=alive & progress.valid & ~escaped_now & (e.s[:,0,39]<=0.) & middle_support
                if getattr(t,'ring_landing_potential',False):
                    within_first=valid_middle & (stages==1) & (count==progress.count) & (t.frame<horizon)
                    reward+=anticipatory.score_ring_landing(within_first,ring_coordinates,learner.gamma)
                else:
                    reward+=anticipatory.score_ring_preparation(count,valid_middle,ring_coordinates)
        if practice is not None:
            dwell=np.where(event,7,progress.hold)
            local_hold[indices]=np.maximum(local_hold[indices],np.where(progress.valid,dwell,0)[indices])
            if component_video is not None:
                _,w=component_video
                if alive[w]:rows[w][-1]['local_grip_frames']=int(dwell[w]) if progress.valid[w] else 0
            reward+=np.where(progress.valid,np.minimum(dwell,7)*.35,0.)
        learner.reward(reward, alive & ppo_active)
        discounted_returns[indices] += learner.gamma**frames[indices] * reward[indices]
        frames[indices] += 1
        sum_change[indices] += jerk[indices]
        load_frames[indices] += supported[indices]
        returns[indices] += reward[indices]
        peak_event[indices] = progress.count[indices]
        previous, new_stage = potential, event
        age = np.where(event, 0., age + speed)
        last = change
        if record is not None and t.frame in getattr(t,'capture_native_receipt_frames',()):
            w=t.record_world
            if alive[w]:
                record.mkdir(parents=True,exist_ok=True)
                state=t.snapshot(progress,w)
                np.savez_compressed(record/f'receipt_state_{t.frame:04d}.npz',**state,
                    policy_age=age[w],winch_residual=residual[w],last_winch_change=last[w],
                    contact_physics=json.dumps(e.physics_info,sort_keys=True),cables=e.drive.labels)
        alive &= progress.valid & ~escaped_now & (peak_event < (2 if practice is not None else 1 + 7 * loops))
        write_progress = (t.frame % 5 == 0 if sustained is not None else not train and t.frame % 30 == 0)
        if record is not None and (sustained is not None or not train) and (write_progress or not alive.any() or t.frame == horizon):
            record.mkdir(parents=True,exist_ok=True)
            current = dict(frame=int(t.frame),wall_seconds=perf_counter()-episode_start,
                           live_worlds=np.flatnonzero(alive).tolist(),events_so_far=peak_event.tolist(),
                           requested_loops=loops)
            if direct is not None:
                current.update(policy_from_reset=(first_draw==1).tolist(),postcatch_choices=direct.choices.tolist(),
                               returned_worlds=np.flatnonzero(peak_event>=8).tolist(),
                               reflipped_worlds=np.flatnonzero(peak_event>=10).tolist())
                second_samples=[]
                for w in np.flatnonzero(alive & (progress.stage==2)):
                    row=e.last_rows[w]
                    measurement=row['loop_measurement']
                    bits=np.asarray(measurement['loaded_bits'])
                    turn=np.arccos(np.clip(np.dot(progress.face[w],row['axis_palm']),-1.,1.))
                    sample=dict(world=int(w),frames_since_catch=int(t.frame-progress.last[w]),
                                turn_deg=float(np.rad2deg(turn)),ulnar_mm=float(progress.origin[w,1]-row['center_palm_mm'][1]),
                                dorsal_clearance_mm=-measurement['palmar_depth_mm'],mf_rf_lf_N=row['loads'][1:4],
                                shared_ticks=int(np.count_nonzero((bits&12)==12)),substeps=len(bits),
                                qualified_streak=int(progress.hold[w]))
                    if 'released_opposed_face_counts' in measurement:
                        sample['released_opposed_ticks']=measurement['released_opposed_face_counts'][1][int(progress.parity[w]==-1)]
                    second_samples.append(sample)
                current['live_second_beat']=second_samples
            if anticipatory is not None:
                current.update(first_directional_action_frame=anticipatory.first_frame.tolist(),
                               ring_preparation_frames=anticipatory.preparation_frames.tolist(),
                               ring_preparation_credit=anticipatory.preparation_credit.tolist())
            write(record/'rollout_progress.json',current)
    if train and (alive & ppo_active).any():  # Bootstrap only trajectories that sampled actions.
        idx = np.flatnonzero(alive & ppo_active)
        with torch.no_grad():
            _, tail = net(torch.from_numpy(observation(t, progress, age, residual, last, distance)[idx]))
        for w, v in zip(idx, tail.tolist(), strict=True):
            transition = learner.records[w][-1]
            transition[4] += learner.gamma ** transition[5] * v
    if receiver_seat is not None:
        report=dict(control='sampled_PPO' if train else 'frozen_mean_PPO',conditional_only=True,original_start_trials=0,
            seed=seed,source_ids=[receiver_seat.ids[i] for i in receiver_seat.selection],acquired=seated.tolist(),
            minimum_entry_correct_face_ticks=receiver_seat.min_ticks.tolist(),entry_frames=7,
            nominal_force_error_N=receiver_seat.max_nominal_force_error,policy_frames=frames.tolist(),
            policy_frames_by_stage=seat_stages.tolist(),events=seat_events,longest_second_hold=longest_second_hold.tolist(),
            second=sum(any(ev['event']=='out_RF_LF' for ev in trial) for trial in seat_events),
            episode_material=episode_material,solver_resets_per_world=t.initialization_calls-resets,
            max_applied_coin_force=e.coin_input_peak,max_direct_servo_force=e.servo_force_peak,
            physics=e.physics_info,gravity_m_s2=e.gravity_m_s2)
        if record is not None and seated.any():
            w=max(np.flatnonzero(seated),key=lambda j:(len(seat_events[j]),longest_second_hold[j],len(rows[j])))
            recorded_rows=receiver_seat.prelude[w]+rows[w]
            seq=[tuple(item[w] for item in frame) for frame in t.all_frames[:len(recorded_rows)]]
            audit=dict(events=[dict(event='seated_MF_RF',frame=7),*seat_events[w]],certified_loops=0,
                       failure=None if progress.valid[w] and not escaped[w] else dict(frame=len(recorded_rows),reason='conditional_loss'))
            write_drive_rollout(record,t,w,seq,audit,recorded_rows)
            write(record/'evaluation.json',dict(report,controller='native_middle_ring_practice',backend='xpbd',
                 recorded_world=int(w),first_policy_frame=8,source_stage=2))
        return learner, report
    if return_practice is not None:
        recorded_world=None
        velocities,motors=np.stack(window_velocity),np.stack(window_motors)
        smooth=[dict(motion_metrics(velocities[:,w],motors[:,w],t.names),seconds=8/30.) if frames_valid>=8 else None
                for w,frames_valid in enumerate(valid_policy_frames)]
        if pickup_recording is not None and seated.any():
            # Once the coin is carried, rank its measured travel toward the index.
            # Motion while the thumb is unloaded does not count toward that distance.
            score=release_peak if relative_release is None else relative_release.best[:,1]
            unloading=np.zeros_like(score) if relative_release is None else relative_release.best[:,0]
            carried=(relative_release.lift_best if getattr(e,'thumb_support',None) is not None
                     else np.zeros((n,2)))
            w=max(np.flatnonzero(seated),key=lambda i:(len(local_events[i]),post_release_travel[i,1],
                                                       carried[i,1],score[i],carried[i,0],unloading[i],valid_policy_frames[i]))
            recorded_world=int(w)
            pickup_recording.save(pickup_output,t,return_practice,w,int(valid_policy_frames[w]),local_events[w],
                                  policy_kind='training_sample' if train else 'frozen_mean')
        return learner,dict(seed=seed,source=return_practice.manifest,acquired=seated.tolist(),recorded_world=recorded_world,
                  native_entry_body_error_mm=return_practice.entry_errors,
                  observed_prelude_events=return_practice.entry_events,episode_material=episode_material,
                  pickup_offsets_palm_mm=(return_practice.entry_offsets.tolist() if 'pickup_jitter_mm' in return_practice.manifest else None),
                  pickup_tilt_deg=(return_practice.entry_tilts.tolist() if 'pickup_jitter_mm' in return_practice.manifest else None),
                  peak_shared_thumb_donor_substeps=thumb_shared.tolist(),peak_thumb_substeps=thumb_loaded.tolist(),
                  peak_thumb_supported_little_clear_fraction=release_peak.tolist(),
                  continuous_thumb_release_credit=(relative_release.best.tolist() if relative_release is not None else None),
                  continuous_upward_support=(relative_release.lift_best.tolist() if getattr(e,'thumb_support',None) is not None else None),
                  supported_indexward_carry_mm=(carry.traveled.tolist() if carry is not None else None),
                  supported_index_gap_credit=(index_credit_total.tolist() if index_shaping is not None else None),
                  regrasp=dict(valid_policy_frames=repinch_frames.tolist(),peak_shared_FF_MF_substeps=repinch_shared.tolist(),
                      rewarded_gap_and_dorsal_lift_mm=regrasp_shaping.earned.tolist() if regrasp_shaping is not None else None,
                      peak_opposed_N_with_shared_load=repinch_opposed.tolist(),longest_qualified_hold_frames=repinch_hold.tolist(),
                      best_depth_mm_with_opposed_shared_load=[x if np.isfinite(x) else None for x in repinch_depth]),
                  post_release_measurement=dict(phases=list(EVENTS[5:7]),
                      columns=['total_indexward_mm','thumb_loaded_little_clear_mm','without_thumb_load_mm'],
                      by_world=post_release_travel.tolist()),
                  thumb_links=['TH3','TH2','TH1'],entry_thumb_gaps_mm=entry_thumb_gaps.tolist(),
                  nearest_supported_thumb_gaps_mm=best_supported_gaps.tolist(),nearest_native_frames=nearest_frames.tolist(),
                  measured_events=local_events,policy_frames=frames.tolist(),return_by_world=returns.tolist(),
                  peak_cable_stroke_first_policy_frame_mm=first_policy_stroke.tolist(),
                  mean_absolute_cable_second_difference_mm=(sum_change/np.maximum(frames,1)).tolist(),
                  motion_first_eight_valid_intervals=smooth,
                  solver_resets_per_world=t.initialization_calls-resets,gravity_m_s2=float(e.gravity_m_s2),
                  max_direct_servo_force=e.servo_force_peak,max_applied_coin_force=e.coin_input_peak,full_loop_trials=0)
    if practice is not None:
        metric=dict(source_frames=source_frames.tolist(),max_local_hold=local_hold.tolist(),episode_material=episode_material,
                            seven_frame_holds=int((local_hold>=7).sum()),decisions=int(frames.sum()),
                            solver_resets_per_world=t.initialization_calls-resets,gravity_m_s2=e.gravity_m_s2)
        if hasattr(practice,'motion'):
            metric.update(moving_start=practice.motion.tolist(),measured_source_twists=True,
                          max_reset_coin_twist_error_per_axis=practice.twist_error.tolist())
        if surface is not None:metric.update(surface.metrics())
        if not train:
            channels=('axis_palm','center_palm_mm','loads','positive_N','negative_N','max_overlap_mm')
            metric.update(start='reference_frame' if hasattr(practice,'motion') else 'initialized_MF_RF',
                          zero_initial_velocity=not hasattr(practice,'motion'),seed=seed,physics=e.physics_info,
                          offsets_mm=t.reset_offsets.tolist(),frames=frames.tolist(),worlds=n,
                          max_applied_coin_force=e.coin_input_peak,max_direct_servo_force=e.servo_force_peak,
                          measurements=[[{k:r[k] for k in channels} for r in world] for world in rows])
        if component_video is not None:
            folder,w=component_video
            states=[tuple(channel[w] for channel in frame) for frame in t.all_frames[:len(rows[w])]]
            write_drive_rollout(folder,t,w,states,dict(events=[],failure=None,component='moving_MF_RF',
                                max_local_hold_frames=int(local_hold[w])),rows[w],policy_inputs=policy_inputs[w])
            write(folder/'evaluation.json',dict(controller='moving_middle_ring',backend=t.backend,physics=e.physics_info,
                  gravity_m_s2=e.gravity_m_s2,source_frame=int(source_frames[w]),recorded_world=w,seed=seed,
                  zero_initial_velocity=not bool(practice.motion[w]),required_hold_frames=7,
                  max_direct_servo_force=e.servo_force_peak,max_applied_coin_force=e.coin_input_peak,
                  solver_resets_per_world=t.initialization_calls-resets))
            del t.all_frames
        return learner,metric
    full_policy_frame=first_draw.copy()
    if anticipatory is not None:
        early=anticipatory.first_frame
        first_draw=np.where((early>0)&((first_draw==0)|(early<first_draw)),early,first_draw)
    report = dict(calibration_worlds=calibration_worlds,backend=t.backend, physics=e.physics_info, seed=seed, episode_material=episode_material, gravity_m_s2=np.asarray(e.gravity_m_s2).tolist(), horizon=horizon, worlds=n, frames=frames.tolist(),
                  offsets_mm=t.reset_offsets.tolist(), events_by_world=peak_event.tolist(),
                  initial=int((peak_event >= 1).sum()), first=int((peak_event >= 2).sum()), second=int((peak_event >= 3).sum()),
                  max_loops=int(np.maximum(peak_event-1, 0).max() // 7), escaped=escaped.tolist(),
                  supported_frames=load_frames.tolist(), return_mean=float(returns.mean()),
                  return_by_world=returns.tolist(), discounted_return_by_world=discounted_returns.tolist(),
                  mean_spool_second_difference_mm=float(sum_change.sum()/frames.sum()),
                  solver_resets_per_world=t.initialization_calls-resets, max_direct_servo_force=e.servo_force_peak,
                  max_applied_coin_force=e.coin_input_peak)
    if direct is not None:
        report['native_free_reels'] = dict(postcatch_frames=direct.frames.tolist(),
            postcatch_choices=direct.choices.tolist(),accumulated_mean_reel_change_mm=direct.motion_mm.tolist(),
            repeated_outward_pass_reward=t.reflip_bonus,phase_specific_ppo_log_probability=True)
        if little_tension is not None:
            report['native_free_reels']['little_tension_control']=little_tension.report()
        if brake_channel is not None:
            report['native_free_reels']['middle_brake']=dict(eligible_frames=brake_opportunities.tolist(),
                changed_frames=brake_frames.tolist(),peak_stroke_difference_mm=brake_peak.tolist())
        if getattr(t,'palm_hull_sensor',None) is not None:
            report['native_free_reels']['palm_hull']=dict(approach_frames=t.palm_hull_sensor.near_frames.tolist(),
                accumulated_cost=t.palm_hull_sensor.total_cost.tolist())
        if getattr(t,'native_dorsal_replan',False):
            report['native_free_reels']['geometry_triggered_choices'] = direct.geometry_choices.tolist()
        if direct.transport is not None:
            report['native_free_reels']['receipt_transport']=dict(frames=direct.transport_frames.tolist(),
                accumulated_mean_stroke_difference_mm=direct.transport_change_mm.tolist())
        if anticipatory is not None:
            report['native_free_reels']['anticipatory_transport']=dict(first_frame=anticipatory.first_frame.tolist(),
                pre_receipt_frames=anticipatory.before.tolist(),second_stage_frames=anticipatory.after.tolist(),
                full_policy_frame=full_policy_frame.tolist(),
                ring_preparation_enabled=getattr(t,'prepare_first_receiver',False),
                ring_preparation_frames=anticipatory.preparation_frames.tolist(),ring_preparation_reward=anticipatory.preparation_credit.tolist(),
                accumulated_mean_stroke_difference_mm=anticipatory.changed_mm.tolist(),supported_face_progress_reward=anticipatory.face_credit.tolist())
            if getattr(t,'ring_landing_potential',False):
                report['native_free_reels']['anticipatory_transport']['ring_landing_motion']=dict(
                    columns=['consecutive_supported_frames','toward_band','away_from_band'],
                    by_world=anticipatory.landing_changes.tolist())
        if direct.tempo:
            report['native_free_reels']['learned_receipt_tempo']=dict(eligible_frames=direct.tempo_frames.tolist(),
                paused_support_frames=direct.paused_frames.tolist(),little_travel_while_paused_mm=direct.little_travel_while_paused_mm.tolist())
        if receipt_prefixes:
            report['native_free_reels']['native_receipt_prefixes']=[
                dict(world=int(w),source=opening.meta,first_policy_frame=int(first_draw[w]))
                for w,opening in receipt_prefixes.items()]
    if not train and practice is None and receiver_seat is None and return_practice is None:
        report['frozen_policy'] = dict(mode='sample' if frozen_rng is not None else 'mean',
                                       action_seed=frozen_policy_seed)
    if sustained is not None:
        report['sustained_loop_reward'] = dict(full_origin=sustained.full_origin, columns=list(sustained.leg_names),
            by_world=sustained.totals.tolist(), rewarded_laps=sustained.laps.tolist())
    if opening_trace is not None:
        report['opening_measurement_cost_by_world'] = opening_cost.tolist()
    if peak_early_wrist is not None:
        report['early_wrist_additional_differential_peak_mm']=peak_early_wrist.tolist()
    if continuity is not None:
        report['handoff_continuity_by_world']=dict(columns=['shared_catch_credit','unsupported_time_cost','supported_pivot_crossing_credit'],
                                                    values=continuity.totals.tolist(),first_catch_rim_bonus=perch_reward.tolist())
    if released_roll is not None:
        report['released_middle_roll_credit_by_world'] = released_roll.total.tolist()
        report['released_middle_roll_comparison'] = dict(
            policy_credit='substep' if released_roll.substep_credit else 'frame',
            substep_credit=released_roll.tick_total.tolist(), frame_credit=released_roll.frame_total.tolist(),
            clean_new_forward_degrees=np.rad2deg(released_roll.clean_forward_rad).tolist())
    if pivot_shaping is not None:
        report['ring_pivot_gain_and_depth_cost'] = pivot_shaping.total.tolist()
    if reach_shaping is not None:
        report['active_little_reach'] = dict(gain_by_phase=reach_shaping.gain.tolist(),
                                             retreat_cost_by_phase=reach_shaping.retreat_cost.tolist(),
                                             max_step_endpoint_error_mm=reach_shaping.max_step_endpoint_error_mm,
                                             eligible_frames_by_phase=reach_shaping.eligible.tolist())
    if native_ring_metrics is not None:
        report['dorsal_ring_departure']=dict(mf_released_rf_loaded_substeps=native_ring_metrics[:,0].astype(int).tolist(),
            signed_roll_deg=np.rad2deg(native_ring_metrics[:,1]).tolist(),
            signed_indexward_mm=native_ring_metrics[:,2].tolist(),little_load_frames=native_ring_metrics[:,3].astype(int).tolist())
    if wrist_control is not None:
        report['wrist_depth_adjusted_frames']=adjusted_wrist_frames.tolist()
        report['wrist_depth_peak_adjustment_mm']=peak_wrist_mm.tolist()
    if hasattr(t,'native_reference_label'):
        if getattr(t,'ring_approach_mm',0.):
            report['ring_extra_peak_by_axis_mm'] = ring_extra_peak.tolist()
        report['controller']=t.native_reference_label
    if t.supported_roll_reward:
        report["unsupported_positive_shaping_removed"]=suppressed_shape.tolist()
    if surface is not None:report.update(surface.metrics())
    if pivot_rows is not None:
        from coin_winch_supported_transfer import dorsal_pivot_runs
        report['original_dorsal_pivot_by_world'] = [dorsal_pivot_runs(rr) if rr else None for rr in pivot_rows]
        witnesses = []
        for w, stats in enumerate(report['original_dorsal_pivot_by_world']):
            best = stats['middle_after_index_release'] if stats else None
            if best and best['forward_deg'] > 0:
                witnesses.append(dict(world=w, **best, substeps_per_frame=e.substeps,
                    frames=[r for r in pivot_rows[w] if best['start_frame']-1 <= r['frame'] <= best['end_frame']+1]))
        report['original_released_pivot_witnesses'] = witnesses
    if side is not None:report['dorsal_depth_and_reverse_roll_cost']=side.total.tolist()
    if receipt_origin is not None:
        report['receipt_exploration_first_draw']=first_draw.tolist()
        report['sampled_actions_by_world']=[len(learner.records.get(w,())) for w in range(n)]
    if teacher is not None or reference_practice:
        report['demonstration_handover']=handover
        report['unassisted_events_by_world']=peak_event[calibration_worlds:].tolist()
        report['prefix_assisted_events_by_world']=peak_event[:calibration_worlds].tolist()
        report['live_outward_streak_after_handover']=suffix_streak.tolist()
    if wide_clock:report['first_beat_policy_phase_rates_by_world']=first_clock_rates
    if dorsal_credit:report['palmar_roll_travel_credit_removed']=removed_credit.tolist()
    if second_credit:report['second_beat_removed_roll_travel_approach']=removed_second_credit.tolist()
    if pivot_credit:report['substep_pivot_credit_removed']=removed_pivot_credit.tolist()
    if rows is not None:
        audits = [evaluate(r, c*1000., a, e.substeps, requested_loops=loops, initial_anatomy=g)
                  for r,c,a,g in zip(rows, center,axis,initial,strict=True)]
        valid_windows=[dict(a,failure=dict(frame=len(r),reason='unsupported_escape')) if flee and a['failure'] is None else a
                       for r,a,flee in zip(rows,audits,escaped,strict=True)]
        report["audited_events"] = [[(ev["event"],ev["frame"]) for ev in audit["events"]] for audit in audits]
        if direct is not None and getattr(t,'palm_hull_sensor',None) is not None:
            from coin_winch_free_reels import receiving_windows
            report['dorsal_second_windows_by_world']=[receiving_windows(r,a) for r,a in zip(rows,valid_windows,strict=True)]
        if native_departure_practice:
            report['perturbation_radius_mm']=t.departure_radius_mm
            report['perturbed_worlds']=perturbed.tolist()
            report['second_policy_frames_by_world']=second_policy_frames.tolist()
            report['nominal_receipt_worlds']=nominal_receipts.tolist()
            report['perturbed_first']=sum(len(audits[w]['events'])>=2 for w in perturbed)
        report['longest_qualified_outward_streak_by_world']=[a['longest_qualified_outward_streak'] for a in audits]
        report["failures"] = [audit["failure"] or ("unsupported_escape" if flee else None)
                              for audit,flee in zip(audits, escaped, strict=True)]
        report["outward_excluded_contacts_by_world"] = [audit["outward_excluded_contact"] for audit in audits]
        report["certified_loops"] = [audit["certified_loops"] for audit in audits]
        if direct is not None:
            from coin_winch_free_reels import outcome_counts
            outcomes = report['native_free_reels']
            outcomes['policy_from_reset'] = outcome_counts(report['audited_events'], report['certified_loops'], first_draw == 1)
            outcomes['native_first_beat_prefix'] = outcome_counts(report['audited_events'], report['certified_loops'], first_draw != 1)
            if near_worlds.any():
                outcomes['near_origin'] = dict(outcome_counts(report['audited_events'], report['certified_loops'], near_worlds),
                                               radius_mm=t.native_free_radius_mm)
                outcomes['known_origin_policy_from_reset'] = outcome_counts(report['audited_events'],report['certified_loops'],nominal_policy)
                outcomes['broad_originals'] = outcome_counts(report['audited_events'],report['certified_loops'],
                                                              (first_draw == 1) & ~(near_worlds | nominal_policy))
            if early_takeover.any():
                caught = sum(0 < first_draw[w] <= events[1][1] for w,events in enumerate(report['audited_events'])
                             if early_takeover[w] and len(events)>=2)
                outcomes['early_takeover'] = dict(worlds=int(early_takeover.sum()),caught_after_takeover=int(caught),
                                                  qualified_frames=t.native_takeover_hold)
        if sustained is not None and sustained.full_origin:
            if not np.array_equal(sustained.laps, report["certified_loops"]):
                raise RuntimeError("Loop reward count differs from the independent sensor audit")
        report['first_flip_support'] = [initial_flip_support(r,a['events'],a['failure']) for r,a in zip(rows,valid_windows,strict=True)]
        if hasattr(t,'screen_gap_sensor'):
            fields=('frame','center_palm_mm','axis_palm','loads','positive_N','negative_N','max_overlap_mm','ring_phalanx_gaps_mm')
            report['opening_trajectory']=[[{k:r[k] for k in (*fields,'palmar_depth_mm','proximal_command_input','wrist_depth_input','wrist_force_input') if k in r}
                                           for r in world] for world in rows]
        if record is not None:
            w = max(range(n), key=lambda i: (audits[i]["certified_loops"], len(audits[i]["events"]),
                *reversed(audits[i]['longest_qualified_outward_streak']), load_frames[i]))
            if reference_practice:
                # Prefer genuine policy-controlled catches over a world that inherited the same event on its roll-in.
                def sampled_result(i):
                    events=audits[i]['events']
                    after_draw=sum(ev['event']!='initial_FF_MF' and first_draw[i]>0 and ev['frame']>=first_draw[i]
                                   for ev in events)
                    return (audits[i]['certified_loops'],len(events),after_draw,i>=calibration_worlds,
                            *reversed(audits[i]['longest_qualified_outward_streak']),load_frames[i])
                if native_departure_practice:
                    w=max(range(n),key=lambda i:(audits[i]['certified_loops'],len(audits[i]['events']),
                        audits[i]['longest_qualified_outward_streak'][1],native_ring_metrics[i,1],
                        -native_ring_metrics[i,2],native_ring_metrics[i,0],sampled_result(i)))
                else:
                    w=max(range(n),key=sampled_result)
                report['recorded_first_sampled_action_frame']=int(first_draw[w])
                report['recorded_prefix_assisted']=bool(w<calibration_worlds)
                report['kind']='sampled_original_start_before_ppo_update'
            if getattr(t,'record_world',None) is not None:w=t.record_world
            report['certified_stage_motion_by_world']=[
                certified_stage_motion([f[8][i] for f in t.all_frames[:len(rows[i])]],
                                       [f[1][i] for f in t.all_frames[:len(rows[i])]],t.names,a['events'])
                for i,a in enumerate(audits)]
            if direct is not None and not train:
                report['certified_lap_motion_by_world'] = [
                    summarize([f[8][i] for f in t.all_frames[:len(rows[i])]],
                              [f[1][i] for f in t.all_frames[:len(rows[i])]],t.names,a['events'])
                    if a['certified_loops'] else [] for i,a in enumerate(audits)]
            states = [tuple(channel[w] for channel in frame) for frame in t.all_frames[:len(rows[w])]]
            if getattr(t,'capture_native_receipt_frames',None):
                record.mkdir(parents=True,exist_ok=True)
                commands=np.stack([frame[1] for frame in t.all_frames])
                np.savez_compressed(record/'batch_spools.npz',motor_m=commands,offsets_mm=t.reset_offsets,
                                    chosen_world=w,cable_labels=e.drive.labels)
            if getattr(t,'audit_receipt_geometry',False):
                from coin_winch_native_reference import ring_arc_fraction
                # Keep like-for-like geometry for every active original, including trials that terminate early.
                limit=min(56,len(t.all_frames))
                fields=['frame','x_mm','y_mm','z_mm','face_x','face_y','face_z','clearance_mm','ring_fraction',
                        'ff_N','mf_N','rf_N','lf_N','wr1_deg','wr2_deg']
                audit_samples=np.full((n,limit,len(fields)),np.nan,np.float32)
                wrists=[t.names.index(k) for k in ('WR1','WR2')]
                for k,frame in enumerate(t.all_frames[:limit]):
                    poses=frame[0]
                    arc=ring_arc_fraction(poses[:,t.ring_links,:3],poses[:,e.coin,:3])
                    for i in range(n):
                        if k>=len(rows[i]):continue
                        row=rows[i][k]
                        audit_samples[i,k]=[row['frame'],*row['center_palm_mm'],*row['axis_palm'],
                            -row['loop_measurement']['palmar_depth_mm'],arc[i],*row['loads'][:4],
                            *np.rad2deg(frame[7][i,wrists])]
                record.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(record/'original_start_geometry.npz',measurements=audit_samples,fields=fields,
                                    offsets_mm=t.reset_offsets,motor_m=np.stack([v[1] for v in t.all_frames[:limit]],axis=1),
                                    joint_names=t.names,q_rad=np.stack([v[7] for v in t.all_frames[:limit]],axis=1),
                                    qd_rad_s=np.stack([v[8] for v in t.all_frames[:limit]],axis=1))
            if initial_face_loads:
                np.savez_compressed(record/'initial_contact_substeps.npz',signals=np.stack(initial_face_loads),
                    axes=['frame','substep','world','digit','channel'],digits=['FF','MF','RF'],
                    channels=['force_magnitude_N','negative_face_N','positive_face_N','world_up_N'],
                    dt_s=e.dt,offsets_mm=t.reset_offsets)
            write_drive_rollout(record, t, w, states, audits[w], rows[w], policy_inputs=policy_inputs[w])
            del t.all_frames
            report["recorded_world"] = w
            report["requested_uninterrupted_loops"] = loops
            with np.load(record/"rollout.npz") as archive:
                report["recorded_loop_motion"] = summarize(archive["qd_rad_s"],archive["motor_m"],t.names,
                                                            audits[w]["events"])
            write(record/"evaluation.json", report)
    return learner, report


def relocate_checkpoint_references(checkpoint, roots):
    """Rebase only the live file references without changing the saved model or history."""
    old_root, new_root = (Path(root).resolve() for root in roots)

    def rebase(value):
        path = Path(value)
        return str(new_root / path.relative_to(old_root)) if path.is_relative_to(old_root) else value

    reference = checkpoint.get("native_first_reference")
    if reference:
        checkpoint["native_first_reference"] = {
            **reference, "folder": rebase(reference["folder"]), "anchor": rebase(reference["anchor"])
        }
    if checkpoint.get("native_receipt_prefixes"):
        checkpoint["native_receipt_prefixes"] = [
            {**prefix, "folder": rebase(prefix["folder"])} for prefix in checkpoint["native_receipt_prefixes"]
        ]


def run(args):
    torch = load_torch(args.torch_site or ROOT.parents[1]/"newton_f/.venv/lib/python3.12/site-packages")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    checkpoints = sorted(args.output.glob("policy_*.pt"))
    source = args.weights or (checkpoints[-1] if checkpoints else args.branch_from)
    branching = args.branch_from is not None and not checkpoints
    saved = torch.load(source, weights_only=True, map_location="cpu") if source else None
    if saved is not None and args.checkpoint_reference_roots:
        relocate_checkpoint_references(saved, args.checkpoint_reference_roots)
    capture = saved.get("catch_feedback") if saved else None
    if args.catch_screen:
        screen = json.loads(args.catch_screen.read_text())
        from coin_winch_native_catch import selected_case
        winner = selected_case(screen)
        proposed = dict(kind=screen.get("kind","phase"),profile=winner["profile"], damping=winner.get("reel_damping_s"),
                        tape_sha256=screen["tape_sha256"], origin_mm=screen["origin_mm"])
        if saved and not branching and proposed != capture:
            raise ValueError("Freeze or resume the exact trained winch feedback")
        capture = proposed
    damping = capture["damping"] if capture else None
    rotor_drag=bool(saved and saved.get('rotor_drag',False))
    if args.rotor_drag is not None:
        if saved and not branching and args.rotor_drag!=rotor_drag:
            raise ValueError('Frozen and resumed rotor bearing dynamics must match their checkpoint')
        rotor_drag=args.rotor_drag
    rotors=bool(saved and saved.get('reflected_rotors',False))
    if args.reflected_rotors is not None:
        if saved and not branching and args.reflected_rotors!=rotors:
            raise ValueError('Frozen and resumed rotor dynamics must match their checkpoint')
        rotors=args.reflected_rotors
    hinge_scale=saved.get("passive_hinge_scale") if saved else None
    if args.hinge_scale is not None:
        if saved and not branching and args.hinge_scale!=hinge_scale:
            raise ValueError("Frozen and resumed bearing dynamics must match their checkpoint")
        hinge_scale=args.hinge_scale
    test_drag = args.evaluate_bearing_scale
    if test_drag is not None:
        if (args.mode != "evaluate" or not saved or not rotor_drag or hinge_scale is None
                or args.hinge_scale is not None or not np.isfinite(test_drag) or test_drag < 0):
            raise ValueError("Evaluate a frozen rotor-bearing policy with one finite nonnegative test scale")
        hinge_scale = test_drag
    saved_substeps = saved.get('physics_substeps', 256) if saved else 256
    substeps = saved_substeps if args.physics_substeps is None else args.physics_substeps
    if args.mode == 'train' and saved and not branching and substeps != saved_substeps:
        raise ValueError('Changing the integration step requires a new training branch')
    trained_weighting = saved.get('xpbd_contact_weighting',True) if saved else True
    weighting = trained_weighting if args.contact_weighting is None else args.contact_weighting
    if args.mode == 'train' and saved and not branching and weighting != trained_weighting:
        raise ValueError('Changing XPBD contact weighting requires a new training branch')
    trained_relaxation = (saved or {}).get('common_joint_relaxation')
    relaxation = trained_relaxation if args.common_joint_relaxation is None else args.common_joint_relaxation
    if relaxation is not None and not 0 < relaxation <= 1:
        raise ValueError('Common XPBD joint relaxation must be in (0, 1]')
    if args.mode == 'train' and saved and not branching and relaxation != trained_relaxation:
        raise ValueError('Change joint relaxation on a new branch to preserve the checkpoint environment')
    trained_hulls = (saved or {}).get('matched_contact_hulls')
    hull_archive = args.contact_hull_indices
    if hull_archive is None and trained_hulls:
        hull_archive = Path(trained_hulls['file'])
    hull_spec = None
    if hull_archive is not None:
        hull_archive = hull_archive.resolve()
        hull_spec = dict(file=str(hull_archive), sha256=hashlib.sha256(hull_archive.read_bytes()).hexdigest())
        if trained_hulls and trained_hulls['sha256'] != hull_spec['sha256'] and not branching and args.contact_hull_indices is None:
            raise ValueError('Saved contact hull vertices changed on disk')
    if saved and args.mode == 'train' and not branching and hull_spec != trained_hulls:
        raise ValueError('Change contact hulls on a new training branch')
    saved_pivot_credit=bool(saved and saved.get('substep_pivot_credit',False))
    pivot_credit=saved_pivot_credit if args.substep_pivot_credit is None else args.substep_pivot_credit
    if saved and not branching and pivot_credit!=saved_pivot_credit:
        raise ValueError('Changing substep pivot rewards requires a new training branch')
    prior_departure=bool(saved and saved.get('native_departure',False))
    native_departure=prior_departure if args.native_departure is None else args.native_departure
    if prior_departure and not native_departure:raise ValueError('The native policy requires its ring geometry sensors')
    if native_departure!=prior_departure and not branching:
        raise ValueError('Change native departure control and practice in a new training branch')
    prior_reach = bool(saved and saved.get('little_reach',False))
    use_reach = prior_reach if args.little_reach is None else args.little_reach
    from coin_winch_audit import Samples
    from coin_winch_contact_slip import ContactSlipSamples
    from coin_winch_contact_moment import ContactMomentSamples
    prior_slip = bool(saved and saved.get('sense_contact_slip', False))
    use_slip = prior_slip if args.sense_contact_slip is None else args.sense_contact_slip
    prior_moment = bool(saved and saved.get('sense_contact_moment', False))
    use_moment = prior_moment if args.sense_contact_moment is None else args.sense_contact_moment
    if use_moment and args.sense_contact_slip is False:
        raise ValueError('Signed contact moment sensing includes the original slip and support observations')
    if prior_moment and not use_moment or saved and not branching and use_moment != prior_moment:
        raise ValueError('Add signed contact moment sensing on a new branch and retain it on replay')
    use_slip = use_slip or use_moment
    if prior_slip and not use_slip or saved and not branching and use_slip != prior_slip:
        raise ValueError('Add slip sensing on a new branch and retain it when resuming or evaluating')
    audit_class = ContactSlipSamples if use_slip else Samples
    if use_moment:
        audit_class = ContactMomentSamples
    prior_index_trace = bool((saved or {}).get('substep_index_approach'))
    use_index_trace = prior_index_trace or args.substep_index_approach
    if use_index_trace:
        if not (args.index_approach or (saved or {}).get('index_approach')):
            raise ValueError('Substep index approach requires index approach sensing')
        if not prior_index_trace and not branching:
            raise ValueError('Enable substep index approach on a new training branch')
        from coin_winch_index_trace import with_index_gap_trace
        audit_class = with_index_gap_trace(audit_class)
    task = MatchedTask(args.opening, args.worlds, backend="xpbd", substeps=substeps, xpbd_iterations=16,
                       xpbd_contact_weighting=weighting,contact_hull_indices=hull_archive,
                       xpbd_relaxation=(relaxation, relaxation, .8) if relaxation is not None else None,
                       vbd_convex_contacts=True, spool_ramp_substeps=substeps, opening_spool_ramp_substeps=substeps,
                       reel_damping=damping,passive_hinge_scale=hinge_scale,reflected_rotors=rotors,rotor_drag=rotor_drag,
                       track_pivot_roll=pivot_credit or native_departure,track_little_reach=use_reach,
                       audit_class=audit_class)
    task.sense_contact_slip = use_slip
    # Preserve exact replay of early slip checkpoints whose anchor consumed the shifted suffix.
    correct_anchor = use_slip and (not prior_slip or branching or saved.get("anchor_skips_contact_features", False))
    task.anchor_trailing_features = task.env.audit.dorsal_features.shape[1] if correct_anchor else 0
    task.native_departure=native_departure
    prior_palm_hull=bool((saved or {}).get('palm_hull_feedback'))
    use_palm_hull=prior_palm_hull or args.palm_hull_feedback
    if args.palm_hull_feedback and not (branching and (saved or {}).get('native_free_reels')):
        raise ValueError('Add the palm collision sensor to a new native direct-winch training branch')
    if use_palm_hull:
        from coin_winch_gap_sensor import PalmHullSensor
        task.palm_hull_sensor=PalmHullSensor(task.env.model,args.worlds)
    prior_anticipatory=bool((saved or {}).get('anticipatory_transport'))
    task.anticipatory_transport=prior_anticipatory or args.anticipatory_transport
    prior_forecast=bool((saved or {}).get('forecast_receiver'))
    task.forecast_receiver=prior_forecast or args.forecast_receiver
    task.ring_landing_potential=bool((saved or {}).get('ring_landing_potential')) or args.ring_landing_potential
    if args.ring_landing_potential and not (branching and task.forecast_receiver):
        raise ValueError('Change ring approach shaping on a new forecast-receiver training branch')
    task.middle_brake=bool((saved or {}).get('middle_brake')) or args.learn_middle_brake
    task.little_tension_control=bool((saved or {}).get('little_tension_control')) or args.little_tension_control
    if args.little_tension_control and not (branching and (saved or {}).get('native_free_reels')):
        raise ValueError('Enable the distal LF force interface on a new direct-reel PPO branch')
    task.disable_middle_brake=args.disable_middle_brake
    if task.disable_middle_brake and not (args.mode=='evaluate' and args.weights and task.middle_brake):
        raise ValueError('The middle-brake ablation requires frozen weights that learned the brake')
    if args.learn_middle_brake and not (branching and (saved or {}).get('native_free_reels')):
        raise ValueError('Add learned middle-finger braking on a new direct-reel PPO branch')
    if args.forecast_receiver and not (branching and task.anticipatory_transport):
        raise ValueError('Add landing geometry on a new anticipatory tendon-policy branch')
    task.prepare_first_receiver=bool((saved or {}).get('prepare_first_receiver'))
    prior_ring = bool(saved and saved.get('ring_pivot_reward', False))
    task.ring_pivot_reward = prior_ring if args.ring_pivot_reward is None else args.ring_pivot_reward
    if task.ring_pivot_reward != prior_ring and not branching:
        raise ValueError('Change ring pivot learning rewards on a separate training branch')
    if task.ring_pivot_reward and not native_departure:
        raise ValueError('Ring pivot rewards need native substep rotations and finger loads')
    task.substep_pivot_credit=pivot_credit
    old_origin=saved.get('receipt_exploration_origin_mm') if saved else None
    task.receipt_exploration_origin_mm=old_origin if args.receipt_origin_mm is None else args.receipt_origin_mm
    if saved and not branching and task.receipt_exploration_origin_mm!=old_origin:
        raise ValueError('Change the native receipt curriculum in a new training branch')
    if task.receipt_exploration_origin_mm is not None and not np.isfinite(task.receipt_exploration_origin_mm).all():
        raise ValueError('Receipt curriculum needs finite initial coin offsets')
    demo=saved.get('receipt_demonstration') if saved else None
    if args.receipt_demonstration:
        folder=args.receipt_demonstration.resolve()
        proposed={'folder':str(folder),'sha256':hashlib.sha256((folder/'rollout.npz').read_bytes()).hexdigest()}
        if saved and not branching and demo!=proposed:
            raise ValueError('Changing the receipt training tape requires a new branch')
        demo=proposed
    if demo and args.mode=='train':
        if task.receipt_exploration_origin_mm is None:
            raise ValueError('Set the receipt demonstration coin offset')
        folder=Path(demo['folder'])
        if hashlib.sha256((folder/'rollout.npz').read_bytes()).hexdigest()!=demo['sha256']:
            raise ValueError('The native receipt demonstration has changed')
        trial=json.loads((folder/'evaluation.json').read_text())
        if (trial['physics']['solver']!='SolverXPBD' or trial['max_applied_coin_force'] or trial['max_direct_servo_force']
                or trial['offsets_mm'][trial['recorded_world']]!=task.receipt_exploration_origin_mm):
            raise ValueError('Use a free-disk native demonstration with the same starting offset')
        with np.load(folder/'rollout.npz') as tape:
            rows=json.loads((folder/'frames.json').read_text())
            if len(rows)<33 or tape['cable_labels'].tolist()!=task.env.drive.labels:
                raise ValueError('Receipt demonstration needs the matching 38 winches through frame 33')
            task.receipt_demonstration=dict(spools=tape['motor_m'][:32].copy(),
                raw=np.arctanh(np.clip(tape['ppo_action'][:32],-.999999,.999999)),
                centers=np.asarray([r['center_palm_mm'] for r in rows]),axes=np.asarray([r['axis_palm'] for r in rows]))
    native_ref=saved.get('native_first_reference') if saved else None
    if args.native_first_reference:
        from coin_winch_native_reference import digest as file_digest
        folder=args.native_first_reference.resolve()
        if source is None:
            raise ValueError('The reference residual needs a parent actor for its neutral action')
        anchor_file=Path(native_ref['anchor']) if native_ref else source.resolve()
        proposed=dict(folder=str(folder),sha256=file_digest(folder/'rollout.npz'),anchor=str(anchor_file),
                      anchor_sha256=file_digest(anchor_file),audit_sha256=file_digest(folder/'audit.json'))
        if not branching and proposed!=native_ref and (args.mode!='evaluate' or native_ref is not None):
            raise ValueError('Create a new branch to change the native reference')
        native_ref=proposed
    task.record_world=args.record_world
    task.capture_native_receipt_frames=tuple(args.capture_native_receipt_frames or ())
    if task.capture_native_receipt_frames and (args.mode!='evaluate' or args.record_world is None or
            not 0<=args.record_world<args.worlds or min(task.capture_native_receipt_frames)<1):
        raise ValueError('Capture measurements in one specified frozen-evaluation world at positive frames')
    saved_range = saved.get('early_reel_range_mm') if saved else None
    task.early_reel_range_mm = saved_range if args.early_reel_range_mm is None else args.early_reel_range_mm
    if saved and not branching and task.early_reel_range_mm!=saved_range:
        raise ValueError('A different PPO reel range requires a new training branch')
    if task.early_reel_range_mm is not None:
        task.early_reel_pairs = [task.env.drive.pairs.index((name,None)) for name in ('WR1','WR2','FF4','MF4')]
    saved_twist = bool(saved and saved.get('observe_palm_twist', False))
    task.observe_palm_twist = saved_twist if args.palm_relative_velocity is None else args.palm_relative_velocity
    if saved_twist and not task.observe_palm_twist:
        raise ValueError('The trained policy requires palm-relative coin velocity')
    if saved and task.observe_palm_twist != saved_twist and not branching:
        raise ValueError('Add palm-relative velocity only on a new training branch')
    if task.observe_palm_twist:
        task.local_centers_of_mass = task.env.model.body_com.numpy()[:task.env.nb]
    grips=dict(saved.get('grip_reference',{}) if saved else {})
    if args.launch_phase is not None:
        if saved and not branching and args.launch_phase!=grips.get('launch_phase',0):
            raise ValueError('Frozen launch timing must match its checkpoint')
        grips['launch_phase']=args.launch_phase
    if args.donor_dwell is not None:
        if saved and not branching and args.donor_dwell!=grips.get('donor_dwell',0):
            raise ValueError('Frozen and resumed actors require their original donor dwell')
        grips['donor_dwell']=args.donor_dwell
    for key,value in [('launch_profile',args.launch_profile),('seated_grip',args.seated_grip),('wrist_tracking',args.wrist_tracking),('wrist_gravity_gain',args.wrist_gravity_gain),('receiver_angle',args.receiver_angle)]:
        if value is not None:
            if saved and not branching and value!=grips.get(key):
                raise ValueError('Frozen and resumed policies require identical physical grip references')
            grips[key]=value
    if grips:
        from coin_winch_native_grip import OpeningGrip,SeatedGrip
        if 'launch_phase' in grips:
            from coin_winch_launch_phase import LaunchPhase
            task.launch_phase=LaunchPhase(task,args.opening,grips['launch_phase'])
        if 'donor_dwell' in grips:task.donor_dwell=grips['donor_dwell']
        if grips.get('launch_profile') is not None:task.opening_grip=OpeningGrip(task,grips['launch_profile'])
        if grips.get('seated_grip'):task.seated_grip=SeatedGrip(task,args.opening,grips.get('receiver_angle',45.))
        if grips.get('wrist_gravity_gain') is not None:
            from coin_winch_wrist_gravity import WristGravity
            task.wrist_gravity=WristGravity(task,grips['wrist_gravity_gain'])
        if grips.get('wrist_tracking') is not None:
            from coin_winch_native_wrist_track import WristTracking
            task.wrist_tracking=WristTracking(task,args.opening,grips['wrist_tracking'])
    task.catch_guide = task.capture_origin = None
    if capture:
        from coin_winch_native_catch import CatchGuide
        with np.load(args.opening/"rollout.npz") as tape:
            if hashlib.sha256(tape["motor_m"].tobytes()).hexdigest() != capture["tape_sha256"]:
                raise ValueError("The screened spool trajectory differs")
        guide_type = CatchGuide
        if capture.get("kind") == "preload":
            from coin_winch_native_catch import PairedWinchPreload
            guide_type = PairedWinchPreload
        if capture.get("kind") == "wrist_balance":
            from coin_winch_native_catch import WristCapture
            guide_type = WristCapture
        if capture.get("kind") == "length":
            from coin_winch_geometric_stroke import GeometricStroke
            guide_type = GeometricStroke
        if capture.get("kind") == "pads":
            from coin_winch_dorsal_pads import PadCapture
            guide_type = PadCapture
        task.catch_guide = guide_type(task,args.opening,capture["profile"])
        task.capture_origin = np.array(capture["origin_mm"])

    saved_duty = bool(saved and saved.get('observe_pivot_duty', False))
    task.observe_pivot_duty = saved_duty if args.observe_pivot_duty is None else args.observe_pivot_duty
    if saved and not branching and task.observe_pivot_duty != saved_duty:
        raise ValueError('Changing the pivot support observation requires a new training branch')
    task.supported_roll_reward=bool(saved and saved.get('supported_roll_reward',False))
    surface_reward=bool(saved and saved.get('loaded_surface_progress',False))
    if args.loaded_surface_progress is not None:
        if saved and not branching and surface_reward!=args.loaded_surface_progress:
            raise ValueError('Resume or evaluate with the trained surface reward')
        surface_reward=args.loaded_surface_progress
    saved_slip=bool(saved and saved.get('penalize_loaded_slip',False))
    prior_continuity=bool(saved and saved.get('handoff_continuity',False))
    task.handoff_continuity=prior_continuity or args.handoff_continuity or args.handoff_reward_only
    prior_released_roll = bool((saved or {}).get('released_middle_roll'))
    prior_tick_roll = bool((saved or {}).get('substep_middle_roll'))
    task.substep_middle_roll = prior_tick_roll or args.substep_middle_roll
    if task.substep_middle_roll and not prior_tick_roll and not branching:
        raise ValueError('Branch from an existing policy to change released-roll reward timing')
    task.released_middle_roll = prior_released_roll or args.released_middle_roll or task.substep_middle_roll
    if task.released_middle_roll and (not native_departure or not task.handoff_continuity
            or (not prior_released_roll and not branching)):
        raise ValueError('Branch from native departure with continuous handoff measurements for released middle roll')
    prior_pivot_observation=bool(saved and saved.get('observe_pivot_crossing',False))
    task.observe_pivot_crossing=prior_pivot_observation or (args.handoff_continuity and (branching or not saved))
    if task.handoff_continuity:
        from newton import GeoType
        model=task.env.model
        match=(model.shape_body.numpy()==task.env.coin) & (model.shape_type.numpy()==int(GeoType.CYLINDER))
        if match.sum()!=1:raise ValueError('Expected a single cylindrical disk for dorsal rim-height measurement')
        task.coin_half_dims_mm=1000.*model.shape_scale.numpy()[match][0,:2]
    if saved and not branching and task.handoff_continuity!=prior_continuity:
        raise ValueError('Add continuous dorsal contact shaping in a new training branch')
    task.penalize_loaded_slip=saved_slip if args.penalize_loaded_slip is None else args.penalize_loaded_slip
    if saved and not branching and task.penalize_loaded_slip!=saved_slip:
        raise ValueError('Changing the measured slip reward requires a new training branch')
    if task.penalize_loaded_slip and not surface_reward:
        raise ValueError('The loaded-slip reward requires --loaded-surface-progress')
    saved_side = bool(saved and saved.get('dorsal_side_reward',False))
    saved_credit=bool(saved and saved.get('dorsal_credit_only',False))
    task.dorsal_credit_only=saved_credit if args.dorsal_credit_only is None else args.dorsal_credit_only
    if saved and not branching and task.dorsal_credit_only!=saved_credit:
        raise ValueError('Changing where loaded roll earns credit requires a new training branch')
    if task.dorsal_credit_only and not surface_reward:
        raise ValueError('Dorsal roll credit requires --loaded-surface-progress')
    task.released_ring_credit=bool((saved or {}).get('released_ring_credit')) or args.released_ring_credit
    if args.released_ring_credit and not (branching and task.dorsal_credit_only and task.env.audit.pivot_roll is not None):
        raise ValueError('Enable second-beat shaping on a native dorsal-credit branch with substep rotation')
    if pivot_credit and not surface_reward:
        raise ValueError('Substep pivot credit requires --loaded-surface-progress')
    task.dorsal_side_reward = saved_side if args.dorsal_side_reward is None else args.dorsal_side_reward
    if saved and not branching and task.dorsal_side_reward != saved_side:
        raise ValueError('Resume or evaluate with the trained dorsal-side reward')
    if task.dorsal_side_reward and not surface_reward:
        raise ValueError('Signed dorsal-side credit requires --loaded-surface-progress')
    if surface_reward:
        from coin_winch_gap_sensor import DorsalGapSensor
        task.transfer_sensor=DorsalGapSensor(task.env.model,args.worlds,digits=['RF','LF'])
    if use_reach!=prior_reach and (prior_reach or (saved and not branching)):
        raise ValueError('Add phalanx measurements on a new training branch; trained actors need the same inputs')
    if use_reach:
        from coin_winch_little_reach import LittleReachSensor
        task.little_reach = LittleReachSensor(task.env.model,args.worlds,task.ids)
    if args.supported_roll_reward is not None:
        if saved and not branching and task.supported_roll_reward!=args.supported_roll_reward:
            raise ValueError('Resume or evaluate with the trained motion reward')
        task.supported_roll_reward=args.supported_roll_reward
    task.audit_initial_contacts=bool(args.local_receipt_radii_mm)
    task.audit_receipt_geometry=bool(task.native_departure or task.audit_initial_contacts)
    if task.audit_receipt_geometry:
        task.ring_links=[task.ids[k] for k in ('RF3_Link','RF2_Link','RF1_Link','RF1_tip')]
    task.receiver_face_reward = args.receiver_face_reward
    task.wrist_cables = np.array([name.startswith("WR") for name in task.env.drive.labels])
    old_wrist_range=(saved or {}).get('handoff_wrist_range_mm',0.)
    task.handoff_wrist_range_mm=old_wrist_range if args.handoff_wrist_range_mm is None else args.handoff_wrist_range_mm
    prior_from_reset=bool((saved or {}).get('sample_from_reset'))
    task.sample_from_reset=prior_from_reset or args.sample_from_reset
    if task.sample_from_reset and (not native_ref or (not prior_from_reset and not branching)):
        raise ValueError('Branch from the native handoff policy to sample every original-start action')
    if not 0.<=task.handoff_wrist_range_mm<=task.env.drive.params.max_travel*1000.:
        raise ValueError('First-beat wrist correction must fit the physical reel travel')
    if task.handoff_wrist_range_mm!=old_wrist_range and not branching:
        raise ValueError('Change first-beat wrist authority on a new training branch')
    if task.handoff_wrist_range_mm:
        if not native_ref:
            raise ValueError('The wrist timing adjustment requires the native handoff reference')
        task.handoff_wrist_pairs=np.array([task.env.drive.pairs.index((k,None)) for k in ('WR1','WR2')])
    task.receiver_cables = [np.array([s.startswith(d) for s in task.env.drive.labels]) for d in ("MF","RF")]
    task.opening_wrist_gain = 1. if args.opening_wrist_gain is None else args.opening_wrist_gain
    segments = motor_segments(args.opening, args.loop, task.env.drive.labels)
    digest = hashlib.sha256(b"".join(s.tobytes() for s in segments)).hexdigest()
    prior_tracking = bool(saved and saved.get('opening_tracking', False))
    tracking = prior_tracking if args.opening_tracking is None else args.opening_tracking
    if tracking != prior_tracking and (not branching or prior_tracking):
        raise ValueError('Add opening feedback on a new native departure branch')
    if tracking:
        from coin_winch_native_reference import OpeningTrace
        if not native_ref or not native_departure:
            raise ValueError('Opening feedback needs the original native departure trajectory')
        trace_folder = Path(native_ref['folder'])
        trace_hash = hashlib.sha256((trace_folder / 'frames.json').read_bytes()).hexdigest()
        if prior_tracking and trace_hash != saved['opening_trace_sha256']:
            raise ValueError('The measured opening trajectory has changed')
        task.opening_trace = OpeningTrace(trace_folder)
    prior_lift=bool(saved and saved.get('thumb_support_feedback',False))
    use_lift=prior_lift or args.thumb_support_feedback
    if use_lift:
        if saved and not branching and not prior_lift:
            raise ValueError('Add the thumb support observations in a new policy branch')
        if not (args.relative_thumb_release or (saved and saved.get('relative_thumb_release',False))):
            raise ValueError('Use thumb support feedback with the relative thumb-release interface')
        from coin_winch_native_return import ThumbSupport
        e=task.env
        e.thumb_support=ThumbSupport(e.n,e.model.body_mass.numpy()[e.coin])
    prior_index=bool(saved and saved.get('index_approach',False))
    trained_span=float((saved or {}).get('physical_span',0.))
    requested_span=args.physical_span
    task.physical_span=(trained_span if args.mode=='train' else 0.) if requested_span is None else requested_span
    if not np.isfinite(task.physical_span) or not 0.<=task.physical_span<1.:
        raise ValueError('Physical parameter variation must be in [0, 1)')
    if args.mode=='train' and saved and not branching and task.physical_span!=trained_span:
        raise ValueError('Change the physical training distribution in a new branch')
    prior_balanced = bool((saved or {}).get('balanced_departure_material'))
    task.balanced_departure_material = prior_balanced or args.balanced_departure_material
    if args.balanced_departure_material and (not native_departure or not task.physical_span or
            args.worlds<4 or (not prior_balanced and not branching)):
        raise ValueError('Enable the mixed receipt cohort in a randomized native departure training branch')
    if task.physical_span:
        from coin_winch_physical_variation import CoinPhysicalVariation
        task.physical_variation=CoinPhysicalVariation(task.env)
    use_index=prior_index or args.index_approach
    if use_index:
        from coin_winch_gap_sensor import DorsalGapSensor
        if saved and not prior_index and not branching:
            raise ValueError('Add index observations in a new training branch')
        task.index_probe=(task.env.audit.index_gap_trace.probe if use_index_trace else
                          DorsalGapSensor(task.env.model,args.worlds,digits=('FF',)))
    prior_regrasp=bool((saved or {}).get('continuous_regrasp'))
    regrasp=prior_regrasp or args.continuous_regrasp
    if regrasp:
        if not (saved and saved.get('palmar_fine_reels')) or (not prior_regrasp and not branching):
            raise ValueError('Enable continuous regrasp in a new branch of a fine-reel policy')
        from coin_winch_gap_sensor import DorsalGapSensor
        task.middle_return_probe=DorsalGapSensor(task.env.model,args.worlds,digits=('MF',))
    prior_dorsal_preload = bool((saved or {}).get('dorsal_pair_preload'))
    use_dorsal_preload = prior_dorsal_preload or args.dorsal_pair_preload
    if use_dorsal_preload:
        if not native_ref or (not prior_dorsal_preload and not branching):
            raise ValueError('Dorsal preload needs a native-reference training branch')
        from coin_winch_dorsal_preload import DorsalPairPreload
        task.dorsal_preload = DorsalPairPreload(task.env.drive.labels, args.worlds)
    prior_pinch_hold = bool((saved or {}).get('pinch_reel_hold'))
    use_pinch_hold = prior_pinch_hold or args.pinch_reel_hold
    if use_pinch_hold:
        if not use_dorsal_preload or (not prior_pinch_hold and not branching):
            raise ValueError('Add the pinch hold to a dorsal preload policy on a new branch')
        from coin_winch_pinch_hold import PinchReelHold
        task.pinch_reel_hold = PinchReelHold(task.env.drive.labels,args.worlds)
    prior_ring_range = (saved or {}).get('ring_approach_mm',0.)
    task.ring_approach_mm = prior_ring_range if args.ring_approach_mm is None else args.ring_approach_mm
    prior_receiver_faces=bool((saved or {}).get('observe_receiver_faces',False))
    task.observe_receiver_faces=prior_receiver_faces or bool(task.ring_approach_mm)
    if not np.isfinite(task.ring_approach_mm) or not 0. <= task.ring_approach_mm <= 1000.*task.env.drive.params.max_travel:
        raise ValueError('Ring differential travel must fit the physical reel stroke')
    if saved and not branching and task.ring_approach_mm != prior_ring_range:
        raise ValueError('Change ring approach authority on a new training branch')
    if task.observe_receiver_faces:
        if not use_pinch_hold or not native_ref:
            raise ValueError('Ring approach uses the native residual policy and measured initial grip')
        task.ring_pairs=np.array([task.env.drive.labels.index(label)//2 for label in
                                 ('RF4_single_flex','RF3_single_flex','RF2_RF1_flex')])
        task.env.audit.track_opposed_faces=True
    prior_curl=bool((saved or {}).get('learn_pivot_curl',False))
    use_curl=prior_curl or args.learn_pivot_curl
    if use_curl:
        if not task.observe_receiver_faces or (not prior_curl and not branching):
            raise ValueError('Add independent pivot curl on a receiver-approach policy branch')
        from coin_winch_pinch_hold import MiddlePivotCurl
        curl_archive=Path(__file__).resolve().parent/'references/coin_winch_xpbd_middle_pivot.npz'
        curl_sha=hashlib.sha256(curl_archive.read_bytes()).hexdigest()
        if prior_curl and saved['pivot_curl_sha256']!=curl_sha:
            raise ValueError('The measured pivot tendon excursion differs from this checkpoint')
        task.pivot_curl=MiddlePivotCurl(task.env.drive.labels,args.worlds,curl_archive)
    task.reset(args.seed)
    width = observation(task, Progress(task), np.zeros(args.worlds), np.zeros((args.worlds,19)),
                        np.zeros_like(task.prev), distance_from_hand(task)).shape[1]
    saved_actions = len(saved["policy"]["logstd"]) if saved else ACTIONS
    index_range=(saved or {}).get('index_range_mm',0.) if args.index_winch_range_mm is None else args.index_winch_range_mm
    if args.index_winch_range_mm is not None and (args.mode!='train' or not branching
            or not saved or not saved.get('palmar_fine_reels') or not np.isfinite(index_range) or index_range<1.5):
        raise ValueError('Add independent index strokes in a fine-reel training branch with at least 1.5 mm of travel')
    task.native_free_reels = bool((saved or {}).get('native_free_reels') or args.native_free_reels)
    task.wide_first_clock = bool((saved or {}).get('wide_first_clock') or args.wide_first_clock)
    if args.wide_first_clock and not (branching and task.native_free_reels):
        raise ValueError('Train the wider first-beat clock on a new native free-reel branch')
    task.native_dorsal_replan = task.native_free_reels and (args.mode=='train' or bool((saved or {}).get('native_dorsal_replan')))
    task.learn_receipt_tempo=bool((saved or {}).get('learn_receipt_tempo') or args.learn_receipt_tempo)
    use_transport=bool((saved or {}).get('receipt_transport') or args.learn_receipt_transport)
    if args.anticipatory_transport and not (branching and use_transport and use_palm_hull):
        raise ValueError('Add early three-direction control on a direct-winch branch with palm and digit geometry')
    if args.learn_receipt_transport and not (branching and task.native_free_reels):
        raise ValueError('Add transverse finger actions on a new direct-winch PPO branch')
    if args.learn_receipt_tempo and not (branching and task.native_free_reels):
        raise ValueError('Introduce learned receipt timing on a new direct-winch PPO training branch')
    if task.native_free_reels and not (native_ref and task.native_departure):
        raise ValueError('Direct postcatch exploration needs a recorded native XPBD first beat')
    layout, action_count = winch_action_layout(saved, saved_actions, ACTIONS + 2*args.learn_preload,
        dict(dorsal_pair_preload=use_dorsal_preload, pinch_reel_hold=use_pinch_hold,
             learn_pivot_curl=use_curl, index_range_mm=bool(index_range), native_free_reels=task.native_free_reels,
             receipt_transport=use_transport,anticipatory_transport=task.anticipatory_transport,middle_brake=task.middle_brake))
    task.winch_action_layout = layout
    if use_transport:
        from coin_winch_receipt_transport import ReceiptTransport
        task.receipt_transport=ReceiptTransport(task,layout['receipt_transport'])
    expanding = action_count != saved_actions
    if expanding and saved and not branching:
        raise ValueError("Add preload actions only to a new training branch")
    net = actor_critic(torch, width, np.zeros(action_count), trailing_features=task.anchor_trailing_features)
    cfg = dict(physics=task.env.physics_info, model_sha256=hashlib.sha256(task.env.source.read_bytes()).hexdigest(),
               tape_sha256=digest, action_count=action_count, seed=args.seed, worlds=args.worlds,
               physics_substeps=substeps,
               held_out_seed=args.dev_seed, jitter_mm=args.jitter_mm, gravity_schedule=GRAVITY,
               holdout_every=args.dev_every, training_worlds_reset_once_per_episode=True)
    if args.mode == 'evaluate' and relaxation != trained_relaxation:
        cfg['joint_relaxation_intervention'] = dict(checkpoint_common=trained_relaxation,
                                                   evaluation_common=relaxation, contact_relaxation=.8)
    if test_drag is not None:
        cfg["bearing_intervention"] = dict(checkpoint_scale=saved["passive_hinge_scale"],
                                           evaluation_scale=test_drag, held_constant_across_episode=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if task.physical_span or trained_span:
        cfg['physical_variation']=dict(fractional_half_range=task.physical_span,
            parameters=['coin sliding coefficient','rotor bearing damping'],world_zero_nominal=True)
        if args.mode=='evaluate':
            cfg['physical_variation']['checkpoint_half_range']=trained_span
    if task.balanced_departure_material:
        cfg['balanced_departure_material'] = dict(training_cohort='native departure practice only',
            nominal_indices='1 mod 4',nominal_from_reset=True,policy_starts_after='measured middle-ring catch',
            all_original_and_evaluation_worlds='ordinary distribution')
    if use_pinch_hold:
        cfg['pinch_reel_hold'] = dict(action_index=layout['pinch_reel_hold'][0], digits=['FF','MF'], required_shared_fraction=.125,
            opposed_load_N=.012, nominal_hold_frames=4, nominal_fade_end=12,
            observations=['latched','age_in_eight_frames','previous_mix','12_captured_minus_previous_reels'])
    if task.observe_receiver_faces:
        cfg['ring_approach'] = dict(extra_differential_mm=task.ring_approach_mm, ramp_frames=5,
                                    pairs=['RF4','RF3','RF2_RF1'], action_indices=task.ring_pairs.tolist(),
                                    observation_mm_per_unit=20.,observations=['pivot_desired_face','pivot_radius',
                                                                            'receiver_desired_face','receiver_radius'],
                                    opposed_face_support='same physics substep after preceding finger release')
    if use_curl:
        cfg['pivot_curl']=dict(reference_sha256=curl_sha,active_phase='out_MF_RF',actions=['blend','phase_speed'],
            action_indices=layout['learn_pivot_curl'],cables=['MF2_MF1_flex','MF2_MF1_extend'],reference_intervals=len(task.pivot_curl.path)-1,
            speed_range=[.5,2.],neutral_blend=.7,fade_intervals=3)
    if hull_spec:
        cfg['matched_contact_hulls'] = hull_spec
    if use_dorsal_preload:
        cfg['dorsal_pair_preload'] = dict(action_indices=layout['dorsal_pair_preload'], digits=DorsalPairPreload.digits,
            axes=DorsalPairPreload.axes, range_mm=1000.*DorsalPairPreload.travel_m,
            step_mm=1000.*DorsalPairPreload.step_m, observation='six applied common offsets',
            prefix='unchanged until learner takes over')
    if use_slip:
        cfg['dorsal_contact_observations'] = dict(digits=['FF','MF','RF','LF'], phases=[1,2],
            per_digit=['force_weighted_tangential_slip', 'mean_normal_load', 'loaded_substep_fraction'])
        if correct_anchor:
            cfg['dorsal_contact_observations']['excluded_from_frozen_anchor'] = task.anchor_trailing_features
        if use_moment:
            cfg['dorsal_contact_observations']['signed_roll_channels'] = dict(
                per_digit=['normal_force_lever_about_palm_x', 'total_contact_moment_about_palm_x'],
                lever_scale_mm=13., moment_scale_mNm=5., lever_minimum_normal_N=.004)
    if use_index:
        cfg['index_approach']=dict(links=['FF3','FF2','FF1'],phases=[4,5,6],observations=['clearance','closing_speed'],
            required_thumb_loaded_fraction=1.,max_credited_mm=40.,reward_per_mm=.15)
        if use_index_trace:
            del cfg['index_approach']['required_thumb_loaded_fraction']
            cfg['index_approach']['supported_progress']='net convex gap closure on thumb-loaded physics ticks, capped by new frame minimum'
    if use_lift:
        cfg['thumb_support_feedback']=dict(width=task.env.thumb_support.width,phases=[3,4,5],weight_fraction=.25,
            minimum_force_N=.012,maximum_upward_credit=1.,maximum_upward_and_little_clear_credit=2.)
    if use_reach:
        cfg['little_reach'] = dict(fingers=['LF3','LF2','LF1'],features=['convex_gap','closing_speed'],
            shallow_clearance_mm=12.,preparation_gap_mm=4.,max_gain_per_stage=2.,max_retreat_cost_per_stage=1.5,
            travel_target_mm=8.)
    if args.mode=='evaluate':cfg['checkpoint_contact_weighting']=trained_weighting
    opt = torch.optim.Adam(net.parameters(), lr=.00035)
    use_release=bool(saved and saved.get('relative_thumb_release',False))
    if args.relative_thumb_release:
        if saved and not branching and not use_release:
            raise ValueError('Changing the learned thumb-release interface requires a training branch')
        use_release=True
    if use_release:
        if action_count < 23:
            raise ValueError('Relative thumb release needs thumb and little preload actions')
        from coin_winch_native_return import RelativeThumbRelease
        task.relative_thumb_release=RelativeThumbRelease(args.worlds,task.env.drive.labels,segments[3][-1])
        cfg['relative_thumb_release']=dict(phase=4,reference_origin='last_reference_pickup_strokes',
            common_actions=[21,22],common_pairs=[['TH1','TH2'],['LF3','LF4']],common_range_mm=4.,
            ramp_frames=4,disconnected_after_unloaded_frames=1,max_support_credit=1.,max_clear_credit=2.)
    fine_reels=bool(saved and saved.get('palmar_fine_reels',False)) or args.palmar_fine_reels
    saved_response=(saved or {}).get('palmar_reel_response',.4)
    reel_response=saved_response if args.palmar_reel_response is None else args.palmar_reel_response
    if args.palmar_reel_response is not None and (not fine_reels or (saved and not branching and reel_response!=saved_response)):
        raise ValueError('A new fine-reel response requires an explicitly configured training branch')
    if fine_reels:
        if not use_release or (saved and not branching and not saved.get('palmar_fine_reels',False)):
            raise ValueError('Fine palmar reels require a 23-action thumb-release branch')
        from coin_winch_native_return import PalmarReelIncrements
        task.palmar_reels=PalmarReelIncrements(args.worlds,task.env.drive.labels,reel_response,index_range,regrasp,
                                              index_actions=layout.get('index_range_mm'))
        reel_stages=list(task.palmar_reels.rates_mm)
        cfg['palmar_fine_reels']=dict(stages=reel_stages,max_increment_mm_by_stage=task.palmar_reels.rates_mm,
            command_filter=reel_response,reference='actual_previous_winch',policy_actions_per_frame=action_count)
        if index_range:
            cfg['independent_index_winches']=dict(cables=np.asarray(task.env.drive.labels)[task.palmar_reels.index].tolist(),
                max_increment_mm=index_range,stages=reel_stages,action_indices=layout['index_range_mm'])
        if regrasp:
            cfg['continuous_regrasp']=dict(observation_stages=[6,7],distance_links=['MF3','MF2','MF1'],
                additional_observations=['closing_speed_by_link','index_middle_shared_fraction','opposed_face_load'],
                first_regrasp_command='increment_from_last_live_winches',stage7_max_increment_mm=task.palmar_reels.rates_mm[7],
                stage7_middle_closure_credit_per_mm=.15,max_closure_mm=40.,
                opposed_dorsal_travel_credit_per_mm=.20,max_dorsal_travel_mm=50.)
    previous_carry=bool(saved and saved.get('supported_palmar_carry',False))
    use_carry=previous_carry or args.supported_palmar_carry
    saved_mm=float(saved.get('carry_event_travel_mm',0.)) if saved else 0.
    event_mm=saved_mm if args.carry_event_travel_mm is None else args.carry_event_travel_mm
    if not np.isfinite(event_mm) or event_mm<0. or (event_mm and not use_carry):
        raise ValueError('A positive post-release event distance needs supported palmar carry')
    if saved and not branching and event_mm!=saved_mm:
        raise ValueError('Change the post-release event reward in a new training branch')
    if use_carry:
        if saved and not branching and not previous_carry:
            raise ValueError('Add the supported palmar carry control in a new branch')
        from coin_winch_native_return import SupportedPalmarCarry
        task.supported_palmar_carry=SupportedPalmarCarry(args.worlds,segments[4][-1],event_mm)
        cfg['supported_palmar_carry']=dict(phase=5,anchor='measured_release',max_credit=3.,travel_fraction_of_mcp_width=.25)
        if event_mm:cfg['supported_palmar_carry'].update(event_bonus=18.,post_release_event_travel_mm=event_mm)
    history = []
    practice=None
    return_practice=None
    seat_manifest=saved.get('return_seat') if saved else None
    takeover=(saved.get('return_takeover',None) if saved else None)
    omitted_return = (saved or {}).get('omitted_return_rehearsal')
    if (args.mode == 'train' and branching and seat_manifest and seat_manifest.get('release_prefix')
            and not args.return_seat and not args.return_release_prefix):
        prefix_folder = Path(seat_manifest['release_prefix'])
        prefix_physics = json.loads((prefix_folder/'evaluation.json').read_text())['physics']
        # This auxiliary start uses a saved body-state prefix checked to micrometre precision.
        # Original-start PPO can still collect every return phase through actual live contacts.
        default_relaxation = dict(joint_linear_relaxation=.7, joint_angular_relaxation=.4, rigid_contact_relaxation=.8)
        changes = {}
        for key, fallback in [('xpbd_relaxation', default_relaxation), ('contact_hull_indices', None)]:
            before = prefix_physics.get(key, fallback)
            after = task.env.physics_info.get(key, fallback)
            if before != after:
                changes[key] = dict(source=before, training=after)
        if changes:
            omitted_return = dict(release_prefix=str(prefix_folder), physics_changes=changes)
            seat_manifest = None
            takeover = None
    if args.return_seat or args.return_release_prefix:
        omitted_return = None
    if omitted_return:
        cfg['omitted_return_rehearsal'] = omitted_return
    if (args.return_release_prefix or args.return_takeover_frames or args.return_pickup_jitter_mm is not None
            or args.return_practice_horizon is not None) and (args.mode!='train' or not (args.return_seat or seat_manifest)):
        raise ValueError('A conditional release curriculum requires training and its measured return seat')
    if args.return_takeover_frames:
        frames=list(args.return_takeover_frames)
        if takeover is None or frames!=takeover['frames']:
            if saved and not branching:raise ValueError('Change the takeover curriculum in a new training branch')
            takeover=dict(frames=frames,first_update=(len(saved['history'])+1 if saved else 1))
    if args.evaluate_return_after is not None and not (seat_manifest and seat_manifest.get('release_prefix')):
        raise ValueError('Frozen pickup evaluation requires weights trained with a verified native release prefix')
    if (args.mode=='train' or args.evaluate_return_after is not None) and (args.return_seat or seat_manifest):
        from coin_winch_native_return import NativeReturnPractice
        return_practice=NativeReturnPractice(task,args.return_seat or seat_manifest['evidence'])
        horizon=(seat_manifest or {}).get('horizon',return_practice.manifest['horizon'])
        if args.return_practice_horizon is not None:
            if args.return_practice_horizon<1 or (saved and not branching and horizon!=args.return_practice_horizon):
                raise ValueError('Change the positive conditional training horizon in a new branch')
            horizon=args.return_practice_horizon
        return_practice.manifest['horizon']=horizon
        prefix=args.return_release_prefix or ((seat_manifest or {}).get('release_prefix') if not args.return_seat else None)
        if prefix:
            return_practice.use_release_prefix(task,prefix)
        radius=args.return_pickup_jitter_mm
        if radius is None:radius=(seat_manifest or {}).get('pickup_jitter_mm')
        if radius is not None:
            if not return_practice.thumb_pickup or not np.isfinite(radius) or radius<=0. or task.env.n<2:
                raise ValueError('Random pickup practice needs a measured thumb pickup, a positive finite radius and two or more worlds')
            return_practice.manifest.update(pickup_jitter_mm=float(radius),pickup_tilt_deg=.35)
        if takeover:
            for frame in takeover['frames']:return_practice.takeover_after(frame)
            cfg['return_takeover']=takeover
        if saved and not branching and return_practice.manifest!=seat_manifest:
            raise ValueError('Change the training return seat in a new branch')
        seat_manifest=return_practice.manifest
        cfg['return_seat']=seat_manifest
    receiver_bank=(saved or {}).get('middle_ring_seat_bank')
    seat_file=args.middle_ring_seat_bank or (Path(receiver_bank['file']) if receiver_bank else None)
    middle_ring_seat=None
    if args.middle_ring_seat_bank and not branching and not args.evaluate_middle_ring:
        raise ValueError('Change the native middle-ring curriculum in a training branch or an explicit conditional evaluation')
    if args.evaluate_middle_ring and not seat_file:
        raise ValueError('Conditional MF/RF evaluation requires a measured seat bank')
    if seat_file and (args.mode=='train' or args.evaluate_middle_ring):
        if not task.native_departure:
            raise ValueError('Native middle-ring practice uses live departure winches from the measured receipt')
        from coin_winch_native_receiver_seat import NativeMiddleRingSeat
        middle_ring_seat=NativeMiddleRingSeat(task,seat_file)
        spec=middle_ring_seat.protocol
        if receiver_bank and not branching and spec['sha256']!=receiver_bank['sha256']:
            raise ValueError('The measured middle-ring seat bank changed')
        receiver_bank=dict(spec,first_update=(len(saved['history'])+1 if not receiver_bank or
                    (branching and args.middle_ring_seat_bank) else receiver_bank['first_update']))
    if receiver_bank:cfg['middle_ring_seat_bank']=receiver_bank
    if args.initial_gravity is not None:cfg['initial_training_gravity_m_s2']=args.initial_gravity
    old_sustained = bool(saved and saved.get('sustained_loop', False))
    task.sustained_loop = old_sustained or args.sustained_loop or task.native_free_reels
    if task.sustained_loop:
        if saved and not branching and not old_sustained:
            raise ValueError('Start the sustained-loop objective on a separate training branch')
        task.env.audit.track_opposed_faces = True
        cfg['sustained_loop'] = SustainedLoopReward.protocol()
    if task.native_free_reels:
        from coin_winch_free_reels import NEAR_START_RADII_MM
        task.reflip_bonus = 50.
        cfg['sustained_loop']['auxiliary_batches'] = 'native first-beat roll-in and policy from reset in each original-start batch'
        cfg['native_free_reels'] = dict(first_beat='measured native XPBD and neural residual',
            after_first_catch='38 independent spool velocities from the current physical strokes, including subsequent laps',
            channels=layout['native_free_reels'],wrist_mm_per_frame=8.,other_mm_per_frame=6.,
            max_held_control_frames=3, immediate_replan='phase or loaded-digit change',
            original_training_bootstrap='half use the native opening, other half policy from reset',
            frozen_original_trials='policy from reset, no teaching prefix or mid-episode state load')
        cfg['native_free_reels']['training_settings'] = dict(
            repeated_outward_pass_reward=task.reflip_bonus, phase_specific_policy_gradient=True,
            unassisted_near_fraction=.125, unassisted_exact_fraction=.125, early_takeover_fraction=.125,
            takeover_qualified_frames=(5,3,1,0), near_origin_radii_mm=NEAR_START_RADII_MM)
        if task.native_dorsal_replan:
            cfg['native_free_reels']['dorsal_replan'] = dict(phase='out_RF_LF',ring_load_N=.012,
                clearance_band_mm=[-4.,8.],change_per_frame_mm=1.5,on_sign_change=True)
        if use_transport:
            cfg['native_free_reels']['receipt_transport']=dict(phase='out_RF_LF',digits=['MF','RF','LF'],
                directions=['ulnar','dorsal'],target_range_mm=12.,mcp_reel_correction_limit_mm=4.,
                channels=layout['receipt_transport'])
        if task.learn_receipt_tempo:
            cfg['native_free_reels']['learned_receipt_tempo']=dict(channel=19,ring_load_N=.012,phases=['out_MF_RF','out_RF_LF'],
                held='all except LF winches',full_brake_at=-.65,normal_speed_above=-.2,normalized_action='tanh')
        if task.anticipatory_transport:
            cfg['native_free_reels']['anticipatory_transport']=dict(digits=['MF','RF','LF'],
                axial_channels=layout['anticipatory_transport'],requested_axial_range_mm=12.,maximum_offset_mm=4.,
                onset='MF and RF each loaded to 0.012 N with 6 mm ulnar travel, or a qualified frame',
                observations='RF and LF shaft distances along the required signed face normal and radial distances in the disk plane, during both dorsal stages',
                ring_preparation_curriculum='After an original batch with zero first catches and zero pre-receipt actions on unassisted starts, enable RF-only preparation under dorsal MF load; 2 mm offset, 0.5 mm per frame, 2 maximum progress reward per outward pass',
                face_approach_reward='at most 3 per dorsal pass; 1 per 5 mm new reduction in signed face and radial miss, with consecutive valid dorsal RF support of 1/8 frame',
                phases=['out_MF_RF','out_RF_LF'],early_guided='nine learned direction actions over recorded winches',
                late_guided='full policy takes over at acceptance or the end of the recorded opening')
            if task.forecast_receiver:
                cfg['native_free_reels']['anticipatory_transport']['forecast_receiver']=dict(
                    source='previous verified grip normal and live MCP spacing',blend_to_live_deg=[80,150],
                    features=['pivot signed face mm','pivot radial mm','receiver signed face mm','receiver radial mm'],
                    usage='actor and critic measurements; existing bounded progress shaping follows the current receiving pair; no imposed winch command')
    if task.little_tension_control:
        cfg['native_free_reels']['little_tension_control']=dict(stage='out_RF_LF',cables=['LF2_LF1_flex','LF2_LF1_extend'],
            neutral_request_N=[.1,1.5],range_N=[0.,3.],slew_mm_per_frame=6.,interface='two existing direct reel actions')
    previous_prefixes=(saved or {}).get('native_receipt_prefixes',[])
    if task.ring_landing_potential:
        cfg['native_free_reels']['anticipatory_transport']['ring_landing_potential']=dict(
            shaft_signed_band_mm=[8.,10.5],radial_limit_mm=13.,miss_scale_mm=5.,peak=2.,
            support='dorsal first beat during RF preparation, MF loaded for at least 1/8 frame',
            shaping='gamma * next potential - previous potential; zero potential outside support and at terminal')
    if task.middle_brake:
        cfg['native_free_reels']['middle_brake']=dict(action=layout['middle_brake'][0],digits=['MF'],
            enable='policy-controlled first beat, preceding frame MF mean at least 12 mN',
            brake='clip(2*tanh(action),0,1) of previous minus proposed MF winch strokes',
            reward='existing native contact and full-cycle rewards')
        if task.disable_middle_brake:
            cfg['middle_brake_intervention']='set only the learned MF retention action to zero'
    selected_prefixes=previous_prefixes
    if args.replay_training_update:
        replay_checkpoint = torch.load(args.replay_training_update, map_location='cpu', weights_only=True)
        if args.checkpoint_reference_roots:
            relocate_checkpoint_references(replay_checkpoint, args.checkpoint_reference_roots)
        selected_prefixes = replay_checkpoint.get('native_receipt_prefixes', [])
    if args.intact_training_receipt is not None and (not branching or not args.training_receipt_prefix or args.mode!='train'):
        raise ValueError('Choose the intact first catch together with the prefixes of a new training branch')
    if args.intact_receipt_through is not None and args.intact_training_receipt is None:
        raise ValueError('Choose the measured intact training trajectory to extend through a dorsal frame')
    if args.intact_receipt_through and len(args.intact_receipt_through)!=len(args.intact_training_receipt):
        raise ValueError('Specify one dorsal cutoff per intact receipt in the same order')
    if args.training_receipt_prefix:
        if args.mode!='train' or args.replay_training_update:
            raise ValueError('Additional roll-ins apply only to original-start PPO training')
        paths=args.training_receipt_prefix
    else:
        paths=[v['folder'] for v in selected_prefixes]
    task.receipt_prefixes=[]
    training_prefix_spec=selected_prefixes
    if paths and args.mode=='train':
        from coin_winch_free_reels import ReceiptPrefix
        if not task.native_free_reels or args.worlds//8<len(paths):
            raise ValueError('Native receipt roll-ins need direct reel control and enough identical training starts')
        intact={Path(v['folder']).resolve() for v in selected_prefixes if v.get('intact_through_first_catch')}
        if args.intact_training_receipt is not None:
            intact={v.resolve() for v in args.intact_training_receipt}
            if len(intact)!=len(args.intact_training_receipt):
                raise ValueError('Select each intact receipt once')
        if not intact.issubset({Path(v).resolve() for v in paths}):
            raise ValueError('An intact training opening must be among the selected native receipts')
        extended={Path(v['folder']).resolve():v['through_dorsal_frame'] for v in selected_prefixes
                  if 'through_dorsal_frame' in v}
        if args.intact_training_receipt is not None:
            extended={} if args.intact_receipt_through is None else {
                v.resolve():frame for v,frame in zip(args.intact_training_receipt,args.intact_receipt_through,strict=True)}
        task.receipt_prefixes=[ReceiptPrefix(folder,task,intact=Path(folder).resolve() in intact,
                                             through=extended.get(Path(folder).resolve())) for folder in paths]
        training_prefix_spec=[prefix.meta for prefix in task.receipt_prefixes]
        if selected_prefixes and training_prefix_spec!=selected_prefixes and not (branching and args.training_receipt_prefix):
            raise ValueError('Recorded native first-catch histories changed')
    if training_prefix_spec:
        cfg['native_free_reels']['training_receipt_prefixes']=training_prefix_spec
        if args.mode=='train' and task.physical_span:
            cfg['physical_variation']['training_cohort']='broad original starts only; keep guided, exact and near-start materials nominal'
    task.replicate_intact_receipt=task.forecast_receiver and any(v.get('intact_through_first_catch') for v in training_prefix_spec)
    if task.replicate_intact_receipt:
        cfg['native_free_reels']['anticipatory_transport']['forecast_receiver']['guided_practice']='spare nominal guided worlds replay the intact first catch, then independently sample PPO; half the batch remains policy controlled from reset'
        if any('through_dorsal_frame' in v for v in training_prefix_spec):
            cfg['native_free_reels']['anticipatory_transport']['forecast_receiver']['guided_practice']='spare nominal worlds integrate the recorded dorsal support after first catch, then independently sample PPO; half the batch uses the policy from reset'
    if task.supported_roll_reward:cfg['supported_roll_reward']=True
    if task.observe_pivot_duty:cfg['observe_pivot_duty']=True
    if pivot_credit:cfg['substep_pivot_credit']=True
    if task.wide_first_clock:
        cfg['wide_first_clock']=dict(stage='out_MF_RF', action=19, neutral=1., range_before_receipt_brake=[.3,1.7],
                                     applies_to='policy-controlled first transfers of the original episode')
    if task.ring_pivot_reward:
        cfg['ring_pivot_reward'] = dict(max_gain=3.,target_dorsal_travel_mm=8.,target_roll_deg=50.,
            max_depth_cost=2.,until_measured_pivot_crossing=True)
    if tracking:
        cfg['opening_tracking'] = dict(frames=task.opening_trace.horizon, frame_data_sha256=trace_hash,
            position_unit_mm=.75, face_axis_unit=.08, force_scale_N=.05, max_cost_per_frame=.60,
            perturbed_practice_policy_from_frame=1)
    if native_ref:
        from coin_winch_native_reference import digest as file_digest, load_reference
        folder=Path(native_ref['folder'])
        anchor_file=Path(native_ref['anchor'])
        if (file_digest(folder/'rollout.npz'),file_digest(folder/'audit.json'),file_digest(anchor_file))!=(
                native_ref['sha256'],native_ref['audit_sha256'],native_ref['anchor_sha256']):
            raise ValueError('The native reference or its parent policy has changed')
        task.native_reference=load_reference(folder,task.env.drive.labels,include_departure=task.native_departure)
        task.native_reference_label=('native_reference_without_update' if args.mode=='evaluate' and
            not saved.get('native_first_reference') else 'native_reference_residual_ppo')
        task.native_catch_frame=json.loads((folder/'audit.json').read_text())['events'][1]['frame']
        if task.native_departure:
            first=len(task.native_reference[0])
            task.native_entry_strokes=task.native_reference[1][task.native_catch_frame-first-1].copy()
        if demo:raise ValueError('Use one physical training prefix per branch')
        anchor_weights=torch.load(anchor_file,weights_only=True,map_location='cpu')['policy']
        task.native_anchor_width=anchor_weights['body.0.weight'].shape[1]
        with torch.random.fork_rng(devices=[]):
            anchor=actor_critic(torch,task.native_anchor_width,np.zeros(len(anchor_weights['logstd'])))
        anchor.load_state_dict(anchor_weights)
        task.native_anchor=anchor.eval().requires_grad_(False)
        cfg['native_first_reference']=native_ref
        cfg['outward_face_rewards_on_original_starts']=[1,2]
        if action_count>=23:
            from coin_winch_dorsal_wrist import DorsalWrist
            task.native_depth_control=DorsalWrist(task,np.zeros(args.worlds))
            cfg['learned_wrist_depth_during_receipt']=dict(action=21,clearance_mm=7.,max_gain=3.,
                start_after_qualified_frames=2,second_phase_window_frames=14)
    if demo:cfg['receipt_demonstration']=demo
    if task.receipt_exploration_origin_mm is not None:
        cfg['receipt_exploration_origin_mm']=task.receipt_exploration_origin_mm
    if surface_reward:cfg['loaded_surface_progress']=True
    if task.released_middle_roll:
        cfg['released_middle_roll'] = dict(stage=1, max_credit=5., rotation_deg=150.,
                                           receiving_room_coin_radii=2., middle_load_N=.012, index_release_N=.004)
        if task.substep_middle_roll:
            cfg['released_middle_roll']['credit_timing'] = 'new maximum and qualifying contact on same physics substep'
    if task.handoff_continuity:
        cfg['handoff_continuity']=dict(unsupported_grace_ms=10.,maximum_cost_at_ms=100.,
                                       maximum_cost=3.,maximum_shared_catch_credit=4.,maximum_pivot_crossing_credit=4.,
                                       crossing_target_mm_beyond_pivot=4.,maximum_first_catch_rim_bonus=2.,
                                       supported_first_catch_rim_target_mm=4.,coin_radius_half_height_mm=task.coin_half_dims_mm.tolist())
    if task.observe_pivot_crossing:cfg['pivot_observation']=['middle_lateral_mm/20','middle_dorsal_mm/20',
                                                            'ring_lateral_mm/20','ring_dorsal_mm/20']
    if task.penalize_loaded_slip:cfg['penalize_loaded_slip']=True
    if task.dorsal_side_reward:cfg['dorsal_side_reward']=True
    if task.dorsal_credit_only:cfg['dorsal_credit_only']=True
    if task.released_ring_credit:cfg['released_ring_credit']=dict(phase='out_RF_LF',pivot_load_N=.012,
        previous_finger_release_N=.004,dorsal_depth_max_mm=0.,components=['roll','travel','approach'])
    if task.early_reel_range_mm is not None:cfg['early_reel_range_mm']=task.early_reel_range_mm
    if task.observe_palm_twist:cfg['observe_palm_twist']=True
    if use_palm_hull:
        cfg['palm_hull_feedback']=dict(body='WR2_Link',receiver='training_coin',features=['hull_gap_m','closing_m_s'],
            feature_scales=[.020,.15],dorsal_stages=[1,2],prediction_seconds=2/30.,
            caution_gap_m=.004,risk_span_m=.012,maximum_cost_per_outward_pass=2.)
    if task.handoff_wrist_range_mm:
        cfg['handoff_wrist_range_mm']=task.handoff_wrist_range_mm
    if task.sample_from_reset:
        cfg['sample_from_reset']=True
    if grips:cfg['grip_reference']=grips
    if task.native_departure:
        if not native_ref or task.receipt_exploration_origin_mm is None:
            raise ValueError('Native departure needs the measured first catch and its original offset')
        if args.receiver_practice or args.receiver_motion:
            raise ValueError('Native departure practice physically runs in from the original grip')
        cfg['native_departure']=dict(roll_in='measured native original start',early_fraction=.25,
            early_frames_before_catch=4,late_release='frame of measured native catch',relative_spool_reference=True,
            perturbed_fraction=.25,perturbation_radii_mm=[.002,.006,.02,.06,.15,.4],
            ring_fraction_target=[.25,.55],dorsal_clearance_target_mm=[7.,22.],receipt_quality_event_weight=1.)
    if args.receiver_motion:
        from coin_winch_moving_receiver import MovingReceiver
        practice=MovingReceiver(task,args.opening,args.receiver_motion,args.receiver_source_frames,
                                matched_pairs=args.pair_stationary)
        practice.balanced=args.balanced_receiver_frames
        cfg["auxiliary_receiver_practice"]=dict(jitter_mm=.1,source_frames=args.receiver_source_frames,
              measured_velocity_and_bowden_memory=hashlib.sha256(args.receiver_motion.read_bytes()).hexdigest(),
              max_frames=args.practice_horizon,paired=args.pair_stationary)
        if practice.balanced:cfg["auxiliary_receiver_practice"]["balanced"]=True
    elif args.receiver_practice:
        if args.mode!="train":
            raise ValueError("Frozen evaluation must start from the original coin grip")
        from coin_winch_receiver_hold import ReceiverPractice
        practice=ReceiverPractice(task,args.opening)
        cfg["auxiliary_receiver_practice"]=dict(max_frames=args.practice_horizon,jitter_mm=.1,weighting="joint PPO batch with original starts")
    level, length = 0, 64
    if capture:
        cfg["catch_feedback"] = capture
    if args.mode == 'evaluate' and saved:
        cfg['checkpoint_physics_substeps']=saved_substeps
    if args.branch_from:
        cfg["branch_from_sha256"] = hashlib.sha256(args.branch_from.read_bytes()).hexdigest()
    if saved:
        if (saved["tape"], saved["model"]) != (digest, cfg["model_sha256"]):
            raise ValueError("Different hand or reference winches")
        if not branching and args.opening_wrist_gain is not None and args.opening_wrist_gain != saved.get("opening_wrist_gain", 1.):
            raise ValueError("Frozen and resumed actors require their training wrist reference gain")
        if args.opening_wrist_gain is None:task.opening_wrist_gain = saved.get("opening_wrist_gain", 1.)
        if args.mode == "evaluate":
            task.receiver_face_reward = saved.get("receiver_face_reward", False)
        weights = saved["policy"].copy()
        # Actual left-to-right input order in observation(). A newly enabled velocity
        # block sits behind existing contact geometry; padding only on the left would
        # move the old weights onto unrelated sensors.
        groups=[
            (4*task.forecast_receiver,prior_forecast),
            (4*task.anticipatory_transport,prior_anticipatory),
            (2*use_palm_hull,prior_palm_hull),
            (4*use_curl,prior_curl),(4*task.observe_receiver_faces,prior_receiver_faces),
            (15*use_pinch_hold,prior_pinch_hold),(6*use_dorsal_preload,prior_dorsal_preload),
            (8*bool(regrasp),prior_regrasp),(6*use_index,prior_index),
            (4*task.observe_pivot_crossing,prior_pivot_observation),
            (task.env.thumb_support.width if use_lift else 0,prior_lift),
            (task.little_reach.width if use_reach else 0,prior_reach),
            (task.opening_trace.width if tracking else 0,prior_tracking),
            (2*task.native_departure,prior_departure),(6*task.observe_palm_twist,saved_twist)]
        extra_inputs=sum(width for width,old in groups if not old)
        previous_contact_width = ContactSlipSamples.feature_count if prior_slip else 0
        if prior_moment:
            previous_contact_width = ContactMomentSamples.feature_count
        slip_inputs = task.env.audit.dorsal_features.shape[1] - previous_contact_width if use_slip else 0
        if extra_inputs or slip_inputs:
            first = weights['body.0.weight']
            weights['body.0.weight'] = expanded_observation_weights(torch,first,groups,slip_inputs)
        if expanding:
            for name in ("logstd", "center", "actor.weight", "actor.bias"):
                expanded = net.state_dict()[name].clone()
                expanded[:saved_actions] = weights[name]
                weights[name] = expanded
        net.load_state_dict(weights)
        if args.mode == "train":
            if not branching:
                prior = json.loads((args.output/"protocol.json").read_text())
                if prior.get('native_free_reels') and prior['sustained_loop']['auxiliary_batches'] == SustainedLoopReward.protocol()['auxiliary_batches']:
                    prior['sustained_loop']['auxiliary_batches'] = cfg['sustained_loop']['auxiliary_batches']
                if prior.get('native_free_reels') and 'training_settings' not in prior['native_free_reels']:
                    # The first direct-reel update predated the near-origin cohort and the repeated-pass bonus.
                    prior['native_free_reels']['training_settings'] = json.loads(json.dumps(cfg['native_free_reels']['training_settings']))
                    prior['native_free_reels']['original_training_bootstrap'] = cfg['native_free_reels']['original_training_bootstrap']
                if task.native_dorsal_replan and not saved.get('native_dorsal_replan'):
                    prior['native_free_reels']['dorsal_replan'] = cfg['native_free_reels']['dorsal_replan']
                if prior_anticipatory and 'prepare_first_receiver' not in saved:
                    settings=cfg['native_free_reels']['anticipatory_transport']
                    prior['native_free_reels']['anticipatory_transport'].setdefault('ring_preparation_curriculum',settings['ring_preparation_curriculum'])
                if training_prefix_spec and not previous_prefixes:
                    prior['native_free_reels']['training_receipt_prefixes']=training_prefix_spec
                prior.setdefault('physics_substeps', 256)
                if prior['physics']['solver']=='SolverXPBD':
                    # Earlier rigs called XPBD without overriding these three Newton defaults.
                    prior['physics'].setdefault('xpbd_relaxation',dict(joint_linear_relaxation=.7,
                        joint_angular_relaxation=.4,rigid_contact_relaxation=.8))
                # Early training protocols also stored the parent's setting. The actual solver mode is in physics.
                prior.pop('checkpoint_contact_weighting', None)
                # Historical branch creation recorded the parent's span here. The training
                # distribution is checked by fractional_half_range and by the checkpoint itself.
                if 'physical_variation' in prior:
                    prior['physical_variation'].pop('checkpoint_half_range',None)
                # Starting gravity and ancestry describe the original run, even after the curriculum has advanced.
                for key in ('initial_training_gravity_m_s2','branch_from_sha256','parent_training_worlds'):
                    if key in prior:cfg.setdefault(key,prior[key])
                same_gain = prior.pop("opening_wrist_gain", 1.) == task.opening_wrist_gain
                same_reward = prior.pop("receiver_face_reward", False) == task.receiver_face_reward
                current = json.loads(json.dumps(cfg))
                # Older protocols recorded the batch size but not the native convex dispatch.
                # Compare these diagnostics when they were measured; retain them in the new protocol.
                for key in ('convex_gjk_mpr_dispatch', 'collision_worlds'):
                    if key not in prior['physics']:
                        current['physics'].pop(key, None)
                if not same_gain or not same_reward or prior != current:
                    raise ValueError("Resume with the same training and evaluation protocol")
            else:
                parent_protocol = json.loads((source.parent/"protocol.json").read_text())
                if args.resize_batch:
                    cfg['parent_training_worlds']=parent_protocol['worlds']
                elif parent_protocol['worlds']!=cfg['worlds']:
                    raise ValueError('Paired branches need equal world counts; use --resize-batch for a new batch size')
                for key in ("seed", "held_out_seed", "jitter_mm", "holdout_every"):
                    if parent_protocol[key] != cfg[key]:
                        raise ValueError(f"Paired training branches must agree on {key}")
            opt.load_state_dict(saved["optimizer"])
            if expanding or extra_inputs or slip_inputs:
                for param, state in opt.state.items():
                    for key in ("exp_avg","exp_avg_sq"):
                        if key in state and state[key].shape != param.shape:
                            if (extra_inputs or slip_inputs) and param is net.body[0].weight:
                                state[key] = expanded_observation_weights(torch,state[key],groups,slip_inputs)
                            else:
                                padded = torch.zeros_like(param)
                                padded[:saved_actions] = state[key]
                                state[key] = padded
            torch.set_rng_state(saved["torch_rng"])
            rng.bit_generator.state = json.loads(saved["numpy_rng"])
            history, level, length = saved["history"], saved["level"], saved["horizon"]
    if task.sustained_loop:
        length = max(length, SustainedLoopReward.training_frames)
    original_loops = SustainedLoopReward.training_laps if task.sustained_loop else 3
    if args.initial_gravity is not None and (not saved or branching):
        level=GRAVITY.index(args.initial_gravity)
    cfg["opening_wrist_gain"] = task.opening_wrist_gain
    cfg["receiver_face_reward"] = task.receiver_face_reward
    if args.screen_donor_dwell or args.screen_wrist_gains or args.screen_launch_phases or args.screen_gravities:
        if args.screen_donor_dwell and task.catch_guide is None:
            raise ValueError('Donor timing screening requires a checkpoint with a contact-phase guide')
        levels=args.screen_donor_dwell or args.screen_wrist_gains or args.screen_launch_phases or args.screen_gravities
        count=args.worlds//len(levels)
        offsets=rng.uniform(-1.,1.,(count,3))*[args.jitter_mm,args.jitter_mm,args.jitter_mm*.25]
        groups=np.repeat(levels,count)
        if args.screen_donor_dwell:
            task.donor_dwell=groups
            field,experiment='donor_dwell_frames','donor_timing'
        elif args.screen_wrist_gains:
            task.opening_wrist_gain=groups
            field,experiment='opening_wrist_gain','opening_wrist'
        elif args.screen_launch_phases:
            from dataclasses import asdict
            from coin_winch_launch_phase import LaunchPhase,PROFILES
            task.launch_phase=LaunchPhase(task,args.opening,groups)
            field,experiment='launch_phase','launch_phase'
        else:
            field,experiment='world_gravity_m_s2','world_gravity'
        if args.screen_launch_phases or args.screen_gravities:
            from coin_winch_gap_sensor import DorsalGapSensor
            task.screen_gap_sensor=DorsalGapSensor(task.env.model,args.worlds,digits=['RF'])
        if args.screen_gravities:task.env.set_native_world_gravities(groups)
        else:task.env.set_gravity_m_s2(args.gravity)
        offsets=np.tile(offsets,(len(levels),1))
        control=None
        if args.same_slot_controls:
            task.launch_phase=LaunchPhase(task,args.opening,np.zeros(args.worlds,int))
            _,control=episode(task,torch,net,segments,args.seed,args.jitter_mm,args.horizon,args.eval_loops,
                              train=False,paired_offsets=offsets)
            task.launch_phase=LaunchPhase(task,args.opening,groups)
        _,sample=episode(task,torch,net,segments,args.seed,args.jitter_mm,args.horizon,args.eval_loops,
                         train=False,paired_offsets=offsets)
        if control is not None:
            control[field]=[0]*args.worlds
            control['paired_candidate_profile']=groups.tolist()
            sample['paired_control_profile']=0
            sample['baseline_by_same_world_slot']=control
        sample[field]=groups.tolist()
        if args.screen_launch_phases:
            sample['release_source_frame']=task.launch_phase.release+1
            sample['profiles']=[asdict(x) if x else None for x in PROFILES]
            sample['opening_wrist_gain']=float(task.opening_wrist_gain)
        write(args.output/f'{experiment}_screen.json',dict(sample,checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              checkpoint_physics_substeps=saved_substeps,physics_substeps=substeps,intervention=experiment))
        return
    if args.mode in ("evaluate", "baseline"):
        if args.mode == "baseline" and source:
            raise ValueError("An untrained comparison uses a fresh output directory and no weights")
        if args.mode == "evaluate" and not source:
            raise ValueError("Frozen evaluation requires a checkpoint")
        task.env.set_gravity_m_s2(args.gravity)
        local_offsets=None
        if args.pinch_positions:
            if (args.mode != 'evaluate' or args.evaluate_receiver or args.evaluate_return_after is not None
                    or args.local_receipt_radii_mm):
                raise ValueError('Prescribed pinch positions require an original-start frozen evaluation')
            positions=json.loads(args.pinch_positions.read_text())
            if positions['frame']!='WR2_Link' or positions['source_sha256']!=cfg['model_sha256']:
                raise ValueError('Prescribed pinches must use the current hand model and palm coordinates')
            local_offsets=np.array([point['offset_mm'] for point in positions['points']],dtype=float)
            if local_offsets.shape!=(args.worlds,3) or not np.isfinite(local_offsets).all():
                raise ValueError('Each world needs three finite initial coin offsets in millimetres')
            cfg['prescribed_pinch_positions']=dict(file=str(args.pinch_positions.resolve()),
                sha256=hashlib.sha256(args.pinch_positions.read_bytes()).hexdigest(),offsets_mm=local_offsets.tolist())
        if args.local_receipt_radii_mm:
            local_origin=args.local_origin_mm if args.local_origin_mm is not None else task.receipt_exploration_origin_mm
            if args.mode!='evaluate' or args.evaluate_receiver or local_origin is None:
                raise ValueError('Local sensitivity requires a frozen original-start policy and its measured origin')
            radii=np.array(args.local_receipt_radii_mm,float)
            if args.worlds%len(radii) or not np.isfinite(radii).all() or min(radii)<0.:
                raise ValueError('Use finite nonnegative radii and an equal number of worlds per radius')
            directions=np.random.default_rng(args.seed).normal(size=(args.worlds//len(radii),3))
            directions/=np.linalg.norm(directions,axis=1)[:,None]
            local_offsets=np.asarray(local_origin)+(
                radii[:,None,None]*directions[None,:,:]*np.array([1.,1.,.25])).reshape(args.worlds,3)
            cfg['local_original_starts']=dict(origin_mm=local_origin,
                radii_mm=radii.tolist(),directions=directions.tolist(),z_to_xy_scale=.25,
                note='Matched directions at each radius; deterministic policy controls all frames')
        if args.evaluate_middle_ring:
            write(args.output/'protocol.json',dict(cfg,mode='evaluate',checkpoint=str(source),
                  weights_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),evaluation_start='moving_MF_RF',full_loop_trials=0))
            _,trial=episode(task,torch,net,segments,args.seed,0.,args.horizon,args.eval_loops,train=False,
                           receiver_seat=middle_ring_seat,record=args.output/'recorded')
            write(args.output/'conditional_receiver.json',trial)
            return
        if args.evaluate_return_after is not None:
            rehearsal=return_practice.takeover_after(args.evaluate_return_after)
            mode='hold_last_measured_winches' if args.hold_return_winches else 'deterministic_mean'
            frozen=dict(cfg,mode='evaluate',weights_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                checkpoint=str(source),evaluation_start='moving_thumb_pickup',takeover_after=args.evaluate_return_after,
                evaluation_horizon=args.horizon,evaluation_gravity_m_s2=args.gravity,full_loop_trials=0,control_source=mode)
            write(args.output/'protocol.json',frozen)
            _,sample=episode(task,torch,net,segments,args.seed,0.,args.horizon,1,train=False,return_practice=rehearsal,
                pickup_output=None if args.hold_return_winches else args.output/'recorded',hold_after_prelude=args.hold_return_winches)
            if args.hold_return_winches:
                sample['held_command_frames']=sample['policy_frames']
                sample['policy_frames']=[0]*args.worlds
                sample['regrasp']['valid_held_frames']=sample['regrasp'].pop('valid_policy_frames')
                assert not any(sample['peak_cable_stroke_first_policy_frame_mm'])
            write(args.output/'conditional_return.json',dict(sample,weights_sha256=frozen['weights_sha256'],
                policy_action=mode,nominal_control_world=0 if rehearsal.manifest.get('pickup_jitter_mm') else None))
            return
        evaluation_protocol = dict(cfg, mode=args.mode, checkpoint=str(source) if source else None,
                weights_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source else None,
                evaluation_gravity_m_s2=args.gravity, evaluation_horizon=args.horizon,
                requested_uninterrupted_loops=None if args.evaluate_receiver else args.eval_loops,
                evaluation_start="reference_frame" if args.receiver_motion else "initialized_MF_RF" if args.evaluate_receiver else
                "prescribed_FF_MF" if args.pinch_positions else "original_FF_MF")
        write(args.output/"protocol.json", evaluation_protocol)
        if args.evaluate_receiver:
            from coin_winch_receiver_hold import ReceiverPractice
            task.reference_only_receiver=args.reference_only_receiver
            if args.screen_receiver_angles:
                if not hasattr(task,'seated_grip'):
                    raise ValueError('Angle comparison needs the existing seated-grip winch reference')
                # Each angle sees the identical pre-measured twist, source frame and perturbation.
                practice.angle_groups=len(args.screen_receiver_angles)
                task.seated_grip.set_activation_angle(np.repeat(args.screen_receiver_angles,args.worlds//practice.angle_groups))
            _,component=episode(task,torch,net,segments,args.seed,.1,args.horizon,1,train=False,
                                practice=practice if practice is not None else ReceiverPractice(task,args.opening),
                                component_video=(args.output/'component',args.record_receiver_case)
                                                if args.record_receiver_case is not None else None)
            component['weights_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
            if args.screen_receiver_angles:
                component['receiver_activation_deg']=np.repeat(args.screen_receiver_angles,args.worlds//practice.angle_groups).tolist()
                write(args.output/'receiver_angle_screen.json',component)
            elif args.reference_only_receiver:
                component['control']='same phase and receiving winch references with zero policy residual, unit tempo, neutral preload'
                write(args.output/'reference_only_receiver.json',component)
            else:
                write(args.output/'receiver_evaluation.json',component)
        else:
            mode = args.frozen_actions or ('paired' if task.native_free_reels and local_offsets is None else 'mean')
            action_seed = args.seed+1347263
            modes = ('mean','sample') if mode == 'paired' else (mode,)
            first = None
            for index, action_mode in enumerate(modes):
                folder = args.output/'sampled_policy' if index else args.output
                folder.mkdir(exist_ok=True)
                policy_seed = action_seed if action_mode == 'sample' else None
                write(folder/'protocol.json',dict(evaluation_protocol,frozen_actions=action_mode,
                                                  frozen_policy_seed=policy_seed))
                _, trial = episode(task,torch,net,segments,args.seed,args.jitter_mm,args.horizon,args.eval_loops,
                                   train=False,record=folder,paired_offsets=local_offsets,frozen_policy_seed=policy_seed)
                if first is not None and (first['offsets_mm'] != trial['offsets_mm']
                                          or first['episode_material'] != trial['episode_material']):
                    raise ValueError('Paired frozen policies must see identical initial conditions')
                first = trial
        return
    if args.replay_training_update:
        if not branching:
            raise ValueError('Replay an exploratory batch into a fresh output directory from its previous checkpoint')
        recorded=torch.load(args.replay_training_update,map_location='cpu',weights_only=True)
        observed=recorded['history'][-1]
        task.prepare_first_receiver=recorded.get('prepare_first_receiver',False)
        if task.native_free_reels:
            original = observed['native_free_reels']
            task.native_dorsal_replan = 'geometry_triggered_choices' in original
            task.learn_receipt_tempo = 'learned_receipt_tempo' in original
            task.native_free_radius_mm = original.get('near_origin',{}).get('radius_mm')
            task.native_takeover_hold = original.get('early_takeover',{}).get('qualified_frames',5)
            if 'repeated_outward_pass' not in observed['sustained_loop_reward']['columns']:
                task.reflip_bonus = 0.
        if args.worlds != observed['worlds']:
            raise ValueError('Exploration replay requires the exact world count of the sampled update')
        if (observed['batch']!=len(history)+1 or recorded['tape']!=digest or recorded['model']!=cfg['model_sha256']
                or recorded['history'][:-1]!=history):
            raise ValueError('The target update must be the direct successor on the same hand and tape')
        task.env.set_gravity_m_s2(GRAVITY[level])
        seed=int(rng.integers(2**30))
        if seed!=observed['seed']:raise ValueError('Sampler state differs from the recorded update')
        _,sample=episode(task,torch,net,segments,seed,args.jitter_mm,length,3,train=True,record=args.output)
        checks={k:sample[k]==observed[k] for k in ('frames','offsets_mm','events_by_world','supported_frames','escaped')}
        for k in ('loaded_roll_travel_approach_reward', 'loaded_indexward_slip_and_opening_gap_cost',
                  'substep_pivot_credit_removed'):
            if k in observed:
                checks[k] = bool(np.allclose(sample[k], observed[k], rtol=0., atol=1.e-5))
        write(args.output/'replay.json',dict(kind='sampled_training_trajectory',checks=checks,
              mean_return_difference=sample['return_mean']-observed['return_mean'],
              update=observed['batch'],policy_used=str(source),verified_against=str(args.replay_training_update),
              parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              gravity_m_s2=GRAVITY[level],physics_substeps=substeps,original_starts_only=True))
        return
    write(args.output/"protocol.json", cfg)
    for i in range(len(history)+1, args.updates+1):
        if task.anticipatory_transport and history:
            from coin_winch_receipt_transport import AnticipatoryTransport
            task.prepare_first_receiver |= AnticipatoryTransport.missed_unassisted_starts(history[-1])
        if task.native_free_reels:
            from coin_winch_free_reels import near_start_radius, takeover_hold
            task.native_free_radius_mm = near_start_radius(history)
            task.native_takeover_hold = takeover_hold(history)
        task.env.set_gravity_m_s2(GRAVITY[level])
        sampled_at = perf_counter()
        # The native direct-reel branch already mixes original-start policy and first-catch roll-in in every batch.
        auxiliary_update = not task.native_free_reels and (not task.sustained_loop or i % 2 == 1)
        use_middle_seat = middle_ring_seat is not None and auxiliary_update and (
            task.sustained_loop or (i-receiver_bank['first_update'])%2==0)
        if use_middle_seat:
            seat_seed=args.seed+17*i
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seat_seed)
                seat_batch,seat_metrics=episode(task,torch,net,segments,seat_seed,0.,48,3,train=True,
                      receiver_seat=middle_ring_seat,record=args.output/'sampled_middle_ring'/f'update_{i:04d}')
            write(args.output/f'middle_ring_practice_{i:04d}.json',seat_metrics)
        if auxiliary_update and return_practice is not None:
            return_seed=args.seed+31*i
            rehearsal=return_practice
            if takeover:
                ticks=takeover['frames']
                rehearsal=return_practice.takeover_after(ticks[(i-takeover['first_update'])%len(ticks)])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(return_seed)
                return_batch,return_metrics=episode(task,torch,net,segments,return_seed,0.,
                    rehearsal.manifest['horizon'],1,train=True,return_practice=rehearsal,
                    pickup_output=args.output/'sampled_returns'/f'update_{i:04d}')
            write(args.output/f'return_practice_{i:04d}.json',return_metrics)
        original_at=perf_counter()
        record=(args.output/'sampled_originals'/f'update_{i:04d}') if native_ref else None
        learner, result = episode(task,torch,net,segments,int(rng.integers(2**30)),args.jitter_mm,length,original_loops,
                                 train=True,record=record)
        original_seconds = perf_counter() - original_at
        original_decisions = sum(len(trajectory) for trajectory in learner.records.values())
        result['original_rollout_seconds'] = original_seconds
        result['original_decisions_per_wall_second'] = int(sum(result['frames']))/original_seconds
        result['original_policy_decisions_per_wall_second'] = original_decisions/original_seconds
        result['original_policy_decisions'] = original_decisions
        result['original_simulated_control_frames'] = int(sum(result['frames']))
        if use_middle_seat:
            learner.records.update({3*args.worlds+w:trajectory for w,trajectory in seat_batch.records.items()})
            result['middle_ring_seat_practice']=seat_metrics
            result['decisions_from_original_grip']=original_decisions
        elif task.native_departure and auxiliary_update:
            from coin_winch_native_reference import departure_radius
            task.departure_radius_mm=departure_radius(history)
            local,metrics=episode(task,torch,net,segments,args.seed+17*i,0.,length,3,train=True,
                record=args.output/'sampled_departures'/f'update_{i:04d}',native_departure_practice=True)
            learner.records.update({args.worlds+w:trajectory for w,trajectory in local.records.items()})
            result['native_departure_rehearsal']={k:metrics[k] for k in ('frames','initial','first','second',
                'solver_resets_per_world','demonstration_handover','live_outward_streak_after_handover','dorsal_ring_departure',
                'wrist_depth_adjusted_frames','max_applied_coin_force','max_direct_servo_force','audited_events','certified_loops',
                'offsets_mm','perturbed_worlds','perturbation_radius_mm','perturbed_first','second_policy_frames_by_world',
                'nominal_receipt_worlds','episode_material')}
            if task.ring_pivot_reward:
                result['native_departure_rehearsal']['ring_pivot_gain_and_depth_cost']=metrics['ring_pivot_gain_and_depth_cost']
            if use_reach:
                result['native_departure_rehearsal']['active_little_reach']=metrics['active_little_reach']
            result['decisions_from_original_grip']=sum(len(v) for w,v in learner.records.items() if w<args.worlds)
        if practice is not None and auxiliary_update:
            local,metrics=episode(task,torch,net,segments,args.seed+17*i,.1,args.practice_horizon,1,train=True,practice=practice)
            learner.records.update({args.worlds+w:trajectory for w,trajectory in local.records.items()})
            result["auxiliary_receiver_practice"]=metrics
            result["decisions_from_original_grip"]=sum(len(v) for w,v in learner.records.items() if w<args.worlds)
        if return_practice is not None and auxiliary_update:
            result['return_seat_practice']=return_metrics
            learner.records.update({2*args.worlds+w:trajectory for w,trajectory in return_batch.records.items()})
        result.update(batch=i, decisions=learner.update(opt,rng), receiver_face_reward=task.receiver_face_reward)
        result['rollout_and_ppo_seconds'] = perf_counter()-sampled_at
        result['decisions_per_wall_second'] = result['decisions']/result['rollout_and_ppo_seconds']
        if i == 1 or i % args.dev_every == 0:
            _, dev = episode(task,torch,net,segments,args.dev_seed,args.jitter_mm,length,original_loops,train=False,
                             record=args.output/f"development_{i:04d}")
            verified = [len(events) for events in dev["audited_events"]]
            required = max(2, (args.worlds+3)//4)
            if sum(k>=2 for k in verified) >= required:
                length = max(length, 160)
            if sum(k>=3 for k in verified) >= required:
                length = max(length, 480)
                level = min(len(GRAVITY)-1, level+1)
            if max(dev["certified_loops"]) >= 1:
                length = max(length, 1500)
            result["development"] = dict(initial=sum(k>=1 for k in verified), first=sum(k>=2 for k in verified),
                                         second=sum(k>=3 for k in verified), certified_loops=dev["certified_loops"])
        history.append(result)
        save_checkpoint(torch,dict(tape=digest,model=cfg["model_sha256"],policy=net.state_dict(),
                        optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=json.dumps(rng.bit_generator.state),
                        history=history,level=level,horizon=length,opening_wrist_gain=task.opening_wrist_gain,sustained_loop=task.sustained_loop,native_free_reels=task.native_free_reels,
                        native_dorsal_replan=task.native_dorsal_replan,native_receipt_prefixes=training_prefix_spec,
                        learn_receipt_tempo=task.learn_receipt_tempo,receipt_transport=use_transport,palm_hull_feedback=use_palm_hull,
                        wide_first_clock=task.wide_first_clock,
                        anticipatory_transport=task.anticipatory_transport,prepare_first_receiver=task.prepare_first_receiver,
                        forecast_receiver=task.forecast_receiver,middle_brake=task.middle_brake,little_tension_control=task.little_tension_control,
                        ring_landing_potential=task.ring_landing_potential,
                        receiver_face_reward=task.receiver_face_reward,catch_feedback=capture,
                        passive_hinge_scale=hinge_scale,reflected_rotors=rotors,rotor_drag=rotor_drag,grip_reference=grips,
                        common_joint_relaxation=relaxation,matched_contact_hulls=hull_spec,
                        supported_roll_reward=task.supported_roll_reward,observe_palm_twist=task.observe_palm_twist,
                        loaded_surface_progress=surface_reward,penalize_loaded_slip=task.penalize_loaded_slip,
                        handoff_continuity=task.handoff_continuity,observe_pivot_crossing=task.observe_pivot_crossing,
                        released_middle_roll=task.released_middle_roll,substep_middle_roll=task.substep_middle_roll,
                        observe_pivot_duty=task.observe_pivot_duty,sense_contact_slip=use_slip,sense_contact_moment=use_moment,
                        anchor_skips_contact_features=correct_anchor,dorsal_pair_preload=use_dorsal_preload,
                        substep_pivot_credit=pivot_credit,
                        receipt_exploration_origin_mm=task.receipt_exploration_origin_mm,
                        receipt_demonstration=demo,native_first_reference=native_ref,native_departure=task.native_departure,
                        opening_tracking=tracking,opening_trace_sha256=trace_hash if tracking else None,
                        ring_pivot_reward=task.ring_pivot_reward,
                        little_reach=use_reach,return_seat=seat_manifest,relative_thumb_release=use_release,
                        omitted_return_rehearsal=omitted_return,pinch_reel_hold=use_pinch_hold,
                        ring_approach_mm=task.ring_approach_mm,observe_receiver_faces=task.observe_receiver_faces,
                        learn_pivot_curl=use_curl,pivot_curl_sha256=curl_sha if use_curl else None,
                        winch_action_layout=layout,substep_index_approach=use_index_trace,index_approach=use_index,middle_ring_seat_bank=receiver_bank,physical_span=task.physical_span,index_range_mm=index_range,continuous_regrasp=regrasp,
                        balanced_departure_material=task.balanced_departure_material,
                        thumb_support_feedback=use_lift,supported_palmar_carry=use_carry,carry_event_travel_mm=event_mm,
                        return_takeover=takeover,palmar_fine_reels=fine_reels,palmar_reel_response=reel_response,
                        dorsal_side_reward=task.dorsal_side_reward,
                        dorsal_credit_only=task.dorsal_credit_only,
                        released_ring_credit=task.released_ring_credit,
                        early_reel_range_mm=task.early_reel_range_mm,handoff_wrist_range_mm=task.handoff_wrist_range_mm,
                        sample_from_reset=task.sample_from_reset,
                        physics_substeps=substeps,xpbd_contact_weighting=weighting),
                        args.output/f"policy_{i:04d}.pt")
        write(args.output/"training.json", history)
        print(f"batch {i} frames {result['decisions']} initial {result['initial']}/{args.worlds}"
              f" handoffs {result['first']}/{result['second']} loops {result['max_loops']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate", "baseline"))
    parser.add_argument("--torch-site", type=Path, help="Optional site-packages directory providing PyTorch")
    parser.add_argument("--checkpoint-reference-roots", type=Path, nargs=2, metavar=("OLD_ROOT", "NEW_ROOT"),
                        help="Locate archived native first-catch files under NEW_ROOT, retaining their hash checks")
    parser.add_argument('--native-free-reels',action='store_true',help='Explore 38 independent winch rates after the first native XPBD catch')
    parser.add_argument('--learn-receipt-tempo',action='store_true',help='Learn to pause supporting winches with independent LF motion under ring load')
    parser.add_argument('--learn-receipt-transport',action='store_true',help='Learn transverse MF, RF and LF tendon motions during the second dorsal handoff')
    parser.add_argument('--palm-hull-feedback',action='store_true',help='Observe live palm hull clearance and penalize imminent disk contact on the dorsal pass')
    parser.add_argument('--anticipatory-transport',action='store_true',help='Learn three-dimensional receiver motion through the forming grip and second dorsal transfer')
    parser.add_argument('--forecast-receiver',action='store_true',help='Observe a phase-dependent estimate of the next grip while learning all winch actions')
    parser.add_argument('--ring-landing-potential',action='store_true',help='Shape the first RF approach around the measured signed landing band during MF support')
    parser.add_argument('--learn-middle-brake',action='store_true',help='Let PPO retain or release the middle-finger winches under measured load in the first handoff')
    parser.add_argument('--little-tension-control',action='store_true',help='Use the two distal little-finger policy outputs as Bowden tension requests during the second dorsal beat')
    parser.add_argument('--disable-middle-brake',action='store_true',help='Evaluate the same frozen actor with only its MF retention output bypassed')
    parser.add_argument('--training-receipt-prefix',type=Path,action='append',help='Native XPBD winch history through the first catch for one exact guided training start')
    parser.add_argument('--intact-training-receipt',type=Path,action='append',help='Replay a native training prefix through its verified catch; repeat for multiple catches')
    parser.add_argument('--intact-receipt-through',type=int,action='append',help='End each intact prefix within its verified dorsal window, in receipt order')
    parser.add_argument('--sustained-loop', action='store_true', help='Learn repeated verified catches, returns and uninterrupted laps')
    parser.add_argument('--replay-training-update', type=Path,
                        help='Resample a saved exploratory original-grip batch from its parent and check recorded events')
    parser.add_argument('--relative-thumb-release',action='store_true',
                        help='Learn release from the actual pickup strokes with distal thumb and little MCP preload')
    parser.add_argument('--thumb-support-feedback',action='store_true',
                        help='Measure thumb lift against gravity and its overlap with little-finger clearance')
    parser.add_argument('--return-seat',type=Path,
                        help='Also collect PPO actions after re-acquiring a measured XPBD ring/little grip')
    parser.add_argument('--return-release-prefix',type=Path,
                        help='Replay and verify a measured XPBD pickup and release before conditional PPO practice')
    parser.add_argument('--return-takeover-frames',type=int,nargs='+',
                        help='Cycle through measured prefix lengths; PPO controls every subsequent physics frame')
    parser.add_argument('--return-pickup-jitter-mm',type=float,
                        help='Perturb conditional pickup positions up to this radius and tilt by up to 0.35 degrees, preserving one nominal control')
    parser.add_argument('--return-practice-horizon',type=int,help='Maximum policy frames after the measured return prelude')
    parser.add_argument('--middle-ring-seat-bank',type=Path,help='Native seven-frame MF/RF holds for alternating second-beat PPO practice')
    parser.add_argument('--evaluate-middle-ring',action='store_true',help='Evaluate the frozen policy after a fresh native seven-frame MF/RF hold')
    parser.add_argument('--evaluate-return-after',type=int,help='Frozen conditional return from a verified pickup prefix of this many frames')
    parser.add_argument('--hold-return-winches',action='store_true',help='Compare against holding every physical spool at its measured takeover value')
    parser.add_argument('--index-winch-range-mm',type=float,
                        help='Add six independent index cable increments during thumb release and delivery')
    parser.add_argument('--continuous-regrasp',action='store_true',
                        help='Keep incremental reels after index reception and observe the middle finger and both coin-face loads')
    parser.add_argument('--palmar-fine-reels',action='store_true',
                        help='Use submillimetric policy winch increments after real thumb pickup')
    parser.add_argument('--palmar-reel-response',type=float,help='Fraction of desired winch velocity reached in one control interval')
    parser.add_argument('--substep-index-approach',action='store_true',
                        help='Reward new index-to-coin closure measured on individual thumb-loaded solver ticks')
    parser.add_argument('--index-approach',action='store_true',
                        help='Observe index phalanx clearances and credit new closure with uninterrupted thumb load')
    parser.add_argument('--physical-span',type=float,
                        help='Per-episode fractional half-range for independent coin friction and bearing damping. Frozen evaluations default to nominal physics.')
    parser.add_argument('--supported-palmar-carry',action='store_true',
                        help='Anchor phase-five reels at the observed release and reward thumb-supported indexward travel')
    parser.add_argument('--carry-event-travel-mm',type=float,
                        help='Pay the carry event bonus as supported forward motion accumulates after little release')
    parser.add_argument("--physics-substeps", type=int, choices=(64,128,256),
                        help="Physical steps per 30 Hz decision. Frozen cross-step evaluations record both settings.")
    parser.add_argument('--contact-weighting',action=argparse.BooleanOptionalAction,default=None,
                        help='Divide XPBD corrections by contact count. Frozen comparisons record trained and tested modes.')
    parser.add_argument('--early-reel-range-mm',type=float,choices=(1.6,4.,8.),
                        help='Minimum PPO differential stroke range for WR1/WR2 and FF4/MF4 during initial pinch and first transfer')
    continuity_options = parser.add_mutually_exclusive_group()
    continuity_options.add_argument('--handoff-continuity',action='store_true',
                        help='Shape continuous dorsal transfer and observe pivot-relative coordinates')
    continuity_options.add_argument('--handoff-reward-only',action='store_true',
                        help='Reward the same supported dorsal transfer while preserving the policy observation layout')
    parser.add_argument('--released-middle-roll',action='store_true',
                        help='Reward new middle-supported rotation after index release with room left to the ring fingertip')
    parser.add_argument('--handoff-wrist-range-mm',type=float,
                        help='Differential wrist reel authority reached over the first five first-beat reference frames')
    parser.add_argument('--sample-from-reset',action='store_true',
                        help='Sample PPO actions from the first physical frame in all original and departure-training worlds')
    parser.add_argument('--substep-middle-roll',action='store_true',
                        help='Attribute each new rotation maximum only to contact on that same physics substep')
    parser.add_argument('--dorsal-credit-only',action=argparse.BooleanOptionalAction,default=None,
                        help='Credit first-beat loaded roll and travel only during consecutive dorsal samples')
    parser.add_argument('--wide-first-clock',action='store_true',
                        help='Allow the native policy to advance 0.3 to 1.7 reference frames per step while approaching its first catch')
    parser.add_argument('--released-ring-credit',action='store_true',
                        help='Credit second-beat roll and travel on dorsal RF-supported substeps after MF releases')
    parser.add_argument('--sense-contact-moment',action=argparse.BooleanOptionalAction,default=None,
                        help='Include the signed contact moment and pressure lever for each dorsal digit')
    parser.add_argument('--sense-contact-slip',action=argparse.BooleanOptionalAction,default=None,
                        help='Observe the loaded contact point sliding speeds, normal loads and support times')
    parser.add_argument('--observe-pivot-duty',action=argparse.BooleanOptionalAction,default=None,
                        help='During a dorsal handoff, sense the fraction of physics substeps without pivot support')
    parser.add_argument('--substep-pivot-credit',action=argparse.BooleanOptionalAction,default=None,
                        help='Limit dorsal transfer shaping to turn and travel during measured donor support')
    parser.add_argument('--pinch-positions',type=Path,
                        help='Evaluate a frozen policy at prescribed initial palm-frame coin positions from a JSON file')
    parser.add_argument('--local-origin-mm',type=float,nargs=3,
                        help='Origin for a frozen local sensitivity experiment')
    parser.add_argument('--local-receipt-radii-mm',type=float,nargs='+',
                        help='Frozen original-grip sensitivity on ellipsoids around the recorded training offset')
    parser.add_argument('--receipt-origin-mm',type=float,nargs=3,metavar=('X','Y','Z'),
                        help='For one third of training worlds, run the PPO mean from this coin offset until live receipt or approach')
    parser.add_argument('--native-departure',action=argparse.BooleanOptionalAction,default=None,
                        help='Learn the second transfer from actual XPBD catches with a continuous native spool reference')
    parser.add_argument('--native-first-reference',type=Path,
                        help='Certified native first-beat spool reference with closed-loop PPO residuals')
    parser.add_argument('--opening-tracking',action=argparse.BooleanOptionalAction,default=None,
                        help='Sense early palm-relative coin and opposing-force errors with respect to the native opening')
    parser.add_argument('--ring-pivot-reward',action=argparse.BooleanOptionalAction,default=None,
                        help='Credit second-beat littleward roll during measured dorsal RF support after MF releases')
    parser.add_argument('--little-reach',action=argparse.BooleanOptionalAction,default=None,
                        help='Let PPO sense each little phalanx and credit finger-driven approach in shallow supported catches')
    parser.add_argument('--receipt-demonstration',type=Path,
                        help='Drive the training-only receipt cohort with a native spool recording through frame 29 or 32')
    parser.add_argument('--dorsal-side-reward',action=argparse.BooleanOptionalAction,default=None,
                        help='Penalize new palmar-side sinking and wrong-way roll during the first dorsal handoff')
    parser.add_argument('--penalize-loaded-slip', action=argparse.BooleanOptionalAction,default=None,
                        help='Charge new indexward slip and increasing receiver clearance while the pivot is carrying the coin')
    parser.add_argument("--opening", type=Path, default=RUNS/"two_beat_ppo_41967513/nominal_0002")
    parser.add_argument("--loop", type=Path, default=RUNS/"whole_new_returns_ppo_72506194/nominal_record_0048")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument('--record-world',type=int,help='Save a specific original-start world during frozen evaluation or exact exploration replay')
    parser.add_argument('--capture-native-receipt-frames',type=int,nargs='+',
                        help='Export the integrated native state at selected frames of a recorded frozen trajectory')
    parser.add_argument("--catch-screen", type=Path, help="Use a physically screened native winch correction and its witnessed training origin")
    parser.add_argument("--branch-from", type=Path, help="Initialize a paired training branch with optimizer and RNG state")
    parser.add_argument('--resize-batch',action='store_true',
                        help='Continue from a parent checkpoint with a different number of independent physics worlds')
    parser.add_argument("--supported-roll-reward",action=argparse.BooleanOptionalAction,default=None,help="Credit forward shaping only with measured pivot support and penalize finger speed reversals")
    parser.add_argument('--loaded-surface-progress',action=argparse.BooleanOptionalAction,default=None,
                        help='Reward new signed roll, lateral travel and receiver surface approach during pivot contact')
    parser.add_argument("--palm-relative-velocity", action=argparse.BooleanOptionalAction, default=None,
                        help="Observe linear and angular coin velocity relative to the moving wrist")
    parser.add_argument("--donor-dwell", type=int, help="Control frames to delay phase-guided winches after initial grip")
    parser.add_argument("--launch-phase",type=int,help="Coordinated donor/receiver winch reference after initial grip")
    parser.add_argument("--screen-launch-phases",type=int,nargs='+',help="Compare release timing on equal original starts, measuring live ring gaps")
    parser.add_argument('--screen-gravities',type=float,nargs='+',help='Use the same frozen policy and equal original offsets at each constant gravity')
    parser.add_argument('--same-slot-controls',action='store_true',
                        help='Repeat each launch from the original offset in the same GPU world with the baseline control')
    parser.add_argument("--screen-donor-dwell", type=int, nargs='+',
                        help="Screen delays with one frozen actor and identical free-coin perturbations")
    parser.add_argument("--screen-wrist-gains", type=float,nargs='+',
                        help="Screen wrist winch gains with one frozen actor and identical free-coin perturbations")
    parser.add_argument("--receiver-angle", type=float, help="Cone half-angle for blending into receiving winches")
    parser.add_argument("--screen-receiver-angles", type=float, nargs='+',
                        help="Compare receiving cones at identical moving component starts")
    parser.add_argument("--record-receiver-case",type=int,help="Record one measured local component in a separate video directory")
    parser.add_argument("--reference-only-receiver",action="store_true",
                        help="Compare the same component physics and reference winches with zero PPO corrections")
    parser.add_argument("--receiver-face-reward", action="store_true",
                        help="Shape first-handoff credit using the two signed coin-face loads")
    parser.add_argument("--balanced-departure-material",action="store_true",
                        help="Keep one quarter of second-beat teaching worlds at nominal material through real receipt and exploration")
    parser.add_argument("--dorsal-pair-preload", action="store_true",
                        help="Independently adjust antagonist preload of the donor and pivot during both dorsal handoffs")
    parser.add_argument("--learn-preload", action="store_true",
                        help="Allow PPO to command MF and RF antagonist common-mode travel independently during receiving")
    parser.add_argument("--evaluate-receiver",action="store_true",help="Frozen local MF/RF component check, saved separately from full-task evaluation")
    parser.add_argument("--receiver-motion",type=Path,help="Verified teacher generalized velocities and tendon history for auxiliary moving starts")
    parser.add_argument("--receiver-source-frames",type=int,nargs="+",help="One-based reference frames to practice")
    parser.add_argument("--balanced-receiver-frames", action="store_true",
                        help="Practice every selected incoming source frame equally in each training batch")
    parser.add_argument("--pair-stationary",action="store_true",help="Validate paired moving and stationary starts at identical offsets")
    parser.add_argument("--practice-horizon",type=int,default=14,help="Maximum decisions for the separate training-only component")
    parser.add_argument("--receiver-practice",action="store_true",
                        help="Mix extra seated MF/RF training states into PPO while evaluating all transfers from FF/MF")
    parser.add_argument("--opening-wrist-gain", type=float,
                        help="Scale only the four wrist reference spools through the first handoff; PPO retains differential control")
    parser.add_argument("--wrist-gravity-gain",type=float,help="Compensate the missing arm weight through the four wrist cables")
    parser.add_argument("--wrist-tracking",type=int,help="Add the selected bounded wrist winch feedback during dorsal transfer")
    parser.add_argument("--seated-grip",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--launch-profile",type=int,help="Measured starting wrist and FF/MF differential jaw profile")
    parser.add_argument("--rotor-drag",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--reflected-rotors",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--hinge-scale",type=float,help="Scale the source MJCF's passive viscous hinge loads on native XPBD")
    parser.add_argument('--ring-approach-mm',type=float,
                        help='Extra early differential authority of the three receiving ring finger tendon pairs (mm)')
    parser.add_argument('--learn-pivot-curl',action='store_true',
                        help='Learn the amplitude and speed of a measured middle distal tendon excursion after the live pinch')
    parser.add_argument('--pinch-reel-hold', action='store_true',
                        help='Learn when to release the actual index/middle reel positions captured under opposed load')
    parser.add_argument('--contact-hull-indices', type=Path,
                        help='Use archived MuJoCo Warp support vertices for native convex finger collisions')
    parser.add_argument('--common-joint-relaxation', type=float,
                        help='Use the same XPBD relaxation on the linear and angular components of joint impulses. '
                             'Omit to inherit the checkpoint settings. Contact relaxation stays at 0.8.')
    parser.add_argument("--evaluate-bearing-scale", type=float,
                        help="Test frozen weights at a specified nominal rotor damping scale and record the intervention")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dev-seed", type=int, default=51938642)
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--dev-every", type=int, default=4)
    parser.add_argument("--jitter-mm", type=float, default=.4)
    parser.add_argument("--initial-gravity",type=float,choices=GRAVITY,help="Starting gravity for a fresh training branch; resumed rollouts retain their saved level")
    parser.add_argument("--gravity", type=float, default=9.81, help="Fixed evaluation gravity in m/s²")
    parser.add_argument("--horizon", type=int, default=1500, help="Frozen evaluation duration in control frames")
    parser.add_argument("--eval-loops",type=int,default=3,help="Stop a frozen evaluation after this many consecutive returns")
    parser.add_argument('--frozen-actions',choices=('mean','sample','paired'),
                        help='Compare frozen mean and sampled PPO actions on the same original coin poses')
    args = parser.parse_args()
    if args.frozen_actions and (args.mode != 'evaluate' or args.evaluate_middle_ring or
            args.evaluate_return_after is not None or args.evaluate_receiver or not args.weights or args.screen_gravities or
            args.screen_launch_phases or args.screen_donor_dwell or args.screen_wrist_gains):
        parser.error('--frozen-actions uses a saved policy and original-start evaluation')
    if args.evaluate_middle_ring and (args.mode!='evaluate' or not args.weights or args.evaluate_receiver or args.evaluate_return_after is not None):
        parser.error('Use one frozen conditional evaluation mode with a checkpoint')
    if args.hold_return_winches and args.evaluate_return_after is None:
        parser.error('A held-spool comparison requires --evaluate-return-after')
    if args.evaluate_return_after is not None and (args.mode!='evaluate' or not args.weights or args.evaluate_receiver
        or args.record_world is not None or args.screen_gravities or args.screen_launch_phases or args.screen_donor_dwell
        or args.screen_wrist_gains or args.local_receipt_radii_mm or args.evaluate_return_after<1):
        parser.error('Choose a frozen checkpoint and a valid conditional return prefix')
    if args.record_world is not None and ((args.mode!='evaluate' and not args.replay_training_update) or args.evaluate_receiver or not 0<=args.record_world<args.worlds
            or args.screen_gravities or args.screen_launch_phases or args.screen_donor_dwell or args.screen_wrist_gains):
        parser.error('Choose a valid original-start world in a frozen evaluation or a training-update replay')
    if min(args.worlds, args.dev_every, args.horizon, args.updates,args.eval_loops) < 1 or args.jitter_mm < 0 or args.gravity < 0:
        parser.error("Invalid rollout parameters")
    if args.initial_gravity is not None and args.mode!="train":parser.error("Starting gravity applies to training only")
    if bool(args.receiver_motion)!=bool(args.receiver_source_frames) or args.practice_horizon<1:
        parser.error("Moving practice requires a velocity recording and source frames; use a positive practice horizon")
    if args.balanced_receiver_frames and (args.mode!="train" or not args.receiver_source_frames
                                         or args.worlds%len(args.receiver_source_frames)):
        parser.error("Use equal training-world counts for all balanced incoming source frames")
    if args.receiver_motion and not (args.evaluate_receiver or args.mode=="train" and args.receiver_practice):
        parser.error("Reference motion applies only to component practice or component evaluation")
    if args.pair_stationary and not (args.receiver_motion and args.evaluate_receiver):
        parser.error("Paired velocity controls apply only to moving component evaluation")
    if args.record_receiver_case is not None and (not args.evaluate_receiver or not args.receiver_motion or
            not 0<=args.record_receiver_case<args.worlds):
        parser.error("Select a valid moving component case for recording")
    if args.reference_only_receiver and (not args.evaluate_receiver or not args.weights or args.screen_receiver_angles
                                        or args.record_receiver_case is not None):
        parser.error("For the reference-only component comparison select frozen weights and component evaluation")
    if args.screen_receiver_angles and (not args.evaluate_receiver or not args.receiver_motion or args.pair_stationary
            or args.worlds % (len(args.screen_receiver_angles)*len(args.receiver_source_frames))):
        parser.error("For receiving angles supply equal groups of moving starts at the same source frames")
    if args.evaluate_receiver and args.mode!="evaluate":parser.error("Local component evaluation requires a frozen policy")
    if args.branch_from and (args.mode != "train" or args.weights):
        parser.error("Use a single parent checkpoint when branching training")
    if args.resize_batch and not args.branch_from:
        parser.error('Batch resizing requires the parent checkpoint of a new training branch')
    if args.replay_training_update and (args.mode!='train' or not args.branch_from):
        parser.error('Replaying training samples requires the previous checkpoint via --branch-from')
    if args.donor_dwell is not None and args.donor_dwell<0:parser.error("Use a nonnegative donor dwell")
    if args.screen_donor_dwell and (args.mode!='evaluate' or not args.weights or args.evaluate_receiver or
            min(args.screen_donor_dwell)<0 or args.worlds%len(args.screen_donor_dwell)):
        parser.error("Timing screening requires explicit frozen weights and equal original starts per delay")
    if args.screen_wrist_gains and (args.mode!='evaluate' or not args.weights or args.evaluate_receiver or
            args.screen_donor_dwell or not all(0<=g<=1 for g in args.screen_wrist_gains) or args.worlds%len(args.screen_wrist_gains)):
        parser.error("Wrist screening requires frozen weights and equal original starts per gain in [0,1]")
    if args.same_slot_controls and not args.screen_launch_phases:
        parser.error('Use same-slot controls with the frozen launch comparison')
    if args.screen_launch_phases and (args.mode!='evaluate' or not args.weights or args.evaluate_receiver or
            args.screen_donor_dwell or args.screen_wrist_gains or args.worlds%len(args.screen_launch_phases)):
        parser.error("Run the launch screen using frozen weights and equal original starts per profile")
    if args.screen_gravities and (args.mode!='evaluate' or not args.weights or args.evaluate_receiver or
            args.screen_donor_dwell or args.screen_wrist_gains or args.screen_launch_phases
            or not all(np.isfinite(x) and x>=0 for x in args.screen_gravities) or args.worlds%len(args.screen_gravities)):
        parser.error('Compare isolated gravities using one frozen policy and equal original starts per magnitude')
    if args.opening_wrist_gain is not None and not 0. <= args.opening_wrist_gain <= 1.:
        parser.error("Opening wrist reference gain must be in [0,1]")
    protocol_file = args.output/'protocol.json'
    free_reel_writer = args.mode=='train' and (args.native_free_reels or args.learn_receipt_transport or args.wide_first_clock or args.palm_hull_feedback or args.anticipatory_transport or args.ring_landing_potential or
        (protocol_file.is_file() and json.loads(protocol_file.read_text()).get('native_free_reels')))
    if free_reel_writer:
        import fcntl
        args.output.mkdir(parents=True,exist_ok=True)
        with (args.output/'ppo_writer.lock').open('a') as writer:
            # Pick the latest checkpoint only after other training writers finish. Frozen readers use explicit files.
            fcntl.flock(writer,fcntl.LOCK_EX)
            run(args)
    else:
        run(args)
