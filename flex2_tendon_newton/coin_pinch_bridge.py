"""Search a continuous Flex2 coin roll from the FF/MF gap to the MF/RF gap."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from coin_rl import CoinPhysics, HOLD_FRAMES, perturbations, write_json
from coin_route import ClampController, capture, pinch_controls, pinch_settings, place_coin
from coin_validation import FPS, GRAPH_STEPS, GROUPS, OUT, PINCH_HOLD_SECONDS, ROOT


START_PAIR = ('FF', 'MF')
END_PAIR = ('MF', 'RF')
FF, MF, RF = (GROUPS.index(digit) for digit in ('FF', 'MF', 'RF'))
EXCLUDED = [GROUPS.index(digit) for digit in ('LF', 'thumb', 'palm', 'base')]
CLAMP_FORCE = .012
BOUNDS = {
    'approach_s': (.11, .50, .29),
    'lift_s': (.12, .42, .21),
    'middle_prepare_deg': (4., 24., 14.),
    'ring_prepare_deg': (0., 30., 3.),
    'middle_push_deg': (9., 20., 17.),
    'ring_reach_deg': (11., 20., 18.),
    'ring_lift_deg': (1., 19., 10.),
    'ring_sink_deg': (12., 40., 30.),
    'sink_tilt_deg': (12., 39., 27.),
    'catch_tilt_deg': (34., 71., 46.),
    'catch_s': (.07, .25, .13),
    'catch_ring_deg': (0., 32., 9.),
    'catch_middle_deg': (0., 28., 8.),
    'wrist_pitch_deg': (-6., 16., 5.),
    'middle_takeup_mm': (0., 2.2, 1.50),
    'ring_takeup_mm': (0., 1.7, .35),
}
ENDPOINT_BOUNDS = {
    'catch_middle_yaw_deg': (5., 12., 7.35),
    'catch_ring_yaw_deg': (5., 13., 7.35),
}
PREPOSITION_BOUNDS = {
    'ring_prepare_deg': (0., 9., 1.),
    'ring_lift_deg': (0., 10., 3.),
    'ring_sink_deg': (2., 16., 6.),
    'wrist_pitch_deg': (2., 22., 10.),
    'preposition_yaw_deg': (3., 11., 6.),
    'catch_advance_mm': (-1.5, 5., 0.),
    'catch_ring_deg': (7., 19., 14.),
    'catch_middle_deg': (4., 13., 8.),
}
BRAKE_BOUNDS = {
    'wrist_pitch_deg': (4., 23., 12.),
    'brake_pitch_deg': (6., 20., 12.),
    'brake_after_mm': (1., 7., 3.),
    'catch_advance_mm': (-1., 5., 1.5),
    'catch_middle_deg': (4., 18., 8.),
    'catch_ring_deg': (7., 25., 14.),
}
LATCH_BOUNDS = {
    'latch_tilt_deg': (59., 78., 68.),
    'grip_lift_deg': (0., 9., 4.),
    'grip_lift_s': (.06, .20, .11),
}
STABILIZE_BOUNDS = {
    'hold_force_n': (.24, .58, .38),
    'hold_yaw_gain_deg_n': (1., 6., 3.5),
    'hold_yaw_limit_deg': (1., 8., 5.),
    'hold_slip_force_gain': (0., 4., 2.5),
    'hold_lift_gain': (0., .25, .09),
}


def ramp(elapsed, duration):
    value = np.clip(elapsed/duration, 0., 1.)
    return value*value*(3.-2.*value)


def axial_clamp(negative, positive, first, second):
    return np.maximum(np.minimum(negative[...,first],positive[...,second]),
                      np.minimum(positive[...,first],negative[...,second]))


def measurements(env):
    palm = env.q[:,env.palm]
    coin = env.q[:,env.coin]
    local = Rotation.from_quat(palm[:,3:]).inv()
    center = local.apply(coin[:,:3]-palm[:,:3])
    axis = local.apply(Rotation.from_quat(coin[:,3:]).apply((0.,0.,1.)))
    return center,axis


def prepare_wrist(env, frame, pitch_deg):
    """Set the initial physical wrist pose and transport the coin with the palm."""
    poses = np.asarray(frame['body_q'],dtype=np.float32).copy()
    state = env.model.state()
    state.body_q.assign(np.tile(poses,(env.n,1)))
    q,qd = wp.clone(env.model.joint_q),wp.clone(env.model.joint_qd)
    newton.eval_ik(env.model,state,q,qd)
    local = q.numpy().reshape(env.n,-1)
    local[:,env.joints['WR1']] = np.radians(pitch_deg)
    q.assign(local.ravel())
    newton.eval_fk(env.model,q,qd,state)
    former = poses[env.palm].copy()
    hand = list(env.bodies.values())
    poses[hand] = state.body_q.numpy()[hand]
    new_palm = poses[env.palm]
    swap = Rotation.from_quat(new_palm[3:])*Rotation.from_quat(former[3:]).inv()
    poses[env.coin,:3] = swap.apply(poses[env.coin,:3]-former[:3])+new_palm[:3]
    poses[env.coin,3:] = (swap*Rotation.from_quat(poses[env.coin,3:])).as_quat()
    return frame|{'body_q':poses.tolist()}


class GripFeedback:
    """Adjust the two physical jaws as the seated coin starts slipping."""

    def __init__(self, env, direction, profiles, pair=END_PAIR):
        self.profiles = profiles
        self.direction = direction[:,None]*np.array((1.,-1.))
        self.yaw_joints = [env.joints[f'{finger}4'] for finger in pair]
        self.flex_joints = [env.joints[f'{finger}3'] for finger in pair]
        self.lower = env.model.joint_limit_lower.numpy()[self.yaw_joints]
        self.upper = env.model.joint_limit_upper.numpy()[self.yaw_joints]
        self.squeeze_deg = np.zeros(env.n)
        self.lift_deg = np.zeros(env.n)
        self.speed_down = np.zeros(env.n)
        self.previous_z = None

    def apply(self, grip, center, opposing, t, latched):
        z = center[:,2]
        if self.previous_z is not None:
            speed_down = (self.previous_z-z)*FPS
            self.speed_down = .6*speed_down+.4*self.speed_down
        self.previous_z = z.copy()
        held = np.isfinite(latched)
        p = self.profiles
        slip = np.clip(self.speed_down-.008,0.,.10)
        wanted = p['hold_force_n']+p['hold_slip_force_gain']*slip
        error = wanted-opposing
        blend = ramp(t-latched,.12)
        correction = np.clip(error*p['hold_yaw_gain_deg_n'],-.24,.52)*blend
        self.squeeze_deg = np.clip(self.squeeze_deg+correction,-1.,p['hold_yaw_limit_deg'])
        self.lift_deg = np.minimum(6.,self.lift_deg+1000.*p['hold_lift_gain']*slip*blend)
        yaw = grip[:,self.yaw_joints]+np.radians(self.squeeze_deg[held,None])*self.direction[held]
        grip[:,self.yaw_joints] = np.clip(yaw,self.lower,self.upper)
        grip[:,self.flex_joints] = np.maximum(0.,grip[:,self.flex_joints]-np.radians(self.lift_deg[held,None]))


class BridgeControl:
    """Feed the disk over the middle knuckle, then catch its two faces."""

    def __init__(self, env, start, direction, profiles, pair=END_PAIR, face_sign=1.):
        self.env = env
        self.rest = start.copy()
        self.direction = direction
        self.profiles = profiles
        self.started = np.full(env.n,np.inf)
        self.lifted = self.started.copy()
        self.sunk = self.started.copy()
        self.caught = self.started.copy()
        self.start_y = np.zeros(env.n)
        self.last_closing = None
        self.touched = self.started.copy()
        self.latched = self.started.copy()
        self.grip = start.copy()
        sending,receiving = pair
        self.dofs = [env.joints[name] for name in (f'{sending}3',f'{sending}4',f'{receiving}3',f'{receiving}4',
                                                   'WR1',f'{sending}1',f'{sending}2',f'{receiving}1',f'{receiving}2')]
        self.donor,self.receiver = (GROUPS.index(finger) for finger in pair)
        self.face_sign = face_sign
        self.yaw_limit = float(np.degrees(env.model.joint_limit_upper.numpy()[self.dofs[3]]))
        self.feedback = GripFeedback(env,direction,profiles,pair) if 'hold_force_n' in profiles else None

    def step(self,t,entry,targets,center,axis):
        env = self.env
        new = entry & np.isinf(self.started)
        self.rest[new] = targets[new]
        self.started[new] = t
        self.start_y[new] = center[new,1]
        active = np.isfinite(self.started)
        if not active.any():
            return targets
        p = self.profiles
        elapsed = t-self.started
        middle, middle_side, ring, ring_side, wrist, *spool = self.dofs
        direction = self.direction
        toward = 1000.*direction*(center[:,1]-self.start_y)
        over_edge = np.degrees(np.arcsin(np.clip(-self.face_sign*direction*axis[:,1],0.,1.)))
        donor,receiver = self.donor,self.receiver
        donor_face,receiver_face = (env.positive,env.negative) if self.face_sign>0 else (env.negative,env.positive)
        ring_taps = (env.rim[:,receiver]>.006) & (env.up[:,donor]>.008)
        lift = active & np.isinf(self.lifted) & ((elapsed>=p['approach_s']) |
                   (ring_taps & (elapsed>=.55*p['approach_s'])))
        self.lifted[lift] = t
        since_lift = t-self.lifted
        sink = active & np.isinf(self.sunk) & (since_lift>=.55*p['lift_s']) & (toward>3.) \
            & (over_edge>=p['sink_tilt_deg'])
        self.sunk[sink] = t
        advance = p.get('catch_advance_mm',4.)
        catch_ready = (toward>advance) & (over_edge>=p['catch_tilt_deg'])
        if 'catch_advance_mm' in p:
            brace = (toward>advance-2.) & (over_edge>p['catch_tilt_deg']-14.) & (receiver_face[:,receiver]>.032)
            catch_ready |= brace
        catch = active & np.isinf(self.caught) & (since_lift>=.45*p['lift_s']) & catch_ready
        self.caught[catch] = t
        prepare = self.rest.copy()
        lift_target = self.rest.copy()
        degrees = np.radians
        prepare[:,middle] = degrees(p['middle_prepare_deg'])
        prepare[:,ring] = degrees(p['ring_prepare_deg'])
        prepare[:,middle_side] = degrees(direction*.25*p['middle_push_deg'])
        prepare[:,ring_side] = degrees(-direction*.85*p['ring_reach_deg'])
        lift_target[:,middle] = 0.
        lift_target[:,ring] = degrees(p['ring_lift_deg'])
        lift_target[:,middle_side] = degrees(direction*p['middle_push_deg'])
        lift_target[:,ring_side] = degrees(-direction*p['ring_reach_deg'])
        prepare[:,wrist] = lift_target[:,wrist] = degrees(p['wrist_pitch_deg'])
        lift_target[:,spool[:2]] = p['middle_takeup_mm'][:,None]/12.
        lift_target[:,spool[2:]] = p['ring_takeup_mm'][:,None]/12.
        change = self.rest + (prepare-self.rest)*ramp(elapsed,p['approach_s'])[:,None] \
            + (lift_target-prepare)*ramp(since_lift,p['lift_s'])[:,None]
        depth = ramp(t-self.sunk,.22)
        change[:,ring] += degrees(p['ring_sink_deg']-p['ring_lift_deg'])*depth
        if self.last_closing is None:
            self.last_closing = np.full((env.n,2),self.yaw_limit)
        bilateral = env.load[:,[donor,receiver]]
        both = (np.abs(axis[:,2])<.50) & np.isfinite(self.caught)
        # Once the disk is upright, ease the more heavily loaded jaw back.
        correction = np.clip(6.*(.11-bilateral),-.5,.32)*both[:,None]
        self.last_closing = np.clip(self.last_closing+correction,8.,self.yaw_limit)
        closed = change.copy()
        closed[:,middle] = degrees(p['catch_middle_deg'])
        closed[:,ring] = degrees(p['catch_ring_deg'])
        closed[:,middle_side] = degrees(direction*self.last_closing[:,0])
        closed[:,ring_side] = degrees(-direction*self.last_closing[:,1])
        blend = ramp(t-self.caught,p['catch_s'])[:,None]
        command = change+(closed-change)*blend
        if 'catch_middle_yaw_deg' in p:
            # The seated coin needs less adduction than the edge-first approach.
            # Release the middle pusher once the ring jaw takes an axial load.
            ready = (receiver_face[:,receiver]>.012) | ((direction*(center[:,1]-self.start_y)>.010)
                                                & (over_edge>p['catch_tilt_deg']+10.))
            touch = active & (t>=self.caught) & ready & np.isinf(self.touched)
            self.touched[touch] = t
            middle_open = ramp(t-self.touched,p['catch_s'])
            fast = blend[:,0]
            command[:,ring_side] = (1.-fast)*change[:,ring_side] \
                - fast*degrees(direction*p['catch_ring_yaw_deg'])
            command[:,middle_side] = (1.-middle_open)*change[:,middle_side] \
                + middle_open*degrees(direction*p['catch_middle_yaw_deg'])
        if 'latch_tilt_deg' in p:
            opposing = np.minimum(donor_face[:,donor],receiver_face[:,receiver])
            latch = active & np.isinf(self.latched) & (opposing>.035) & (toward>p.get('latch_advance_mm',4.)) \
                & (over_edge>=p['latch_tilt_deg'])
            self.latched[latch] = t
            if latch.any():
                self.grip[latch] = env.applied_target[latch]
            hold = np.isfinite(self.latched)
            lift = degrees(p['grip_lift_deg'])*ramp(t-self.latched,p['grip_lift_s'])
            grip = self.grip[hold].copy()
            grip[:,[middle,ring]] = np.maximum(0.,grip[:,[middle,ring]]-lift[hold,None])
            if self.feedback is not None:
                self.feedback.apply(grip,center,opposing,t,self.latched)
            command[hold] = grip
        targets[active] = command[active]
        return targets


def evaluate_episode(env, record, offsets, profiles, opening, entry_delay, pitch_deg, residual=None):
    base = pinch_controls(record,env)[0].copy()
    frame = record['frames'][0]
    if pitch_deg:
        frame = prepare_wrist(env,frame,pitch_deg)
        base[env.joints['WR1']] = np.radians(pitch_deg)
    opening_direction = place_coin(env,frame,offsets,opening)
    initial_xyz = env.q[:,env.coin,:3].copy()
    initial_center,initial_axis = measurements(env)
    palm = env.q[:,env.palm]
    roots = env.q[:,env.bodies['RF3_Link'],:3]-env.q[:,env.bodies['MF3_Link'],:3]
    direction = np.sign(Rotation.from_quat(palm[:,3:]).inv().apply(roots)[:,1])
    settings = pinch_settings(record)
    first = [ClampController(env,settings,base,sign) for sign in opening_direction]
    bridge = BridgeControl(env,np.tile(base,(env.n,1)),direction,profiles)
    histories = [[] for _ in range(env.n)]
    center,axis = initial_center.copy(),initial_axis.copy()
    seen_start = np.zeros(env.n,dtype=bool)
    start_streak = np.zeros(env.n,dtype=int)
    quiet_until = np.full(env.n,np.inf)
    brake_since = quiet_until.copy()
    if residual is not None:
        residual.reset(env,initial_center,opening_direction)
    for i in range(env.horizon+1):
        t = i/FPS
        if i:
            targets = np.stack([control.update(t,history[-1]) for control,history in zip(first,histories,strict=True)])
            travel = opening_direction*(center[:,1]-initial_center[:,1])
            if 'brake_after_mm' in profiles:
                brake = seen_start & (1000.*travel>=profiles['brake_after_mm']) & (axis[:,2]<-.13)
                brake_since[brake & np.isinf(brake_since)] = t
                weight = ramp(t-brake_since,.18)
                targets[:,env.joints['WR1']] += np.radians(profiles['brake_pitch_deg'])*weight
            if 'preposition_yaw_deg' in profiles:
                anticipates = seen_start & (travel>.002) & (axis[:,2]<-.18) & np.isinf(bridge.started)
                targets[anticipates,env.joints['RF3']] = np.radians(profiles['ring_prepare_deg'][anticipates])
                targets[anticipates,env.joints['RF4']] = np.radians(
                    -direction[anticipates]*profiles['preposition_yaw_deg'][anticipates])
                targets[anticipates,env.joints['LF3']] = np.radians(18.)
            ready = seen_start & (travel>.004) \
                & (axis[:,2]<-.63) & (env.up[:,MF]>.015) & (env.load[:,FF]<.023)
            delay = np.full(env.n,entry_delay)
            if residual is not None:
                delay += residual.decide(i,center,axis,bridge,seen_start)
            armed = ready & np.isinf(quiet_until)
            quiet_until[armed] = t+np.maximum(0.,delay[armed])
            targets = bridge.step(t,(t>=quiet_until) & (env.up[:,MF]>.012),targets,center,axis)
            if residual is not None:
                residual.apply(targets,bridge)
            env.advance(targets)
            center,axis = measurements(env)
        else:
            targets = np.tile(base,(env.n,1))
        bilateral = axial_clamp(env.negative,env.positive,FF,MF)
        initial_clamp = (bilateral>=CLAMP_FORCE) & (np.abs(axis[:,2])<.26) \
            & (np.max(env.load[:,RF:],axis=1)<.004)
        start_streak = np.where(initial_clamp,start_streak+1,0)
        seen_start |= start_streak >= round(PINCH_HOLD_SECONDS*FPS)+1
        names = [cls.roll_phase for cls in first]
        for j in np.flatnonzero(np.isfinite(bridge.started)):
            names[j] = ('grip' if t>=bridge.latched[j] else 'catch' if t>=bridge.caught[j]
                        else 'roll' if t>=bridge.lifted[j] else 'guide')
        rows = capture(env,t,targets,initial_xyz,initial_center[:,1],opening_direction,names)
        for j,(row,history) in enumerate(zip(rows,histories,strict=True)):
            row['face_force_minus_N'] = dict(zip(GROUPS,env.negative[j].tolist(),strict=True))
            row['face_force_plus_N'] = dict(zip(GROUPS,env.positive[j].tolist(),strict=True))
            row['face_axis_palm'] = axis[j].tolist()
            row['coin_center_palm_mm'] = (center[j]*1000.).tolist()
            if residual is not None and i:
                if residual.enabled[j] and not np.isfinite(bridge.latched[j]):
                    row['first_residual_action'] = residual.action[j].tolist()
                if armed[j]:
                    row['first_entry_delay_s'] = float(max(0.,delay[j]))
            if np.isfinite(bridge.started[j]):
                row['route_pair'] = list(END_PAIR)
            history.append(row)
        if i and i%30==0:
            print(json.dumps(dict(sim_s=t,initial_clamps=int(seen_start.sum()),
                                  bridge_starts=int(np.isfinite(bridge.started).sum()),
                                  catch_commands=int(np.isfinite(bridge.caught).sum()),
                                  grip_latches=int(np.isfinite(bridge.latched).sum()))),flush=True)
    results = []
    for rows in histories:
        for row,overlap in zip(rows,env.shell_overlap_series(rows),strict=True):
            row['shell_overlap_mm'] = {'maximum':float(overlap)}
        results.append(assess_bridge(rows))
    return results,histories


def assess_bridge(rows):
    t = np.asarray([row['t'] for row in rows])
    if len(rows)<HOLD_FRAMES or t[0]!=0. or not np.allclose(np.diff(t),1/FPS,atol=1e-6,rtol=0.):
        raise ValueError('Use a trajectory sampled continuously from the initial upright clamp')
    axes = np.array([row['face_axis_palm'] for row in rows])
    center = np.array([row['coin_center_palm_mm'] for row in rows])
    load = np.array([[row['group_load_N'][g] for g in GROUPS] for row in rows])
    minus = np.array([[row['face_force_minus_N'][g] for g in GROUPS] for row in rows])
    plus = np.array([[row['face_force_plus_N'][g] for g in GROUPS] for row in rows])
    overlap = np.array([max(row['shell_overlap_mm'].values()) for row in rows])
    if not all(np.isfinite(a).all() for a in (axes,center,load,minus,plus,overlap)):
        raise ValueError('Nonfinite measurements in coin bridge')
    turn = np.degrees(np.arccos(np.clip(axes@axes[0],-1.,1.)))
    direction = np.sign(axes[0,1])
    moved = direction*(center[:,1]-center[0,1])
    initial = (axial_clamp(minus,plus,FF,MF)>=CLAMP_FORCE) & (np.abs(axes[:,2])<.26) \
        & (np.max(load[:,RF:],axis=1)<.004)
    end_load = axial_clamp(minus,plus,MF,RF)
    forbidden = np.max(load[:,EXCLUDED],axis=1)>=.004
    drop = center[:,2]<center[0,2]-40.
    hit = overlap>=.25
    initial_streak = 0
    final_streak = longest = 0
    confirmed = crossed = False
    passed_s = None
    supported_turn = 0.
    max_bilateral = 0.
    fail = forbidden | drop | hit
    cutoff = int(np.flatnonzero(fail)[0]) if fail.any() else len(rows)
    for i in range(cutoff):
        initial_streak = initial_streak+1 if initial[i] else 0
        confirmed |= initial_streak>=round(PINCH_HOLD_SECONDS*FPS)+1
        crossed |= confirmed and abs(axes[i,2])>=.65 and load[i,MF]>.012
        if crossed and moved[i]>=8. and np.max(load[i,MF:RF+1])>.012:
            supported_turn = max(supported_turn,turn[i])
            if turn[i]>=140.:
                max_bilateral = max(max_bilateral,end_load[i])
        held = (crossed and turn[i]>=150. and abs(axes[i,2])<=.31 and moved[i]>=12.
                and end_load[i]>=CLAMP_FORCE and load[i,FF]<.004)
        final_streak = final_streak+1 if held else 0
        longest = max(longest,final_streak)
        if final_streak>=HOLD_FRAMES and passed_s is None:
            passed_s = float(t[i])
    failure = [name for name,mask in (('excluded_contact',forbidden),('drop',drop),('penetration',hit))
               if cutoff<len(rows) and mask[cutoff]]
    score = (1.1*confirmed+1.1*crossed+supported_turn/90.+.12*longest+
             8.*min(max_bilateral,.13)+6.*(passed_s is not None)-.25*len(failure))
    return dict(passed=passed_s is not None and passed_s<=t[-1] and final_streak>=HOLD_FRAMES and not failure,
                score=float(score),confirmed_start=bool(confirmed),crossed_middle=bool(crossed),
                supported_turn_deg=float(supported_turn),best_opposing_clamp_N=float(max_bilateral),
                longest_hold_s=max(0,longest-1)/FPS,terminal_hold_s=0. if failure else max(0,final_streak-1)/FPS,
                passed_s=passed_s,first_failure_s=float(t[cutoff]) if failure else None,
                failure=failure,max_overlap_mm=float(overlap.max()),max_lateral_mm=float(moved[:max(cutoff,1)].max()))


def audit_trajectory(path, assessor=assess_bridge):
    record = json.loads(path.read_text())
    labels = {label.rsplit('/',1)[-1]:i for i,label in enumerate(record['body_labels'])}
    rows = record['frames']
    poses = np.asarray([row['body_q'] for row in rows])
    palm = poses[:,labels['WR2_Link']]
    coin = poses[:,labels['training_coin']]
    inverse = Rotation.from_quat(palm[:,3:]).inv()
    centers = 1000.*inverse.apply(coin[:,:3]-palm[:,:3])
    axes = inverse.apply(Rotation.from_quat(coin[:,3:]).apply((0.,0.,1.)))
    if not np.allclose(axes,[row['face_axis_palm'] for row in rows],atol=1e-6) or not np.allclose(
        centers,[row['coin_center_palm_mm'] for row in rows],atol=1e-5):
        raise ValueError('Logged palm-relative coin poses differ from the rigid body states')
    return assessor(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    entry = p.add_mutually_exclusive_group(required=True)
    entry.add_argument('--source',type=Path,help='Simulate a recorded vertical FF/MF start')
    entry.add_argument('--audit',type=Path,help='Check a saved trajectory and print the measured result')
    p.add_argument('--output',type=Path,default=OUT/'pinch_bridge')
    p.add_argument('--worlds',type=int,default=16)
    p.add_argument('--substeps',type=int,default=64)
    p.add_argument('--horizon',type=int,default=90)
    p.add_argument('--iterations',type=int,default=2)
    p.add_argument('--seed',type=int,default=114031)
    p.add_argument('--jitter-mm',type=float,default=.22)
    p.add_argument('--jitter-deg',type=float,default=.4)
    p.add_argument('--all-perturbed',action='store_true',help='Do not reserve a nominal starting pose when drawing offsets')
    p.add_argument('--offsets-from',type=Path,help='Reuse the exact starts in an earlier evaluation JSON')
    p.add_argument('--opening-deg',type=float,default=2.)
    p.add_argument('--initial-wrist-deg',type=float,default=0.)
    p.add_argument('--entry-delay',type=float,default=.20)
    p.add_argument('--deterministic',action='store_true')
    p.add_argument('--endpoint-guided',action='store_true',help='Seed catch goals from a measured middle/ring clamp')
    p.add_argument('--preposition-receiver',action='store_true',help='Raise the ring finger before the disk reaches it')
    p.add_argument('--brake-forward',action='store_true',help='Pitch the wrist during tipping to limit forward slip')
    p.add_argument('--latch-grip',action='store_true',help='Stop the rolling joint motion once opposite faces are loaded')
    p.add_argument('--stabilize-grip',action='store_true',help='Adjust the latched jaw targets using contact and slip feedback')
    p.add_argument('--prefer-raised-grip',action='store_true',help='Prefer a valid terminal grip above the ring knuckle')
    p.add_argument('--spread',type=float,default=.27,help='Initial search standard deviation as a fraction of each range')
    p.add_argument('--parameters',type=Path,help='Evaluate one previously saved controller')
    p.add_argument('--warm-start',type=Path,help='Search around a previously saved controller')
    args = p.parse_args()
    if args.audit:
        print(json.dumps(audit_trajectory(args.audit),indent=2))
        return
    if (args.worlds<1 or args.substeps<GRAPH_STEPS or args.substeps%GRAPH_STEPS or args.horizon<25
            or args.iterations<1 or args.jitter_mm<0 or args.jitter_deg<0 or args.opening_deg<0 or args.entry_delay<0):
        p.error('Use at least one world, at least 25 frames and substeps divisible by 16')
    if args.parameters and args.warm_start:
        p.error('Choose either evaluation or search')
    args.latch_grip |= args.stabilize_grip
    if not np.isfinite(args.initial_wrist_deg) or not -69. < args.initial_wrist_deg < 49.:
        p.error('Use an initial wrist pitch within the Flex2 URDF joint limits')
    if not np.isfinite(args.spread) or not 0.<args.spread<=1.:
        p.error('Use a search spread greater than zero and at most one')
    record = json.loads(args.source.read_text())
    fixed_offsets = None
    if args.offsets_from:
        fixed_offsets = np.asarray(json.loads(args.offsets_from.read_text())['offsets'])
        if fixed_offsets.shape!=(args.worlds,3) or not np.isfinite(fixed_offsets).all():
            p.error('Saved offsets must match the world count and contain finite numbers')
    args.output.mkdir(parents=True,exist_ok=True)
    args.windowed_load = args.measure_faces = True
    wp.config.kernel_cache_dir = str(ROOT/'.runtime'/'warp_cache')
    wp.config.enable_backward = False
    rng = np.random.default_rng(args.seed)
    bounds = BOUNDS | (ENDPOINT_BOUNDS if args.endpoint_guided else {})
    if args.preposition_receiver:
        bounds |= PREPOSITION_BOUNDS
    if args.brake_forward:
        bounds |= BRAKE_BOUNDS
    if args.latch_grip:
        bounds |= LATCH_BOUNDS
    if args.stabilize_grip:
        bounds |= STABILIZE_BOUNDS
    lo,hi,center = np.asarray(list(bounds.values())).T.copy()
    if args.endpoint_guided:
        center[list(bounds).index('catch_ring_deg')] = 14.
    sigma = args.spread*(hi-lo)
    if args.warm_start or args.parameters:
        saved = json.loads((args.warm_start or args.parameters).read_text())['parameters']
        center = np.asarray([saved.get(name,default) for name,default in zip(bounds,center,strict=True)])
        if not np.isfinite(center).all():
            p.error('Controller parameters must be finite')
        if args.warm_start:
            center = np.clip(center,lo,hi)
    champion = center.copy()
    best_score = -np.inf
    with wp.ScopedDevice('cuda:0'):
        env = CoinPhysics(args,record)
        for i in range(1,(1 if args.parameters else args.iterations)+1):
            start = perf_counter()
            table = np.tile(center,(args.worlds,1)) if args.parameters else \
                np.clip(rng.normal(center,sigma,(args.worlds,len(center))),lo,hi)
            table[0] = champion
            offsets = fixed_offsets
            if offsets is None:
                offsets = perturbations(rng,args.worlds,args.jitter_mm,args.jitter_deg)
                if not args.all_perturbed:
                    offsets[0] = 0.
            rows,histories = evaluate_episode(env,record,offsets,dict(zip(bounds,table.T,strict=True)),
                                               args.opening_deg,args.entry_delay,args.initial_wrist_deg)
            preference = np.zeros(args.worlds)
            for j,(row,frames) in enumerate(zip(rows,histories,strict=True)):
                if row['passed']:
                    height = min(frame['coin_center_palm_mm'][2] for frame in frames[-HOLD_FRAMES:])
                    row['terminal_min_height_mm'] = height
                    if args.prefer_raised_grip:
                        preference[j] = 20.*(height>=8.)+.08*np.clip(height,-20.,28.)
            order = sorted(range(args.worlds),key=lambda j:(rows[j]['passed'],rows[j]['score']+preference[j]),reverse=True)
            win = order[0]
            summary = dict(iteration=i,worlds=args.worlds,passed=sum(r['passed'] for r in rows),
                           clamped=sum(r['confirmed_start'] for r in rows),over_middle=sum(r['crossed_middle'] for r in rows),
                           seed=args.seed,substeps=args.substeps,horizon=args.horizon,source=str(args.source),
                           perturbed_starts=int(np.count_nonzero(np.any(offsets!=0.,axis=1))),
                           perturbed_passes=sum(r['passed'] for r,offset in zip(rows,offsets,strict=True)
                                                if np.any(offset!=0.)),
                           raised_passes=sum(r.get('terminal_min_height_mm',-np.inf)>=8. for r in rows),
                           opening_deg=args.opening_deg,entry_delay_s=args.entry_delay,
                           initial_wrist_deg=args.initial_wrist_deg,
                           deterministic=args.deterministic,endpoint_guided=args.endpoint_guided,
                           preposition_receiver=args.preposition_receiver,brake_forward=args.brake_forward,
                           latch_grip=args.latch_grip,stabilize_grip=args.stabilize_grip,
                           initial_resets_per_world=1,wall_s=perf_counter()-start,best=rows[win])
            summary['best_world'] = win
            write_json(args.output/f'evaluation_{i:03}.json',summary|{'trials':rows,'offsets':offsets.tolist(),
                      'tested_parameters':[dict(zip(bounds,values,strict=True)) for values in table.tolist()]})
            print(json.dumps(summary),flush=True)
            winner = rows[win]['score']+100.*rows[win]['passed']+preference[win]
            if winner>best_score:
                best_score = winner
                champion = table[win].copy()
                write_json(args.output/'parameters.json',summary|{'parameters':dict(zip(bounds,champion.tolist(),strict=True))})
                replay = {k:record[k] for k in ('body_labels','support_centers','coin_mass_g','coin_radius_mm','coin_bevel_mm')}
                replay['settings'] = record['settings']|{'coin_bridge':True,'continuous_route':True,'pinch_average_load':True}
                write_json(args.output/'trajectory.json',replay|{'fps':FPS,'frames':histories[win],'summary':rows[win]})
            elite = table[order[:max(1,args.worlds//4)]]
            center = .30*center+.70*elite.mean(axis=0)
            sigma = np.maximum(.08*(hi-lo),.45*sigma+.55*elite.std(axis=0))


if __name__=='__main__':
    main()
