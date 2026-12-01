"""Measure the effect of delaying the giving finger's winches during two free-coin handoffs."""
import argparse
import json
from pathlib import Path

import numpy as np

from coin_pinch_bridge import measurements
from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_choice_ppo import Selector
from coin_winch_gap_sensor import DorsalGapSensor
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion_search import Progress
from coin_winch_ppo import write


def release_lags(rows, starts, stops, threshold=.03):
    """Find the first unloading after three loaded frames in each measured transfer."""
    lags = []
    for digit, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        dwell = 0
        for row in rows:
            if not start <= row['frame'] <= stop:
                continue
            if row['loads'][digit] < threshold:
                if dwell >= 3:
                    lags.append(row['frame'] - start)
                    break
                dwell = 0
            else:
                dwell += 1
        else:
            raise ValueError(f'No measured unloading in transfer {digit+1}')
    return np.asarray(lags)


def donor_schedule(commands, previous, stage, due, delays, cable_masks, intervals):
    """Hold only the active donor at its previous physical stroke for a fraction of a frame."""
    active = np.flatnonzero(due & (delays > 0))
    if not len(active):
        return None
    tape = np.broadcast_to(commands, (intervals, *commands.shape)).copy()
    for w in active:
        channels = cable_masks[stage[w]-1]
        tape[:delays[w], w, channels] = previous[w, channels]
    return tape


class DonorTiming(Selector):
    """Choose the donor release interval from live surface motion and contact loading."""
    width = 15
    intervals = np.array([0,2,4,6])

    def __init__(self, torch, net, training, task, lags):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.lags = lags
        self.sensor = DorsalGapSensor(task.env.model,task.env.n,digits=('RF','LF'))
        self.channels = np.array([[name.startswith(d) for name in task.env.drive.labels] for d in ('FF','MF')])

    def reset(self, task):
        self.records.clear()
        self.log = [[] for _ in range(task.env.n)]

    def schedule(self, t, p, command, live):
        e = t.env
        stage = p.stage
        digit = np.clip(stage-1,0,1)
        due = (live & np.isin(stage,(1,2)) & (t.frame+1-p.last==self.lags[digit])
               & (e.load[np.arange(e.n),digit]>=.03))
        worlds = np.flatnonzero(due)
        if not worlds.size:
            return None
        delays = np.zeros(e.n,int)
        readings = self.sensor.readings(e.state.body_q,e.state.body_qd)
        features = []
        for w in worlds:
            k = digit[w]
            gap,speed = readings[w,k]
            delta = (command[w]-t.prev[w])[self.channels[k]]
            features.append(np.r_[k, gap/.02, speed/.20, e.load[w,k:k+3],
                            e.s[w,0,3:6], (e.s[w,0,:3]-p.origin[w])/20.,
                            delta.max()/.01, delta.min()/.01, np.linalg.norm(e.coin_velocity[w,3:])/10.])
        x = self.torch.from_numpy(np.clip(features,-10,10).astype(np.float32))
        with self.torch.no_grad():
            dist, value = self.net(x)
            actions = dist.sample() if self.training else dist.logits.argmax(-1)
            logs = dist.log_prob(actions)
        for i,w in enumerate(worlds):
            choice = int(actions[i])
            delays[w] = self.intervals[choice]
            self.log[w].append(dict(frame=t.frame+1,beat=int(stage[w]),delay_intervals=int(delays[w]),
                                    gap_mm=float(1000*readings[w,digit[w],0]),closing_m_s=float(readings[w,digit[w],1])))
            if self.training:
                self.records.setdefault(w,[]).append([x[i],choice,float(logs[i]),float(value[i]),0.,0,self.torch.empty(0)])
        return donor_schedule(command,t.prev,stage,due,delays,self.channels,e.substeps//4)


def run(a):
    meta = json.loads((a.reference/'evaluation.json').read_text())
    audit = json.loads((a.reference/'audit.json').read_text())
    rows = json.loads((a.reference/'frames.json').read_text())
    events = audit['events'][:3]
    if ([x['event'] for x in events] != ['initial_FF_MF','out_MF_RF','out_RF_LF']
            or meta['backend'] != 'mujoco-warp' or meta['substeps'] != 32
            or not meta['starts_from_original_pinch'] or meta['solver_resets_per_world'] != 1):
        raise ValueError('Expected an uninterrupted, audited, two-beat Newton reference')
    boundaries = np.array([x['frame'] for x in events])
    lags = release_lags(rows, boundaries[:2], boundaries[1:])
    origin = meta['initial_offsets_mm'][meta['recorded_world']]
    repeats = np.array([0,2,4,6])
    offsets = np.random.default_rng(a.seed).uniform(-1,1,(a.origins,3))*[a.jitter_mm,a.jitter_mm,.25*a.jitter_mm]
    offsets[0] = 0
    centers = np.repeat(offsets + origin,len(repeats),axis=0)
    assigned = np.concatenate([np.roll(repeats,i) for i in range(a.origins)])
    delays = np.zeros_like(assigned) if a.same_slot_baseline else assigned
    n = len(centers)
    t = MatchedTask(a.reference,n,backend='mujoco-warp')
    e = t.env
    with np.load(a.reference/'rollout.npz') as z:
        if (z['cable_labels'].tolist()!=e.drive.labels or 'motor_m_by_interval' in z
                or len(z['motor_m'])!=len(rows)):
            raise ValueError('Expected matching direct winch records for every frame')
        ref = z['motor_m'].copy()
    masks = np.array([[name.startswith(digit) for name in e.drive.labels] for digit in ('FF','MF')])
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/'protocol.json',dict(reference=str(a.reference),seed=a.seed,origin_mm=origin,
          offsets_mm=centers.tolist(),assigned_intervals=assigned.tolist(),held_intervals=delays.tolist(),
          same_slot_baseline=a.same_slot_baseline,interval_ms=4000*e.dt,
          release_age_frames=lags.tolist(),perturbation_mm=a.jitter_mm,original_origin_group=0,
          horizon=a.horizon,backend=t.backend,gravity_m_s2=e.gravity_m_s2,substeps=e.substeps))
    t.reset(a.seed,0,center_mm=centers)
    p = Progress(t)
    init, axis = measurements(e)
    an = [anatomy(q,t.ids) for q in e.q]
    active = np.ones(n,bool)
    history = [[] for _ in range(n)]
    interventions = [[] for _ in range(n)]
    while active.any() and t.frame<a.horizon:
        stage = p.stage
        age = t.frame + 1 - p.last
        # Index zero is the command applied to reach frame one. The actual catch starts beat two.
        idx = np.where(stage==2,boundaries[1]+age-1,t.frame)
        commands = ref[idx.clip(0,len(ref)-1)]
        digit = np.clip(stage-1,0,1)
        due = active & np.isin(stage,(1,2)) & (age==lags[digit]) & (e.load[np.arange(n),digit]>=.03)
        tape = donor_schedule(commands,t.prev,stage,due,delays,masks,e.substeps//4)
        for w in np.flatnonzero(due):
            channels = masks[digit[w]]
            interventions[w].append(dict(frame=t.frame+1,beat=int(stage[w]),prior_donor_N=float(e.load[w,digit[w]]),
                 donor_target_change_mm=float(1000*abs(commands[w,channels]-t.prev[w,channels]).max()),
                 preceding_coin_pose_palm=e.s[w,0,:6].tolist()))
        t.step_spools(commands,active_worlds=np.flatnonzero(active),interval_strokes=tape)
        for w in np.flatnonzero(active):
            history[w].append(e.last_rows[w])
        p.step(t)
        active &= p.valid & (p.count<3)
        if t.frame%10==0:
            print(f'frame {t.frame}, {active.sum()} active, {(p.count>=2).sum()} first and {(p.count>=3).sum()} second catches',flush=True)
    cases = []
    for w,states in enumerate(history):
        result = evaluate(states,init[w]*1000,axis[w],e.substeps,requested_loops=1,initial_anatomy=an[w])
        cases.append(dict(world=w,origin=w//len(repeats),assigned_intervals=int(assigned[w]),
             delay_ms=4000*e.dt*int(delays[w]),frames=len(states),
             events=[(v['event'],v['frame']) for v in result['events']],failure=result['failure'],
             triggers=interventions[w]))
    write(a.output/'evaluation.json',dict(backend=t.backend,stage='two dorsal transfers',cases=cases,
           solver_initializations=t.initialization_calls,boundary_restores=t.boundary_restore_calls,
           applied_coin_force=e.coin_input_peak,direct_joint_servo_force=e.servo_force_peak))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('reference','output'):
        parser.add_argument('--'+field,required=True,type=Path)
    parser.add_argument('--origins',type=int,default=5)
    parser.add_argument('--horizon',type=int,default=100)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--jitter-mm',type=float,default=.4)
    parser.add_argument('--same-slot-baseline',action='store_true',
                        help='Repeat every original world slot and placement with immediate donor release')
    args=parser.parse_args()
    if args.origins<2 or args.horizon<1 or not np.isfinite(args.jitter_mm) or args.jitter_mm<=0:
        parser.error('Use a reference and at least one independently perturbed starting position')
    run(args)
