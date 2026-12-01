"""Collect Newton spool-correction examples at the two dorsal releases."""
import json
from pathlib import Path

import numpy as np

from coin_winch_cycle import restore, sensors
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion_search import Progress
from coin_winch_return_lookahead import copy_from_live
from coin_winch_receiver_timing import ReceiverTiming, observe_release, timed_strokes


def qualified_opening(folder, labels, joint_names):
    """Keep only the executed prefix that reached an audited middle/ring grip."""
    result = json.loads((folder / 'evaluation.json').read_text())
    audit = json.loads((folder / 'audit.json').read_text())
    events = audit['events']
    # Earlier single-reset measured-spool replays used these two explicit fields.
    old_opening=(result.get('controller')=='measured_spool_connection' and result.get('starts_from_original_pinch') is True)
    start=result.get('start_count',0 if old_opening else None)
    gravity=result.get('gravity_m_s2',result.get('gravity',np.nan) if old_opening else np.nan)
    if (result['backend'] != 'mujoco-warp' or result['substeps'] != 32
            or not np.isclose(gravity, 9.81) or start != 0
            or result.get('solver_resets_per_world') != 1 or not audit['substep_telemetry_complete']
            or result['max_direct_servo_force'] or result['max_applied_coin_force']
            or [item['event'] for item in events[:2]] != ['initial_FF_MF', 'out_MF_RF']):
        raise ValueError('A release example needs a measured uninterrupted first flip in the same physics')
    end = int(events[1]['frame'])
    world = result['recorded_world']
    if result['results'][world]['events'][:2] != [[item['event'], item['frame']] for item in events[:2]]:
        raise ValueError('The recorded world and the audited first flip differ')
    with np.load(folder / 'rollout.npz') as z:
        strokes, angles = z['motor_m'][:end], z['q_rad'][:end]
        if (z['cable_labels'].tolist() != labels or z['hand_joints'].tolist() != joint_names
                or strokes.shape != (end, len(labels)) or angles.shape != (end, len(joint_names))
                or not np.isfinite(strokes).all() or not np.isfinite(angles).all() or end < 1):
            raise ValueError('Invalid hand or motor history in the recorded release')
    return strokes, angles


def ensemble_features(merit, survived, caught, correction):
    """Rows are candidate commands, columns are repeated integrations."""
    lower = np.quantile(merit,.25,axis=1)
    return np.column_stack((lower/40.,merit.mean(1)/40.,merit.std(1)/40.,
                            survived.mean(1),caught.mean(1),np.linalg.norm(correction,axis=1)/12.))


def forecast_actor(torch):
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=torch.nn.Sequential(torch.nn.Linear(10,32),torch.nn.Tanh(),torch.nn.Linear(32,24),torch.nn.Tanh())
            self.score=torch.nn.Linear(24,1)
            self.value=torch.nn.Linear(24,1)
            torch.nn.init.zeros_(self.score.weight)
            torch.nn.init.zeros_(self.score.bias)

        def forward(self,x):
            h=self.encoder(x)
            # Prefer repeatable survival and a verified receipt under the same action.
            prior=1.8*x[...,0]+x[...,1]+1.5*x[...,3]+2.*x[...,4]-.1*x[...,5]
            return torch.distributions.Categorical(logits=prior+self.score(h).squeeze(-1)),self.value(h.mean(-2)).squeeze(-1)
    return Actor()


class DorsalLookahead:
    def __init__(self, task, recording, guide, worlds, seed, through_beat=2, repeats=1, learner=None,
                 receiver_timing=False):
        if task.env.n != 1 or task.backend != 'mujoco-warp' or task.env.substeps != 32:
            raise ValueError('The executed teacher trajectory uses one 32-substep Newton world')
        self.trials = MatchedTask(recording,worlds,ccd_tolerance=task.ccd_tolerance,
                                  ordered_contact_rows=task.env.ordered_contact_rows,ordered_limit_rows=task.env.ordered_limit_rows)
        self.trials.reset(seed)
        self.progress = Progress(self.trials)
        self.rng = np.random.default_rng(seed)
        self.through_beat = through_beat
        if worlds % repeats or worlds//repeats < 5:
            raise ValueError('Each release decision needs at least five distinct commands and equal replica counts')
        self.repeats,self.learner=repeats,learner
        with np.load(guide / 'rollout.npz') as z:
            if z['cable_labels'].tolist() != task.env.drive.labels:
                raise ValueError('Outward reference uses different cable ordering')
            self.strokes = z['motor_m'].copy()
            self.joints = z['q_rad'].copy()
        events = json.loads((guide / 'audit.json').read_text())['events'][:3]
        if [e['event'] for e in events] != ['initial_FF_MF', 'out_MF_RF', 'out_RF_LF']:
            raise ValueError('The training reference must have both qualified dorsal flips')
        self.ends = [e['frame'] for e in events]
        self.receiver = ReceiverTiming(task,self.trials,guide,self.ends) if receiver_timing else None
        rows = json.loads((guide / 'frames.json').read_text())
        self.pose = np.array([r['center_palm_mm'] + r['axis_palm'] for r in rows])
        self.loads = np.array([r['loads'][:4] for r in rows])
        self.names = ('FF2','FF3','FF4','MF2','MF3','MF4','RF2','RF3','RF4','LF2','LF3','LF4','WR1','WR2')
        self.channels = [next(i for i, (a, _) in enumerate(task.env.drive.pairs) if name == a)
                         for name in self.names]
        self.gains = np.tile([2.5, 2., 1.5], 4).tolist() + [3., 2.]

    def reset(self, task):
        self.clock = 0
        self.stage = 0
        self.event_count = 0
        self.restart_bias = np.zeros((1,38))
        self.restart_frame = -100
        self.tail = []
        self.examples = []
        self.votes = []
        self.loaded, self.released = 0, -1
        if self.learner:
            self.learner.records.clear()
            self.rng=np.random.default_rng(task.reset_seed)
        self.prior = np.zeros(len(self.channels))

    def score(self, task, progress, frames, prior_count):
        env = task.env
        target = self.pose[frames]
        actual = env.s[:, 0, :6]
        position = np.linalg.norm((actual[:, :3] - target[:, :3]) / [4., 4., 3.], axis=1)
        axis = np.sum(actual[:, 3:] * target[:, 3:], axis=1).clip(-1., 1.)
        load_delta = np.log1p(env.load[:, :4] / .06) - np.log1p(self.loads[frames] / .06)
        overlap = env.s[:, 0, 34]
        return (4. * np.exp(-.28 * position) + 2.5 * axis - .14 * np.linalg.norm(load_delta, axis=1)
                + .8 * progress.hold + .7 * progress.cross - 2. * np.maximum(0., overlap - .16) / .09
                + 36. * (progress.count > prior_count))

    def apply(self, task, progress, commands, live):
        stage=int(progress.stage[0])
        event_count=int(progress.count[0])
        if not live[0] or stage > self.through_beat or (not self.learner and event_count>self.through_beat):
            return commands
        if event_count != self.event_count:
            self.clock = self.ends[stage - 1]
            self.stage = stage
            self.event_count=event_count
            self.tail.clear()
            self.prior[:] = 0.
            self.loaded, self.released = 0, -1
            if stage==1 and event_count>=8:
                self.restart_bias=task.prev[:1]-self.strokes[self.clock-1]
                self.restart_frame=task.frame
        if self.receiver and stage in (1,2):
            self.loaded, self.released = observe_release(self.loaded,self.released,task.env.load[0,stage-1],task.frame)
        if self.clock < 15:
            result = self.strokes[self.clock:self.clock + 1]+self.restart_correction(task.frame)
            self.clock += 1
            return result.clip(-task.env.drive.params.max_travel,task.env.drive.params.max_travel)
        if not self.tail:
            self.search(task, progress)
        result, clock = self.tail.pop(0)
        self.clock = clock
        return result

    def restart_correction(self,frame):
        age=np.clip((frame-self.restart_frame)/12.,0.,1.)
        return self.restart_bias*(1.-age*age*(3.-2.*age))

    def search(self, task, progress):
        trials, p = self.trials, self.progress
        restore(trials, p, copy_from_live(task, progress))
        n = trials.env.n
        original = int(progress.count[0])
        # Candidates change release timing and antagonistic tendon strokes. The
        # completed handoff remains gated by physical contact in the execution world.
        actions=n//self.repeats
        speeds = np.resize([1., .66, 1.33, 1., 1.], actions)
        corrections = np.clip(self.rng.normal(size=(actions, len(self.channels))) * self.gains
                              + .55 * self.prior, -6., 6.)
        corrections[:3] = 0.
        corrections[3] = self.prior
        phase = int(progress.stage[0])-1
        timed = self.receiver and phase in (0,1)
        shifts = np.zeros(actions,dtype=int)
        if timed:
            shifts[-2:] = [2,-2]
            corrections[-2:] = 0.
            speeds[-2:] = 1.
        offsets = np.zeros((n, 19))
        # Rotate candidate IDs across CUDA world slots on successive repetitions.
        ids=np.concatenate([np.roll(np.arange(actions),r) for r in range(self.repeats)])
        groups=np.argsort(ids,kind='stable').reshape(actions,self.repeats)
        offsets[:, self.channels] = corrections[ids] * .001
        adjustment = np.stack((offsets, -offsets), axis=-1).reshape(n, 38)
        clock = np.full(n, float(self.clock))
        last = self.ends[int(progress.stage[0])] - 1
        merit = np.zeros(n)
        trajectory = []
        sample = sensors(task, progress, True)[0].copy()
        active = p.valid.copy()
        survived=np.zeros(n,bool)
        caught=np.zeros(n,bool)
        if timed:
            loaded = np.full(n,self.loaded)
            released = np.full(n,self.released)
            gap = self.receiver.gaps(trials.env,phase)
            release = self.receiver.release[phase]
        for k in range(5):
            frame = np.clip(np.rint(clock).astype(int), 0, last)
            reference = self.strokes[frame]
            if timed:
                reference = timed_strokes(self.strokes,frame,shifts[ids],self.receiver.channels[phase],release,last)
            cmd = (reference+self.restart_correction(task.frame+k) + adjustment * min(1., (k+1)/2.)).clip(
                -trials.env.drive.params.max_travel, trials.env.drive.params.max_travel)
            clock += speeds[ids]
            trajectory.append((cmd.copy(), np.minimum(last, np.rint(clock).astype(int))))
            trials.step_spools(cmd, active_worlds=np.flatnonzero(active))
            p.step(trials)
            valid = active & p.valid
            caught |= valid & (p.count>original)
            survived = valid | caught
            score = self.score(trials, p, frame, original)
            if timed:
                tick = task.frame+k+1
                loaded, released = observe_release(loaded,released,trials.env.load[:,phase],tick)
                relative = np.where(released>=0,tick-released,frame-release)
                next_gap = self.receiver.gaps(trials.env,phase)
                score += self.receiver.score(phase,relative,gap,next_gap)
                gap = next_gap
            merit += np.where(valid, 3. + score,
                              np.where(active, -45., 0.))
            active &= p.valid & (p.count == original)
            if not active.any():
                break
        feat=ensemble_features(merit[groups],survived[groups],caught[groups],corrections)
        if self.learner:
            e=task.env
            context=[float(progress.stage[0]==2),abs(e.s[0,0,5]),min(1.,np.max(e.load[0,:4])/2.),
                     np.clip((task.frame-progress.last[0])/35.,0.,2.)]
            data=np.column_stack((feat,np.broadcast_to(context,(actions,4))))
            agent=self.learner
            x=agent.torch.from_numpy(data.clip(-10,10).astype(np.float32))
            with agent.torch.no_grad():
                dist,value=agent.net(x[None])
                action=dist.sample() if agent.training else dist.mode
                choice=int(action.item())
                if agent.training:
                    agent.records.setdefault(0,[]).append([x,choice,dist.log_prob(action).item(),value.item(),
                                                           0.,0,agent.torch.empty(0)])
        elif self.repeats==1:
            choice=int(np.argmax(merit-.015*np.linalg.norm(corrections,axis=1)))
        else:
            choice=int(np.argmax(1.8*feat[:,0]+feat[:,1]+1.5*feat[:,3]+2.*feat[:,4]-.1*feat[:,5]))
        self.votes.append(dict(frame=task.frame,events=original,choice=choice,
                               survivors=survived[groups].sum(1).tolist(),receipts=caught[groups].sum(1).tolist(),
                               lower_score=np.quantile(merit[groups],.25,axis=1).tolist()))
        if timed:
            self.votes[-1].update(receiver_shift_frames=int(shifts[choice]),donor_release_frame=int(self.released))
        self.prior = corrections[choice].copy()
        self.examples.append((sample, self.prior.copy(), speeds[choice], task.frame, self.clock, original))
        # All replicas of a candidate were given exactly the same motor program.
        slot=groups[choice,0]
        self.tail = [(cmd[slot:slot + 1].copy(), int(next_clock[slot]))
                     for cmd, next_clock in trajectory[:2]]

    def save(self, folder):
        if self.examples:
            x, corr, speed, frame, tick, stage = zip(*self.examples, strict=True)
            np.savez_compressed(Path(folder) / 'dorsal_training_examples.npz', observation=x,
                                correction_mm=corr, rate=speed, frame=frame, reference_frame=tick,
                                stage=stage, tendon_pairs=self.names)
