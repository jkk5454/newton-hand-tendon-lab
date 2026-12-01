"""Adjust both loaded pads before the first dorsal flip through differential cable travel."""
import json

import numpy as np
from scipy.spatial.transform import Rotation
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors


class PinchSeat:
    def __init__(self, task, recording):
        from coin_winch_gpu_path_ppo import LoadedSurfaces

        rows = json.loads((recording / 'frames.json').read_text())
        audit = json.loads((recording / 'audit.json').read_text())
        events = audit['events']
        if [e['event'] for e in events[:2]] != ['initial_FF_MF', 'out_MF_RF']:
            raise ValueError('A measured initial pinch and first flip are required')
        first, catch = [e['frame'] for e in events[:2]]
        self.first_frame = first
        self.start_position = np.array(rows[first-1]['center_palm_mm'])
        self.reference = np.array([r['center_palm_mm'] for r in rows[:catch]])
        measured = np.array([r['loads'][:2] for r in rows[:catch]])
        held = np.min(measured, axis=1) >= .15
        # Start after five sustained, loaded control frames. Stop when the index lets go.
        dwell = np.convolve(held.astype(int), np.ones(5, dtype=int), mode='valid')
        ends = np.flatnonzero((dwell == 5) & (np.arange(len(dwell)) + 5 >= first))
        if not len(ends):
            raise ValueError('The reference has no sustained loaded opening')
        self.start_frame = int(ends[0]) + 5
        unloaded = np.flatnonzero(measured[self.start_frame:, 0] < .03)
        if not len(unloaded):
            raise ValueError('The recorded index never releases during its first flip')
        self.release_frame = self.start_frame + int(unloaded[0]) + 1
        self.surfaces = LoadedSurfaces(task, ('FF', 'MF'))
        self.reset(task)

    def reset(self, task):
        self.applied = np.zeros((task.env.n, len(task.pairs)))
        self.peak_mm = np.zeros(task.env.n)

    def reference_frame(self, t, progress):
        # Each palm-side return starts a new dorsal beat. Its initial position can
        # differ from the first grip, so replay the measured displacement from it.
        return np.where(progress.count == 1, t.frame, t.frame - progress.last + self.first_frame)

    def target(self, progress, frames):
        positions = self.reference[np.clip(frames - 1, 0, len(self.reference)-1)]
        return positions + np.where((progress.count > 1)[:, None], progress.origin - self.start_position, 0.)

    def apply(self, t, progress, commands, live, gain):
        e = t.env
        desired = np.zeros_like(self.applied)
        gain = np.broadcast_to(gain, (e.n,))
        frames = self.reference_frame(t, progress)
        active = (live & (progress.stage == 1) & ~progress.cross & (gain != 0)
                  & (e.load[:, :2].min(1) >= .12) & (frames >= self.start_frame) & (frames < self.release_frame))
        if active.any():
            target = self.target(progress, frames)
            for w in np.flatnonzero(active):
                pose = e.q[w]
                palm = Rotation.from_quat(pose[e.palm, 3:])
                face = e.s[w, 0, 3:6]
                # Translate along the disk plane. The solver determines the resulting clamp force.
                error = target[w] - e.s[w, 0, :3]
                shift = (error - face * (error @ face)) * .001
                shift *= min(1., .003 / max(np.linalg.norm(shift), 1.e-12))
                shift = palm.apply(shift) * gain[w]
                delta = np.zeros(len(t.names))
                for children, origin, axis, tip, hand in self.surfaces.digits.values():
                    body = pose[children]
                    rotation = Rotation.from_quat(body[:, 3:])
                    _, jac = self.surfaces.point_jacobian(body, pose[tip, :3],
                        body[:, :3] + rotation.apply(origin), rotation.apply(axis), pose[e.coin, :3])
                    angles = jac.T @ np.linalg.solve(jac @ jac.T + .006**2 * np.eye(3), shift)
                    delta[hand] = np.r_[angles, angles[-1]].clip(-.24, .24)
                a, b = t.pairs.T
                desired[w] = t.radius * (delta[a] + np.where(b >= 0, delta[b], 0.))
        self.applied[live] += (desired[live].clip(-.002, .002) - self.applied[live]).clip(-.00045, .00045)
        correction = np.stack((self.applied, -self.applied), axis=-1).reshape(commands.shape)
        limit = e.drive.params.max_travel
        output = np.clip(commands + correction, -limit, limit)
        self.peak_mm = np.maximum(self.peak_mm, np.max(np.abs(output - commands), axis=1) * 1000.)
        return output


class PinchSeatPolicy(Selector):
    gains = np.array([0., .5, 1., 3.])
    extra_observations = 4

    def __init__(self, torch, net, training, task, guide):
        super().__init__(torch, net, training, gamma=.998, gae_lambda=.997)
        self.seat = PinchSeat(task, guide)

    def reset(self, t):
        self.seat.reset(t)
        self.choose_after = np.zeros(t.env.n, int)
        self.count = np.full(t.env.n, -1)
        self.option = np.zeros(t.env.n, int)
        self.log = [[] for _ in range(t.env.n)]
        self.records.clear()

    def apply(self, t, p, commands, live):
        frames = self.seat.reference_frame(t, p)
        ids = np.flatnonzero(live & (p.stage == 1) & ~p.cross & (frames >= self.seat.start_frame)
                             & (frames < self.seat.release_frame) & (t.env.load[:, :2].min(1) >= .12)
                             & ((self.count != p.count) | (t.frame >= self.choose_after)))
        if len(ids):
            error = self.seat.target(p, frames)[ids] - t.env.s[ids, 0, :3]
            context = np.column_stack((error / 3., (frames[ids] - self.seat.start_frame) / 30.))
            obs = np.column_stack((sensors(t, p, True)[ids], context))
            x = self.torch.from_numpy(obs.clip(-10., 10.).astype(np.float32))
            with self.torch.no_grad():
                dist, value = self.net(x)
                action = dist.sample() if self.training else dist.mode
                logp = dist.log_prob(action)
            self.option[ids] = action.numpy()
            self.choose_after[ids] = t.frame + 8
            self.count[ids] = p.count[ids]
            for j, w in enumerate(ids):
                self.log[w].append([int(t.frame), int(p.count[w]), int(action[j])])
                if self.training:
                    self.records.setdefault(w, []).append([x[j], int(action[j]), logp[j].item(),
                        value[j].item(), 0., 0, self.torch.empty(0)])
        return self.seat.apply(t, p, commands, live, self.gains[self.option])


class RingLead(PinchSeat):
    """Bring the unloaded receiving ring finger nearer before the index releases."""
    def __init__(self, task, recording):
        from coin_winch_gap_sensor import DorsalGapSensor
        super().__init__(task, recording)
        e = task.env
        self.sensor = DorsalGapSensor(e.model, e.n, digits=('RF',))
        joints = [e.joints['RF' + n] for n in '4321']
        self.children = e.model.joint_child.numpy()[joints]
        frame = e.model.joint_X_c.numpy()[joints]
        self.origin = frame[:, :3]
        axes = e.model.joint_axis.numpy()[e.model.joint_qd_start.numpy()[joints]]
        self.axis = Rotation.from_quat(frame[:, 3:]).apply(axes)
        self.pair = [next(i for i, (a, _) in enumerate(e.drive.pairs) if a == 'RF' + s) for s in '432']

    def apply(self, t, progress, commands, live, gain):
        e = t.env
        links = self.sensor.links(e.state.body_q, e.state.body_qd)[:, 0]
        near = np.argmin(links[:, :, 0], axis=1)
        ids = np.arange(e.n)
        self.reading = links[ids, near]
        witness = self.sensor.witness.numpy()[ids, near]
        desired = np.zeros_like(self.applied)
        phase = self.reference_frame(t, progress)
        gap = self.reading[:, 0]
        # Begin during the final eight loaded frames. Retire corrections once the
        # ring makes contact or the disk approaches faster than the moving pad.
        active = (live & (progress.stage == 1) & ~progress.cross & (gain > 0)
                  & (phase >= self.release_frame - 8) & (phase < self.release_frame + 4)
                  & (gap > .009) & (self.reading[:, 1] < .16) & (e.load[:, 2] < .012))
        for w in np.flatnonzero(active):
            body = e.q[w, self.children]
            rot = Rotation.from_quat(body[:, 3:])
            point, normal = witness[w]
            gradient = np.cross(rot.apply(self.axis), point - body[:, :3] - rot.apply(self.origin)) @ normal
            # RF3, RF2, RF1 are the three measured phalanges. A proximal
            # witness is immobile under the distal joints.
            gradient[2+near[w]:] = 0.
            g = np.r_[gradient[:2], gradient[2:].sum()]
            advance = min(gap[w] - .009, .004) * gain[w]
            dq = np.clip(advance*g/(g@g+.007**2), -.35, .35)
            desired[w, self.pair] = dq*t.radius[self.pair]*[1.,1.,2.]
        self.applied[live] += (desired[live].clip(-.003,.003)-self.applied[live]).clip(-.00065,.00065)
        corr = np.stack((self.applied,-self.applied),axis=-1).reshape(commands.shape)
        limit = e.drive.params.max_travel
        out = np.clip(commands+corr,-limit,limit)
        self.peak_mm = np.maximum(self.peak_mm,np.max(np.abs(out-commands),axis=1)*1000.)
        return out


def summarize_pairs(reference, release, results, offsets, gains):
    """Compare the same reset offsets; report the denominator at each sampled frame."""
    gains = np.asarray(gains, dtype=float)
    width = len(np.unique(gains))
    if len(results) != len(gains) or len(results) % width or 0. not in gains:
        raise ValueError('Use complete groups containing a zero-gain control')
    summary = {}
    values = {g: [] for g in np.unique(gains)}
    for begin in range(0, len(results), width):
        take = slice(begin, begin+width)
        if not np.all(np.asarray(offsets)[take] == offsets[begin]) or len(set(gains[take])) != width:
            raise ValueError('Paired controls must have the same original coin offset')
        for gain, result in zip(gains[take], results[take], strict=True):
            trace = {v['frame']: v for v in result['approach']}
            loaded = trace.get(release-1)
            error = None
            if loaded is not None:
                face = np.asarray(loaded['axis'])
                delta = np.asarray(loaded['center_mm']) - reference[release-2]
                error = float(np.linalg.norm(delta - face*(delta@face)))
            receiver = trace.get(release+3)
            values[gain].append((error, receiver['ring_gap_mm'] if receiver else None,
                                 len(result['events']), result['max_seating_travel_mm']))
    for gain, rows in values.items():
        data = {}
        for k, label in enumerate(('disk_plane_error_before_release_mm','ring_gap_100ms_after_release_mm')):
            measured = [r[k] for r in rows if r[k] is not None]
            differences = [r[k]-c[k] for r,c in zip(rows,values[0.],strict=True)
                           if r[k] is not None and c[k] is not None]
            data[label] = dict(observed=len(measured),median=float(np.median(measured)) if measured else None,
                               paired_with_control=len(differences),
                               median_paired_delta=float(np.median(differences)) if differences else None)
        summary[str(gain)] = dict(worlds=len(rows), first=sum(r[2]>=2 for r in rows),
                                  second=sum(r[2]>=3 for r in rows),peak_correction_mm=max(r[3] for r in rows),**data)
    return summary
