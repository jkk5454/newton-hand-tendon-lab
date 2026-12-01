"""Measure the last palmar-to-dorsal handoff from a physical Newton index receipt."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_cycle import restore, sensors
from coin_winch_choice_ppo import Selector
from coin_winch_gpu_successor_ppo import boundary
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion_search import Progress
from coin_winch_ppo import write


def reference_returns(recording, labels, *, approach=False):
    events = json.loads((recording / 'audit.json').read_text())['events']
    with np.load(recording / 'rollout.npz') as archive:
        if archive['cable_labels'].tolist() != labels:
            raise ValueError('Reference and Newton cable ordering differ')
        motor = archive['motor_m']
    start, finish = ('palmar_carry', 'index_receives') if approach else ('index_receives', 'return_FF_MF')
    return [motor[a['frame'] - 1:b['frame']].copy() for a, b in zip(events, events[1:])
            if a['event'] == start and b['event'] == finish]


def return_command(reference, age, incoming, mode):
    index = min(age, len(reference) - 1)
    anchor = incoming - reference[0]
    if mode == 'relative':
        return reference[index] + anchor
    if mode == 'blend':
        # Remove the offset over twelve frames without a step in tendon length.
        u = min(age / 12., 1.)
        return reference[index] + (1. - u * u * (3. - 2. * u)) * anchor
    if mode == 'absolute':
        return reference[index]
    raise ValueError(mode)


def limited(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1.e-12))


def middle_pad_target(offset,axis,forward):
    """Guide a centerline outside the coin rim before crossing to its far face."""
    height=offset@axis
    radial=offset-height*axis
    radius=np.linalg.norm(radial)
    if height>-.004:
        direction=radial if radius>.001 else forward-axis*(forward@axis)
        if np.linalg.norm(direction)<1.e-7:
            direction=np.cross(axis,np.eye(3)[np.argmin(np.abs(axis))])
        direction=direction/max(np.linalg.norm(direction),1.e-9)
        if height>0 and radius<.018:
            return .019*direction+max(.005,height)*axis
        return .019*direction-.0065*axis
    return limited(radial,.007)-.0065*axis


def supported_opposition(env):
    s=env.s[:,0]
    opposed=np.where(s[:,4]<0.,np.minimum(env.negative[:,0],env.positive[:,1]),
                     np.minimum(env.positive[:,0],env.negative[:,1]))
    occupied=(env.bits[:,0,:,0]&3)==3
    return opposed,(occupied.sum(axis=1)>=(env.substeps+7)//8)


class ReturnPads:
    """Translate the loaded thumb/index pads and roll the disk toward the middle finger."""
    digits = ('FF', 'MF', 'TH')
    groups = (0, 1, 4)

    def __init__(self, task):
        e = task.env
        joints = np.array([[e.joints[d + n] for n in '4321'] for d in self.digits])
        self.hand = [[task.names.index(d + n) for n in '4321'] for d in self.digits]
        self.children = e.model.joint_child.numpy()[joints]
        local = e.model.joint_X_c.numpy()[joints]
        self.pivots = local[:, :, :3]
        dofs = e.model.joint_qd_start.numpy()[joints]
        axes = e.model.joint_axis.numpy()[dofs].reshape(-1, 3)
        self.axes = Rotation.from_quat(local[:, :, 3:].reshape(-1, 4)).apply(axes).reshape(3, 4, 3)
        self.tips = [e.ids[d + '1_tip'] for d in self.digits]

    @staticmethod
    def pad(body, tip, center, pivots, axes):
        nodes = np.vstack((body[-3:, :3], tip))
        segments = np.diff(nodes, axis=0)
        fraction = np.sum((center - nodes[:-1]) * segments, axis=1) / np.maximum(1.e-12, (segments**2).sum(1))
        points = nodes[:-1] + np.clip(fraction, 0, 1)[:, None] * segments
        link = np.argmin(np.linalg.norm(points - center, axis=1))
        point = points[link]
        rot = Rotation.from_quat(body[:, 3:])
        jac = np.cross(rot.apply(axes), point - body[:, :3] - rot.apply(pivots)).T
        jac[:, link + 2:] = 0.
        return point, jac

    def differential(self, task, w, speed, rotate, engage_middle, *, seated=None):
        env = task.env
        pose = env.q[w]
        center = pose[env.coin, :3]
        palm = Rotation.from_quat(pose[env.palm, 3:])
        pads = [self.pad(pose[child], pose[tip, :3], center, pivots, axes)
                for child, tip, pivots, axes in zip(self.children, self.tips, self.pivots, self.axes, strict=True)]
        s = env.s[w, 0]
        axis = palm.apply(s[3:6])
        if (pads[0][0] - center) @ axis < 0:
            axis = -axis
        to_index = palm.apply([0., 1., 0.])
        turn = rotate * np.cross(axis, to_index)
        # Palm-frame target lies in the measured dorsal FF/MF restart region.
        travel = palm.apply(limited((np.array([148., 22., 8.]) - s[:3]) * .001, speed))
        if seated is False:
            travel=np.zeros(3)
        release = (min(env.load[w, :2]) >= .012 and abs(s[5]) < .26 and s[39] <= 2.)
        dq = np.zeros(len(task.names))
        for i, (point, jac) in enumerate(pads):
            if i == 1 and not engage_middle:
                continue
            side = 1. if i == 0 else -1.
            offset = point - center
            tangent = limited(offset - axis * (offset @ axis), .007)
            # Use a shaft-radius allowance when locating the side of a phalanx.
            desired = center + tangent + side * .006 * axis
            if seated is False and i==1:
                desired=center+middle_pad_target(offset,axis,palm.apply([1.,0.,0.]))
            approach = limited(desired - point, .003)
            pressure = env.load[w, self.groups[i]]
            normal = side * axis * np.clip((pressure - .18) * .002, -.001, .002)
            shift = travel + np.cross(turn, offset) + approach + normal
            if i == 1 and pressure < .012:
                shift = limited(desired - point, max(.003, speed)) + .3 * travel
            if i == 2 and release:
                shift = side * axis * .004
            elif i==2 and seated:
                shift=side*axis*.0015
            # The distal pair is driven by a common cable on FF and MF.
            if i < 2:
                jac = np.column_stack((jac[:, :2], jac[:, 2:].sum(1)))
            step = jac.T @ np.linalg.solve(jac @ jac.T + .007**2 * np.eye(3), shift)
            dq[self.hand[i]] = np.clip(np.r_[step, step[-1]] if i < 2 else step, -.30, .30)
        a, b = task.pairs.T
        return task.radius * (dq[a] + np.where(b >= 0, dq[b], 0.))


def grip_potential(env, *, lateral_face=False):
    """Reward physically supported elevation and roll; freely falling poses earn zero."""
    s = env.s[:, 0]
    bits = env.bits[:, 0, :, 0]
    shared = np.mean(((bits & 1) != 0) & ((bits & 18) != 0), axis=1)
    positive, negative = env.positive, env.negative
    opposed = np.where(s[:, 4] < 0., np.minimum(negative[:, 0], positive[:, 1]),
                      np.minimum(positive[:, 0], negative[:, 1]))
    lift = np.clip((46. - s[:, 39]) / 44., 0., 1.)
    turn = np.clip((1. - np.abs(s[:, 5])) / .74, 0., 1.)
    if lateral_face:
        # A forward-facing edge can be perfectly upright while still presenting
        # neither coin face to the two opposing finger pads.
        lateral = np.clip(np.abs(s[:, 4]) / .75, 0., 1.)
        turn *= lateral
        opposed = opposed * (.25 + .75 * lateral)
    return np.minimum(1., 2. * shared) * (
        lift + .6 * turn + .5 * np.minimum(1., opposed / .025) + lift * turn)


class RegripPolicy(Selector):
    # Old whole-cycle output, held incoming winches, measured reference strokes,
    # and three choices of physical pad transport selected from contact feedback.
    options = 9
    extra_features = 3

    def __init__(self, torch, net, training, task, references, approaches):
        super().__init__(torch, net, training, gamma=.998, gae_lambda=.997)
        if len(references) < 7 or len(approaches) < 7:
            raise ValueError('The return controller uses verified receipts from seven reference laps')
        self.references, self.approaches = references, approaches
        self.pads = ReturnPads(task)
        self.receivers = np.array([name.startswith(('FF', 'MF')) for name in task.env.drive.labels])

    def reset(self, task):
        n = task.env.n
        self.count = np.full(n, -1)
        self.follow = np.zeros(n, int)
        self.entry = np.zeros(n, int)
        self.option = np.zeros(n, int)
        self.anchor = task.prev.copy()
        self.offset = np.zeros((n, 19))
        self.potential = np.zeros(n)
        self.shaping = np.zeros(n)
        self.best_hold = np.zeros(n, int)
        self.best_roll = np.zeros(n)
        self.shared_steps = np.zeros(n, int)
        self.best_depth = np.full(n, np.inf)
        self.records.clear()
        self.log = [[] for _ in range(n)]

    def apply(self, task, p, commands, live, forced=None):
        active = live & np.isin(p.stage, (6, 7))
        if not active.any():
            return commands
        entering = active & (p.count != self.count)
        if entering.any():
            self.entry[entering] = task.frame
            self.follow[entering] = task.frame
            self.anchor[entering] = task.prev[entering]
            self.count[entering] = p.count[entering]
            self.offset[entering] = 0.
            self.potential[entering] = grip_potential(task.env)[entering]
        ids = np.flatnonzero(active & (task.frame >= self.follow))
        if len(ids) and forced is None:
            extra = np.column_stack((p.stage == 6, task.env.s[:, 0, 39] / 40.,
                                     (task.frame - self.entry) / 40.))
            features = np.column_stack((sensors(task, p, True)[ids], extra[ids]))
            x = self.torch.from_numpy(features.clip(-10, 10).astype(np.float32))
            with self.torch.no_grad():
                dist, value = self.net(x)
                action = dist.sample() if self.training else dist.mode
                lp = dist.log_prob(action)
            self.option[ids] = action.numpy()
            for j, w in enumerate(ids):
                self.log[w].append([task.frame, int(p.stage[w]), int(action[j])])
                if self.training:
                    self.records.setdefault(w, []).append([x[j], int(action[j]), lp[j].item(),
                        value[j].item(), 0., 0, self.torch.empty(0)])
        elif len(ids):
            self.option[ids] = forced[ids]
        self.follow[ids] = task.frame + 6
        result = commands.copy()
        for w in np.flatnonzero(active):
            opt = self.option[w]
            if opt == 0:
                continue
            age = task.frame - self.entry[w] + 1
            before_index = p.stage[w] == 6
            if opt < 4 or opt >= 7:
                self.offset[w] = 0.
                tapes = self.approaches if before_index else self.references
                lap = {7: 6, 8: 4}.get(opt, 0)
                mode = {2: 'relative', 3: 'blend', 7: 'absolute', 8: 'relative'}.get(opt)
                stroke = self.anchor[w] if mode is None else return_command(tapes[lap], age, self.anchor[w], mode)
            else:
                slow = opt == 4
                step = self.pads.differential(task, w, .001 if slow else .004, .07 if slow else .19, opt != 6)
                self.offset[w] = np.clip(self.offset[w] + np.clip(step, -.0015, .0015), -.017, .017)
                stroke = self.anchor[w] + np.column_stack((self.offset[w], -self.offset[w])).ravel()
            if before_index:
                # Preserve the ongoing thumb-supported carry, pre-shape the receiving digits.
                result[w, self.receivers] = stroke[self.receivers]
            else:
                result[w] = stroke
        return result.clip(-task.env.drive.params.max_travel, task.env.drive.params.max_travel)

    def after_step(self, task, p, before, live):
        active = live & (before > 0) & np.isin((before - 1) % 7, (5, 6))
        self.shaping.fill(0.)
        if active.any():
            potential = np.where(p.valid, grip_potential(task.env), 0.)
            self.shaping[active] = 3. * (potential[active] - self.potential[active])
            self.potential[active] = potential[active]
            returning = active & p.valid & ((before - 1) % 7 == 6)
            if returning.any():
                e = task.env
                held = np.where(p.count > before, 7, p.hold)
                self.best_hold[returning] = np.maximum(self.best_hold[returning], held[returning])
                shared = ((e.bits[:, 0, :, 0] & 3) == 3).sum(1)
                self.shared_steps[returning] = np.maximum(self.shared_steps[returning], shared[returning])
                supported = returning & (shared >= (e.substeps + 7) // 8)
                self.best_depth[supported] = np.minimum(self.best_depth[supported], e.s[supported, 0, 39])
                self.best_roll[supported] = np.maximum(self.best_roll[supported], np.abs(e.s[supported, 0, 4]))

    def diagnostics(self):
        return dict(return_hold_frames=self.best_hold.tolist(), shared_index_middle_substeps=self.shared_steps.tolist(),
                    best_shared_depth_mm=[float(d) if np.isfinite(d) else None for d in self.best_depth],
                    best_shared_lateral_normal=self.best_roll.tolist())


def readings(task, progress, world):
    env = task.env
    s = env.s[world, 0]
    parity = s[4] < 0
    ff, mf = ((env.negative[world, 0], env.positive[world, 1]) if parity else
              (env.positive[world, 0], env.negative[world, 1]))
    return dict(frame=task.frame, center_mm=s[:3].tolist(), normal=s[3:6].tolist(),
                depth_mm=float(s[39]), lane=float(s[38]), opposed_N=float(min(ff, mf)),
                loads_N=env.load[world].tolist(), overlap_mm=float(s[34]),
                unsupported_ms=float(progress.gap[world] * env.dt * 1000),
                valid=bool(progress.valid[world]), held=int(progress.hold[world]),
                events=int(progress.count[world]))


def run(args):
    state = boundary(args.start)
    if int(state[2]['count'][0]) != 7 or not state[2]['valid'][0]:
        raise ValueError('Start from a qualified index receipt in a live first return')
    # Schema checks in restore_rollin require identical backend, gravity and substeps.
    with np.load(args.recording / 'rollout.npz') as archive:
        labels = archive['cable_labels'].tolist()
    references = reference_returns(args.recording, labels)
    cases = [('hold', 0)] + [(mode, lap) for lap in range(len(references))
                             for mode in ('absolute', 'relative', 'blend')]
    if args.pad_transport:
        cases = [('pad_option', option) for option in (1, 2, 3, 4, 5, 6)] * 2
    task = MatchedTask(args.recording, len(cases))
    if labels != task.env.drive.labels:
        raise ValueError('Reference and Newton cable ordering differ')
    task.reset(args.seed)
    p = Progress(task)
    restore(task, p, state)
    if args.pad_transport:
        controller = RegripPolicy(None, None, False, task, references,
                                  reference_returns(args.recording, labels, approach=True))
        controller.reset(task)
        options = np.array([option for _, option in cases])
    task.landing_directory = args.output / 'training_boundaries'
    incoming = task.prev.copy()
    history = [[readings(task, p, w)] for w in range(len(cases))]
    live = p.valid.copy()
    for age in range(1, args.frames + 1):
        ids = np.flatnonzero(live)
        if not len(ids):
            break
        strokes = incoming.copy()
        if args.pad_transport:
            strokes = controller.apply(task, p, strokes, live, forced=options)
        else:
            for w in ids:
                mode, lap = cases[w]
                if mode != 'hold':
                    strokes[w] = return_command(references[lap], age, incoming[w], mode)
        limit = task.env.drive.params.max_travel
        task.step_spools(strokes.clip(-limit, limit), active_worlds=ids)
        p.step(task)
        for w in ids:
            history[w].append(readings(task, p, w))
            if p.valid[w] and p.count[w] >= 8:
                task.save_landing(p, w)
        live &= p.valid & (p.count == 7)
    rows = []
    for (mode, lap), trace in zip(cases, history, strict=True):
        valid = [entry for entry in trace if entry['valid']]
        rows.append(dict(mode=mode, reference_lap=lap + 1 if mode not in ('hold', 'pad_option') else None,
                         pad_option=lap if mode == 'pad_option' else None,
                         returned=trace[-1]['events'] >= 8, final=trace[-1],
                         best_depth_mm=min(row['depth_mm'] for row in valid),
                         max_opposed_N=max(row['opposed_N'] for row in valid), trace=trace))
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / 'experiment.json', dict(start=str(args.start), recording=str(args.recording),
          conditional=True, seed=args.seed, backend=task.backend, gravity_m_s2=task.env.gravity_m_s2,
          coin_input_N=task.env.coin_input_peak, direct_servo_force=task.env.servo_force_peak, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('start', 'recording', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--frames', type=int, default=240)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--pad-transport', action='store_true')
    run(parser.parse_args())
