"""Search for a return-grip teaching trajectory with Newton GPU spool lookahead."""
import argparse
import json
from pathlib import Path

import numpy as np

from coin_winch_cycle import restore
from coin_winch_gap_sensor import DorsalGapSensor
from coin_winch_gpu_successor_ppo import boundary
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion import drive_frame, write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_return_grip import ReturnPads, grip_potential, readings, reference_returns, return_command, supported_opposition


def copy_from_live(task, progress):
    snapshot = task.snapshot(progress, 0)
    state = {k[9:]: v for k, v in snapshot.items() if k.startswith('progress_')}
    return task.frame, snapshot, state


class ReturnStroke:
    def __init__(self, task, returns, approaches):
        self.task = task
        self.tapes = {6: approaches, 7: returns}
        self.pairs = [next(k for k, (a, _) in enumerate(task.env.drive.pairs) if a == name)
                      for name in ('FF4','FF3','FF2','MF4','MF3','MF2','TH4','TH3','TH2','WR1','WR2')]

    def sample(self, p, entries, anchors, modes, offsets):
        task = self.task
        cmd = anchors.copy()
        for w, mode in enumerate(modes):
            if mode and p.stage[w] in self.tapes:
                tape = self.tapes[p.stage[w]][(6, 4, 0)[mode - 1]]
                style = ('absolute', 'relative', 'blend')[mode - 1]
                cmd[w] = return_command(tape, task.frame - entries[w] + 1, anchors[w], style)
        corr = np.zeros((len(modes), 19))
        corr[:, self.pairs] = offsets * .001
        delta = np.stack((corr, -corr), axis=-1).reshape(cmd.shape)
        return np.clip(cmd + delta, -task.env.drive.params.max_travel, task.env.drive.params.max_travel)


def quality(task, prog, gap_sensor, *, lateral_face=False):
    env = task.env
    s = env.s[:, 0]
    gaps = gap_sensor.readings(env.state.body_q, env.state.body_qd)[:, :, 0]
    # Clearance only helps when at least one finger supports the free disk.
    support = ((env.bits[:, 0, :, 0] & 31) != 0).mean(1)
    near = np.exp(-gaps.max(1) / .009)
    centered = np.exp(-np.linalg.norm(s[:, :3] - [148., 22., 8.], axis=1) / 45.)
    excess_load = np.maximum(0., np.max(env.load, axis=1) - 5.)
    return (grip_potential(env, lateral_face=lateral_face) * 4. + support * (1.6 * near + centered)
            + .6 * prog.hold - .6 * np.log1p(excess_load)
            - .4 * np.square(np.clip(s[:, 34] / .25, 0., 2.)))


def run(a):
    start = boundary(a.start)
    if int(start[2]['count'][0]) not in (6, 7):
        raise ValueError('Select a measured palmar carry or index receipt')
    actual = MatchedTask(a.recording, 1, ordered_contact_rows=a.ordered_contact_rows)
    trials = MatchedTask(a.recording, a.worlds, ordered_contact_rows=a.ordered_contact_rows)
    actual.reset(a.seed)
    trials.reset(a.seed)
    progress = Progress(actual)
    restore(actual, progress, start)
    proposal_progress = Progress(trials)
    labels = actual.env.drive.labels
    tapes = reference_returns(a.recording, labels), reference_returns(a.recording, labels, approach=True)
    sampler = ReturnStroke(trials, *tapes)
    ongoing=None
    if a.ongoing_spools:
        with np.load(a.ongoing_spools) as z:
            parent=boundary(Path(z['source'].item()))
            ongoing=z['motor_m'].copy()
            if z['cable_labels'].tolist()!=labels or not (parent[0]<start[0]<parent[0]+len(ongoing)):
                raise ValueError('Late recovery needs the matching uninterrupted upstream reel sequence')
        for key in ('model_hash','reset_offset_mm','gravity_m_s2','substeps'):
            if not np.array_equal(parent[1][key],start[1][key]):raise ValueError(f'Upstream receipt differs in {key}')
        for key in ('count','last','origin','face'):
            if not np.array_equal(parent[2][key],start[2][key]):raise ValueError(f'Return state lacks its original {key}')
        np.testing.assert_allclose(ongoing[start[0]-parent[0]-1],start[1]['previous'],atol=1.e-7,rtol=0.)
    pads = ReturnPads(trials) if a.align_return_faces else None
    middle_channels=np.array([name.startswith('MF') for name in labels])
    index_channels=np.array([name.startswith('FF') for name in labels])
    sensor = DorsalGapSensor(trials.env.model, a.worlds, digits=('FF', 'MF'))
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(exist_ok=True, parents=True)
    actual.landing_directory = a.output / 'training_boundaries'
    trace = [readings(actual, progress, 0)]
    choices, motors = [], []
    measured, frames, events = [], [], []
    if a.record:
        actual.initial_poses = actual.env.q.copy()
        initial_load = actual.env.load[0].tolist()
        initial_tension = float(actual.env.drive.tension.numpy()[0].max())
    entry, anchor = actual.frame, actual.prev.copy()
    prior_mode, prior_offset = 1, np.zeros(len(sampler.pairs))

    def execute(command):
        nonlocal entry, anchor
        old = int(progress.count[0])
        actual.step_spools(command)
        progress.step(actual)
        motors.append(actual.prev[0].copy())
        trace.append(readings(actual, progress, 0))
        if a.record:
            measured.append(drive_frame(actual, 0, np.zeros(38), np.array(-1)))
            frames.append(dict(actual.env.last_rows[0], frame=len(motors), source_frame=actual.frame))
        advanced = bool(progress.valid[0] and progress.count[0] > old)
        if advanced:
            actual.save_landing(progress, 0)
            events.append(dict(event='index_receives' if old==6 else 'return_FF_MF',
                               frame=len(motors), source_frame=actual.frame))
            entry, anchor = actual.frame, actual.prev.copy()
        return advanced

    prefix_result = None
    if a.prefix:
        reference = json.loads((a.prefix/'experiment.json').read_text())
        with np.load(a.prefix/'spools.npz') as z:
            strokes = z['motor_m']
            if (Path(str(z['source'])).resolve()!=a.start.resolve() or z['cable_labels'].tolist()!=labels
                    or reference['backend']!=actual.backend or len(reference['trace'])!=len(strokes)+1
                    or reference['gravity_m_s2']!=actual.env.gravity_m_s2 or len(strokes)>=a.frames):
                raise ValueError('Resume from the same measured grip with matching tendon strokes and gravity')
        prefix_result = dict(source=str(a.prefix),available_frames=len(strokes),executed_frames=0,
                             max_center_error_mm=0.,max_normal_error_deg=0.)
        for i,cmd in enumerate(strokes,1):
            advanced=execute(cmd[None])
            nominal=reference['trace'][i]
            center_error=float(np.linalg.norm(np.subtract(trace[-1]['center_mm'],nominal['center_mm'])))
            dot=np.dot(trace[-1]['normal'],nominal['normal'])
            normal_error=float(np.degrees(np.arccos(np.clip(dot,-1.,1.))))
            prefix_result.update(executed_frames=i,max_center_error_mm=max(prefix_result['max_center_error_mm'],center_error),
                                 max_normal_error_deg=max(prefix_result['max_normal_error_deg'],normal_error))
            if not progress.valid[0] or advanced or center_error>.75 or normal_error>4.:
                break
        print('Prefix integrated',prefix_result,flush=True)

    while progress.valid[0] and progress.count[0]<8 and len(motors)<a.frames:
        restore(trials, proposal_progress, copy_from_live(actual, progress))
        entries = np.full(a.worlds, entry)
        anchors = np.repeat(anchor, a.worlds, axis=0)
        modes = np.arange(a.worlds) % 4
        offsets = rng.normal(size=(a.worlds, len(sampler.pairs))) * [2., 3., 4., 2., 3., 4., 2., 2., 2., 5., 4.]
        offsets[4:] += prior_offset * .65
        offsets[:4] = 0.
        if a.worlds > 4:
            modes[4], offsets[4] = prior_mode, prior_offset
        offsets = offsets.clip(-9., 9.)
        if ongoing is not None:
            modes[:]=0
            offsets=np.clip(offsets*.35,-2.,2.)
            offsets[0]=0.
        counts = proposal_progress.count.copy()
        merit = np.zeros(a.worlds)
        recorded = []
        predicted_centers = []
        alive = proposal_progress.valid.copy()
        used_pads = np.zeros(a.worlds,bool)
        for tick in range(a.horizon):
            cmd = sampler.sample(proposal_progress, entries, anchors, modes, offsets)
            if ongoing is not None:
                # Sample from the same physical action clock, including on replanning.
                reference=ongoing[min(trials.frame-parent[0],len(ongoing)-1)]
                cmd=(cmd-anchors+reference).clip(-trials.env.drive.params.max_travel,trials.env.drive.params.max_travel)
                cmd[0]=reference
            if pads is not None:
                # Keep the same baseline candidates and compare three closed-loop
                # motions from the loaded spools in these prediction worlds.
                for w in range(5,min(8,a.worlds)):
                    if not alive[w] or proposal_progress.stage[w] != 7:
                        continue
                    used_pads[w] = True
                    fast = w != 5
                    step = pads.differential(trials,w,.003 if fast else .001,
                                             .17 if fast else .075,w != 7).clip(-.0015,.0015)
                    delta = np.column_stack((step,-step)).ravel()
                    limit = trials.env.drive.params.max_travel
                    cmd[w] = (trials.prev[w]+delta).clip(-limit,limit)
            if a.seat_middle_first:
                opposed,shared=supported_opposition(trials.env)
                for w in range(8,12):
                    if not alive[w] or proposal_progress.stage[w]!=7:continue
                    seated=bool(shared[w] and opposed[w]>=.012)
                    slow=w==8
                    step=pads.differential(trials,w,.001 if slow else .004,
                                           .075 if slow else .17,True,seated=seated)
                    delta=np.column_stack((step,-step)).ravel().clip(-.0015,.0015)
                    mask=middle_channels if not seated and w!=10 else middle_channels|index_channels
                    # The other tendons can continue the measured carry while the
                    # receiving middle finger moves around the rim. One proposal holds them.
                    cmd[w]=trials.prev[w] if w==11 else reference
                    cmd[w,mask]=(trials.prev[w,mask]+delta[mask]).clip(-trials.env.drive.params.max_travel,
                                                                      trials.env.drive.params.max_travel)
                    used_pads[w]=True
            recorded.append(cmd.copy())
            trials.step_spools(cmd, active_worlds=np.flatnonzero(alive))
            if tick < a.commit:
                predicted_centers.append(trials.env.q[:, trials.env.coin, :3].copy())
            proposal_progress.step(trials)
            entered = alive & proposal_progress.valid & (proposal_progress.count > counts)
            entries[entered], anchors[entered] = trials.frame, trials.prev[entered]
            counts = proposal_progress.count.copy()
            score = quality(trials, proposal_progress, sensor, lateral_face=a.align_return_faces)
            passed = counts >= 8
            valid = alive & proposal_progress.valid
            merit += np.where(valid, score + 3. + 50. * entered + 150. * passed,
                              np.where(alive, -30., 0.))
            alive &= proposal_progress.valid & ~passed
            if not alive.any():
                break
        travel_cost = np.abs(offsets).sum(1)
        if used_pads.any():
            travel_cost[used_pads] = 500. * np.abs(recorded[0][used_pads]-actual.prev[0]).sum(1)
        best = int(np.argmax(merit - .015 * travel_cost))
        prior_mode = int(modes[best]) if not used_pads[best] else 0
        prior_offset = offsets[best].copy() if not used_pads[best] else np.zeros_like(prior_offset)
        choices.append(dict(frame=actual.frame, selected_world=best, mode=prior_mode, correction_mm=prior_offset.tolist(),
                            predicted_events=int(counts[best]), predicted_score=float(merit[best]),
                            pad_candidate=best if used_pads[best] else None, committed_center_error_mm=[]))
        for tick,cmd in enumerate(recorded[:min(a.commit, a.frames - len(motors))]):
            advanced=execute(cmd[best:best + 1])
            displacement=actual.env.q[0,actual.env.coin,:3]-predicted_centers[tick][best]
            choices[-1]['committed_center_error_mm'].append(float(1000.*np.linalg.norm(displacement)))
            if advanced or not progress.valid[0]:
                break
        print('frame',actual.frame,'events',int(progress.count[0]),'depth_mm',round(trace[-1]['depth_mm'],1),
              'opposed_N',round(trace[-1]['opposed_N'],3),flush=True)
        if not progress.valid[0] or progress.count[0] >= 8:
            break
    np.savez_compressed(a.output / 'spools.npz', motor_m=motors, cable_labels=labels, source=str(a.start))
    write(a.output / 'experiment.json', dict(start=str(a.start), conditional=True, backend=actual.backend,
          physics=actual.env.physics_info, gravity_m_s2=actual.env.gravity_m_s2, worlds=a.worlds, seed=a.seed, horizon=a.horizon, commit=a.commit,
          returned=bool(progress.count[0] >= 8 and progress.valid[0]), executed_frames=len(motors),
          aligned_return_faces=a.align_return_faces, seat_middle_first=a.seat_middle_first, reexecuted_prefix=prefix_result,
          ongoing_spools=str(a.ongoing_spools) if ongoing is not None else None,
          trace=trace, choices=choices, direct_servo_force=actual.env.servo_force_peak,
          coin_input=actual.env.coin_input_peak))
    if a.record:
        failure=None
        if not progress.valid[0]:
            reason = ('coin_penetration' if trace[-1]['overlap_mm'] >= .25 else
                      'unsupported_coin_during_return' if trace[-1]['unsupported_ms'] > 2000/30 else 'excluded_contact')
            failure=dict(frame=len(motors), reason=reason)
        report=dict(events=events,failure=failure,conditional=True,certified_loops=0)
        write_drive_rollout(a.output,actual,0,measured,report,frames)
        write(a.output/'evaluation.json',dict(controller='conditional_return_lookahead',conditional=True,
              start_count=int(start[2]['count'][0]),source_frame=start[0],start=str(a.start),
              backend=actual.backend,physics=actual.env.physics_info,gravity=actual.env.gravity_m_s2,initial_load_N=initial_load,
              initial_tension_N=initial_tension,certified_loops=0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('recording', 'start', 'output'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--worlds', type=int, default=20)
    ap.add_argument('--frames', type=int, default=100)
    ap.add_argument('--horizon', type=int, default=6)
    ap.add_argument('--commit', type=int, default=2)
    ap.add_argument('--ordered-contact-rows',action='store_true',help='Match geometry-ordered contact rows in both forecast and executor')
    ap.add_argument('--record',action='store_true',help='Record the separate execution world for fixed-camera rendering')
    ap.add_argument('--ongoing-spools',type=Path,help='Continue the actual wrist and finger motor phase from a moving return checkpoint')
    ap.add_argument('--prefix',type=Path,help='Integrate a recorded conditional motor prefix and continue closed-loop from its actual state')
    ap.add_argument('--align-return-faces',action='store_true',help='Track lateral coin-face orientation and compare three feedback tendon motions of the finger pads')
    ap.add_argument('--seat-middle-first',action='store_true',help='Compare four tendon commands that lead the middle finger around the rim while the index supports the disk')
    args = ap.parse_args()
    if args.seat_middle_first and (args.worlds<12 or not args.align_return_faces or not args.ongoing_spools):
        ap.error('Middle-finger acquisition needs at least 12 proposals, observed return faces and a continuing physical spool tape')
    if args.worlds < 5 or not 1 <= args.commit <= args.horizon or args.frames < 1:
        ap.error('Use at least five proposals with a positive horizon and valid execution interval')
    run(args)
