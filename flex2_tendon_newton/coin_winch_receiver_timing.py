"""Time the receiving finger against observed donor unloading during Newton lookahead."""
import numpy as np
import warp as wp

from coin_winch_gap_sensor import DorsalGapSensor


def observe_release(loaded, released, donor_force, frame):
    contact = donor_force >= .03
    edge = (released < 0) & (loaded >= 3) & ~contact
    return np.where(contact, loaded + 1, 0), np.where(edge, frame, released)


def timed_strokes(strokes, frame, shifts, channels, release, last):
    # Both antagonist motors follow the same measured finger trajectory.
    shifted = np.clip(frame + shifts, 0, last)
    delta = strokes[shifted][:, channels] - strokes[frame][:, channels]
    weight = np.clip((6 - np.abs(frame - release)) / 2., 0., 1.)
    result = strokes[frame].copy()
    result[:, channels] += weight[:, None] * np.clip(delta, -.005, .005)
    return result


def approach_score(previous_gap, gap, target_gap, target_speed):
    speed = (previous_gap - gap) * 30.  # mm/s, one control frame
    error = np.abs(gap - target_gap) / 7. + np.abs(speed - target_speed) / 180.
    return 3. * np.exp(-error)


class ReceiverTiming:
    def __init__(self, execution, trials, guide, ends):
        e = execution.env
        digits = ('RF', 'LF')
        self.channels = [[i for i, label in enumerate(e.drive.labels) if label.startswith(d)] for d in digits]
        self.sensor = DorsalGapSensor(trials.env.model, trials.env.n, digits=digits)
        reference_sensor = DorsalGapSensor(e.model, 1, digits=digits)
        velocity = wp.zeros(e.nb, dtype=wp.spatial_vector, device=e.model.device)
        self.release, self.profiles = [], []
        with np.load(guide / 'rollout.npz') as z:
            body_order = [str(label).rsplit('/',1)[-1] for label in z['body_labels']]
            actual_order = [label.rsplit('/',1)[-1] for label in e.labels]
            if len(set(body_order)) != len(body_order) or body_order != actual_order:
                raise ValueError('Match the recorded body ordering before sampling receiver clearance')
            poses, loads = z['body_q'], z['contact_N']
        for phase in range(2):
            loaded, release = 0, -1
            for frame in range(ends[phase]-1, ends[phase+1]-1):
                loaded, release = observe_release(loaded, release, loads[frame, phase], frame)
                if release >= 0:
                    break
            if release < 2 or release+4 >= ends[phase+1]:
                raise ValueError('The flip reference needs a complete donor release window')
            release = int(release)
            self.release.append(release)
            gaps = []
            for frame in range(release-2, release+5):
                transforms = wp.array(poses[frame], dtype=wp.transform, device=e.model.device)
                gaps.append(1000.*reference_sensor.readings(transforms, velocity)[0, phase, 0])
            # Samples at offsets -1..+4 have valid backward differences.
            self.profiles.append((np.array(gaps[1:]), -30.*np.diff(gaps)))

    def gaps(self, env, phase):
        return 1000.*self.sensor.readings(env.state.body_q, env.state.body_qd)[:, phase, 0]

    def score(self, phase, relative_frame, previous_gap, gap):
        row = np.clip(relative_frame+1, 0, 5)
        reference, speed = self.profiles[phase]
        active = (relative_frame >= -1) & (relative_frame <= 4)
        return np.where(active, approach_score(previous_gap, gap, reference[row], speed[row]), 0.)
