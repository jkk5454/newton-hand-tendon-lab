"""Common-mode tendon travel of the two fingers carrying each dorsal handoff."""
import numpy as np


class DorsalPairPreload:
    # Millimetres are relative to the current reference and its differential correction.
    # These limits apply to the offset; the physical winches also have absolute end stops.
    travel_m = .018
    step_m = .003
    digits = {1: ('FF', 'MF'), 2: ('MF', 'RF')}
    axes = (4, 3, 2)

    def __init__(self, labels, worlds):
        self.flex = {}
        for stage, digits in self.digits.items():
            ids = []
            for digit in digits:
                for axis in self.axes:
                    stem = f'{digit}{axis}_' + (f'{digit}1' if axis == 2 else 'single')
                    i = labels.index(stem + '_flex')
                    if labels[i + 1] != stem + '_extend':
                        raise ValueError(f'Expected the extension winch after {stem}_flex')
                    ids.append(i)
            self.flex[stage] = np.array(ids)
        self.offset = np.zeros((worlds, 6))
        self.stage = np.full(worlds, -1)

    def reset(self):
        self.stage.fill(-1)
        self.offset.fill(0.)

    def observation(self, stages):
        matched = (stages == self.stage) & np.isin(stages, (1, 2))
        return self.offset * matched[:, None] / self.travel_m

    def apply(self, cmd, stages, active, actions, limit):
        # The successor nominal command already incorporates the real stroke at takeover.
        self.offset[(self.stage != stages) | ~active] = 0.
        self.stage[:] = stages
        for stage, flex in self.flex.items():
            worlds = np.flatnonzero(active & (stages == stage))
            if not len(worlds):
                continue
            f, e = np.ix_(worlds, flex), np.ix_(worlds, flex + 1)
            a, b = cmd[f], cmd[e]
            desired = self.travel_m * np.clip(actions[worlds], -1., 1.)
            old = self.offset[worlds]
            request = old + np.clip(desired-old, -self.step_m, self.step_m)
            # Apply one common displacement to both winches even at a physical end stop.
            shift = np.clip(request, -limit-np.minimum(a, b), limit-np.maximum(a, b))
            cmd[f], cmd[e] = a + shift, b + shift
            self.offset[worlds] = shift
