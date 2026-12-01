"""A local reel controller that pays out under measured hand–coin overload."""
import numpy as np
import warp as wp


@wp.kernel
def apply_payout(target: wp.array2d[float], payout: wp.array2d[float], travel: float,
                 interval: int, actual: wp.array2d[float], trace: wp.array3d[float]):
    world, cable = wp.tid()
    stroke = wp.clamp(target[world, cable] - payout[world, cable], -travel, travel)
    actual[world, cable] = stroke
    trace[interval, world, cable] = stroke


@wp.kernel
def measure_overload(signals: wp.array4d[float], tension: wp.array2d[float], groups: wp.array[int],
                     thresholds: wp.array[float], first: int, seconds: float, payout: wp.array2d[float]):
    w, c = wp.tid()
    digit = groups[c]
    threshold = thresholds[w]
    if digit < 0 or threshold <= 0.0:
        return
    force = float(0.0)
    for i in range(4):
        force += 0.25 * signals[first + i, w, digit, 0]
    other = c ^ 1
    share = tension[w, c] / (0.1 + tension[w, c] + tension[w, other])
    desired = 0.003 * share * wp.clamp(force / threshold - 1.0, 0.0, 1.0)
    # Payout is limited to 120 mm/s; rewinding after unloading is slower at 40 mm/s.
    prev = payout[w, c]
    payout[w, c] = prev + wp.clamp(desired - prev, -0.040 * seconds, 0.120 * seconds)


class ContactYield:
    def __init__(self, env, thresholds):
        values = np.broadcast_to(np.asarray(thresholds, np.float32), (env.n,)).copy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Specify a nonnegative finite hand–coin load threshold in newtons')
        fingers = ('FF', 'MF', 'RF', 'LF', 'TH')
        names = [label[:2] for label in env.drive.labels]
        if set(names) != {*fingers, 'WR'}:
            raise ValueError('Unknown hand cable layout')
        self.thresholds = values
        self.threshold = wp.array(values)
        self.groups = wp.array([fingers.index(d) if d in fingers else -1 for d in names], dtype=int)
        self.target = wp.empty_like(env.drive.strokes)
        self.payout = wp.zeros_like(self.target)
        self.trace = wp.zeros((env.substeps // 4, env.n, len(names)))

    def apply(self, env, i):
        wp.launch(apply_payout, dim=self.target.shape,
                  inputs=[self.target, self.payout, env.drive.params.max_travel, i, env.drive.strokes, self.trace])

    def observe(self, env, i):
        wp.launch(measure_overload, dim=self.target.shape,
                  inputs=[env.audit.signals, env.drive.tension, self.groups, self.threshold, 4*i, 4*env.dt, self.payout])
