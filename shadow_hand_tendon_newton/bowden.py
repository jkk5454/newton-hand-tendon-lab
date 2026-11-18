"""Batched, unilateral Bowden transmission + optional model-based feedforward.

R = -d(length)/dq, tau = R.T @ distal_tension. One GPU thread owns two joints
and two antagonist cables; all history is per environment and cable. This is
a calibrated-parameter model interface, not an identified real Shadow drive.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
import warp as wp


@dataclass
class Parameters:
    stiffness: float = 180.0       # N/m
    mu: float = 0.12
    wrap: float = 3.14159265       # fixed sheath bends [rad]
    wrap_gain: float = 0.15
    slack: float = 0.0005          # m
    backlash: float = 0.0004       # m, play half-width
    dahl_force: float = 0.15       # N
    dahl_length: float = 0.0007    # m
    preload: float = 0.1          # N
    max_force: float = 8.0        # N
    max_travel: float = 0.05      # m
    damping: float = 0.2          # desired distal impedance [N s/m]

    def array(self):
        values = np.array(list(asdict(self).values()), dtype=np.float32)
        if not np.isfinite(values).all() or np.any(values < 0) or min(self.stiffness, self.dahl_length, self.max_force, self.max_travel) <= 0:
            raise ValueError("Invalid Bowden parameters")
        return values


@wp.func
def span(q: float, a: float, b: float, r: float):
    length = wp.sqrt(wp.max(1e-10, a*a+b*b+2.0*a*b*wp.cos(q)+2.0*r*r*(1.0-wp.cos(q))-2.0*r*(a+b)*wp.sin(q)))
    moment = ((a*b-r*r)*wp.sin(q)+r*(a+b)*wp.cos(q))/length
    return wp.vec2(length-a-b, moment)


@wp.kernel
def transmission(q: wp.array[float], qd: wp.array[float], indices: wp.array2d[int],
                 command: wp.array[float], actual: wp.array[float], estimate: wp.array[float],
                 radius: float, stroke: float, compensate: int, reset: wp.array[int],
                 memory: wp.array3d[float], tension: wp.array2d[float],
                 requested: wp.array2d[float], motor: wp.array2d[float],
                 routing: wp.array3d[float], joint_f: wp.array[float]):
    env, finger = wp.tid()
    i, j = indices[env, 2*finger], indices[env, 2*finger+1]
    qa, qb = q[i], q[j]
    flex_a, flex_b = span(qa, 0.015, 0.0125, radius), span(qb, 0.0125, 0.018, radius)
    tau_a, tau_b = float(0), float(0)
    for side in range(2):
        cable = finger*2+side
        sign = 1.0-2.0*float(side)
        dl, ra, rb = flex_a[0]+flex_b[0], flex_a[1], flex_b[1]
        if side == 1:
            dl, ra, rb = radius*(qa+qb), -radius, -radius
        routing[env, cable, 0] = ra
        routing[env, cable, 1] = rb
        ideal_x = sign*stroke*command[env]
        desired = wp.clamp(estimate[0]*(ideal_x+dl)+estimate[8]-estimate[11]*(ra*qd[i]+rb*qd[j]), 0.0, estimate[9])
        requested[env, cable] = desired
        old_x = float(memory[env, cable, 0])
        old_y = float(memory[env, cable, 1])
        z = float(memory[env, cable, 2])
        z_hat = float(memory[env, cable, 3])
        y_hat = float(memory[env, cable, 4])
        if reset[env] != 0:
            old_x, old_y, z, z_hat = 0.0, 0.0, 0.0, 0.0
            y_hat = 0.0
        x = ideal_x
        if compensate != 0 and desired > 0.0:
            eta_hat = wp.exp(-estimate[1]*(estimate[2]+estimate[3]*(wp.abs(qa)+wp.abs(qb))))
            # Feedforward inverse with a prior-state Dahl estimate. Physical
            # limits and unmatched parameters intentionally leave residual error.
            x = (desired/eta_hat+estimate[6]*z_hat/estimate[7]-estimate[8])/estimate[0] + estimate[4]-dl
            direction = wp.sign(x-y_hat)
            x += direction*estimate[5]
        x = wp.clamp(x, -actual[10], actual[10])
        dx = x-old_x
        direction = wp.sign(dx)
        z = direction*actual[7] + (z-direction*actual[7])*wp.exp(-wp.abs(dx)/actual[7])
        z_hat = direction*estimate[7] + (z_hat-direction*estimate[7])*wp.exp(-wp.abs(dx)/estimate[7])
        y = wp.clamp(old_y, x-actual[5], x+actual[5])
        y_hat = wp.clamp(y_hat, x-estimate[5], x+estimate[5])
        elongation = y+dl+actual[8]/actual[0]-actual[4]
        proximal = float(0)
        if elongation > 0.0:
            proximal = wp.max(0.0, actual[0]*elongation-actual[6]*z/actual[7])
        eta = wp.exp(-actual[1]*(actual[2]+actual[3]*(wp.abs(qa)+wp.abs(qb))))
        distal = wp.clamp(eta*proximal, 0.0, actual[9])
        tension[env, cable] = distal
        motor[env, cable] = x
        memory[env, cable, 0] = x
        memory[env, cable, 1] = y
        memory[env, cable, 2] = z
        memory[env, cable, 3] = z_hat
        memory[env, cable, 4] = y_hat
        tau_a += ra*distal
        tau_b += rb*distal
    joint_f[i] = tau_a
    joint_f[j] = tau_b


class BowdenDrive:
    def __init__(self, indices, dof_count, radius=.008, stroke=.024, compensation=False, config=None):
        self.actual, self.estimate = Parameters(), Parameters()
        if config:
            data = json.loads(config.read_text())
            self.actual = Parameters(**data.get("actual", {}))
            self.estimate = Parameters(**data.get("estimate", data.get("actual", {})))
        indices = np.asarray(indices, dtype=np.int32).reshape(-1, 8)
        if np.any(indices < 0) or np.any(indices >= dof_count) or len(np.unique(indices)) != indices.size:
            raise ValueError("Each cable pair must own two distinct, in-range generalized coordinates")
        self.worlds = len(indices)
        self.indices = wp.array(indices, dtype=int)
        self.actual_gpu, self.estimate_gpu = wp.array(self.actual.array()), wp.array(self.estimate.array())
        self.radius, self.stroke, self.compensation = radius, stroke, compensation
        self.command = wp.zeros(self.worlds)
        self.reset = wp.zeros(self.worlds, dtype=int)
        self.memory = wp.zeros((self.worlds, 8, 5))
        self.tension, self.requested, self.motor = [wp.zeros((self.worlds, 8)) for _ in range(3)]
        self.routing = wp.zeros((self.worlds, 8, 2))

    def apply(self, q, qd, joint_f):
        wp.launch(transmission, dim=(self.worlds, 4), inputs=[q, qd, self.indices, self.command,
            self.actual_gpu, self.estimate_gpu, self.radius, self.stroke, int(self.compensation),
            self.reset, self.memory, self.tension, self.requested, self.motor, self.routing, joint_f])

    def metadata(self):
        return {"actual": asdict(self.actual), "estimate": asdict(self.estimate),
                "compensation": bool(self.compensation), "identified_from_hardware": False}
