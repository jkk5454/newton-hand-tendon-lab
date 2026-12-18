"""Batched, unilateral Bowden transmission + optional model-based feedforward.

R = -d(length)/dq, tau = R.T @ distal_tension. One GPU thread owns two joints
and two antagonist cables; all history is per environment and cable. This is
a calibrated-parameter model interface, not an identified real Shadow drive.
"""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import sys
import numpy as np
import warp as wp


sys.path.append(str(Path(__file__).resolve().parents[1]))
from wrist_tendon_lab.bowden_model import CableParameters, actuate, sample_ports, span


@dataclass
class Parameters(CableParameters):
    stiffness: float = 180.0  # N/m


@wp.kernel
def transmission(q: wp.array[float], qd: wp.array[float], indices: wp.array2d[int],
                 command: wp.array[float], actual: wp.array[float], estimate: wp.array[float],
                 radius: float, stroke: float, compensate: int, reset: wp.array[int],
                 memory: wp.array3d[float], tension: wp.array2d[float],
                 requested: wp.array2d[float], tension_in: wp.array2d[float], motor_effort: wp.array2d[float],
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
        distal = actuate(env, cable, ideal_x, dl, wp.abs(qa)+wp.abs(qb), ra*qd[i]+rb*qd[j],
                         actual, estimate, compensate, reset[env], memory, requested, tension_in, motor_effort)
        tension[env, cable] = distal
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
        self.memory = wp.zeros((self.worlds, 8, 6))
        self.motor, self.inlet, self.transport = (self.memory[:, :, i] for i in range(3))
        self.tension, self.requested, self.tension_in, self.motor_effort = [wp.zeros((self.worlds, 8)) for _ in range(4)]
        self.routing = wp.zeros((self.worlds, 8, 2))

    def apply(self, q, qd, joint_f):
        wp.launch(transmission, dim=(self.worlds, 4), inputs=[q, qd, self.indices, self.command,
            self.actual_gpu, self.estimate_gpu, self.radius, self.stroke, int(self.compensation),
            self.reset, self.memory, self.tension, self.requested, self.tension_in, self.motor_effort,
            self.routing, joint_f])

    def sample_ports(self):
        return sample_ports(self)

    def metadata(self):
        return {"model": "bowden_two_span_v2", "actual": asdict(self.actual), "estimate": asdict(self.estimate),
                "compensation": bool(self.compensation), "identified_from_hardware": False}
