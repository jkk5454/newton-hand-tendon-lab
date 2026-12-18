"""Flex2 port of shadow_hand_tendon_newton/bowden.py.

R = -d(length)/dq, tau = R.T @ distal_tension. One GPU thread owns two joints
and two antagonist cables; all history is per environment and cable. Four
compliant differential cable pairs replace the URDF's rigid mimic constraints.
Routing and material parameters are synthetic, not manufacturer measurements.
"""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import sys
import numpy as np
import warp as wp


sys.path.append(str(Path(__file__).resolve().parents[1]))
from wrist_tendon_lab.bowden_model import CableParameters, actuate, cable_step, sample_ports, span


@dataclass
class Parameters(CableParameters):
    stiffness: float = 300.0  # N/m


@wp.func
def delivered(x: float, dl: float, bend: float, actual: wp.array[float],
              old_x: float, old_y: float, old_s: float):
    """Direct winch ABI. History is motor, inlet and guide transport, all in m."""
    stroke = wp.clamp(x, -actual[10], actual[10])
    state = cable_step(stroke, dl, bend, actual, old_y, old_s)
    return wp.vec4(stroke, state[0], state[1], state[3])


@wp.func
def differential_pull(elongation: float, velocity: float, coupling: float):
    pull = float(0)
    if elongation > 0.0 and coupling > 0.0:
        pull = wp.clamp(coupling*elongation+2.0*velocity, 0.0, 12.0)
    return pull


@wp.kernel
def transmission(q: wp.array[float], qd: wp.array[float], indices: wp.array2d[int],
                 target: wp.array[float], geometry: wp.array2d[float], actual: wp.array[float], estimate: wp.array[float],
                 radius: float, coupling: float, compensate: int, reset: wp.array[int],
                 memory: wp.array3d[float], tension: wp.array2d[float],
                 requested: wp.array2d[float], tension_in: wp.array2d[float], motor_effort: wp.array2d[float],
                 routing: wp.array3d[float], coupling_tension: wp.array2d[float], joint_f: wp.array[float]):
    env, finger = wp.tid()
    i, j = indices[env, 2*finger], indices[env, 2*finger+1]
    qa, qb = q[i], q[j]
    a, b, c = geometry[finger, 0], geometry[finger, 1], geometry[finger, 2]
    flex_a, flex_b = span(qa, a, b, radius), span(qb, b, c, radius)
    ref_a, ref_b = span(target[i], a, b, radius), span(target[j], b, c, radius)
    tau_a, tau_b = float(0), float(0)
    for side in range(2):
        cable = finger*2+side
        dl, ra, rb = flex_a[0]+flex_b[0], flex_a[1], flex_b[1]
        ideal_x = -(ref_a[0]+ref_b[0])
        if side == 1:
            dl, ra, rb = radius*(qa+qb), -radius, -radius
            ideal_x = -radius*(target[i]+target[j])
        routing[env, cable, 0] = ra
        routing[env, cable, 1] = rb
        distal = actuate(env, cable, ideal_x, dl, wp.abs(qa)+wp.abs(qb), ra*qd[i]+rb*qd[j],
                         actual, estimate, compensate, reset[env], memory, requested, tension_in, motor_effort)
        tension[env, cable] = distal
        tau_a += ra*distal
        tau_b += rb*distal
    # A passive crossed cable pair: L = +/- r*(q2-q1), R = -dL/dq.
    # Unlike a mimic equation this stores elastic energy and can deform under
    # contact. No q target, position overwrite, or joint drive is used here.
    for side in range(2):
        sgn = 1.0-2.0*float(side)
        elongation = sgn*radius*(qa-qb)
        velocity = sgn*radius*(qd[i]-qd[j])
        pull = differential_pull(elongation, velocity, coupling)
        coupling_tension[env, 2*finger+side] = pull
        tau_a -= sgn*radius*pull
        tau_b += sgn*radius*pull
    joint_f[i] = tau_a
    joint_f[j] = tau_b


class BowdenDrive:
    def __init__(self, indices, dof_count, geometry, radius=.006, coupling=800.0, compensation=False, config=None):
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
        geometry=np.asarray(geometry,dtype=np.float32)
        if geometry.shape!=(4,3) or not np.isfinite(geometry).all() or np.any(geometry<=0):
            raise ValueError('Four positive finite span triples are required')
        if not np.isfinite(radius+coupling) or radius<=0 or coupling<0:
            raise ValueError('Radius must be positive and coupling nonnegative')
        self.radius, self.coupling, self.compensation = radius, coupling, compensation
        self.geometry = wp.array(geometry)
        self.reset = wp.zeros(self.worlds, dtype=int)
        self.memory = wp.zeros((self.worlds, 8, 6))
        self.motor, self.inlet, self.transport = (self.memory[:, :, i] for i in range(3))
        self.tension, self.requested, self.tension_in, self.motor_effort = [wp.zeros((self.worlds, 8)) for _ in range(4)]
        self.routing = wp.zeros((self.worlds, 8, 2))
        self.coupling_tension = wp.zeros((self.worlds, 8))

    def apply(self, q, qd, target, joint_f):
        wp.launch(transmission, dim=(self.worlds, 4), inputs=[q, qd, self.indices, target, self.geometry,
            self.actual_gpu, self.estimate_gpu, self.radius, self.coupling, int(self.compensation),
            self.reset, self.memory, self.tension, self.requested, self.tension_in, self.motor_effort,
            self.routing, self.coupling_tension, joint_f])

    def sample_ports(self):
        return sample_ports(self)

    def metadata(self):
        return {"model": "bowden_two_span_v2", "actual": asdict(self.actual), "estimate": asdict(self.estimate),
                "compensation": bool(self.compensation), "identified_from_hardware": False,
                "radius_m":self.radius, "span_geometry_m":self.geometry.numpy().tolist(),
                "differential_coupling_N_per_m":self.coupling,
                "driven_bowden_cables":8, "passive_differential_cables":8}
