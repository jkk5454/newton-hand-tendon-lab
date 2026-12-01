"""Flex2 port of shadow_hand_tendon_newton/bowden.py.

R = -d(length)/dq, tau = R.T @ distal_tension. One GPU thread owns two joints
and two antagonist cables; all history is per environment and cable. Four
compliant differential cable pairs replace the URDF's rigid mimic constraints.
Routing and material parameters are synthetic, not manufacturer measurements.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
import warp as wp


@dataclass
class Parameters:
    stiffness: float = 300.0       # N/m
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


@wp.func
def delivered(x: float, dl: float, bend: float, actual: wp.array[float],
              old_x: float, old_y: float, old_z: float):
    """Forward cable law shared by the compensated demo and direct winch control."""
    stroke = wp.clamp(x, -actual[10], actual[10])
    dx = stroke - old_x
    limit = wp.sign(dx)*actual[7]
    z = limit + (old_z-limit)*wp.exp(-wp.abs(dx)/actual[7])
    y = wp.clamp(old_y, stroke-actual[5], stroke+actual[5])
    elongation = y+dl+actual[8]/actual[0]-actual[4]
    proximal = float(0)
    if elongation > 0.0:
        proximal = wp.max(0.0, actual[0]*elongation-actual[6]*z/actual[7])
    efficiency = wp.exp(-actual[1]*(actual[2]+actual[3]*bend))
    return wp.vec4(stroke, y, z, wp.clamp(efficiency*proximal, 0.0, actual[9]))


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
                 requested: wp.array2d[float], motor: wp.array2d[float],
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
        state = delivered(x, dl, wp.abs(qa)+wp.abs(qb), actual, old_x, old_y, z)
        x, y, z, distal = state[0], state[1], state[2], state[3]
        z_hat = direction*estimate[7] + (z_hat-direction*estimate[7])*wp.exp(-wp.abs(dx)/estimate[7])
        y_hat = wp.clamp(y_hat, x-estimate[5], x+estimate[5])
        tension[env, cable] = distal
        motor[env, cable] = x
        memory[env, cable, 0] = x
        memory[env, cable, 1] = y
        memory[env, cable, 2] = z
        memory[env, cable, 3] = z_hat
        memory[env, cable, 4] = y_hat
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
        self.memory = wp.zeros((self.worlds, 8, 5))
        self.tension, self.requested, self.motor = [wp.zeros((self.worlds, 8)) for _ in range(3)]
        self.routing = wp.zeros((self.worlds, 8, 2))
        self.coupling_tension = wp.zeros((self.worlds, 8))

    def apply(self, q, qd, target, joint_f):
        wp.launch(transmission, dim=(self.worlds, 4), inputs=[q, qd, self.indices, target, self.geometry,
            self.actual_gpu, self.estimate_gpu, self.radius, self.coupling, int(self.compensation),
            self.reset, self.memory, self.tension, self.requested, self.motor, self.routing, self.coupling_tension, joint_f])

    def metadata(self):
        return {"actual": asdict(self.actual), "estimate": asdict(self.estimate),
                "compensation": bool(self.compensation), "identified_from_hardware": False,
                "radius_m":self.radius, "span_geometry_m":self.geometry.numpy().tolist(),
                "differential_coupling_N_per_m":self.coupling,
                "driven_bowden_cables":8, "passive_differential_cables":8}
