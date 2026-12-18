"""Passive, two-span Bowden cable shared by both hands' custom Warp kernels.

Lengths in metres, take-up positive. The port conjugate to joint path length
change dl is Tout. See BOWDEN.md for state, limits and work conventions.
"""
from dataclasses import asdict, dataclass

import numpy as np
import warp as wp


@dataclass
class CableParameters:
    # Serialized order is also the device ABI.
    stiffness: float              # 0  equivalent series stiffness, N/m
    mu: float = 0.12              # 1
    wrap: float = 3.14159265      # 2  rad
    wrap_gain: float = 0.15       # 3
    slack: float = 0.0005         # 4  m
    backlash: float = 0.0004      # 5  half-width of motor play, m
    dahl_force: float = 0.15      # 6  motor friction, N
    dahl_length: float = 0.0007   # 7  m
    preload: float = 0.1          # 8  N
    max_force: float = 8.0        # 9  distal spring plateau, N
    max_travel: float = 0.05      # 10 motor travel limit, m
    damping: float = 0.2          # 11 desired distal impedance, N s/m

    def array(self):
        values = np.array(list(asdict(self).values()), dtype=np.float32)
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values[[0, 7, 9, 10]] <= 0):
            raise ValueError("Invalid Bowden parameters")
        return values


@wp.func
def span(q: float, a: float, b: float, r: float):
    length = wp.sqrt(wp.max(1e-10, a*a+b*b+2.0*a*b*wp.cos(q)+2.0*r*r*(1.0-wp.cos(q))-2.0*r*(a+b)*wp.sin(q)))
    moment = ((a*b-r*r)*wp.sin(q)+r*(a+b)*wp.cos(q))/length
    return wp.vec2(length-a-b, moment)


@wp.func
def ratio(bend: float, p: wp.array[float]):
    # Avoid overflow in the inverse even for an effectively locked guide.
    return wp.exp(-wp.min(80.0, p[1] * (p[2] + p[3] * wp.abs(bend))))


@wp.func
def cable_step(x: float, dl: float, bend: float, p: wp.array[float],
               old_y: float, old_s: float):
    """Return inlet stroke, guide transport, Tin and Tout for a bounded motor stroke."""
    k2 = 2.0 * p[0]
    offset = p[8] / p[0] - p[4]
    free = -dl - offset
    # A pulling cable seats the transmission on its load-bearing flank.
    # An unloaded play operator alone would hold a load through free travel.
    y = wp.clamp(wp.min(old_y, free), x - p[5], x + p[5])
    e = y - free
    b = dl + 0.5 * offset
    if e <= 0.0:
        # Both spans can be loose. Keep transport if possible, store no strain.
        s_loose = wp.clamp(old_s, e - b, -b)
        return wp.vec4(y, s_loose, 0.0, 0.0)

    # With a sticking guide, distal extension is b + old_s. Moving joints
    # stretch the distal span even when the motor does not turn.
    r = ratio(bend, p)
    low = e * r / (1.0 + r)
    cap = p[9] / k2
    # r Tin <= Tout <= Tin/r with Tout = min(2k u, Fmax).
    # Include the plateau in the feasible interval, before projecting.
    lower = wp.max(low, e - cap / r)
    upper = e - wp.min(low, cap * r)
    u = wp.clamp(b + old_s, lower, upper)
    s = wp.clamp(old_s, lower - b, upper - b)
    return wp.vec4(y, s, k2 * (e - u), wp.min(p[9], k2 * u))


@wp.func
def inverse_stroke(desired: float, ideal_x: float, dl: float, bend: float,
                   p: wp.array[float], old_x: float, old_s: float):
    """Use only the estimated guide state. Pick the appropriate slip boundary."""
    offset = p[8] / p[0] - p[4]
    onset = p[5] - dl - offset
    if desired <= 0.0:
        return wp.min(ideal_x, onset)
    r = ratio(bend, p)
    u = desired / (2.0 * p[0])
    prior = dl + 0.5 * offset + old_s
    # A fixed target admits an interval of strokes during sticking. Retain
    # the last stroke there instead of switching branches on float32 noise.
    release = onset + u * (1.0 + r)
    takeup = onset + u * (1.0 + 1.0 / r)
    if u > prior + 1.0e-8:
        return takeup
    if u < prior - 1.0e-8 and desired < p[9]:
        return release
    if desired >= p[9]:
        return wp.max(old_x, release)
    return wp.clamp(old_x, release, takeup)


@wp.func
def actuate(env: int, cable: int, ideal_x: float, dl: float, bend: float, velocity: float,
            actual: wp.array[float], estimate: wp.array[float], compensate: int, reset: int,
            memory: wp.array3d[float], requested: wp.array2d[float], tension_in: wp.array2d[float],
            motor_effort: wp.array2d[float]):
    desired = wp.clamp(estimate[0]*(ideal_x+dl)+estimate[8]-estimate[11]*velocity, 0.0, estimate[9])
    requested[env, cable] = desired
    old_x = float(memory[env, cable, 0])
    y = float(memory[env, cable, 1])
    s = float(memory[env, cable, 2])
    s_hat = float(memory[env, cable, 3])
    h = float(memory[env, cable, 4])
    y_hat = float(memory[env, cable, 5])
    if reset != 0:
        old_x, y, s, s_hat, h = 0.0, 0.0, 0.0, 0.0, 0.0
        y_hat = 0.0
    x = ideal_x
    if compensate != 0:
        x = inverse_stroke(desired, ideal_x, dl, bend, estimate, old_x, s_hat)
        x = wp.clamp(x, -estimate[10], estimate[10])
    x = wp.clamp(x, -actual[10], actual[10])
    state = cable_step(x, dl, bend, actual, y, s)
    # Advance the estimated plant with the achieved stroke, even when saturated.
    predicted = cable_step(x, dl, bend, estimate, y_hat, s_hat)
    dx = x - old_x
    direction = wp.sign(dx)
    h += (direction - h) * (1.0 - wp.exp(-wp.abs(dx) / actual[7]))
    tension_in[env, cable] = state[2]
    motor_effort[env, cable] = state[2] + actual[6] * h
    memory[env, cable, 0] = x
    memory[env, cable, 1] = state[0]
    memory[env, cable, 2] = state[1]
    memory[env, cable, 3] = predicted[1]
    memory[env, cable, 4] = h
    memory[env, cable, 5] = predicted[0]
    return state[3]


def sample_ports(drive):
    """Additional quantities shared by both replay JSON formats."""
    return {"inlet_m": drive.inlet.numpy()[0].tolist(),
            "guide_transport_m": drive.transport.numpy()[0].tolist(),
            "tension_in_N": drive.tension_in.numpy()[0].tolist(),
            "tension_out_N": drive.tension.numpy()[0].tolist(),
            "motor_effort_N": drive.motor_effort.numpy()[0].tolist()}
