"""Run with python -m wrist_tendon_lab.check_bowden --device cpu (or cuda:0).

Exercises the compiled functions and both hand kernels without meshes or Newton.
"""
import argparse
from dataclasses import replace
import json

import numpy as np
import warp as wp

from flex2_tendon_newton.transmission import BowdenDrive as Flex, Parameters, delivered
from shadow_hand_tendon_newton.bowden import BowdenDrive as Shadow
from wrist_tendon_lab.bowden_model import cable_step


@wp.kernel
def sweep(path: wp.array2d[wp.vec3], p: wp.array[float],
          ports: wp.array2d[wp.vec4], winch: wp.array2d[wp.vec4]):
    i = wp.tid()
    state = wp.vec4(0.0)
    direct = wp.vec4(0.0)
    for j in range(path.shape[1]):
        row = path[i, j]
        x = wp.clamp(row[0], -p[10], p[10])
        state = cable_step(x, row[1], row[2], p, state[0], state[1])
        direct = delivered(row[0], row[1], row[2], p, direct[0], direct[1], direct[2])
        ports[i, j] = state
        winch[i, j] = direct


def simulate(p, x, dl=0., bend=0.):
    path = np.stack(np.broadcast_arrays(np.atleast_2d(x), dl, bend), axis=-1).astype('f')
    ports, winch = (wp.empty(path.shape[:2], dtype=wp.vec4) for _ in range(2))
    wp.launch(sweep, dim=len(path), inputs=[wp.array(path, dtype=wp.vec3), wp.array(p.array()), ports, winch])
    out = ports.numpy().astype(float)
    direct = winch.numpy()
    np.testing.assert_allclose(direct[..., 0], np.clip(path[..., 0], -p.max_travel, p.max_travel))
    np.testing.assert_allclose(direct[..., 1:], out[..., [0, 1, 3]], atol=2e-6)
    assert np.isfinite(out).all()
    return np.moveaxis(out, -1, 0)


def cycle_mj(force, stroke):
    return float(500*np.sum((force[1:]+force[:-1])*np.diff(stroke)))


def locked():
    # The calibration figure prescribes inlet stroke, excluding motor play.
    p = Parameters(backlash=0.)
    x = np.minimum(np.arange(121), np.arange(120, -1, -1)) * .0001
    inlet, transport, tin, tout = simulate(p, np.tile(x, 2))[:, 0]
    # Slack permits different unloaded transport coordinates on the first pass.
    for z in (tin, tout):
        np.testing.assert_allclose(z[:121], z[121:], atol=1e-7)
    np.testing.assert_allclose(transport[2:119], transport[123:240], atol=1e-8)
    np.testing.assert_allclose([tin[30], tout[30], tin[90], tout[90]],
                               [1.008350, .691650, .691650, 1.008350], atol=1e-6)
    np.testing.assert_allclose(tout[60:79], tout[60], atol=5e-7)
    assert tin[70] < tin[60] and tout[79] < tout[78] and tin[120] == tout[120] == 0
    work = cycle_mj(tin[:121], inlet[:121])
    np.testing.assert_allclose(work, 1.304192, atol=3e-6)
    # Default play changes how far the cable actually travels. It must not
    # reverse the sign of the cycle work or leave a loaded cable at zero.
    y, _, a, b = simulate(Parameters(), x)[:, 0]
    np.testing.assert_allclose(y[60], .0056, atol=1e-8)
    assert a[30] > b[30] and a[90] < b[90] and a[-1] == b[-1] == 0
    motor_trial = cycle_mj(a, y)
    np.testing.assert_allclose(motor_trial, 1.13198, atol=3e-6)
    _, _, a, b = simulate(replace(p, mu=0.), x)[:, 0]
    np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_allclose(a, np.maximum(p.stiffness*(x-p.slack)+p.preload, 0), atol=1e-6)
    assert abs(cycle_mj(a, x)) < 1e-6
    # Displacing the distal end at fixed x loads that end first.
    _, s, a, b = simulate(p, 0., dl=x[None, :])[:, 0]
    np.testing.assert_allclose([a, b], [tout[:121], tin[:121]], atol=1e-6)
    assert s[30] < 0 < transport[30]
    return dict(takeup_3mm_N=[tin[30], tout[30]], release_3mm_N=[tin[90], tout[90]],
                inlet_cycle_mJ=work, default_play_cycle_mJ=motor_trial,
                reverse_slip_first_mm=round(1000*inlet[79], 2))


def check_work():
    # Randomized, moving, two-port trials with changing wrap, preload, travel
    # limits and a saturated distal spring. Backward work bounds delta storage.
    rng = np.random.default_rng(42)
    size = (64, 401)
    x, dl = (rng.normal(0, sigma, size).cumsum(axis=1) for sigma in (.0015, .0009))
    bend = rng.uniform(0, 3.0, size)
    count = 0
    for p in (Parameters(), Parameters(mu=0., preload=.9), Parameters(mu=.8, max_force=.35),
              Parameters(max_travel=.004, preload=1., backlash=.0015, max_force=.25)):
        y, s, a, b = simulate(p, x, dl, bend)
        r = np.exp(-p.mu*(p.wrap+p.wrap_gain*bend))
        assert a.min() >= 0 and b.min() >= 0 and b.max() <= p.max_force+1e-6
        assert np.min(a-r*b) >= -1e-5 and np.min(b-r*a) >= -1e-5
        assert np.min((a-b)[:, 1:]*np.diff(s)) >= -1e-7
        bias = .5*(p.preload/p.stiffness-p.slack)
        ei, eo = np.maximum(0., y+bias-s), np.maximum(0., dl+bias+s)
        np.testing.assert_allclose(a, 2*p.stiffness*ei, atol=1e-5)
        np.testing.assert_allclose(b, np.minimum(2*p.stiffness*eo, p.max_force), atol=1e-5)
        cap = p.max_force/(2*p.stiffness)
        stored = p.stiffness*(ei**2+eo**2-np.maximum(0., eo-cap)**2)
        for stroke in (y, np.clip(x, -p.max_travel, p.max_travel)):
            work = a[:, 1:]*np.diff(stroke) + b[:, 1:]*np.diff(dl)
            assert np.min(work-np.diff(stored)) >= -2e-7
        count += work.size
    return count


def check_drives():
    idx = np.arange(16).reshape(2, 8)
    geo = np.tile([.015, .0125, .018], (4, 1))
    q, v, f, target = (wp.zeros(16) for _ in range(4))
    for drive in (Flex(idx, 16, geo, compensation=True), Shadow(idx, 16, compensation=True)):
        # Motor friction only changes effort. Check the inverse through a reversal and hold.
        def step(u):
            if isinstance(drive, Flex):
                target.fill_(u)
                drive.apply(q, v, target, f)
            else:
                drive.command.fill_(u)
                drive.apply(q, v, f)
        drive.actual_gpu.assign(replace(drive.actual, dahl_force=1.5).array())
        for u in (.15, .4, .65, .45, .35, .35, .35, 0., -.25):
            step(u)
            np.testing.assert_allclose(drive.tension.numpy(), drive.requested.numpy(), atol=1e-5)
            assert np.isfinite(f.numpy()).all()
        assert np.max(np.abs(drive.motor_effort.numpy()-drive.tension_in.numpy())) > 1.
        drive.reset.assign([1, 0])
        step(.25)
        before = drive.memory.numpy().copy()
        step(.25)
        np.testing.assert_allclose(drive.memory.numpy(), before, atol=1e-7)
        drive.reset.zero_()
        drive.actual_gpu.assign(replace(drive.actual, max_travel=.001).array())
        step(.8)
        assert np.max(np.abs(drive.motor.numpy())) <= .00100001
        assert np.max(drive.requested.numpy()-drive.tension.numpy()) > .5
        np.testing.assert_allclose(drive.memory.numpy()[..., 2], drive.memory.numpy()[..., 3], atol=1e-7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    wp.config.enable_backward = False
    with wp.ScopedDevice(args.device):
        result = locked()
        result['two_port_steps'] = check_work()
        check_drives()
        print(json.dumps(dict(device=args.device, **result, both_drives=True), indent=2))
