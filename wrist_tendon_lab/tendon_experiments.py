"""Controlled tendon experiments on the shipped Shadow Hand and Flex2 models."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp
from newton.examples.tendon.utils import get_tendon_attachment_worlds

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'wrist_tendon_lab/outputs/parameter_study'
sys.path.insert(0, str(ROOT))
from wrist_tendon_lab.experiment_control import JointCommands
from wrist_tendon_lab.routing import WristDrive, point

FPS, SUBSTEPS, STROKE_MM = 24, 20, 24.
DT = 1 / (FPS * SUBSTEPS)


def setup(hand):
    directory = ROOT / ('shadow_hand_tendon_newton' if hand == 'shadow' else 'flex2_tendon_newton')
    sys.path.insert(0, str(directory))
    wp.config.enable_backward = False
    wp.config.kernel_cache_dir = str(directory / '.runtime/warp_cache')


def names(hand):
    if hand == 'shadow':
        return ['rh_WRJ1', 'rh_WRJ2'], [f'rh_{f}J{k}' for f in ('FF', 'MF', 'RF', 'LF') for k in (2, 1)]
    return ['WR1', 'WR2'], [f'{f}{k}' for f in ('FF', 'MF', 'RF', 'LF') for k in (2, 1)]


def build(hand, native=True, preload=.25, compliance=.006, contact_resolution=None):
    args = SimpleNamespace(self_collision=False, wrist_friction=.12, wrist_preload=preload,
                           wrist_tendon_compliance=compliance, gravity=0., radius=.008 if hand == 'shadow' else .006)
    if hand == 'shadow':
        from demo import build as make_model
        args.wrist_routing, args.transmission = 'pinhole', 'native' if native else 'bowden'
        args.disable_tendons = not native
        args.contact = 'none' if contact_resolution is None else 'hydro'
        args.hydro_kh, args.contact_mu = 2e7, .7
        args.sdf_resolution, args.contact_response = contact_resolution, 'hydro-only'
        args.contact_geometry, args.show_contact_shapes = 'surface', False
        model, bodies, _, _, _, _, _, _, pairs = make_model(args)
        geometry = np.tile([.015, .0125, .018], (4, 1))
        obj = getattr(args, 'contact_object_body', None)
    else:
        from model import build as make_model
        args.drive = 'native' if native else 'bowden'
        args.scene = 'gestures' if contact_resolution is None else 'grasp'
        args.object, args.contact_geometry = 'fixed', 'tacta'
        args.kh, args.mu, args.contact_sdf_resolution = 2e7, .7, contact_resolution
        model, _, _, bodies, _, geometry, pairs, _, obj, _ = make_model(args)
    return model, bodies, args, np.asarray(geometry), pairs, obj


def solver_for(model):
    return newton.solvers.SolverXPBD(model, iterations=35, joint_linear_relaxation=.5,
                                    joint_angular_relaxation=.3, tendon_max_sweeps=32)


def states(model):
    s, t = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s)
    return s, t


def ramp(t):
    def smooth(x):
        z = np.clip(x, 0, 1)
        return z*z*(3-2*z)
    return float(smooth((t-.24)/1.08)*(1-smooth((t-1.77)/.93)))


class WristWrench:
    def __init__(self, model, wrists):
        self.guide_body = model.tendon_guide_body.numpy()
        jp, jc = model.joint_parent.numpy(), model.joint_child.numpy()
        self.parent = {int(c): int(p) for p, c in zip(jp, jc, strict=True)}
        xp, xd = model.joint_X_p.numpy(), model.joint_qd_start.numpy()
        axis = model.joint_axis.numpy()
        self.cuts = []
        for j in wrists:
            descendants = {int(jc[j])}
            for _ in range(model.body_count):
                expanded = descendants | {b for b, p in self.parent.items() if p in descendants}
                if len(expanded) == len(descendants):
                    break
                descendants = expanded
            self.cuts.append((jp[j], wp.transform(*xp[j]), wp.vec3(*axis[xd[j]]), list(descendants)))

    def sample(self, model, solver, state, poses):
        p0, p1 = get_tendon_attachment_worlds(solver, model, state)
        active = solver.tendon_segment_active.numpy().astype(bool)
        guide0 = solver.tendon_segment_active_guide_l.numpy()[active]
        guide1 = solver.tendon_segment_active_guide_r.numpy()[active]
        tensions = np.maximum(solver.tendon_segment_material_tension.numpy() +
                              solver.tendon_segment_damping_tension.numpy(), 0.)[active]
        ray = p1[active] - p0[active]
        f = ray * (tensions / np.maximum(np.linalg.norm(ray, axis=1), 1e-9))[:, None]
        pos = np.concatenate((p0[active], p1[active]))
        force = np.concatenate((f, -f))
        bodies = self.guide_body[np.concatenate((guide0, guide1))]
        output = []
        for parent, frame, hinge_axis, subtree in self.cuts:
            j = frame if parent < 0 else wp.transform(*poses[parent]) * frame
            axis = np.asarray(wp.transform_vector(j, hinge_axis))
            selected = np.isin(bodies, subtree)
            moment = np.cross(pos[selected]-point(j), force[selected]).sum(axis=0)
            output.append(float(np.dot(moment, axis)*1000))
        return output


def native_run(hand, mode, slack_mm=0., preload=.25):
    model, _, args, _, _, _ = build(hand, preload=preload)
    rest = model.tendon_segment_rest_length.numpy()
    starts = model.tendon_start.numpy()[:-1] - np.arange(model.tendon_count)
    rest[starts] += slack_mm / 1000
    model.tendon_segment_rest_length.assign(rest)
    wrists, passive = names(hand)
    ctrl = model.control()
    api = JointCommands(model, ctrl, passive)
    if mode == 'wrist':
        # Equal wrist servo for each preload level, exposing tracking under cable load.
        stiffness = model.joint_target_ke.numpy()
        stiffness[[api.joints[n]['dof'] for n in wrists]] = .65
        model.joint_target_ke.assign(stiffness)
    solver = solver_for(model)
    s, nxt = states(model)
    q, qd = wp.clone(model.joint_q), wp.clone(model.joint_qd)
    wd = WristDrive(args.wrist_winches, model, STROKE_MM/1000, args.radius, use_closure=True)
    command = wp.zeros(1)
    wrist_load = WristWrench(model, [api.joints[n]['joint'] for n in wrists])
    with wp.ScopedCapture() as capture:
        for _ in range(2):
            s.clear_forces()
            wd.apply(s, ctrl, command, DT)
            solver.step(s, nxt, ctrl, None, DT)
            s, nxt = nxt, s
    rows = []
    for frame in range(3*FPS):
        t = (frame+1)/FPS
        requested = STROKE_MM*ramp(t) if mode == 'slack' else 0.
        target = [.40*np.sin(t*2*np.pi/3), .16*np.sin(t*4*np.pi/3)] if mode == 'wrist' else [0., 0.]
        api.set_winch_mm(command, requested, STROKE_MM)
        api.set_positions_rad(dict(zip(wrists, target, strict=True)))
        for _ in range(SUBSTEPS//2):
            wp.capture_launch(capture.graph)
        newton.eval_ik(model, s, q, qd)
        joint = np.degrees(q.numpy()[api.coordinate_indices(wrists+passive[:2])])
        tendon = wd.sample(model, solver, s)
        poses = s.body_q.numpy()
        # Tendon 0 is the index flexor. All its guides are pinholes or anchors.
        end = model.tendon_start.numpy()[1]
        guide = np.array([point(wp.transform(*poses[b]), x)
                          for b, x in zip(wd.guide_bodies[:end], wd.guide_offsets[:end], strict=True)])
        rows.append(dict(t=t, travel_mm=tendon['winch_travel_m'][0]*1000,
            tension_in_N=tendon['tension_in_N'][0], tension_out_N=tendon['tension_out_N'][0],
            bend_deg=np.degrees(tendon['wrist_bend_rad'][0]), bridge_mm=tendon['bridge_length_m'][0]*1000,
            total_mm=tendon['route_length_m'][0]*1000, target_deg=np.degrees(target).tolist(),
            joint_deg=joint.tolist(), wrist_tendon_mNm=wrist_load.sample(model, solver, s, poses),
            body_q=poses.tolist(), route=guide.tolist()))
    assert not np.any(ctrl.joint_f.numpy()), 'Native routing must not inject generalized motor torques'
    return {'frames': rows, 'extra_slack_mm': slack_mm, 'preload_N': preload,
            'mode': mode, 'stiffness_wrist_Nm_per_rad': .65 if mode == 'wrist' else None}


def make_bowden(hand, model, geometry, api, changes):
    _, passive = names(hand)
    idx = api.passive_dofs(passive)
    if api.coordinate_indices(passive) != idx:
        raise ValueError('The existing Bowden kernels require scalar equal-layout indices')
    if hand == 'shadow':
        from bowden import BowdenDrive
        drive = BowdenDrive(idx, model.joint_dof_count, stroke=STROKE_MM/1000)
    else:
        from transmission import BowdenDrive
        drive = BowdenDrive(idx, model.joint_dof_count, geometry, coupling=0.)
    drive.actual = replace(drive.actual, **changes)
    drive.actual_gpu.assign(drive.actual.array())
    return drive


def shaft_lengths(q, geometry, r):
    a, b = geometry[:2], geometry[1:]
    return np.sqrt(a*a+b*b+2*a*b*np.cos(q)+2*r*r*(1-np.cos(q))-2*r*(a+b)*np.sin(q))


@wp.kernel
def add_distal_load(q: wp.array[float], coordinate: int, dof: int, k: float, force: wp.array[float]):
    force[dof] -= k * wp.max(q[coordinate], 0.)


def bowden_run(hand, kind, cap=3., stop_deg=None, **changes):
    model, _, _, geometry, _, _ = build(hand, native=False)
    wrists, passive = names(hand)
    ctrl = model.control()
    api = JointCommands(model, ctrl, passive)
    dofs, q_index = api.passive_dofs(passive), api.coordinate_indices(passive)
    if stop_deg is not None:
        top = model.joint_limit_upper.numpy()
        top[dofs[0]] = np.deg2rad(stop_deg)
        model.joint_limit_upper.assign(top)
    defaults = dict(stiffness=540., mu=.035, wrap=1.5, wrap_gain=0., slack=.0005,
                    backlash=.00015, dahl_force=0., preload=.0, max_force=cap)
    drive = make_bowden(hand, model, geometry, api, {**defaults, **changes})
    q, qd = wp.clone(model.joint_q), wp.clone(model.joint_qd)
    transmission_force = wp.zeros(model.joint_dof_count)
    load_k = .005 if kind == 'loaded' else 0.
    target = wp.zeros(model.joint_dof_count)
    targets = np.zeros(model.joint_dof_count, np.float32)
    if kind == 'fixture':
        v = q.numpy(); v[q_index] = .10; q.assign(v)
    else:
        if hand == 'shadow':
            solver, substeps = solver_for(model), SUBSTEPS
        else:
            solver, substeps = newton.solvers.SolverVBD(model, iterations=35,
                rigid_joint_linear_ke=1e5, rigid_joint_angular_ke=1e3, rigid_avbd_gamma=0,
                rigid_joint_linear_kd=.05, rigid_joint_angular_kd=.001), 96
        dt = 1/(FPS*substeps)
        s, nxt = states(model)
    def apply():
        if hand == 'shadow':
            drive.apply(q, qd, transmission_force)
        else:
            drive.apply(q, qd, target, transmission_force)
    if kind != 'fixture':
        with wp.ScopedCapture() as capture:
            for _ in range(2):
                s.clear_forces()
                newton.eval_ik(model, s, q, qd)
                apply()
                wp.copy(ctrl.joint_f, transmission_force)
                if load_k:
                    wp.launch(add_distal_load, dim=1, inputs=[q, q_index[1], dofs[1], load_k, ctrl.joint_f])
                solver.step(s, nxt, ctrl, None, dt)
                s, nxt = nxt, s
    rows = []
    for frame in range(3*FPS):
        t = (frame+1)/FPS
        u = ramp(t)
        if hand == 'shadow':
            drive.command.assign([u])
        else:
            targets[dofs] = 1.4*u
            target.assign(targets)
        if kind == 'fixture':
            apply()
        else:
            for _ in range(substeps//2):
                wp.capture_launch(capture.graph)
        qpair = q.numpy()[q_index[:2]]
        if not np.isfinite(qpair).all():
            raise RuntimeError(f'Non-finite {hand} {kind} posture at t={t:.3f}')
        tension = drive.tension.numpy()[0,:2]
        routing = drive.routing.numpy()[0,:2]
        tau = transmission_force.numpy()[dofs[:2]]
        expected = routing.T @ tension
        # Cross-check the actual Warp moment arms with independent geometry derivatives.
        eps = 2e-5
        arm_fd = -(shaft_lengths(qpair+eps, geometry[0], drive.radius) -
                   shaft_lengths(qpair-eps, geometry[0], drive.radius)) / (2*eps)
        memory = drive.memory.numpy()[0,0]
        p = drive.actual
        dl = shaft_lengths(qpair, geometry[0], drive.radius).sum()-sum(geometry[0,:2]+geometry[0,1:])
        elongation = memory[1]+dl+p.preload/p.stiffness-p.slack
        proximal = max(0., p.stiffness*elongation-p.dahl_force*memory[2]/p.dahl_length) if elongation > 0 else 0.
        rows.append(dict(t=t, motor_mm=float(memory[0]*1000), travel_play_mm=float(memory[1]*1000),
            tension_N=tension.tolist(), proximal_N=float(proximal), angles_deg=np.degrees(qpair).tolist(),
            arm_mm=(routing*1000).tolist(), tau_mNm=(tau*1000).tolist(),
            tau_bound_mNm=(np.abs(routing).sum(axis=0)*p.max_force*1000).tolist(),
            map_error_mNm=float(np.abs(tau-expected).max()*1000), fd_error_mm=float(np.abs(arm_fd-routing[0]).max()*1000),
            opposing_load_mNm=float(load_k*max(0.,qpair[1])*1000),
            direct_input_Nm=float(np.abs(ctrl.joint_f.numpy()[list(set(range(model.joint_dof_count))-set(dofs))]).max()),
            body_q=None if kind == 'fixture' else s.body_q.numpy().tolist()))
    return {'frames':rows, 'params':drive.metadata()['actual'], 'stop_deg':stop_deg, 'kind':kind, 'distal_spring_Nm_per_rad':load_k,
            'solver':None if kind == 'fixture' else type(solver).__name__}


def index_audit(hand):
    model, _, _, _, _, _ = build(hand, native=False)
    wrist, passive = names(hand)
    ctrl = model.control()
    real = JointCommands(model, ctrl, passive)
    old = ctrl.joint_target_q.numpy().copy()
    old_dofs = ctrl.joint_f.numpy().copy()
    real.set_positions_rad({wrist[0]:.21})
    touched = np.flatnonzero(np.abs(ctrl.joint_target_q.numpy()-old)>1e-6).tolist()
    assert touched == [real.joints[wrist[0]]['target']]
    assert np.array_equal(old_dofs, ctrl.joint_f.numpy())
    try:
        real.set_positions_rad({passive[0]:.2})
    except ValueError:
        rejected = True
    else:
        raise AssertionError('Passive channel accepted a position command')

    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    free = builder.add_link(label='free')
    joint = builder.add_joint_free(free, label='floating')
    builder.add_articulation([joint])
    rotor = builder.add_link(label='rotor')
    joint = builder.add_joint_revolute(-1, rotor, axis=newton.Axis.Z, label='hinge')
    builder.add_articulation([joint])
    mixed = builder.finalize()
    test = JointCommands(mixed, mixed.control())
    test.set_positions_rad({'hinge':.31})
    assert test.joints['hinge']['q'] != test.joints['hinge']['dof']
    mixed_force = test.control.joint_f.numpy()
    mixed_force[test.joints['hinge']['dof']] = .017
    test.control.joint_f.assign(mixed_force)
    return dict(wrist=real.joints[wrist[0]], finger=real.joints[passive[0]],
                rejected_passive_position=rejected, mixed=test.joints['hinge'],
                q_target=test.control.joint_target_q.numpy().tolist(), force=test.control.joint_f.numpy().tolist())


def save(hand, section, result):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT/f'{hand}_{section}.json'
    path.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    print(f'Saved {path}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('hand', choices=('shadow','flex2'))
    ap.add_argument('section', choices=('native','bowden','hydro','released','loaded'))
    args = ap.parse_args()
    setup(args.hand)
    with wp.ScopedDevice('cuda:0'):
        if args.section == 'native':
            result = {}
            for slack in (0., 7., 14.):
                result[f'slack_{int(slack)}'] = native_run(args.hand, 'slack', slack_mm=slack)
                print(f'{args.hand} slack {slack} mm', flush=True)
            for preload in (0., .8, 3.):
                result[f'preload_{preload:g}'] = native_run(args.hand,'wrist',preload=preload)
                print(f'{args.hand} wrist preload {preload} N', flush=True)
        elif args.section == 'released':
            result = native_run(args.hand, 'wrist', slack_mm=30., preload=0.)
        elif args.section == 'loaded':
            result = {label:bowden_run(args.hand,'loaded',cap=cap,stop_deg=10.)
                      for label,cap in [('load_low',.06),('load_high',3.)]}
        elif args.section == 'bowden':
            result = {'index':index_audit(args.hand)}
            for label, p in {'base':{}, 'high_mu':{'mu':.55}, 'high_wrap':{'wrap':6.},
                'high_bend':{'mu':.55,'wrap':6.}, 'play':{'backlash':.0045},
                'dahl':{'dahl_force':1.1,'dahl_length':.0025}}.items():
                result[label] = bowden_run(args.hand,'fixture',cap=30.,**p)
            for label, cap, stop in [('free_3',3.,None),('stop_3',3.,10.),('stop_0p06',.06,10.)]:
                result[label] = bowden_run(args.hand,'limit',cap=cap,stop_deg=stop)
                print(f'{args.hand} torque allocation {label}', flush=True)
        else:
            from wrist_tendon_lab.experiment_hydro import probe
            result = probe(args.hand)
        save(args.hand,args.section,result)


if __name__ == '__main__':
    main()
