"""Generate Newton records for a general three-joint, antagonistic tendon finger."""

import argparse
import json
from pathlib import Path
import sys

import newton
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wrist_tendon_lab.routing import WristDrive, add_wrist_cable, finger_guides, point

OUTPUT = Path(__file__).resolve().parent / 'outputs/single_finger_demo.json'
FPS = 30
SUBSTEPS = 16
STROKE = .014
LENGTHS = (.065, .052, .037, .028)


def transform(x):
    return wp.transform(wp.vec3(x, 0, 0), wp.quat_identity())


def build():
    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    x = .066
    parent = -1
    bodies, joints = [], []
    shape = newton.ModelBuilder.ShapeConfig(density=1200, has_shape_collision=False)
    names = ('WR', 'MCP', 'PIP', 'DIP')
    for i, (name, length) in enumerate(zip(names, LENGTHS, strict=True)):
        body = builder.add_link(xform=transform(x), label=f'{name}_link')
        builder.add_shape_box(body, xform=transform(length / 2), hx=length / 2, hy=.007, hz=.009, cfg=shape)
        joints.append(builder.add_joint_revolute(
            parent, body, axis=newton.Axis.Z, parent_xform=transform(x if i == 0 else LENGTHS[i-1]),
            child_xform=transform(0.), label=name,
            target_ke=2. if i == 0 else 0., target_kd=.04 if i == 0 else .00065,
            limit_lower=-.65 if i == 0 else 0., limit_upper=(.65, .78, .95, .90)[i],
        ))
        bodies.append(body)
        parent = body
        x += length
    builder.add_articulation(joints, label='bench_finger')
    poses = [wp.transform(*pose) for pose in builder.body_q]
    wrist, proximal, middle, distal = bodies
    winches = []
    for sign, name in ((1, 'flexor'), (-1, 'extensor')):
        guides = finger_guides(proximal, middle, distal, forward=(1, 0, 0),
                               side=(0, sign * .0085, 0), spans=(.028, .019, .023))
        winches.append(add_wrist_cable(
            builder, poses, name=name, wrist=wrist, palm=wrist, proximal=proximal,
            forward=(1, 0, 0), flexion_side=(0, 1, 0), flexor=sign > 0,
            finger_guides=guides, passive_dofs=(2, 3), friction=.12, compliance=.002, preload=.16,
        ))
    builder.color()
    return builder.finalize(), bodies, winches


def smoothstep(value):
    x = np.clip(value, 0, 1)
    return float(x*x*(3 - 2*x))


def run(scene):
    model, bodies, winches = build()
    drive = WristDrive(winches, model, STROKE, .0085, use_closure=True)
    solver = newton.solvers.SolverXPBD(model, iterations=28, tendon_max_sweeps=32,
                                    joint_linear_relaxation=.5, joint_angular_relaxation=.3)
    state, next_state = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    control = model.control()
    q, qd = wp.clone(model.joint_q), wp.clone(model.joint_qd)
    dt = 1 / (FPS * SUBSTEPS)
    command = wp.zeros(1)
    with wp.ScopedCapture() as capture:
        for _ in range(2):
            state.clear_forces()
            drive.apply(state, control, command, dt)
            solver.step(state, next_state, control, None, dt)
            state, next_state = next_state, state

    records = []
    for i in range(4 * FPS):
        t = (i + 1) / FPS
        closure = smoothstep((t-.35)/1.35) * (1-smoothstep((t-2.25)/1.4)) if scene == 'pull' else 0.
        wrist_target = .42 * np.sin(2*np.pi*t/4) if scene == 'sweep' else 0.
        command.assign([closure])
        control.joint_target_q.assign([wrist_target, 0., 0., 0.])
        for _ in range(SUBSTEPS // 2):
            wp.capture_launch(capture.graph)
        newton.eval_ik(model, state, q, qd)
        measured = drive.sample(model, solver, state)
        poses = [wp.transform(*pose) for pose in state.body_q.numpy()]
        centers = [point(poses[b])[:2] for b in bodies]
        centers.append(point(poses[bodies[-1]], (LENGTHS[-1], 0, 0))[:2])
        eyelets = [point(poses[b], off)[:2] for b, off in zip(drive.guide_bodies, drive.guide_offsets, strict=True)]
        flexor, extensor = np.split(np.array(eyelets), 2)
        motor, eye, palm = flexor[:3]
        u, v = motor-eye, palm-eye
        up, down = measured['tension_in_N'][0], measured['tension_out_N'][0]
        reaction = up * u / np.linalg.norm(u) + down * v / np.linalg.norm(v)
        offset = eye-centers[0]
        arm = np.dot(u/np.linalg.norm(u), [-offset[1], offset[0]]) * 1000
        records.append(dict(t=t, command_mm=closure*STROKE*1000,
            travel_mm=measured['winch_travel_m'][0]*1000, route_mm=measured['route_length_m'][0]*1000,
            bridge_mm=measured['bridge_length_m'][0]*1000, bend_deg=np.degrees(measured['wrist_bend_rad'][0]),
            tension_in_n=up, tension_out_n=down, reaction_n=np.linalg.norm(reaction),
            reaction_xy_n=reaction.tolist(), arm_mm_per_rad=arm, angles_deg=np.degrees(q.numpy()).tolist(),
            joints_mm=(np.asarray(centers)*1000).tolist(), flexor_mm=(flexor*1000).tolist(),
            extensor_mm=(extensor*1000).tolist()))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    with wp.ScopedDevice('cuda:0'):
        records = {scene: run(scene) for scene in ('pull', 'sweep')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, separators=(',', ':'), allow_nan=False) + '\n')
    print(f'Wrote two four-second Newton recordings to {args.output}')


if __name__ == '__main__':
    main()
