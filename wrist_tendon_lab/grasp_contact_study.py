"""Record dynamic Hydroelastic contacts, then replay the same states in OVRTX."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import warp as wp
from newton import ShapeFlags, eval_fk
from newton._src.solvers.semi_implicit.kernels_contact import eval_body_contact_forces

from render_tendon_study import RAW, setup


FPS, STRIDE = 30, 2
DURATION = {'shadow': 5.8, 'flex2': 4.0}
SIZE = (688, 400)
LABELS = ('拇指', '食指', '中指', '无名指', '小指', '掌面')
RGB = ((252, 193, 104), (67, 224, 214), (145, 176, 255), (204, 158, 239), (236, 155, 163), (189, 222, 160))


class PatchRecorder:
    def __init__(self, sim, hand, object_body):
        self.model, self.hydro, self.object = sim.model, sim.hydro, object_body
        self.shape_body = sim.model.shape_body.numpy()
        self.shape_group = np.full(sim.model.shape_count, -1, dtype=np.int32)
        for i, label in enumerate(sim.model.shape_label):
            name = label.rsplit('/', 1)[-1]
            if hand == 'flex2' and name.startswith('Tacta_'):
                prefix = name.removeprefix('Tacta_')[:2]
                self.shape_group[i] = ('TT', 'FT', 'MT', 'RT', 'LT', 'PT').index(prefix)
            if hand == 'shadow' and name.endswith('_hydro_surface'):
                self.shape_group[i] = ('th', 'ff', 'mf', 'rf', 'lf').index(name[:2])
        self.force = wp.zeros(sim.model.body_count, dtype=wp.spatial_vector)

    def sample(self, state, dt, time):
        poses = state.body_q.numpy()
        if not np.isfinite(poses).all():
            raise RuntimeError(f'Nonfinite grasp pose at {time:.3f} s')
        pipe, contacts = self.hydro.pipeline, self.hydro.contacts
        pipe.collide(state, contacts, dt=dt)
        self.force.zero_()
        eval_body_contact_forces(self.model, state, contacts, body_f_out=self.force)
        result = pipe.hydroelastic_sdf.get_contact_surface()
        count = int(result.face_contact_count.numpy()[0])
        if count >= result.max_num_face_contacts or int(contacts.rigid_contact_count.numpy()[0]) >= contacts.rigid_contact_max:
            raise RuntimeError(f'Hydroelastic buffers filled at {time:.3f} s')
        select = result.contact_surface_depth.numpy()[:count] < 0
        pairs = result.contact_surface_shape_pair.numpy()[:count][select]
        tri = result.contact_surface_point.numpy()[:3*count].reshape(-1, 3, 3)[select]
        a_is_object = self.shape_body[pairs[:, 0]] == self.object
        finger_shape = np.where(a_is_object, pairs[:, 1], pairs[:, 0])
        group = self.shape_group[finger_shape]
        if np.any(group < 0):
            raise RuntimeError(f'Unclassified patch shapes at {time:.3f} s: {finger_shape[group<0]}')
        area = .5e6 * np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)
        return dict(t=time, body_q=poses.tolist(), object_center=poses[self.object,:3].tolist(),
            area_mm2=np.bincount(group, weights=area, minlength=len(LABELS)).tolist(),
            object_force_N=float(np.linalg.norm(self.force.numpy()[self.object,:3])),
            meshes=[tri[group==k].tolist() for k in range(len(LABELS))])


def save_capture(hand, frames, model, object_body, solver, routes, measurement):
    areas = np.asarray([row['area_mm2'] for row in frames])
    total = areas.sum(axis=1)
    centers = np.asarray([row['object_center'] for row in frames])
    if total.max() < 1 or np.ptp(centers, axis=0).max() > 1e-6:
        raise RuntimeError(f'Expected variable loaded area on a fixed object: peak {total.max()} mm²')
    output = RAW / hand / 'grasp_contact.json'
    payload = dict(frames=frames, fps=FPS/STRIDE, finger_labels=LABELS, solver=solver,
                   routes=routes, object_body=object_body, body_labels=list(model.body_label), measurement=measurement)
    tmp = output.with_suffix('.partial.json')
    tmp.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False)+'\n')
    tmp.replace(output)
    peak = np.argmax(total)
    print(f'{hand} peak {total[peak]:.2f} mm² at {frames[peak]["t"]:.2f} s; start/end {total[0]:.3f}/{total[-1]:.3f} mm²', flush=True)


def simulate_flex2():
    hand = 'flex2'
    setup(hand)
    from common import FINGERS
    from demo import Simulation

    args = SimpleNamespace(drive='native', solver='vbd', scene='grasp', reference='grasp', gravity=0.,
        self_collision=True, object='fixed', wrist_sweep=False, wrist_friction=.12, wrist_preload=.25,
        wrist_tendon_compliance=.006, wrist_stroke=.024, radius=.006, fps=FPS, iterations=40,
        substeps=128, grasp_controller='replay', contact_geometry='tacta', kh=2e7, mu=.7,
        object_center_m=(.045,.028,.322))
    sim = Simulation(args)
    sim.auto = False
    goal = sim.reference.target[-1].copy()
    finger_coordinates = [sim.joints[f'{finger}{joint}'] for finger in FINGERS for joint in (1,2,3)]
    goal[finger_coordinates] *= 1.22
    object_body = sim.object_id
    recorder = PatchRecorder(sim, hand, object_body)
    frames = []
    for i in range(round(DURATION[hand]*FPS)+1):
        t = i/FPS
        if i:
            sim.manual_goal[:] = goal if .45 < t < 2.5 else 0.
            sim.step()
        if i % STRIDE:
            continue
        frame = recorder.sample(sim.s, sim.dt, t)
        frames.append(frame)
        if i % FPS == 0:
            print(f'{hand} {t:.1f} s | area {sum(frame["area_mm2"]):.2f} mm² | net {frame["object_force_N"]:.3f} N', flush=True)
    save_capture(hand,frames,sim.model,object_body,sim.args.solver.upper(),'native','dynamic')


def replay_shadow_recording(history):
    """Restore the original closure trajectory, then sample patch area and elastic load."""
    setup('shadow')
    from hydro import HydroContact
    from tendon_experiments import build, states

    data = json.loads(history.read_text())
    cfg = data['contact']
    if cfg['response'] != 'backed' or cfg['sdf_resolution'] != 64:
        raise ValueError('Expected the 64-grid Shadow grasp with rigid support')
    model, _, _, _, pairs, object_body = build('shadow', native=True, contact_resolution=64)
    state, _ = states(model)
    if not np.allclose(state.body_q.numpy()[object_body,:3],cfg['cylinder_center_m'],atol=1e-6):
        raise ValueError('The cylinder position differs from the recorded fixture')
    sim = SimpleNamespace(model=model, hydro=HydroContact(model,pairs))
    recorder = PatchRecorder(sim, 'shadow', object_body)
    q = model.joint_q.numpy().copy()
    q_gpu = wp.clone(model.joint_q)
    labels = [label.rsplit('/',1)[-1] for label in model.joint_label]
    coordinate = model.joint_q_start.numpy()
    indices = [int(coordinate[labels.index(label)]) for label in data['joint_names']]
    rows = data['history'][:round(DURATION['shadow']*FPS)+1:STRIDE]
    frames = []
    for row in rows:
        q[indices] = row['q']
        q_gpu.assign(q)
        eval_fk(model,q_gpu,model.joint_qd,state)
        frame = recorder.sample(state,data['dt'],row['t']-rows[0]['t'])
        frame['visual_overlap_mm'] = row['penetration']['max_mm']
        frames.append(frame)
    save_capture('shadow',frames,model,object_body,data['solver'].upper(),data['transmission'],'pose-recomputed')


def paint_patches(frame, camera):
    normal = np.asarray(camera.get_front())
    right, up = np.asarray(camera.get_right()), np.asarray(camera.get_up())
    image = Image.new('RGBA', SIZE)
    draw = ImageDraw.Draw(image)
    scale = SIZE[1]/(2*np.tan(np.radians(camera.fov)/2))
    for k, mesh in enumerate(frame['meshes']):
        if not mesh:
            continue
        positions = np.asarray(mesh)-np.asarray(camera.pos)
        depth = positions @ normal
        good = np.all(depth>1e-5, axis=1)
        positions, depth = positions[good], depth[good]
        xy = np.stack((SIZE[0]/2+scale*(positions@right)/depth,
                       SIZE[1]/2-scale*(positions@up)/depth), axis=-1)
        for triangle in xy:
            draw.polygon([tuple(p) for p in triangle], fill=(*RGB[k], 222))
    return image


def render(hand):
    setup(hand)
    from rtx_backend import create_viewer
    from tendon_experiments import build, states

    folder = RAW / hand
    payload = json.loads((folder / 'grasp_contact.json').read_text())
    model, _, _, _, _, _ = build(hand, native=True, contact_resolution=64)
    # Shadow's backed variant adds shapes on the existing object, so body order stays identical.
    state, _ = states(model)
    if model.body_count != len(payload['frames'][0]['body_q']):
        raise RuntimeError('Recorded body order does not match replay model')
    if 'body_labels' in payload and list(model.body_label) != payload['body_labels']:
        raise RuntimeError('Recorded body names do not match replay model')
    assert model.body_label[payload['object_body']].rsplit('/',1)[-1] in ('sphere','hydro_test_object')
    flags = model.shape_flags.numpy()
    for k, label in enumerate(model.shape_label):
        if 'Tacta_' in label:
            flags[k] &= ~int(ShapeFlags.VISIBLE)
    model.shape_flags.assign(flags)
    dest = folder / 'grasp'
    dest.mkdir(parents=True, exist_ok=True)
    viewer, tracker = create_viewer(SimpleNamespace(width=SIZE[0], height=SIZE[1], fps=FPS,
                                                     viewer=False, rtx_environment='studio'))
    location, target, fov = ((.50,-.285,.30),(.315,-.005,.028),44.) if hand=='shadow' else (
        (.385,.345,.390),(.015,.022,.250),42.)
    try:
        viewer.set_model(model)
        viewer.set_camera(wp.vec3(*location))
        viewer.camera.look_at(wp.vec3(*target))
        viewer.camera.fov = fov
        viewer.show_joints = False
        for i, frame in enumerate(payload['frames']):
            state.body_q.assign(np.asarray(frame['body_q'], dtype=np.float32))
            for _ in range(5 if i==0 else 1):
                viewer.begin_frame(frame['t'])
                viewer.log_state(state)
                viewer.end_frame()
            image = Image.fromarray(viewer.get_frame().numpy()[..., :3])
            image.save(dest / f'{i:03d}.webp', quality=88)
            paint_patches(frame, viewer.camera).save(dest / f'{i:03d}.png', optimize=True)
        tracker.update(patch_overlay='world-space native loaded triangles projected with the OVRTX camera',
                       simulation=payload['solver'], pose_count=len(payload['frames']))
        (dest/'renderer.json').write_text(json.dumps(tracker, indent=2)+'\n')
        print(f'{hand} rendered {len(payload["frames"])} dynamic grasp poses with OVRTX', flush=True)
    finally:
        viewer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hand', choices=('shadow', 'flex2'))
    parser.add_argument('mode', choices=('simulate', 'render', 'replay-shadow'))
    parser.add_argument('--history', type=Path)
    args = parser.parse_args()
    with wp.ScopedDevice('cuda:0'):
        if args.mode=='replay-shadow':
            if args.hand!='shadow' or args.history is None:
                parser.error('replay-shadow needs hand shadow and --history')
            replay_shadow_recording(args.history)
        elif args.mode=='simulate':
            if args.hand!='flex2':
                parser.error('Shadow uses its existing verified trajectory through replay-shadow')
            simulate_flex2()
        else:
            render(args.hand)
