"""Record the current Flex2 simulator and OVRTX frames for the tendon explainer."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'flex2_tendon_newton'))
os.environ.setdefault('PYGLET_HEADLESS', 'true')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

from demo import Simulation
from common import GESTURES
from newton.examples.tendon.utils import get_tendon_cable_lines
from rtx_backend import create_viewer
from wrist_tendon_lab.routing import point

FPS = 30
SIZE = (1008, 688)
DURATIONS = {'actuation': 4.7, 'sweep': 4.0, 'contact': 3.5}


def config(scene, solver):
    contact = scene == 'contact'
    return SimpleNamespace(
        drive='native', solver=solver, scene='grasp' if contact else 'gestures',
        reference='grasp' if contact else 'isaacsim', gravity=0.0,
        self_collision=True, object='fixed', wrist_sweep=scene == 'sweep',
        wrist_friction=.12, wrist_tendon_compliance=.006, wrist_preload=.25,
        wrist_stroke=.024, radius=.006, fps=FPS, iterations=40,
        substeps=128 if contact else 16, grasp_controller='replay',
        contact_geometry='tacta', kh=2e7, mu=.7, width=SIZE[0], height=SIZE[1],
        viewer=False, rtx_environment='studio',
    )


def project(camera, world):
    delta = world - np.asarray(camera.pos)
    depth = np.dot(delta, camera.get_front())
    scale = camera.height / (2 * depth * np.tan(np.deg2rad(camera.fov) / 2))
    return [float(camera.width / 2 + scale * np.dot(delta, camera.get_right())),
            float(camera.height / 2 - scale * np.dot(delta, camera.get_up()))]


class FingerView:
    def __init__(self, sim):
        assert sim.model.tendon_label[0] == 'FF_flexor'
        first, end = sim.model.tendon_start.numpy()[:2]
        self.bodies = sim.model.tendon_guide_body.numpy()[first:end]
        self.offsets = sim.model.tendon_guide_offset.numpy()[first:end]
        self.sim = sim
        self.joints = {name: sim.joints[name] for name in ('WR1', 'WR2', 'FF3', 'FF2', 'FF1')}

    def draw(self, viewer, t):
        sim = self.sim
        poses = [wp.transform(*pose) for pose in sim.s.body_q.numpy()]
        guides = np.array([point(poses[b], offset) for b, offset in zip(self.bodies, self.offsets, strict=True)])
        sx, ex = get_tendon_cable_lines(sim.solver, sim.model, sim.s)
        # FF_flexor is the first tendon. All its spans are straight pinhole spans.
        focus = len(guides) - 1
        viewer.begin_frame(t)
        viewer.log_state(sim.s)
        viewer.log_lines('other_tendons', sx[focus:], ex[focus:], (.16, .56, .62), width=.00035)
        viewer.log_lines('index_flexor', sx[:focus], ex[:focus], (1., .57, .10), width=.00105)
        if sim.hydro:
            sim.hydro.draw(viewer)
        viewer.end_frame()
        joint_pixels = {}
        for name, j in self.joints.items():
            local = wp.transform(*sim.xp[j])
            pose = poses[sim.jp[j]] * local if sim.jp[j] >= 0 else local
            joint_pixels[name] = project(viewer.camera, point(pose))
        return guides, [project(viewer.camera, p) for p in guides], joint_pixels


def sample(sim, t, world, guides, joints):
    raw = sim.sample(t)
    tendon = raw['wrist_tendons']
    tension_in, tension_out = tendon['tension_in_N'][0], tendon['tension_out_N'][0]
    before, after = world[0] - world[1], world[2] - world[1]
    reaction = tension_in * before / np.linalg.norm(before) + tension_out * after / np.linalg.norm(after)
    row = {
        't': t, 'guides_px': guides, 'joints_px': joints, 'guides_world_m': world.tolist(),
        'spool_mm': tendon['winch_travel_m'][0] * 1000,
        'bridge_mm': tendon['bridge_length_m'][0] * 1000,
        'route_mm': tendon['route_length_m'][0] * 1000,
        'bend_deg': float(np.degrees(tendon['wrist_bend_rad'][0])),
        'load_in_n': tension_in, 'load_out_n': tension_out,
        'reaction_n': float(np.linalg.norm(reaction)), 'reaction_vector_n': reaction.tolist(),
        'angle_deg': {name: float(np.degrees(raw['q'][sim.joints[name]])) for name in joints},
        'self_contacts': raw['self_contacts']['contact_count'],
    }
    if sim.hydro:
        row.update(contact_faces=raw['hydro']['contact_count'], index_contact_n=raw['group_force_N'][1],
                   max_body_contact_n=raw['hydro']['max_body_force_N'], object_world_m=raw['object_position'])
        wrenches = sim.hydro.wrenches.numpy()[sim.pad_bodies]
        row['pad_wrenches_world'] = {name: {'force_n': wrench[:3].tolist(), 'torque_nm': wrench[3:].tolist()}
                                    for name, wrench in zip(sim.pad_labels, wrenches, strict=True)}
    return row


def capture(scene, solver, output):
    directory = output / scene
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / 'telemetry.json'
    args = config(scene, solver)
    sim = Simulation(args)
    camera = (.43, .35, .395) if scene != 'contact' else (.46, .42, .42)
    viewer, rendering = create_viewer(args)
    try:
        viewer.set_model(sim.model)
        viewer.set_camera(wp.vec3(*camera))
        viewer.camera.look_at(wp.vec3(.006, .019, .236))
        viewer.show_joints = False
        view = FingerView(sim)
        if scene == 'actuation':
            sim.auto = False
            fist = GESTURES['fist']['joints']
            target = np.array([fist.get(name, 0.) for name in sim.names], dtype=np.float32)
            for finger in ('FF', 'MF', 'RF', 'LF'):
                target[sim.joints[f'{finger}1']] = target[sim.joints[f'{finger}2']]
        records = []
        metadata.unlink(missing_ok=True)
        for step in range(round(DURATIONS[scene] * FPS)):
            t = (step + 1) / FPS
            if scene == 'actuation':
                sim.manual_goal[:] = target if .4 < t < 2.55 else 0.0
            sim.step()
            world, guides, joints = view.draw(viewer, t)
            if step == 0:
                for _ in range(4):
                    view.draw(viewer, t)
            row = sample(sim, t, world, guides, joints)
            if sim.hydro:
                row['object_px'] = project(viewer.camera, point(wp.transform(*sim.s.body_q.numpy()[sim.object_id])))
            records.append(row)
            frame = viewer.get_frame().numpy()[..., :3]
            Image.fromarray(frame).save(directory / f'{step:04d}.jpg', quality=93)
            if (step + 1) % FPS == 0:
                print(f'{scene} {t:.1f} s · {len(records)} frames', flush=True)
        result = {'scene': scene, 'solver': solver.upper(), 'fps': FPS, 'dt': sim.dt,
                  'rendering': rendering, 'notes': 'Zero gravity, native tendons, self-collision enabled.',
                  'frames': records}
        if scene == 'sweep':
            result['scan'] = sim.wrist_drive.scan(sim.model, sim.wrist_ids, sim.wrist_amplitude)
        metadata.write_text(json.dumps(result, separators=(',', ':')) + '\n')
        print(f'Saved {len(records)} frames to {directory}', flush=True)
    finally:
        viewer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=DURATIONS)
    parser.add_argument('--solver', choices=('xpbd', 'vbd'), default='vbd')
    parser.add_argument('--output', type=Path, default=ROOT / 'wrist_tendon_lab/outputs/tendon_principle/raw')
    args = parser.parse_args()
    with wp.ScopedDevice('cuda:0'):
        capture(args.scene, args.solver, args.output)


if __name__ == '__main__':
    main()
