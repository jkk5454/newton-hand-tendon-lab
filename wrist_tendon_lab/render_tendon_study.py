"""Replay the recorded Newton states and native contact triangles in OVStage/OVRTX."""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
from PIL import Image
import warp as wp

os.environ.setdefault('PYGLET_HEADLESS', 'true')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
from tendon_experiments import OUTPUT, build, setup, states

SIZE = (608, 432)
STEP = 5
RAW = OUTPUT / 'raw'
REPLAY = {
    'slack_0': 'native', 'slack_14': 'native',
    'stop_0p06': 'bowden', 'stop_3': 'bowden',
    'preload_0': 'native', 'preload_3': 'native',
}


def load(hand, key):
    return json.loads((OUTPUT/f'{hand}_{key}.json').read_text())


def save_frame(viewer, path):
    Image.fromarray(viewer.get_frame().numpy()[..., :3]).save(path, quality=92)


def draw(viewer, state, row, count, time, view):
    state.body_q.assign(np.array(row['body_q'][:count], dtype=np.float32))
    viewer.begin_frame(time)
    viewer.log_state(state)
    path = row.get('route')
    if path:
        guide = np.asarray(path, np.float32)
        taut = row['tension_out_N'] > .015
        color = (1., .52, .12) if taut else (.34, .60, .72)
        viewer.log_lines('index_tendon', wp.array(guide[:-1], dtype=wp.vec3),
                         wp.array(guide[1:], dtype=wp.vec3), color, width=.0012)
    if view:
        mesh = np.asarray(view['triangles'], dtype=np.float32).reshape(-1,3)
        if len(mesh) == 0:
            mesh = np.zeros((3,3), np.float32)
        else:
            mesh += view['normal']*.004
        viewer.log_mesh('contact_patch_exploded', wp.array(mesh, dtype=wp.vec3),
                        wp.array(np.arange(len(mesh), dtype=np.int32), dtype=int),
                        color=(.05, .94, .72), dynamic=True, backface_culling=False)
    viewer.end_frame()


def render(hand, loaded_only):
    setup(hand)
    from rtx_backend import create_viewer
    recorded = {key:load(hand,key) for key in ('loaded',) if loaded_only}
    if not loaded_only:
        recorded = {key:load(hand,key) for key in ('native','bowden','hydro')}
    replay = {'load_low':'loaded', 'load_high':'loaded'} if loaded_only else REPLAY
    model, _, _, _, _, _ = build(hand, native=False)
    state, _ = states(model)
    viewer, tracker = create_viewer(SimpleNamespace(width=SIZE[0],height=SIZE[1],fps=24,
                                                   viewer=False,rtx_environment='studio'))
    folder = RAW/hand
    folder.mkdir(parents=True, exist_ok=True)
    try:
        viewer.set_model(model)
        pose = ((.54, -.32, .32),(.32,0,0)) if hand == 'shadow' else ((.43,.35,.395),(.006,.019,.236))
        viewer.set_camera(wp.vec3(*pose[0])); viewer.camera.look_at(wp.vec3(*pose[1]))
        viewer.show_joints = False
        for key, section in replay.items():
            path = folder/key
            path.mkdir(exist_ok=True)
            rows = recorded[section][key]['frames']
            indices = list(range(0, len(rows), STEP))
            if indices[-1] != len(rows)-1:
                indices.append(len(rows)-1)
            for j, idx in enumerate(indices):
                row = rows[idx]
                for _ in range(4 if j == 0 else 1):
                    draw(viewer,state,row,model.body_count,row['t'],None)
                save_frame(viewer,path/f'{idx:03d}.jpg')
            print(f'OVRTX {hand} {key} · {len(indices)} frames', flush=True)
        if loaded_only:
            return
        hydro = recorded['hydro']
        axis = np.array(hydro['normal']); center = np.array(hydro['surface_point_m'])
        # Inspect the complete triangle patch on the original distal finger, from the probe side.
        offset = axis*.10 + np.array([0., .012, .015])
        viewer.set_camera(wp.vec3(*(center+offset)))
        viewer.camera.look_at(wp.vec3(*center))
        viewer.camera.fov = 32.
        for res, rows in hydro['resolutions'].items():
            for k in (0,2):
                view = {**rows[k], 'normal':axis}
                for _ in range(5):
                    draw(viewer,state,view,model.body_count,10+k,view)
                save_frame(viewer, folder/f'hydro_{res}_{k}.jpg')
        tracker.update(replay_stride=STEP, source='recorded Newton body_q and native contact surface triangles',
                       patch_display_offset_mm=4.)
        (folder/'renderer.json').write_text(json.dumps(tracker,indent=2)+'\n')
        print(f'OVRTX {hand} complete',flush=True)
    finally:
        viewer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('hand',choices=('shadow','flex2'))
    ap.add_argument('--loaded-only',action='store_true')
    args = ap.parse_args()
    with wp.ScopedDevice('cuda:0'):
        render(args.hand, args.loaded_only)


if __name__ == '__main__':
    main()
