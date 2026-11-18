"""Recompute a static probe sweep and render the actual hand and probe with OVRTX."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import warp as wp

from render_tendon_study import RAW, load, setup
from compose_principle import Graphics, locate_font
from wrist_tendon_lab.experiment_hydro import ContactBench


SIZE = (688, 400)
DEPTHS_MM = (-9., -7., -5., -3., -2., -1., -.5, -.25, 0., .11, .22, .33, .44, .55, .66, .78,
             .89, 1., 1.12, 1.23, 1.35)


def project(camera, point):
    # The OVRTX camera and these annotations share the vertical FOV and orientation.
    ray = point - camera.pos
    half_height = np.dot(ray, camera.get_front()) * np.tan(np.radians(camera.fov) / 2)
    x = SIZE[0] / 2 + SIZE[1] / 2 * np.dot(ray, camera.get_right()) / half_height
    y = SIZE[1] / 2 - SIZE[1] / 2 * np.dot(ray, camera.get_up()) / half_height
    return np.array([x, y])


def annotate(image, camera, reference, normal, probe_center, gfx, hand):
    draw = ImageDraw.Draw(image)
    target = project(camera, reference)
    cx, cy = target
    draw.ellipse((cx-7, cy-7, cx+7, cy+7), outline='#60ecdf', width=2)
    label = (int(max(10, cx-68)), int(max(14, cy-66)))
    draw.line((tuple(target + [-3, -7]), (label[0]+55, label[1]+23)), fill='#60ecdf', width=2)
    draw.rounded_rectangle((label[0]-6, label[1]-4, label[0]+105, label[1]+23), radius=5, fill='#19252e')
    gfx.text(draw, label, '食指末节', 16, '#dcfffa', True)

    # Draw the feed arrow beside the object, along its actual world-space path.
    tail = project(camera, reference + normal*.037)
    end = project(camera, reference + normal*.010)
    direction = end-tail
    direction /= np.linalg.norm(direction)
    cross = np.array([-direction[1], direction[0]])
    shift = cross*24
    if shift[1] < 0:
        shift = -shift
    tail, end = tail+shift, end+shift
    draw.line((tuple(tail), tuple(end)), fill='#ffd388', width=3)
    draw.polygon([tuple(end), tuple(end-10*direction+5*cross), tuple(end-10*direction-5*cross)], fill='#ffd388')
    gfx.text(draw, tuple((tail+end)/2+[0, 8]), '进给', 14, '#ffd388', True, anchor='mt')

    center = project(camera, probe_center)
    title = '圆柱探针 · Ø44 × 92 mm' if hand == 'shadow' else '球形探针 · Ø80 mm'
    label = tuple(np.clip(center+[0, 34], (110, 46), (SIZE[0]-115, SIZE[1]-27)))
    lx, ly = label
    draw.rounded_rectangle((lx-104, ly-5, lx+104, ly+20), radius=5, fill='#19252e')
    gfx.text(draw, label, title, 15, '#fff2d4', True, anchor='mt')


def replay(hand):
    setup(hand)
    from rtx_backend import create_viewer

    recorded = load(hand, 'hydro')
    normal = np.asarray(recorded['normal'])
    reference = np.asarray(recorded['surface_point_m'])
    resolutions = sorted(map(int, recorded['resolutions']))
    payload = {'normal': normal.tolist(), 'surface_point_m': reference.tolist(), 'resolutions': {}}
    for resolution in resolutions:
        bench = ContactBench(hand, resolution)
        rows = [bench.evaluate(reference, normal, depth, keep=True) for depth in DEPTHS_MM]
        for prev in recorded['resolutions'][str(resolution)][:3]:
            row = rows[DEPTHS_MM.index(prev['depth_mm'])]
            if abs(row['area_mm2']-prev['area_mm2']) > .02:
                raise RuntimeError(f'{hand} SDF {resolution} does not reproduce the existing anchor data: {row["depth_mm"]}')
        if rows[0]['area_mm2'] != 0 or rows[-1]['area_mm2'] <= 0:
            raise RuntimeError('Expected a separated starting pose followed by a loaded final pose')
        payload['resolutions'][str(resolution)] = rows
        print(f'{hand} SDF {resolution}: {len(rows)} fixed poses solved', flush=True)

    fine_rows = payload['resolutions'][str(resolutions[-1])]
    payload['pad_vertices_m'] = bench.vertices.tolist()
    payload['reduction_at_end'] = recorded['resolutions'][str(resolutions[-1])][-1]
    payload['probe'] = {'shape': 'cylinder' if hand == 'shadow' else 'sphere', 'radius_mm': bench.radius*1000}
    if hand == 'shadow':
        payload['probe']['length_mm'] = 92.

    dest = RAW / hand / 'probe'
    dest.mkdir(parents=True, exist_ok=True)
    graphics = Graphics(locate_font('NotoSansCJK-Regular.ttc'), locate_font('NotoSansCJK-Bold.ttc'))
    viewer, tracker = create_viewer(SimpleNamespace(width=SIZE[0], height=SIZE[1], fps=24,
                                                     viewer=False, rtx_environment='studio'))
    try:
        model, state = bench.model, bench.state
        flags = model.shape_flags.numpy()
        from newton import ShapeFlags
        for k, label in enumerate(model.shape_label):
            if 'Tacta_' in label:
                flags[k] &= ~int(ShapeFlags.VISIBLE)
        model.shape_flags.assign(flags)
        viewer.set_model(model)
        viewer.show_joints = False
        # These side views leave the probe and the index finger visible together.
        if hand == 'shadow':
            offset, look = np.array([-.055, -.205, .085]), np.array([-.069, .009, .001])
        else:
            offset, look = np.array([-.077, .218, .055]), np.array([-.015, -.012, -.053])
        viewer.set_camera(wp.vec3(*(reference+offset)))
        viewer.camera.look_at(wp.vec3(*(reference+look)))
        viewer.camera.fov = 49.
        for i, row in enumerate(fine_rows):
            state.body_q.assign(np.asarray(row['body_q'], dtype=np.float32))
            for _ in range(5 if i == 0 else 1):
                viewer.begin_frame(i / 24)
                viewer.log_state(state)
                viewer.end_frame()
            frame = Image.fromarray(viewer.get_frame().numpy()[..., :3])
            annotate(frame, viewer.camera, reference, normal, np.asarray(row['object_center_m']), graphics, hand)
            frame.save(dest / f'{i:02d}.webp', quality=90)
        tracker.update(layout='OVRTX static Newton probe replay', pose_count=len(fine_rows))
        payload['renderer'] = tracker
        target = RAW / hand / 'probe_sweep.json'
        pending = target.with_suffix('.partial.json')
        pending.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False)+'\n')
        pending.replace(target)
        print(f'Saved {target}', flush=True)
    finally:
        viewer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hand', choices=('shadow', 'flex2'))
    args = parser.parse_args()
    with wp.ScopedDevice('cuda:0'):
        replay(args.hand)
