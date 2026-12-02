"""Render the two recorded Newton grasps with OVRTX and a synchronized tactile atlas."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from imageio_ffmpeg import get_ffmpeg_exe
import newton
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import warp as wp

from export_replay import atlas_xy
from run import DEFAULT_HAND, PROJECT, hand_args


OUT = PROJECT / "outputs"
WIDTH, HEIGHT, PANEL = 800, 640, 368
RUNS = (("grasp.npz", "指部抓球", "fingers"), ("palm/grasp.npz", "掌面贴球", "palm"))


def compose_panel(name, points, time, active, depth, fonts):
    panel = Image.new("RGB", (PANEL, HEIGHT), "#12222b")
    draw = ImageDraw.Draw(panel)
    small, medium, large = fonts
    draw.text((24, 18), name, font=large, fill="#f0f4f1")
    draw.text((24, 66), f"全掌触觉图   ·   {len(points)} 个触点", font=medium, fill="#c5d3d4")
    for (x, y), triggered in zip(points, active, strict=True):
        radius, color = (5, "#ff922f") if triggered else (2.4, "#68ada5")
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    draw.line((24, 482, PANEL-24, 482), fill="#486069")
    draw.text((24, 498), f"已触发   {active.sum()} 点", font=medium, fill="#ffae67")
    draw.text((24, 539), f"最大压入   {1000 * depth.max():.3f} mm", font=medium, fill="#f0f4f1")
    draw.text((24, 594), f"记录时间   {time:.2f} s", font=small, fill="#b8c9cc")
    draw.text((PANEL-24, 594), "OVRTX", anchor="ra", font=small, fill="#b8c9cc")
    return panel


def render_recording(viewer, model, names, path, title, writer, peak_image, fonts, fps, paired=None):
    info = json.loads(path.with_suffix(".json").read_text())
    if info["mode"] != "grasp" or info["probe"] != "sphere" or info["fps"] != fps:
        raise ValueError(f"Expected a {fps} Hz spherical grasp recording at {path}")
    with np.load(path, allow_pickle=False) as data:
        times, positions = data["t_s"], data["world_m"]
        centers, contacts, depths = data["object_center_m"], data["contact"].astype(bool), data["depth_m"]
        if not len(times) or not np.allclose(np.diff(times), 1 / fps, atol=1e-6):
            raise ValueError(f"Recording cadence does not match the video rate at {path}")
        order = [info["joint_names"].index(name) for name in names]
        angles = data["q_rad"][:, order]
        if paired is not None:
            from comparison_panel import comparison_frame
            np.testing.assert_array_equal(paired["t_s"], times)
            np.testing.assert_array_equal(paired["newton_depth_m"], depths)
            recorded = data["body_pose_xyzw"]
            ray_peak = int(np.argmax(paired["tacmap_depth_m"].max(axis=1)))
            if info["object_id"] != model.body_count or recorded.shape[1] != model.body_count + 1:
                raise ValueError("Expected the grasp recorder to append the sphere after the hand bodies")
        atlas = np.asarray(atlas_xy(data["rest_world_m"], data["module_names"].tolist(), data["module_id"]))
        atlas *= [1, -1]
        atlas -= (atlas.max(0) + atlas.min(0)) / 2
        atlas *= min((PANEL-48) / np.ptp(atlas[:, 0]), 345 / np.ptp(atlas[:, 1]))
        atlas += [PANEL/2, 285]
        peak = int(np.argmax(depths.max(axis=1)))
        state, coords = model.state(), wp.clone(model.joint_q)
        sites = wp.empty(positions.shape[1], dtype=wp.vec3)
        radii = wp.empty(positions.shape[1], dtype=wp.float32)
        center = wp.empty(1, dtype=wp.vec3)
        for i, time in enumerate(times):
            if paired is None:
                coords.assign(angles[i])
                newton.eval_fk(model, coords, model.joint_qd, state)
            else:
                state.body_q.assign(recorded[i, :model.body_count])
            sites.assign(positions[i])
            center.assign(centers[i:i+1])
            radii.assign(np.where(contacts[i], .0024, .0011).astype(np.float32))
            colors = np.where(contacts[i, :, None], [1., .14, .012], [.055, .36, .30])
            # Let the temporal renderer settle on the first pose of each clip.
            for _ in range(8 if i == 0 else 1):
                viewer.begin_frame(float(time))
                viewer.log_state(state)
                viewer.log_points("Object/ball", center, info["sphere_radius_m"], (.025, .32, .50))
                viewer.log_points("Sensors/taxels", sites, radii, colors)
                viewer.end_frame()
            rgb = viewer.get_frame().numpy()
            if paired is None:
                image = Image.new("RGB", (WIDTH + PANEL, HEIGHT))
                image.paste(Image.fromarray(rgb), (0, 0))
                image.paste(compose_panel(title, atlas, time, contacts[i], depths[i], fonts), (WIDTH, 0))
            else:
                image = comparison_frame(rgb, atlas, time, title, paired, i, fonts)
            writer.write(image.tobytes())
            if i == peak:
                image.save(peak_image)
            if paired is not None and i == ray_peak:
                image.save(peak_image.with_name(peak_image.name.replace("-peak.png", "-oblique.png")))
        return dict(source=path.relative_to(OUT).as_posix(), frames=len(times),
                    peak_frame=peak, peak_time_s=float(times[peak]), peak_depth_mm=float(depths.max()*1000),
                    peak_frame_contacts=int(contacts[peak].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", action="store_true", help="Render the paired Newton, TacMap and TacSL fields")
    comparison = parser.parse_args().comparison
    os.environ.setdefault("PYGLET_HEADLESS", "true")
    os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / ".cache"))
    wp.config.kernel_cache_dir = str(PROJECT / ".cache/warp")
    sys.path.insert(0, str(DEFAULT_HAND))
    from model import build
    import ovrtx
    import ovstage

    fps = json.loads((OUT / "grasp.json").read_text())["fps"]
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fonts = [ImageFont.truetype(font, size, index=2) for size in (18, 23, 33)]
    target = OUT / ("comparison" if comparison else "ovrtx")
    target.mkdir(parents=True, exist_ok=True)
    with wp.ScopedDevice("cuda:0"), tempfile.TemporaryDirectory(dir=target) as workdir:
        work = Path(workdir)
        video = work / ("flex2-methods.mp4" if comparison else "flex2-tactile.mp4")
        model, names, *_ = build(hand_args(False))
        viewer = newton.viewer.ViewerRTX(width=WIDTH, height=HEIGHT, headless=True, fps=fps,
                                         async_rendering=False, environment="studio",
                                         render_settings={"omni:rtx:dlss:frameGeneration": ("bool", False)})
        runs = []
        try:
            viewer.set_model(model)
            viewer.show_joints = False
            viewer.set_camera(wp.vec3(.40, -.15, .345))
            viewer.camera.look_at(wp.vec3(.015, .028, .257))
            viewer.camera.fov = 42
            command = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                       "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH+PANEL}x{HEIGHT}",
                       "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                       "-profile:v", "main", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart",
                       str(video)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                with encoder.stdin as stream:
                    for file, title, tag in RUNS:
                        path = target / tag / "grasp.npz" if comparison else OUT / file
                        paired = None
                        if comparison:
                            with np.load(path.with_name("paired.npz")) as data:
                                paired = {key: data[key] for key in data.files}
                        runs.append(render_recording(viewer, model, names, path, title, stream,
                                                     work / f"{tag}-peak.png", fonts, fps, paired))
                        print(f"{title}: {runs[-1]['frames']} frames", flush=True)
                if encoder.wait():
                    raise RuntimeError("FFmpeg failed to encode the OVRTX frames")
        finally:
            viewer.close()
        metadata = dict(renderer="Newton ViewerRTX", ovrtx=ovrtx.__version__, ovstage=ovstage.__version__,
                        newton=newton.__version__, gpu=wp.get_device().name, fps=fps, runs=runs,
                        rtx_resolution=[WIDTH, HEIGHT], video_resolution=[WIDTH+PANEL, HEIGHT],
                        tactile_atlas="Newton / TacMap / TacSL" if comparison else "Pillow overlay from recorded contact and depth_m",
                        physics_resimulation=False)
        (work / "render.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        for asset in work.iterdir():
            asset.replace(target / asset.name)
    print(target / video.name)


if __name__ == "__main__":
    main()
