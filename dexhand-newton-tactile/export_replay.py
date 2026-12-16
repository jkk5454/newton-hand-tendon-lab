"""Export Newton Flex2 grasp recordings to a self-contained, offline 3D replay."""
import argparse
import base64
from html import escape
from importlib.resources import files
import io
import json
from pathlib import Path
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from preview import preview_geometry, render_preview

PROJECT = Path(__file__).resolve().parent
DEFAULT_URDF = PROJECT.parent / "flex2_tendon_newton/assets/flex2_right_no_mimic.urdf"


def packed(array, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def vector(node, key, default):
    return np.fromstring(node.get(key, default) if node is not None else default, sep=" ")


def origin(node):
    matrix = np.eye(4)
    matrix[:3, 3] = vector(node, "xyz", "0 0 0")
    matrix[:3, :3] = Rotation.from_euler("xyz", vector(node, "rpy", "0 0 0")).as_matrix()
    return matrix


def hand_geometry(robot, urdf):
    meshes = []
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")
            source = geometry.find("mesh")
            if source is not None:
                mesh = trimesh.load_mesh(urdf.parent / source.attrib["filename"])
                limit = 8000 if link.attrib["name"] in ("base_link", "WR2_Link") else 2400
                if len(mesh.faces) > limit:
                    mesh = mesh.simplify_quadric_decimation(face_count=limit)
                mesh.apply_scale(vector(source, "scale", "1 1 1"))
            elif geometry.find("box") is not None:
                mesh = trimesh.creation.box(extents=vector(geometry.find("box"), "size", "0 0 0"))
            else:
                raise ValueError(f"Unsupported visual for {link.attrib['name']}")
            mesh.apply_transform(origin(visual.find("origin")))
            if len(mesh.vertices) > 65535:
                raise ValueError("Mesh exceeds 16-bit index range")
            meshes.append(dict(link=link.attrib["name"], vertices=packed(mesh.vertices),
                               faces=packed(mesh.faces, "<u2")))
    return meshes


def link_poses(robot, q, names):
    """Batched fixed-base URDF forward kinematics using recorded Newton joint angles."""
    joints = robot.findall("joint")
    children = {j.find("child").attrib["link"] for j in joints}
    base, = set(link.attrib["name"] for link in robot.findall("link")) - children
    transforms = {base: np.tile(np.eye(4), (len(q), 1, 1))}
    while joints:
        pending = []
        for j in joints:
            parent = j.find("parent").attrib["link"]
            if parent not in transforms:
                pending.append(j)
                continue
            pose = transforms[parent] @ origin(j.find("origin"))
            if j.attrib["type"] != "fixed":
                if j.attrib["type"] not in ("revolute", "continuous"):
                    raise ValueError(f"Unsupported joint {j.attrib['name']}")
                angle = q[:, names.index(j.attrib["name"])]
                axis = vector(j.find("axis"), "xyz", "1 0 0")
                rotation = Rotation.from_rotvec(angle[:, None] * (axis / np.linalg.norm(axis)))
                pose[:, :3, :3] = pose[:, :3, :3] @ rotation.as_matrix()
            transforms[j.find("child").attrib["link"]] = pose
        if len(pending) == len(joints):
            raise ValueError("Unreachable joints in URDF")
        joints = pending
    return transforms


def atlas_xy(rest, modules, ids):
    centers = {name: rest[ids == i].mean(0) for i, name in enumerate(modules)}
    forward = np.mean([centers[n] for n in ("FT1", "MT1", "RT1", "LT1")], axis=0) - centers["PT1"]
    forward /= np.linalg.norm(forward)
    across = centers["LT1"] - centers["FT1"]
    across -= np.dot(across, forward) * forward
    across /= np.linalg.norm(across)
    return np.round((rest - centers["PT1"]) @ np.column_stack((across, forward)) * 1000, 3).tolist()


def recording(path, title, robot, meshes):
    info = json.loads(path.with_suffix(".json").read_text())
    if info["mode"] != "grasp" or info["probe"] != "sphere":
        raise ValueError(f"{path} is not a spherical grasp recording")
    with np.load(path, allow_pickle=False) as d:
        t = d["t_s"]
        if not len(t) or np.any(np.diff(t) <= 0):
            raise ValueError(f"Expected strictly increasing sample times in {path}")
        if any(not np.isfinite(d[key]).all() for key in
               ("q_rad", "world_m", "depth_m", "force_local_N", "object_center_m", "t_s")):
            raise ValueError(f"Nonfinite data in {path}")
        poses = link_poses(robot, d["q_rad"], info["joint_names"])
        ids, modules = d["module_id"], d["module_names"].tolist()
        local = np.column_stack((d["local_m"], np.ones(len(ids))))
        pad_poses = np.stack([poses[name] for name in d["link_names"]], axis=1)[:, ids, :3]
        error = np.linalg.norm((pad_poses @ local[..., None])[..., 0] - d["world_m"], axis=-1).max()
        if error > .0005:
            raise ValueError(f"{path}: recorded taxels disagree with URDF by {error * 1000:.3f} mm")
        normals = (pad_poses[..., :3] @ d["local_normal"][..., None])[..., 0]
        # Three.js Matrix4.fromArray reads column-major.
        matrices = np.stack([poses[m["link"]] for m in meshes], axis=1).swapaxes(-1, -2)
        return dict(name=title, time=t.tolist(), radius=info["sphere_radius_m"], fps=info["fps"],
                    newton=info["newton"], modules=modules, moduleId=ids.tolist(),
                    atlas=atlas_xy(d["rest_world_m"], modules, ids), pose=packed(matrices),
                    center=packed(d["object_center_m"]), world=packed(d["world_m"]),
                    depth=packed(d["depth_m"] * 1000), contact=packed(d["contact"], "u1"),
                    force=packed(d["force_local_N"]), normals=packed(normals), alignment_mm=float(error * 1000),
                    engage=1000 * info["readout"]["engage_m"], release=1000 * info["readout"]["release_m"])


def three_library():
    # Reuse the MIT Three.js and controls distributed in trimesh's offline viewer.
    resource = files("trimesh").joinpath("resources/templates/viewer.zip")
    with zipfile.ZipFile(io.BytesIO(resource.read_bytes())) as z:
        template = z.read("viewer.html.template").decode()
    start = template.index("<script>") + len("<script>")
    end_marker = "THREE.TrackballControls=TrackballControls;})();"
    end = template.index(end_marker, start) + len(end_marker)
    return template[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--recording", type=Path, action="append",
                        help="Grasp NPZ with its sibling JSON. Repeat for more than one replay.")
    parser.add_argument("--title", action="append", help="Display title for each recording, in order.")
    parser.add_argument("--out", type=Path, default=PROJECT / "outputs/flex2-grasp.html")
    args = parser.parse_args()
    paths = args.recording or [PROJECT / "outputs/grasp.npz", PROJECT / "outputs/palm/grasp.npz"]
    titles = args.title or ([p.parent.name for p in paths] if args.recording else ["指部抓球", "掌面贴球"])
    if len(paths) != len(titles):
        parser.error("Each recording needs a title when --title is supplied")
    robot = ET.parse(args.urdf).getroot()
    meshes = hand_geometry(robot, args.urdf)
    runs = [recording(path, name, robot, meshes) for path, name in zip(paths, titles, strict=True)]
    payload = json.dumps(dict(meshes=meshes, runs=runs), ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    geometry = preview_geometry(meshes)
    previews = []
    for i, run in enumerate(runs):
        gif = render_preview(run, geometry)
        if i == 0:
            args.out.with_suffix(".gif").write_bytes(gif)
        title = escape(run["name"])
        image = base64.b64encode(gif).decode("ascii")
        figure = (f'<img src="data:image/gif;base64,{image}" alt="{title}：Flex2 手、圆球和逐帧触觉">'
                  f'<p>{title} · {len(run["time"])} 帧 · {len(run["moduleId"])} 个触点'
                  ' · 橙色为触发点</p>')
        if i:
            figure = f'<details><summary>{title}</summary>{figure}</details>'
        previews.append(figure)

    template = (PROJECT / "replay_template.html.in").read_text()
    library = three_library()
    controller = (PROJECT / "canvas_stage.js").read_text() + "\n" + (PROJECT / "replay.js").read_text()
    runtime = f"""(function () {{
"use strict";
try {{
{controller}
}} catch (error) {{
  console.error("Flex2 replay initialization", error);
  document.getElementById("interactive").hidden = true;
  document.getElementById("fallback").hidden = false;
  document.getElementById("bootStatus").textContent = "回放初始化失败 · " + error.message;
}}
}})();"""
    editor_html = args.out.with_suffix(".vscode.html")
    editor_js = args.out.with_suffix(".vscode.js")

    def write_page(path, startup, script_tags):
        html = template.replace("<!--__SCRIPTS__-->", script_tags).replace("<!--__STARTUP__-->", startup)
        path.write_text(html.replace("__REPLAY_DATA__", payload), encoding="utf-8")

    # Resolve beside the document using the preview host's workspace URI.
    resource = "./" + quote(editor_js.name, safe="")
    editor_js.write_text(library + "\n;\n" + runtime, encoding="utf-8")
    write_page(editor_html,
               f'<p id="bootStatus">等待 HTML Preview 加载工作区脚本 {escape(editor_js.name)}…</p>',
               f'<script defer src="{escape(resource, quote=True)}"></script>')
    write_page(args.out,
               '<h2>抓球动画</h2>' + "\n".join(previews) +
               f'<p id="bootStatus">VS Code HTML Preview 请打开同目录的 {escape(editor_html.name)}。</p>',
               f"<script>{library}</script>\n<script>{runtime}</script>")
    print(f"VS Code HTML Preview: {editor_html.resolve()} (with {editor_js.name})")
    for run in runs:
        print(f"{run['name']}: {len(run['time'])} frames, max alignment error {run['alignment_mm']:.4f} mm")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
