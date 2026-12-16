"""Build a finite skin around the original right-hand Flex2 taxel centers."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial import Delaunay, cKDTree
from trimesh.exchange.stl import load_stl

from common import DEMO_ASSETS


@dataclass
class Pad:
    name: str
    parent_link: str
    points: np.ndarray
    normals: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray


def _triangle_mesh(triangles):
    faces = np.arange(triangles.size // 3).reshape(-1, 3)
    return trimesh.Trimesh(triangles.reshape(-1, 3), faces, process=False)


def _outer_normals(points, link_stl, chart_normal, pitch):
    # Ignore invalid facets in the release STL and query only the local CAD.
    with link_stl.open("rb") as stream:
        geometry = load_stl(stream)
    triangles = geometry["vertices"][geometry["faces"]]
    triangles = triangles[np.isfinite(triangles).all(axis=(1, 2))].astype(float)
    lo, hi = points.min(0) - 3 * pitch, points.max(0) + 3 * pitch
    nearby = (triangles.max(1) >= lo).all(1) & (triangles.min(1) <= hi).all(1)
    triangles = triangles[nearby]
    local = _triangle_mesh(triangles)
    _, _, idx = local.nearest.on_surface(points)
    if np.median(local.face_normals[idx] @ chart_normal) < 0:
        chart_normal = -chart_normal
    # At a thin wall the nearest face can belong to the back of the link.
    outer = _triangle_mesh(triangles[local.face_normals @ chart_normal > 0])
    _, distance, idx = outer.nearest.on_surface(points)
    if distance.max() > pitch / 2:
        raise ValueError(f"No nearby outward CAD surface in {link_stl}")
    return chart_normal, outer.face_normals[idx].copy()


def reconstruct_pad(points, link_stl, thickness=0.0015):
    """Return closed mesh and outward taxel normals in the parent link frame (m)."""
    points = np.asarray(points, dtype=float)
    pitch = np.median(cKDTree(points).query(points, k=2)[0][:, 1])
    centered = points - points.mean(axis=0)
    u, _, chart_normal = np.linalg.svd(centered, full_matrices=False)[2]
    chart_normal, normals = _outer_normals(points, Path(link_stl), chart_normal, pitch)
    v = np.cross(chart_normal, u)
    uv = np.column_stack((centered @ u, centered @ v))
    faces = Delaunay(uv).simplices.copy()
    # Discard triangles whose circumradius exceeds two pitches to avoid
    # bridging across the palm cutout.
    a, b, c = uv[faces].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    double_area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    lengths = np.linalg.norm(ab, axis=1) * np.linalg.norm(ac, axis=1) * np.linalg.norm(b - c, axis=1)
    faces = faces[(double_area > 0) & (lengths <= 4 * pitch * double_area)]
    if len(np.unique(faces)) != len(points):
        raise ValueError("Outer skin triangulation omitted a taxel")

    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    start, end = edges[counts[inverse] == 1].T
    if len(set(start)) != len(start) or set(start) != set(end):
        raise ValueError("Invalid skin boundary")
    unit_edges = uv[end] - uv[start]
    unit_edges /= np.linalg.norm(unit_edges, axis=1, keepdims=True)
    side = np.column_stack((unit_edges[:, 1], -unit_edges[:, 0]))
    previous = np.zeros_like(uv)
    previous[end] = side
    scale = 0.5 * pitch / (1 + (previous[start] * side).sum(axis=1))
    delta = (previous[start] + side) * scale[:, None]
    shift = delta[:, :1] * u + delta[:, 1:] * v
    # Extend the rim in its local CAD tangent plane. The top vertices at the
    # actual sensing sites stay at their original coordinates.
    height = (shift * normals[start]).sum(axis=1) / (normals[start] @ chart_normal)
    shift -= height[:, None] * chart_normal
    top = np.vstack((points, points[start] + shift))
    rim_index = np.full(len(points), -1, dtype=int)
    rim_index[start] = len(points) + np.arange(len(start))
    oa, ob = rim_index[start], rim_index[end]
    surface = np.vstack((faces, np.column_stack((end, start, oa)), np.column_stack((end, oa, ob))))
    size = len(top)
    bottom = top - thickness * np.vstack((normals, normals[start]))
    walls = np.vstack((np.column_stack((oa, oa + size, ob + size)), np.column_stack((oa, ob + size, ob))))
    faces = np.vstack((surface, surface[:, ::-1] + size, walls))
    vertices = np.vstack((top, bottom))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError(f"Invalid closed sensing skin for {link_stl}")
    return vertices.astype(np.float32), faces.astype(np.int32), normals.astype(np.float32)


@lru_cache(maxsize=1)
def load_full_hand_pads():
    root = DEMO_ASSETS / "tactile"
    layout = yaml.safe_load((root / "module_binding_template.yaml").read_text())
    pads = {}
    for name, spec in layout["right_hand_default_modules"].items():
        points = np.load(root / spec["points_npy"]).astype(float) * layout["point_scale"]
        parent = spec["parent_link"]
        vertices, faces, normals = reconstruct_pad(points, DEMO_ASSETS / "meshes/right" / (parent + ".STL"))
        pads[name] = Pad(name, parent, points, normals, vertices, faces)
    return pads
