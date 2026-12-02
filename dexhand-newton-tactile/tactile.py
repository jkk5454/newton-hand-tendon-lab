"""Passive, link-mounted Warp taxels for sphere and closed mesh targets in Newton 1.8."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
import yaml


@dataclass
class Layout:
    modules: list[str]
    links: list[str]
    positions: np.ndarray
    normals: np.ndarray
    modules_by_taxel: np.ndarray
    bodies_by_taxel: np.ndarray

    @classmethod
    def from_flex2(cls, directory: Path, bodies: dict[str, int]):
        config = yaml.safe_load((directory / "module_binding_template.yaml").read_text())
        if config["coordinate_frame"] != "parent_link_local":
            raise ValueError("Expected taxels in parent link coordinates")
        names, links, positions, normals, modules, parents = [], [], [], [], [], []
        for i, (name, spec) in enumerate(config["right_hand_default_modules"].items()):
            p = np.load(directory / spec["points_npy"]) * config["point_scale"]
            n = np.load(directory / spec["normals_npy"])
            if p.shape != (spec["taxel_count"], 3) or p.shape != n.shape:
                raise ValueError(f"Invalid layout for {name}")
            rotation = np.asarray(spec.get("source_to_link_rotation", np.eye(3)))
            p, n = p @ rotation.T, n @ rotation.T
            length = np.linalg.norm(n, axis=1, keepdims=True)
            if not (np.isfinite(p).all() and np.isfinite(n).all() and (length > 0).all()):
                raise ValueError(f"Invalid points or normals for {name}")
            names.append(name)
            links.append(spec["parent_link"])
            positions.append(p)
            normals.append(n / length)
            modules.extend([i] * len(p))
            parents.extend([bodies[links[-1]]] * len(p))
        return cls(names, links, np.vstack(positions).astype("f"), np.vstack(normals).astype("f"),
                   np.asarray(modules, np.int32), np.asarray(parents, np.int32))


@dataclass(frozen=True)
class Readout:
    stiffness: float = 180.0            # N/m per taxel
    normal_damping: float = 0.12        # N s/m per taxel
    shear_damping: float = 0.8          # N s/m per taxel
    friction: float = 0.7
    engage_m: float = 0.00020
    release_m: float = 0.00010

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not np.isfinite(values).all() or min(values) < 0 or self.engage_m <= self.release_m:
            raise ValueError("Use finite nonnegative gains and engage_m > release_m >= 0")


@wp.func
def local_tangent(n: wp.vec3):
    seed = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.9:
        seed = wp.vec3(0.0, 1.0, 0.0)
    return wp.normalize(seed - n * wp.dot(seed, n))


@wp.kernel
def sample_surface(
    positions: wp.array[wp.vec3], normals: wp.array[wp.vec3], parents: wp.array[int],
    poses: wp.array[wp.transform], twists: wp.array[wp.spatial_vector], com: wp.array[wp.vec3],
    object_poses: wp.array[wp.transform], object_twists: wp.array[wp.spatial_vector], object_id: int,
    mesh_id: wp.uint64, radius: float, stiffness: float, damping: float, shear: float, friction: float,
    engage: float, release: float, world: wp.array[wp.vec3], gap: wp.array[float],
    depth: wp.array[float], active: wp.array[int], force: wp.array[wp.vec3],
):
    i = wp.tid()
    b = parents[i]
    pose = poses[b]
    n = wp.transform_vector(pose, normals[i])
    p = wp.transform_point(pose, positions[i])
    center = wp.transform_get_translation(object_poses[object_id])
    offset = p - center
    distance = wp.length(offset)
    signed_gap = distance - radius
    surface_normal = -n
    if mesh_id != wp.uint64(0):
        object_pose = object_poses[object_id]
        local_p = wp.transform_point(wp.transform_inverse(object_pose), p)
        query = wp.mesh_query_point_sign_normal(mesh_id, local_p, 1.0e6)
        signed_gap = float(wp.nan)
        if query.result:
            closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
            delta = local_p - closest
            signed_gap = wp.length(delta) * query.sign
            normal = wp.mesh_eval_face_normal(mesh_id, query.face)
            if wp.abs(signed_gap) > 1.0e-8:
                normal = wp.normalize(delta) * query.sign
            surface_normal = wp.transform_vector(object_pose, normal)
    elif distance > 1.0e-9:
        surface_normal = offset / distance
    indentation = float(0.0)
    if wp.dot(n, surface_normal) < 0.0:
        indentation = wp.max(-signed_gap, 0.0)
    world[i] = p
    gap[i] = signed_gap
    depth[i] = indentation
    latched = active[i]
    if indentation >= engage:
        latched = 1
    elif indentation <= release:
        latched = 0
    active[i] = latched
    f = wp.vec3(0.0)
    if indentation > 0.0:
        hv = twists[b]
        bv = object_twists[object_id]
        hand_velocity = wp.spatial_top(hv) + wp.cross(wp.spatial_bottom(hv), p - wp.transform_point(pose, com[b]))
        surface_velocity = wp.spatial_top(bv) + wp.cross(wp.spatial_bottom(bv), offset)
        relative = surface_velocity - hand_velocity
        load = wp.max(0.0, stiffness * indentation + damping * wp.dot(relative, surface_normal))
        tangent_force = shear * (relative - n * wp.dot(relative, n))
        magnitude = wp.length(tangent_force)
        if magnitude > 0.0:
            tangent_force = tangent_force * wp.min(1.0, friction * load / magnitude)
        u = wp.transform_vector(pose, local_tangent(normals[i]))
        f = wp.vec3(wp.dot(tangent_force, u), wp.dot(tangent_force, wp.cross(n, u)), -load)
    force[i] = f


class SurfaceTaxels:
    """One persistent binary latch per taxel. Each instance represents one hand."""
    def __init__(self, layout, device, *, sphere_radius=None, mesh=None, settings=Readout()):
        if (sphere_radius is None) == (mesh is None):
            raise ValueError("Supply one sphere_radius or one closed trimesh.Trimesh")
        self.mesh = None
        if mesh is not None:
            if not mesh.is_volume or not np.isfinite(mesh.vertices).all():
                raise ValueError("Mesh must be closed, consistently oriented and have positive volume")
            self.mesh = wp.Mesh(points=wp.array(mesh.vertices, dtype=wp.vec3, device=device),
                                indices=wp.array(mesh.faces.flatten(), dtype=int, device=device))
        elif not np.isfinite(sphere_radius) or sphere_radius <= 0:
            raise ValueError("Expected a positive finite sphere radius")
        self.radius = float(sphere_radius or 0)
        self.device, self.settings = device, settings
        self.points = wp.array(layout.positions, dtype=wp.vec3, device=device)
        self.normals = wp.array(layout.normals, dtype=wp.vec3, device=device)
        self.parents = wp.array(layout.bodies_by_taxel, dtype=int, device=device)
        count = len(layout.positions)
        self.world = wp.zeros(count, dtype=wp.vec3, device=device)
        self.gap = wp.zeros(count, device=device)
        self.depth = wp.zeros(count, device=device)
        self.active = wp.zeros(count, dtype=int, device=device)
        self.force = wp.zeros(count, dtype=wp.vec3, device=device)

    def reset(self):
        self.active.zero_()

    def read(self, state, body_com, object_poses, object_twists, object_id):
        """Queue one observation. Supply the target twist about its geometry-frame origin."""
        cfg = self.settings
        wp.launch(sample_surface, dim=len(self.points), device=self.device, inputs=[
            self.points, self.normals, self.parents, state.body_q, state.body_qd, body_com,
            object_poses, object_twists, object_id, self.mesh.id if self.mesh else 0, self.radius, cfg.stiffness, cfg.normal_damping,
            cfg.shear_damping, cfg.friction, cfg.engage_m, cfg.release_m, self.world,
            self.gap, self.depth, self.active, self.force,
        ])

    def snapshot(self):
        return dict(world_m=self.world.numpy().copy(), gap_m=self.gap.numpy().copy(),
                    depth_m=self.depth.numpy().copy(), contact=self.active.numpy().astype(bool),
                    force_local_N=self.force.numpy().copy())
