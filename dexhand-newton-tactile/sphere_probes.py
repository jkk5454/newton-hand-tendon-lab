"""Finite-radius depth and contact probes on a batched Newton rigid-body state."""
import numpy as np
from scipy.spatial import cKDTree
import warp as wp

from tactile import Readout


def module_probe_radius(points):
    nearest = cKDTree(points).query(points, k=2)[0][:, 1]
    radius = 0.5 * np.median(nearest)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("A probe module needs distinct, finite taxel positions")
    return float(radius)


@wp.kernel
def skin_meets_sphere(poses: wp.array2d(dtype=wp.transform), target: int, ball_radius: float,
                      meshes: wp.array(dtype=wp.uint64), bodies: wp.array(dtype=int),
                      touching: wp.array2d(dtype=int)):
    env, module = wp.tid()
    center = wp.transform_get_translation(poses[env, target])
    center_local = wp.transform_point(wp.transform_inverse(poses[env, bodies[module]]), center)
    mesh = meshes[module]
    query = wp.mesh_query_point_sign_normal(mesh, center_local, 1.e6)
    hit = int(0)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        if query.sign * wp.length(center_local - closest) <= ball_radius:
            hit = 1
    touching[env, module] = hit


@wp.kernel
def probe_sphere(poses: wp.array2d(dtype=wp.transform), target: int, ball_radius: float,
                 touching: wp.array2d(dtype=int), points: wp.array(dtype=wp.vec3),
                 modules: wp.array(dtype=int), bodies: wp.array(dtype=int), radii: wp.array(dtype=float),
                 engage: float, release: float, depth: wp.array2d(dtype=float), active: wp.array2d(dtype=bool)):
    env, i = wp.tid()
    module = modules[i]
    d = float(0.)
    if touching[env, module] != 0:
        p = wp.transform_point(poses[env, bodies[module]], points[i])
        center = wp.transform_get_translation(poses[env, target])
        gap = wp.length(p - center) - ball_radius
        d = wp.max(0., radii[module] - gap)
    depth[env, i] = d
    active[env, i] = d > engage or (active[env, i] and d > release)


class SphereDepthProbes:
    """Each batch slot keeps its own contact history. Meshes are shared between hands."""
    def __init__(self, layout, device, sphere_radius, skin_builder, batch=1, settings=Readout()):
        if batch < 1 or not np.isfinite(sphere_radius) or sphere_radius <= 0:
            raise ValueError("Expected a positive batch size and sphere radius")
        self.device, self.settings, self.sphere_radius = device, settings, sphere_radius
        self.meshes, radii, bodies = [], [], []
        for i in range(len(layout.modules)):
            mask = layout.modules_by_taxel == i
            points = layout.positions[mask]
            bodies.append(np.unique(layout.bodies_by_taxel[mask]).item())
            radii.append(module_probe_radius(points))
            vertices, faces = skin_builder(points.astype(float), layout.normals[mask].astype(float))
            self.meshes.append(wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=device),
                                       indices=wp.array(faces.flatten(), dtype=int, device=device)))
        self.mesh_ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device=device)
        self.radii = wp.array(radii, dtype=float, device=device)
        self.bodies = wp.array(bodies, dtype=int, device=device)
        self.modules = wp.array(layout.modules_by_taxel, dtype=int, device=device)
        self.points = wp.array(layout.positions, dtype=wp.vec3, device=device)
        self.touching = wp.zeros((batch, len(bodies)), dtype=int, device=device)
        self.depth = wp.zeros((batch, len(layout.positions)), dtype=float, device=device)
        self.active = wp.zeros(self.depth.shape, dtype=bool, device=device)

    def reset(self):
        self.active.zero_()

    def detect(self, poses, target):
        wp.launch(skin_meets_sphere, self.touching.shape, device=self.device,
                  inputs=[poses, target, self.sphere_radius, self.mesh_ids, self.bodies, self.touching])

    def sample(self, poses, target):
        wp.launch(probe_sphere, self.depth.shape, device=self.device,
                  inputs=[poses, target, self.sphere_radius, self.touching, self.points, self.modules,
                          self.bodies, self.radii, self.settings.engage_m, self.settings.release_m,
                          self.depth, self.active])

    def read(self, poses, target):
        if poses.ndim == 1:
            poses = poses.reshape((1, len(poses)))
        if poses.shape[0] != self.depth.shape[0] or not 0 <= target < poses.shape[1]:
            raise ValueError("Pose batch size or sphere body index does not match the probe configuration")
        self.detect(poses, target)
        self.sample(poses, target)
