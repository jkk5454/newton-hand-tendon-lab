"""Normal preload and a side approach for the right Shadow Hand cylinder fixture."""

import numpy as np
import warp as wp


THUMB_JOINTS = tuple(f"rh_THJ{i}" for i in range(5, 0, -1))
# Fitted by FK against the original USD distal surface and this fixture.
# First clear the cap, then approach the side 5 mm inboard of the cap.
# Joint order is THJ5 through THJ1. The differential follows the inward
# normal at the selected material point, with negligible axial motion.
PREGRASP = (0.04386249, 0.81619566, 0.13248414, 0.38569739, 0.93038024)
CONTACT = (0.10286148, 0.78905762, 0.12102597, 0.38348138, 0.89278327)
INWARD_RAD_PER_M = (13.06302, -4.93904, -1.90204, -0.82519, -9.02569)
ANCHOR = (-0.007572875, 0.000675964, 0.031349762)


@wp.func
def smoothstep(value: float):
    x = wp.clamp(value, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@wp.kernel
def thumb_targets(
    closure: wp.array[float],
    poses: wp.array[wp.transform],
    thumb: int,
    object_body: int,
    anchor: wp.vec3,
    compression: float,
    joint_ids: wp.array[int],
    pregrasp: wp.array[float],
    contact: wp.array[float],
    inward: wp.array[float],
    targets: wp.array[float],
):
    i = wp.tid()
    u = closure[0]
    reach = smoothstep(u / 0.65)
    approach = smoothstep((u - 0.65) / 0.32)
    preload = smoothstep((u - 0.92) / 0.08)
    world_point = wp.transform_point(poses[thumb], anchor)
    p = wp.transform_point(wp.transform_inverse(poses[object_body]), world_point)
    gap = wp.length(wp.vec2(p[0], p[2])) - 0.022
    # Bounded virtual overtravel sets the position drive's normal preload.
    # Feedback uses measured compression and only acts near full closure.
    # Contact and the solver determine actual compression and normal load.
    advance = wp.clamp(0.0035 + (compression - 0.00014) +
                       0.5 * (gap + compression), 0.0, 0.005)
    targets[joint_ids[i]] = reach * pregrasp[i] + approach * (
        contact[i] - pregrasp[i]) + preload * advance * inward[i]


class ThumbControl:
    def __init__(self, model, joints, thumb, object_body, compression):
        self.thumb = thumb
        self.object_body = object_body
        self.compression = compression
        self.joint_ids = wp.array([joints[n] for n in THUMB_JOINTS], dtype=int)
        self.pregrasp = wp.array(PREGRASP, dtype=float)
        self.contact = wp.array(CONTACT, dtype=float)
        self.inward = wp.array(INWARD_RAD_PER_M, dtype=float)
        self.anchor = wp.vec3(*ANCHOR)
        self.com = wp.vec3(*model.body_com.numpy()[thumb])

    def apply(self, closure, poses, targets):
        wp.launch(thumb_targets, dim=5, inputs=[
            closure, poses, self.thumb, self.object_body, self.anchor, self.compression,
            self.joint_ids, self.pregrasp, self.contact, self.inward, targets])

    def sample(self, poses, velocities, hydro_wrenches):
        # Track one material point, not the moving closest point. The latter
        # can walk over the surface even during pure rolling.
        pose = wp.transform(*poses[self.thumb])
        object_pose = wp.transform(*poses[self.object_body])
        world_point = wp.transform_point(pose, self.anchor)
        p = np.asarray(wp.transform_point(wp.transform_inverse(object_pose), world_point))
        radial = np.array([p[0], 0.0, p[2]])
        radius = np.linalg.norm(radial)
        normal = radial / max(radius, 1e-9)
        com = wp.transform_point(pose, self.com)
        v = velocities[self.thumb]
        velocity = v[:3] + np.cross(v[3:], np.asarray(world_point - com))
        object_rot_inverse = wp.transform_get_rotation(wp.transform_inverse(object_pose))
        local_velocity = np.asarray(wp.quat_rotate(object_rot_inverse, wp.vec3(*velocity)))
        tangential = local_velocity - normal * np.dot(normal, local_velocity)
        force = hydro_wrenches[self.thumb, :3]
        return {"pad_point_world_m": list(map(float, world_point)),
                "side_gap_mm": float((radius - .022) * 1000),
                "distance_to_end_mm": float((.046 - abs(p[1])) * 1000),
                "pad_tangent_speed_mm_s": float(np.linalg.norm(tangential) * 1000),
                "hydro_force_N": float(np.linalg.norm(force))}
