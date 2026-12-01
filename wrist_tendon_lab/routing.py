"""Shared Newton spatial routing for the two fixed-forearm hand demos."""

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from newton.examples.tendon.utils import get_tendon_total_lengths


@dataclass(frozen=True)
class Winch:
    body: int
    start: tuple
    retract: tuple
    passive_dofs: tuple


def point(pose, offset=(0.0, 0.0, 0.0)):
    return np.asarray(wp.transform_point(pose, wp.vec3(*offset)), dtype=float)


def local_point(pose, world_point):
    return tuple(point(wp.transform_inverse(pose), world_point))


def direction(pose, axis):
    return np.asarray(wp.transform_vector(pose, wp.vec3(*axis)), dtype=float)


def zero_hinge_poses(builder):
    """Get neutral FK for the URDF, whose builder link poses are placeholders."""
    poses = [wp.transform(*pose) for pose in builder.body_q]
    resolved = {-1}
    for j, (parent, child) in enumerate(zip(builder.joint_parent, builder.joint_child, strict=True)):
        if parent not in resolved or builder.joint_type[j] != newton.JointType.REVOLUTE:
            raise ValueError("Expected the topologically sorted, fixed-base Flex2 hinge tree")
        if builder.joint_q[builder.joint_q_start[j]] != 0.0:
            raise ValueError("Wrist guide authoring requires the zero-angle URDF reference")
        parent_pose = poses[parent] if parent >= 0 else wp.transform_identity()
        poses[child] = parent_pose * builder.joint_X_p[j] * wp.transform_inverse(builder.joint_X_c[j])
        resolved.add(child)
    return poses


def add_wrist_cable(
    builder, poses, *, name, wrist, palm, proximal, forward, flexion_side,
    flexor, finger_guides, passive_dofs, friction, compliance, preload,
):
    """Attach a forearm-fixed winch across two body-local wrist guides."""
    forward = np.asarray(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    normal = direction(poses[proximal], flexion_side)
    normal -= forward * np.dot(normal, forward)
    normal /= np.linalg.norm(normal)
    side = normal if flexor else -normal
    lane = point(poses[proximal]) - point(poses[palm])
    lane -= forward * np.dot(lane, forward) + normal * np.dot(lane, normal)
    eye = point(poses[wrist]) + .012 * forward + .014 * side + .35 * lane
    exit_point = point(poses[palm]) + .043 * forward + .013 * side + .70 * lane
    motor_point = eye - .061 * forward - .005 * side + .08 * lane
    motor = builder.add_link(
        xform=wp.transform(wp.vec3(*motor_point), wp.quat_identity()),
        is_kinematic=True, mass=0.0, label=f"{name}_forearm_winch",
    )
    span_compliance = compliance / (2 + len(finger_guides))
    span = dict(compliance=span_compliance, damping=.10)
    route = [
        newton.TendonGuide(body=motor),
        newton.TendonGuide(
            body=wrist, offset=local_point(poses[wrist], eye),
            guide_type=newton.TendonGuideType.PINHOLE, mu=friction,
            rest_length=float(np.linalg.norm(eye - motor_point) - preload * compliance),
            **span,
        ),
        newton.TendonGuide(
            body=palm, offset=local_point(poses[palm], exit_point),
            guide_type=newton.TendonGuideType.PINHOLE, mu=friction, **span,
        ),
    ]
    for body, offset, options in finger_guides:
        route.append(newton.TendonGuide(body=body, offset=offset, **span, **options))
    builder.add_tendon(route, label=name)
    return Winch(motor, tuple(motor_point), tuple(-forward if flexor else forward), passive_dofs)


def finger_guides(prox, middle, distal, *, forward, side, spans, rollers=()):
    """Guide three straight link spans, inserting isolated extensor rollers."""
    forward, side = np.asarray(forward), np.asarray(side)
    sliding = dict(guide_type=newton.TendonGuideType.PINHOLE)
    result = []
    for i, (body, span) in enumerate(zip((prox, middle, distal), spans, strict=True)):
        result.append((body, tuple(forward * span + side), sliding if i < 2 else {}))
        if i < len(rollers):
            center, axis, radius = rollers[i]
            result.append((body, center, dict(guide_type=newton.TendonGuideType.ROLLER,
                axis=axis, radius=radius, orientation=1, dynamic=True)))
    return result


def finger_root_guide(builder, joint, flexor):
    """Place the entry eyelet on the driven MCP axis, before the passive joints."""
    frame = builder.joint_X_p[joint]
    axis = direction(frame, builder.joint_axis[builder.joint_qd_start[joint]])
    pivot = point(frame)
    # Separate the flexor and extensor eyelets along the rotation axis. Both
    # retain a constant distance to a point on the rotating proximal link.
    offset = pivot + axis * (.0015 if flexor else -.0015)
    return (builder.joint_parent[joint], tuple(offset),
            dict(guide_type=newton.TendonGuideType.PINHOLE))


@wp.kernel
def move_winches(
    motors: wp.array[int], start: wp.array[wp.vec3], retract: wp.array[wp.vec3],
    joints: wp.array[wp.vec2i], targets: wp.array[float], command: wp.array[float],
    offsets: wp.array[float], common_closure: bool, radius: float, stroke: float, dt: float,
    poses: wp.array[wp.transform], velocities: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    travel = command[0] * stroke
    if not common_closure:
        pair = joints[i]
        travel = wp.clamp(radius * (targets[pair[0]] + targets[pair[1]]), 0.0, stroke)
    if offsets[i] != 0.0:
        travel = wp.clamp(travel + offsets[i], -stroke, stroke)
    body = motors[i]
    position = start[i] + retract[i] * travel
    velocity = (position - wp.transform_get_translation(poses[body])) / dt
    poses[body] = wp.transform(position, wp.quat_identity())
    velocities[body] = wp.spatial_vector(velocity, wp.vec3(0.0))


@wp.kernel
def wrist_sweep_targets(
    clock: wp.array[wp.float64], ids: wp.vec2i, amplitude: wp.vec2, targets: wp.array[float],
):
    angle = float(clock[0]) * wp.pi / 2.0
    targets[ids[0]] = amplitude[0] * wp.sin(angle)
    targets[ids[1]] = amplitude[1] * wp.sin(2.0 * angle)


class WristDrive:
    def __init__(self, winches, model, stroke, radius, use_closure):
        self.ids = wp.array([w.body for w in winches], dtype=int, device=model.device)
        self.starts = wp.array([w.start for w in winches], dtype=wp.vec3, device=model.device)
        self.retract = wp.array([w.retract for w in winches], dtype=wp.vec3, device=model.device)
        self.passive_dofs = wp.array([w.passive_dofs for w in winches], dtype=wp.vec2i, device=model.device)
        self.travel_offsets = wp.zeros(len(winches),dtype=float,device=model.device)
        self.stroke, self.radius, self.use_closure = stroke, radius, use_closure
        self.route_starts = model.tendon_start.numpy()[:-1]
        self.guide_bodies = model.tendon_guide_body.numpy()
        self.guide_offsets = model.tendon_guide_offset.numpy()

    def apply(self, state, control, command, dt):
        wp.launch(move_winches, dim=len(self.ids), inputs=[
            self.ids, self.starts, self.retract, self.passive_dofs, control.joint_target_q,
            command, self.travel_offsets, self.use_closure, self.radius, self.stroke, dt, state.body_q, state.body_qd])

    def bridge_geometry(self, poses):
        # Only the first three guides enter this calculation. No roller lies
        # in this prefix, so straight distances are the exact native lengths.
        p = np.array([
            [point(wp.transform(*poses[self.guide_bodies[g]]), self.guide_offsets[g])
             for g in range(start, start + 3)]
            for start in self.route_starts])
        spans = np.diff(p, axis=1)
        lengths = np.linalg.norm(spans, axis=-1)
        tangents = spans / lengths[..., None]
        angle = np.arccos(np.clip(np.sum(tangents[:, 0] * tangents[:, 1], axis=-1), -1.0, 1.0))
        return lengths.sum(axis=1), angle

    def sample(self, model, solver, state):
        poses = state.body_q.numpy()
        length, angle = self.bridge_geometry(poses)
        tension = np.maximum(solver.tendon_segment_material_tension.numpy() +
                             solver.tendon_segment_damping_tension.numpy(), 0.0)
        segments = self.route_starts - np.arange(len(self.route_starts))
        travel = np.sum((poses[self.ids.numpy(), :3] - self.starts.numpy()) * self.retract.numpy(), axis=1)
        return {
            "bridge_length_m": length.tolist(), "wrist_bend_rad": angle.tolist(),
            "route_length_m": get_tendon_total_lengths(solver, model, state).tolist(),
            "winch_travel_m": travel.tolist(), "tension_in_N": tension[segments].tolist(),
            "tension_out_N": tension[segments + 1].tolist(),
        }

    def scan(self, model, wrist_coords, amplitudes):
        """Sweep one wrist axis at a time, with open fingers and fixed winches."""
        state = model.state()
        q0 = model.joint_q.numpy()
        q = wp.clone(model.joint_q)
        result = []
        for coord, amplitude in zip(wrist_coords, amplitudes, strict=True):
            angles = np.linspace(-amplitude, amplitude, 13)
            lengths, bends = [], []
            for angle in angles:
                values = q0.copy()
                values[coord] = angle
                q.assign(values)
                newton.eval_fk(model, q, model.joint_qd, state)
                length, bend = self.bridge_geometry(state.body_q.numpy())
                lengths.append(length)
                bends.append(bend)
            moment_arm = -np.gradient(lengths, angles, axis=0, edge_order=2)
            result.append({"coord_index": coord, "wrist_rad": angles.tolist(),
                "bridge_length_m": np.asarray(lengths).tolist(), "wrist_bend_rad": np.asarray(bends).tolist(),
                "moment_arm_m_per_rad": moment_arm.tolist()})
        return result
