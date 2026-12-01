"""Substep contact and free-body measurements for the VBD dorsal/palmar loop verifier."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from newton._src.sim.contacts import contact_surface_separation
from coin_roll_loop_verify import anatomy


@wp.kernel
def sample_contacts(
    count: wp.array[int],
    ga: wp.array[int],
    gb: wp.array[int],
    world: wp.array[int],
    group: wp.array[int],
    forces: wp.array[wp.spatial_vector],
    pa: wp.array[wp.vec3],
    pb: wp.array[wp.vec3],
    body: wp.array[int],
    normals: wp.array[wp.vec3],
    margin_a: wp.array[float],
    margin_b: wp.array[float],
    old: wp.array[wp.transform],
    pose: wp.array[wp.transform],
    coin: int,
    nb: int,
    tick: wp.array[int],
    signals: wp.array4d[float],
    depth: wp.array2d[float],
    finger_depth: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = ga[i], gb[i]
    if a < 0 or b < 0:
        return
    g = group[a]
    env = world[b]
    point = pb[i]
    force = -wp.spatial_top(forces[i])
    if group[a] == -2:
        g = group[b]
        env = world[a]
        point = pa[i]
        force = -force
    elif group[b] != -2:
        return
    if g < 0 or env < 0:
        return
    k = tick[0]
    axis = wp.transform_vector(pose[env * nb + coin], wp.vec3(0.0, 0.0, 1.0))
    proj = wp.dot(force, axis)
    wp.atomic_add(signals, k, env, g, 0, wp.length(force))
    if point[2] < -0.0006 and proj > 0.0:
        wp.atomic_add(signals, k, env, g, 1, proj)
    if point[2] > 0.0006 and proj < 0.0:
        wp.atomic_add(signals, k, env, g, 2, -proj)
    wp.atomic_add(signals, k, env, g, 3, force[2])
    if body[a] >= 0 and body[b] >= 0:
        for side in range(2):
            ta = old[body[a]]
            tb = old[body[b]]
            if side == 1:
                ta = pose[body[a]]
                tb = pose[body[b]]
            gap = contact_surface_separation(
                wp.transform_point(ta, pa[i]),
                wp.transform_point(tb, pb[i]),
                normals[i],
                margin_a[i],
                margin_b[i],
            )
            wp.atomic_max(depth, k, env, -1000.0 * gap)
            wp.atomic_max(finger_depth, env, g, -1000.0 * gap)


@wp.kernel
def sample_coin(
    old: wp.array[wp.transform],
    pose: wp.array[wp.transform],
    vel: wp.array[wp.spatial_vector],
    nb: int,
    coin: int,
    palm: int,
    tick: wp.array[int],
    old_trace: wp.array2d[wp.transform],
    new_trace: wp.array2d[wp.transform],
    velocity: wp.array2d[wp.spatial_vector],
    local: wp.array2d[wp.vec3],
):
    w = wp.tid()
    i = w * nb + coin
    k = tick[0]
    old_trace[k, w] = old[i]
    new_trace[k, w] = pose[i]
    velocity[k, w] = vel[i]
    local[k, w] = wp.transform_point(
        wp.transform_inverse(pose[w * nb + palm]), wp.transform_get_translation(pose[i])
    )


@wp.kernel
def sample_palm_roll(old: wp.array[wp.transform], pose: wp.array[wp.transform],
                     nb: int, coin: int, palm: int, tick: wp.array[int], turn: wp.array2d[float]):
    w = wp.tid()
    c = w * nb + coin
    p = w * nb + palm
    normal = wp.vec3(0.0, 0.0, 1.0)
    a = wp.quat_rotate_inv(wp.transform_get_rotation(old[p]), wp.transform_vector(old[c], normal))
    b = wp.quat_rotate_inv(wp.transform_get_rotation(pose[p]), wp.transform_vector(pose[c], normal))
    angle = float(0.0)
    # Match signed_roll's projection validity at both ends, now for a single solver step.
    if a[1]*a[1]+a[2]*a[2] >= 0.25 and b[1]*b[1]+b[2]*b[2] >= 0.25:
        angle = wp.atan2(a[1]*b[2]-a[2]*b[1], a[1]*b[1]+a[2]*b[2])
    turn[tick[0], w] = angle


@wp.kernel
def next_tick(tick: wp.array[int], n: int):
    tick[0] = (tick[0] + 1) % n


@wp.kernel
def little_point_motion(old: wp.array[wp.transform], pose: wp.array[wp.transform], nb: int, palm: int,
                        link: wp.array[int], point: wp.array[wp.vec3], normal: wp.array[wp.vec3],
                        tick: wp.array[int], mm: wp.array2d[float]):
    w=wp.tid()
    finger=w*nb+link[w]
    wrist=w*nb+palm
    a=wp.transform_point(wp.transform_inverse(old[wrist]),wp.transform_point(old[finger],point[w]))
    b=wp.transform_point(wp.transform_inverse(pose[wrist]),wp.transform_point(pose[finger],point[w]))
    mm[tick[0],w]=1000.*wp.dot(b-a,normal[w])


class Samples:
    def __init__(self, e, track_pivot_roll=False, track_little_reach=False):
        self.e = e
        n, w = e.substeps, e.n
        self.tick = wp.zeros(1, dtype=int)
        self.signals = wp.zeros((n, w, 7, 4))
        self.depth = wp.zeros((n, w))
        self.finger_depth = wp.zeros((w,7))
        self.before = wp.zeros((n, w), dtype=wp.transform)
        self.after = wp.zeros_like(self.before)
        self.pre_pose = wp.empty_like(e.state.body_q)
        self.velocity = wp.zeros((n, w), dtype=wp.spatial_vector)
        self.local = wp.zeros((n, w), dtype=wp.vec3)
        self.pivot_roll = wp.empty((n, w)) if track_pivot_roll else None
        self.little_step_mm = wp.empty((n,w)) if track_little_reach else None
        if track_little_reach:
            self.little_link = wp.zeros(w,dtype=int)
            self.little_point = wp.zeros(w,dtype=wp.vec3)
            self.little_normal = wp.zeros(w,dtype=wp.vec3)

    def capture(self, old, new):
        e = self.e
        d = e.hand_contacts.contacts
        wp.launch(
            sample_contacts,
            dim=d.rigid_contact_max,
            inputs=[
                *e.force_inputs,
                e.model.shape_body,
                d.rigid_contact_normal,
                d.rigid_contact_margin0,
                d.rigid_contact_margin1,
                self.pre_pose,
                new.body_q,
                e.coin,
                e.nb,
                self.tick,
                self.signals,
                self.depth,
                self.finger_depth,
            ],
        )
        wp.launch(
            sample_coin,
            dim=e.n,
            inputs=[
                self.pre_pose,
                new.body_q,
                new.body_qd,
                e.nb,
                e.coin,
                e.palm,
                self.tick,
                self.before,
                self.after,
                self.velocity,
                self.local,
            ],
        )
        if self.pivot_roll is not None:
            wp.launch(sample_palm_roll, dim=e.n,
                      inputs=[self.pre_pose,new.body_q,e.nb,e.coin,e.palm,self.tick,self.pivot_roll])
        if self.little_step_mm is not None:
            wp.launch(little_point_motion,dim=e.n,inputs=[self.pre_pose,new.body_q,e.nb,e.palm,self.little_link,
                self.little_point,self.little_normal,self.tick,self.little_step_mm])
        if hasattr(self,'index_gap_trace'):
            self.index_gap_trace.capture(self.pre_pose,new.body_q,self.tick)
        wp.launch(next_tick, dim=1, inputs=[self.tick, e.substeps])

    def start_frame(self):
        self.signals.zero_()
        self.depth.zero_()
        self.finger_depth.zero_()

    def rows(self, frame, ids, last, last_local):
        e = self.e
        dt = e.dt
        signal = self.signals.numpy()
        before = self.before.numpy()
        after = self.after.numpy()
        vel = self.velocity.numpy()
        local = self.local.numpy() * 1000.0
        depth = self.depth.numpy().max(0)
        finger_depth = self.finger_depth.numpy()
        pmax = (
            np.max(np.linalg.norm(after[:, :, :3] - before[:, :, :3] - vel[:, :, :3] * dt, axis=2), axis=0)
            * 1000
        )

        def rot(arr):
            return Rotation.from_quat(arr.reshape(-1, 4))

        predicted = Rotation.from_rotvec((vel[:, :, 3:] * dt).reshape(-1, 3)) * rot(before[:, :, 3:])
        amax = (predicted.inv() * rot(after[:, :, 3:])).magnitude().reshape(-1, e.n).max(0)
        prev = np.concatenate([last[None], after[:-1]], axis=0)
        bp = np.max(np.linalg.norm(before[:, :, :3] - prev[:, :, :3], axis=2), axis=0) * 1000
        ba = (rot(prev[:, :, 3:]).inv() * rot(before[:, :, 3:])).magnitude().reshape(-1, e.n).max(0)
        delta = np.diff(np.vstack([last_local[None, :, 1], local[:, :, 1]]), axis=0)
        load = signal[:, :, :, 0]
        means = signal.mean(0)
        if getattr(self,'track_opposed_faces',False):
            from coin_winch_supported_transfer import opposed_receiver_counts
            self.opposed_faces=opposed_receiver_counts(signal)
        if getattr(e,'thumb_support',None) is not None:
            e.thumb_support.record(signal,e.gravity_m_s2)
        bits = 1 << np.arange(7)
        peaks = load.reshape(4, -1, e.n, 7).mean(1).max(0)
        hand = rot(e.q[:, e.palm, 3:])
        axis = (hand.inv() * rot(e.q[:, e.coin, 3:])).apply([0.0, 0.0, 1.0])
        return [
            dict(
                frame=frame,
                center_palm_mm=local[-1, w].tolist(),
                axis_palm=axis[w].tolist(),
                loads=means[w, :, 0].tolist(),
                negative_N=means[w, :, 1].tolist(),
                positive_N=means[w, :, 2].tolist(),
                up_N=means[w, :, 3].tolist(),
                peak_window_N=peaks[w].tolist(),
                max_overlap_mm=float(depth[w]),
                contact_overlap_mm_by_group=dict(zip(('FF','MF','RF','LF','TH','palm','other'),finger_depth[w].tolist(),strict=True)),
                min_height_mm=float(local[:, w, 2].min()),
                loop_measurement=dict(
                    **anatomy(e.q[w], ids),
                    **({'released_opposed_face_counts':self.opposed_faces[w].tolist()}
                       if getattr(self,'track_opposed_faces',False) else {}),
                    first_solver_step=(frame - 1) * e.substeps + 1,
                    last_solver_step=frame * e.substeps,
                    time_s=frame / 30.0,
                    loaded_bits=((load[:, w] >= 0.012) @ bits).tolist(),
                    contact_bits=((load[:, w] >= 0.004) @ bits).tolist(),
                    indexward_step_delta_mm=delta[:, w].tolist(),
                    max_position_integrator_error_mm=float(pmax[w]),
                    max_rotation_integrator_error_rad=float(amax[w]),
                    max_boundary_position_jump_mm=float(bp[w]),
                    max_boundary_rotation_jump_rad=float(ba[w]),
                ),
            )
            for w in range(e.n)
        ]
