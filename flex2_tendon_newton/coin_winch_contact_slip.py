"""Measure slip at loaded finger–coin contact points during each physical step."""
import numpy as np
import warp as wp

from coin_winch_audit import Samples


@wp.func
def material_point_velocity(pose: wp.transform, twist: wp.spatial_vector,
                            com: wp.vec3, local: wp.vec3):
    arm = wp.transform_vector(pose, local - com)
    return wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), arm)


@wp.kernel
def record_slip(count: wp.array[int], shape0: wp.array[int], shape1: wp.array[int],
                worlds: wp.array[int], groups: wp.array[int], forces: wp.array[wp.spatial_vector],
                point0: wp.array[wp.vec3], point1: wp.array[wp.vec3], bodies: wp.array[int],
                normals: wp.array[wp.vec3], com: wp.array[wp.vec3], poses: wp.array[wp.transform],
                twists: wp.array[wp.spatial_vector], totals: wp.array3d[float]):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    if a < 0 or b < 0:
        return
    g, h = groups[a], groups[b]
    if g != -2 and h != -2:
        return
    finger = g
    if g == -2:
        finger = h
    if finger < 0 or finger > 4:
        return
    ia, ib = bodies[a], bodies[b]
    n = normals[i]
    weight = wp.abs(wp.dot(n, wp.spatial_top(forces[i])))
    if ia < 0 or ib < 0 or weight <= 1.e-6:
        return
    va = material_point_velocity(poses[ia], twists[ia], com[ia], point0[i])
    vb = material_point_velocity(poses[ib], twists[ib], com[ib], point1[i])
    dv = va - vb
    tangent = dv - n * wp.dot(n, dv)
    w = worlds[a]
    wp.atomic_add(totals, w, finger, 0, weight)
    wp.atomic_add(totals, w, finger, 1, weight * wp.length(tangent))


class ContactSlipSamples(Samples):
    feature_count = 12

    def __init__(self, env, *options):
        super().__init__(env, *options)
        self.slip_totals = wp.zeros((env.n, 5, 2))
        self.dorsal_features = np.zeros((env.n, self.feature_count), np.float32)

    def start_frame(self):
        super().start_frame()
        self.slip_totals.zero_()

    def capture(self, old, new):
        super().capture(old, new)
        env = self.e
        contacts = env.hand_contacts.contacts
        wp.launch(record_slip, dim=contacts.rigid_contact_max,
                  inputs=[*env.force_inputs, env.model.shape_body, contacts.rigid_contact_normal,
                          env.model.body_com, new.body_q, new.body_qd, self.slip_totals])

    def rows(self, frame, ids, last, last_local):
        rows = super().rows(frame, ids, last, last_local)
        totals = self.slip_totals.numpy()
        normal = totals[:, :, 0]
        speed = np.divide(totals[:, :, 1], normal, out=np.zeros_like(normal), where=normal > 0)
        for w, row in enumerate(rows):
            row['contact_normal_mean_N'] = (normal[w] / self.e.substeps).tolist()
            row['loaded_contact_slip_mm_s'] = (speed[w] * 1000.).tolist()
            bits = np.asarray(row['loop_measurement']['loaded_bits'])
            duty = ((bits[:, None] & (1 << np.arange(4))) != 0).mean(axis=0)
            self.dorsal_features[w, :ContactSlipSamples.feature_count] = np.column_stack((speed[w, :4] / .2,
                np.log1p(normal[w, :4] / (self.e.substeps * .05)), duty)).ravel().clip(0., 6.)
        return rows
