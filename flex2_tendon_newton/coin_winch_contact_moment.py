"""Measure the contact moment that rolls the free disk about the palm's longitudinal axis."""

import numpy as np
import warp as wp

from coin_winch_contact_slip import ContactSlipSamples


@wp.kernel
def record_roll_moment(count: wp.array[int], shape0: wp.array[int], shape1: wp.array[int],
                       worlds: wp.array[int], groups: wp.array[int], forces: wp.array[wp.spatial_vector],
                       p0: wp.array[wp.vec3], p1: wp.array[wp.vec3], normals: wp.array[wp.vec3], bodies: wp.array[int],
                       body_com: wp.array[wp.vec3], pose: wp.array[wp.transform],
                       nb: int, coin: int, palm: int, totals: wp.array3d[float]):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    if a < 0 or b < 0:
        return
    digit = groups[a]
    point = p1[i]
    sign = float(-1.)
    if groups[a] == -2:
        digit = groups[b]
        point = p0[i]
        sign = 1.
    elif groups[b] != -2:
        return
    if digit < 0 or digit >= 5:
        return
    w = worlds[a]
    disk = w * nb + coin
    F = sign * wp.spatial_top(forces[i])
    N = wp.dot(F, normals[i]) * normals[i]
    arm = wp.transform_vector(pose[disk], point - body_com[disk])
    x = wp.transform_vector(pose[w * nb + palm], wp.vec3(1., 0., 0.))
    # XPBD reports the entire angular impulse on shape 0 about its body's COM.
    # Transfer the opposite wrench to the coin COM if the finger is shape 0.
    total = sign * wp.spatial_bottom(forces[i])
    if sign < 0.:
        ca = wp.transform_point(pose[bodies[a]], body_com[bodies[a]])
        cd = wp.transform_point(pose[disk], body_com[disk])
        total += wp.cross(cd - ca, wp.spatial_top(forces[i]))
    wp.atomic_add(totals, w, digit, 0, wp.length(N))
    wp.atomic_add(totals, w, digit, 1, wp.dot(wp.cross(arm, N), x))
    wp.atomic_add(totals, w, digit, 2, wp.dot(wp.cross(arm, F-N), x))
    wp.atomic_add(totals, w, digit, 3, wp.dot(total, x))


class ContactMomentSamples(ContactSlipSamples):
    feature_count = ContactSlipSamples.feature_count + 8

    def __init__(self, env, *options):
        super().__init__(env, *options)
        self.moments = wp.zeros((env.n, 5, 4), dtype=float, device=env.model.device)

    def start_frame(self):
        super().start_frame()
        self.moments.zero_()

    def capture(self, old, new):
        super().capture(old, new)
        e = self.e
        wp.launch(record_roll_moment, e.hand_contacts.contacts.rigid_contact_max, inputs=[
            *e.force_inputs, e.hand_contacts.contacts.rigid_contact_normal, e.model.shape_body, e.model.body_com,
            new.body_q, e.nb, e.coin, e.palm, self.moments])

    def rows(self, frame, ids, last, last_local):
        rows = super().rows(frame, ids, last, last_local)
        means = self.moments.numpy() / self.e.substeps
        for r, vals in zip(rows, means, strict=True):
            load = vals[:, 0]
            r['normal_lever_about_palm_x_mm'] = (1000.*np.divide(
                vals[:, 1], load, out=np.zeros_like(load), where=load>1.e-6)).tolist()
            r['roll_moment_mNm'] = (1000.*vals[:, 1:]).tolist()
        self.dorsal_features[:, ContactSlipSamples.feature_count:] = self.policy_features(means)
        return rows

    @staticmethod
    def policy_features(means):
        four = means[:, :4]
        load = four[:, :, 0]
        lever = np.divide(four[:, :, 1], load, out=np.zeros_like(load), where=load >= .004)
        # Normalize by disk radius (13 mm) and a 5 mN m moment. Preserve the roll direction.
        return np.stack((lever / .013, four[:, :, 3] / .005), axis=2).reshape(len(means), 8).clip(-6., 6.)
