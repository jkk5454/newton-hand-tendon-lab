"""Search for smooth, continuous multi-lap winch demonstrations with free-coin dynamics.

Branching is an offline training operation. Every saved guide is replayed from the initial
pinch by coin_winch_ppo and judged by the independent substep loop verifier.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import warp as wp

from coin_first_handoff_ppo import load_torch
from coin_winch_cpu import CPUTask
from coin_winch_task import ROOT, REFERENCE_PACK, measurements


class Progress:
    """Per-world contact state for proposal scoring, using physical (unfiltered) signals."""

    def __init__(self, t):
        n = t.env.n
        c, a = measurements(t.env)
        self.origin = c * 1000
        self.face = a.copy()
        self.floor = self.origin[:, 2].copy() - 40.0
        self.parity = np.where(a[:, 1] < 0, 1, -1)
        self.count = np.zeros(n, int)
        self.hold = self.count.copy()
        self.gap = self.count.copy()
        self.last = self.count.copy()
        self.pending = self.parity.copy()
        self.valid = np.ones(n, bool)
        self.cross = np.zeros(n, bool)
        self.signed = np.zeros(n)
        self.support = np.zeros(n)
        self.rough = np.zeros(n)

    @property
    def stage(self):
        return np.where(self.count == 0, 0, (self.count - 1) % 7 + 1)

    def select(self, parent):
        for key, val in vars(self).items():
            setattr(self, key, val[parent].copy())

    def step(self, t):
        e = t.env
        s = e.s[:, 0]
        load = e.load
        st = self.stage
        c = s[:, :3]
        axis = s[:, 3:6]
        peak = s[:, 27:34]
        neg, pos = e.negative, e.positive
        self.valid &= (s[:, 34] < 0.25) & (peak[:, 6] < 0.004) & ((st > 0) | (t.frame <= 6))
        out = st <= 2
        self.valid &= ~out | (
            (s[:, 35] >= self.floor)
            & (peak[:, 4:].max(1) < 0.004)
            & (np.where(st == 2, peak[:, 0], peak[:, 3]) < 0.004)
        )
        g = np.minimum(st, 2)
        w = np.arange(len(st))
        leftplus = (g == 1) == (self.parity == 1)
        opposed = np.minimum(
            np.where(leftplus, pos[w, g], neg[w, g]), np.where(leftplus, neg[w, g + 1], pos[w, g + 1])
        )
        sign = np.where(st == 1, -1.0, 1.0)
        self.cross |= (
            out
            & (st > 0)
            & (self.parity * axis[:, 2] * sign >= np.where(st == 1, 0.65, 0.55))
            & (load[w, g] > 0.012)
        )
        lateral = self.origin[:, 1] - c[:, 1]
        clean = (
            np.max(
                np.where((np.arange(7) != g[:, None]) & (np.arange(7) != (g + 1)[:, None]), load, 0), axis=1
            )
            < 0.004
        )
        geo = (st == 0) | (
            self.cross
            & ((self.face * axis).sum(1) <= np.cos(np.deg2rad(150)))
            & (lateral >= np.where(st == 1, 12, 10))
        )
        outward = (
            geo
            & clean
            & (opposed >= 0.012)
            & (abs(axis[:, 2]) <= np.where(st == 0, 0.26, 0.31))
            & (axis[:, 1] * self.parity * (-sign) > 0.55)
        )
        bits = e.bits[:, 0, :, 0]
        contacts = e.bits[:, 0, :, 1]
        substeps = bits.shape[1]
        shared_min = (substeps+7)//8
        if np.any(~out):
            for b in bits.T:
                self.gap = np.where(out | ((b & 63) != 0), 0, self.gap + 1)
                self.valid &= self.gap <= 2*substeps
        thumb = (bits & 16) != 0
        both = (thumb & ((bits & 12) != 0)).sum(1)
        ffthumb = (thumb & ((bits & 1) != 0)).sum(1)
        self.signed += np.where(st >= 4, (e.dx[:, 0] * thumb).sum(1), 0)
        clear = ((contacts & 8) == 0).all(1)
        dwell = thumb.sum(1) >= substeps/2
        lane, depth, width = s[:, 38:41].T
        travel = -lateral
        parity = np.where(axis[:, 1] < 0, 1, -1)
        self.hold = np.where((st == 7) & (parity != self.pending), 0, self.hold)
        self.pending = parity
        closing = np.minimum(
            np.where(parity == 1, neg[:, 0], pos[:, 0]), np.where(parity == 1, pos[:, 1], neg[:, 1])
        )
        restart = (
            (closing >= 0.012)
            & (abs(axis[:, 2]) <= 0.26)
            & (abs(axis[:, 1]) > 0.55)
            & (lane >= 0.55)
            & (travel >= 0.5 * width)
            & (depth <= 2)
            & (peak[:, 2:].max(1) < 0.004)
        )
        qualified = np.select(
            [out, st == 3, st == 4, st == 5, st == 6, st == 7],
            [
                outward,
                both >= shared_min,
                clear & dwell,
                clear
                & dwell
                & (lane >= 0.22)
                & (lane <= 0.78)
                & (depth >= 2)
                & (travel >= 0.25 * width)
                & (self.signed >= 0.1 * width),
                clear
                & (ffthumb >= shared_min)
                & (lane >= 0.55)
                & (travel >= 0.5 * width)
                & (self.signed >= 0.4 * width),
                restart,
            ],
        )
        self.hold = np.where(qualified, self.hold + 1, 0)
        done = self.valid & (self.hold >= np.choose(st, [3, 7, 7, 1, 2, 2, 1, 7]))
        origin = done & (out | (st == 7))
        self.origin[origin] = c[origin]
        self.face[origin] = axis[origin]
        self.floor[done & (st == 7)] = c[done & (st == 7), 2] - 40.0
        self.parity = np.where(done & (st == 7), parity, self.parity)
        self.signed = np.where(done & (st == 2), 0.0, self.signed)
        self.cross[done] = False
        self.hold[done] = 0
        self.last[done] = t.frame
        self.count += done
        # Shape movement between strictly qualified events.
        angle = np.arctan2(axis[:, 2] * self.parity * sign, axis[:, 1] * self.parity * sign)
        angle = np.where((angle < -1.6) & self.cross, angle + 2 * np.pi, angle)
        frac = np.clip(angle / np.pi, 0, 1)
        goal_y = self.origin[:, 1] - 20 * frac
        support = np.minimum(1, load[w, g] / 0.035)
        self.support = 0.65 * self.support + 0.35 * support
        roll = (
            4 * (np.pi - abs(np.pi - angle))
            + 0.9 * self.cross
            + 1.8 * self.support
            + 2.8 * np.minimum(1, opposed / 0.035)
            + 2.6 * self.hold
        )
        roll -= (
            0.17 * abs(c[:, 0] - (np.clip(self.origin[:, 0], 130, 159) + 5 * frac))
            + 0.16 * abs(c[:, 1] - goal_y)
            + 0.09 * abs(c[:, 2] - 15)
        )
        roll += np.where(st == 0, 3.0 * np.minimum(1.0, opposed / 0.02), 0.0)
        near = lambda idx: 1000 * np.linalg.norm(e.q[:, idx, :3] - e.q[:, e.coin, :3], axis=1)
        td = near(t.ids["TH1_tip"])
        fd = near(t.ids["FF1_tip"])
        target_x = np.where(st == 7, 139.0, 108.0)
        target_y = np.choose(np.minimum(4, np.maximum(0, st - 3)), [-18, -16, 3, 19, 21])
        target_z = np.where(st == 7, 10.0, -19.0)
        track = (
            -0.075 * abs(c[:, 0] - target_x) - 0.11 * abs(c[:, 1] - target_y) - 0.08 * abs(c[:, 2] - target_z)
        )
        tl = np.minimum(1.0, load[:, 4] / 0.035)
        pickup = (
            track
            - 0.18 * td
            + 2 * np.minimum(1.0, load[:, 2:4].max(1) / 0.05)
            + 4 * tl
            + 0.4 * np.minimum(12, both*(32/substeps))
        )
        carry = track - 0.09 * td + 4 * tl + 1.1 * clear + 0.16 * np.minimum(self.signed, 0.5 * width)
        carry += np.where(
            st == 6, 0.1 * np.minimum(travel, 0.6 * width) - 0.15 * fd + 4 * np.minimum(1.0, ffthumb / (substeps/8)), 0
        )
        pressure = np.minimum(1, closing / 0.018)
        excess = np.clip(depth - 1.3, 0, 60)
        end = (
            track
            - 0.35 * excess
            + 4 * (1 - abs(axis[:, 2]) + abs(axis[:, 1]))
            + 8 * pressure
            + 4 * (depth < 2)
            - 2 * np.minimum(1, peak[:, 2:].max(1) / 0.03)
        )
        end += 3 * pressure * np.clip(1 - excess / 18.0, 0, 1) + 3 * pressure * (abs(axis[:, 2]) <= 0.25)
        reward = np.select([out, st == 3, st == 7], [roll, pickup, end], default=carry)
        reward += np.where(out, 0.0, 2 * self.hold - 0.08 * self.gap*(32/substeps))
        return reward


def clone_worlds(t, chosen, fan):
    return copy_worlds(t, np.repeat(chosen, fan))


def copy_worlds(t, parents):
    """Copy a scratch branch with all solver, tendon and contact-observation state."""
    e = t.env
    snapshots = {j: (e.p.get(j), e.worlds[j].history.numpy().copy()) for j in np.unique(parents)}
    for w, j in enumerate(parents):
        physics, history = snapshots[j]
        e.p.set(w, physics)
        e.worlds[w].history.assign(history)
    for key in ("load", "positive", "negative", "s", "bits", "dx"):
        if hasattr(e, key):
            setattr(e, key, getattr(e, key)[parents].copy())
    t.prev = t.prev[parents].copy()
    if t.policy_frame is not None:
        t.policy_frame = np.broadcast_to(t.policy_frame, (e.n,))[parents].copy()
    e.refresh()
    t.observation()
    return parents


def wrist_gravity_samples(t):
    """Downward directions reachable in the palm frame with the forearm fixed."""
    m = t.env.m
    d = mj.MjData(m)
    d.qpos[:] = t.env.p.data[0].qpos
    samples = []
    for a in np.linspace(*m.jnt_range[0], 11):
        for b in np.linspace(*m.jnt_range[1], 11):
            d.qpos[:2] = (a, b)
            mj.mj_kinematics(m, d)
            samples.append(-d.xmat[t.env.palm].reshape(3, 3)[2].copy())
    return np.array(samples)


def receiving_face(t, down):
    e = t.env
    axis = e.s[:, 0, 3:6]
    reach = axis @ down.T
    ring = (e.positive[:, 2] - e.negative[:, 2]) / (0.045 + e.positive[:, 2] + e.negative[:, 2])
    upper = reach.max(1) - 0.45 * ring
    lower = -reach.min(1) + 0.45 * ring
    side = np.where(upper >= lower, 1.0, -1.0)
    rotation = np.stack([d.xmat[e.palm].reshape(3, 3) for d in e.p.data])
    tip = np.einsum("nji,nj->ni", rotation, e.q[:, t.ids["TH1_tip"], :3] - e.q[:, e.coin, :3])
    normal_gap = (tip * axis).sum(1)
    tangent = tip - normal_gap[:, None] * axis
    planar = np.linalg.norm(tangent, axis=1)
    radial = tangent / np.maximum(planar[:, None], 1e-6)
    # Orbit the disk edge before approaching its opposite face.
    offset = (
        side[:, None] * axis * 0.007 + radial * np.where(normal_gap * side < 0.003, 0.024, 0.005)[:, None]
    )
    wanted = np.where(side > 0, e.positive[:, 4], e.negative[:, 4])
    wrong = np.where(side > 0, e.negative[:, 4], e.positive[:, 4])
    opposed = np.maximum(
        np.minimum(e.positive[:, 4], e.negative[:, 2]), np.minimum(e.negative[:, 4], e.positive[:, 2])
    )
    return offset, np.linalg.norm(tip - offset, axis=1) * 1000, wanted, wrong, opposed


def pickup_quality(t, p, down):
    _, gap, wanted, wrong, opposed = receiving_face(t, down)
    quality = (
        -0.35 * np.minimum(gap, 80)
        + 8 * np.minimum(1, wanted / 0.05)
        - 5 * np.minimum(1, wrong / 0.08)
        + 12 * np.minimum(1, opposed / 0.06)
    )
    return np.where((p.stage == 3) | (p.stage == 4), quality, 0.0) - np.where(
        p.stage == 2, 0.15 * np.minimum(gap, 70), 0.0
    )


def grasp_proposal(
    t, stage, action, rng, regrip=False, opposed_pickup=False, middle_support=False, face_target=None
):
    """Damped fingertip IK proposes spool residuals only; acceptance uses integrated free-coin motion."""
    e = t.env
    active = (stage == 7) if regrip else ((stage >= 3) & (stage <= 6))
    if face_target is not None:
        active |= stage == 2
    for w in np.flatnonzero(active):
        d = e.p.data[w]
        palm = d.xmat[e.palm].reshape(3, 3)
        coin = d.xpos[e.coin]
        if regrip:
            axis = e.s[w, 0, 3:6] * np.sign(e.s[w, 0, 4])
            tangent = np.array([0.001, -0.002, 0.004])
            shifts = (("FF", tangent + 0.007 * axis), ("MF", tangent - 0.007 * axis))
        elif face_target is not None and stage[w] in (2, 3, 4):
            shift = face_target[w] * (2.0 if stage[w] == 2 else 1.0)
            shifts = (("TH", shift),)
        elif (opposed_pickup or middle_support) and stage[w] in (3, 4):
            normal = e.s[w, 0, 3:6]
            thumb_side = np.sign(np.dot(d.xpos[t.ids["TH1_tip"]] - coin, palm @ normal)) or 1.0
            shifts = (("TH", normal * thumb_side * 0.006), ("RF", -normal * thumb_side * 0.006))
            if middle_support:
                shifts += (("MF", -normal * thumb_side * 0.007),)
        else:
            shifts = (("TH", [0, 0.006, 0.001]), ("FF", [0.001, 0.010, 0.002]))
        for digit, shift in shifts:
            if digit == "FF" and stage[w] < 5:
                continue
            indices = [i for i, n in enumerate(t.names) if n.startswith(digit)]
            tip = t.ids[digit + "1_tip"]
            jac = np.zeros((3, e.m.nv))
            mj.mj_jacBody(e.m, d, jac, None, tip)
            j = jac[:, indices]
            err = coin + palm @ shift - d.xpos[tip]
            change = j.T @ np.linalg.solve(j @ j.T + 0.00009 * np.eye(3), err)
            correction = dict(zip(indices, change))
            for k, (a, b) in enumerate(t.pairs):
                if a in correction:
                    drive = (correction[a] + correction[b]) * 0.5 if b in correction else correction[a]
                    action[w, k] += rng.uniform(0.3, 1.5) * np.clip(3 * drive, -1, 1)
    return np.clip(action, -0.985, 0.985)


def middle_runway(nodes, centers):
    """Remaining arclength to the middle fingertip and the local distal direction, in world space."""
    segments = np.diff(nodes, axis=1)
    lengths = np.linalg.norm(segments, axis=2)
    tangents = segments / np.maximum(lengths[:, :, None], 1e-9)
    delta = centers[:, None] - nodes[:, :-1]
    along = np.clip(np.sum(delta * tangents, axis=2), 0, lengths)
    residual = delta - along[:, :, None] * tangents
    nearest = np.argmin(np.sum(residual**2, axis=2), axis=1)
    rows = np.arange(len(nodes))
    remaining = np.cumsum(lengths[:, ::-1], axis=1)[:, ::-1] - along
    return remaining[rows, nearest], tangents[rows, nearest]


class SurfaceProposal:
    """Propose tendon strokes at the measured phalanx surfaces around the free disk."""

    def __init__(
        self,
        t,
        inverse=False,
        carry=False,
        receive=False,
        seat=False,
        prepare_receiver=False,
        turn_to_pinch=False,
        match_velocity=False,
        dorsal_seat=False,
        prepare_middle=False,
        stage_little=False,
        stage_ring=False,
        thumb_transport=False,
        damp_transport=False,
        carry_before_index=False,
        lift_regrip=False,
        contact_pivot=False,
        center_regrip=False,
    ):
        self.carry = carry
        self.receive = receive
        self.prepare_receiver = prepare_receiver
        self.seat = seat
        self.turn_to_pinch = turn_to_pinch
        self.match_velocity = match_velocity
        self.dorsal_seat = dorsal_seat
        self.prepare_middle = prepare_middle
        self.stage_little = stage_little
        self.stage_ring = stage_ring
        self.thumb_transport = thumb_transport
        self.damp_transport = damp_transport
        self.carry_before_index = carry_before_index
        self.lift_regrip = lift_regrip
        self.contact_pivot = contact_pivot
        self.center_regrip = center_regrip
        if center_regrip:
            self.middle_nodes = [t.ids[n] for n in ("MF3_Link", "MF2_Link", "MF1_Link", "MF1_tip")]
        self.inverse = inverse
        m = t.env.m
        self.coin = int(np.flatnonzero(m.geom_bodyid == t.env.coin)[0])
        self.digits = ("FF", "MF", "RF", "LF", "TH")
        self.surfaces = {}
        for digit in self.digits:
            links = {digit + str(i) + "_Link" for i in (1, 2, 3)}
            self.surfaces[digit] = [k for k in range(m.ngeom) if m.geom(k).name.split("/")[-2] in links]
        self.joints = {d: [j for j, name in enumerate(t.names) if name.startswith(d)] for d in self.digits}

    def nearest(self, m, d, digit, center, *, both_points=False):
        best = None
        for geom in self.surfaces[digit]:
            pair = np.zeros(6)
            distance = mj.mj_geomDistance(m, d, geom, self.coin, 0.14, pair)
            if distance >= 0.14 or not np.isfinite(pair).all() or np.linalg.norm(pair[:3] - center) > 0.15:
                continue
            if best is None or distance < best[0]:
                best = (distance, int(m.geom_bodyid[geom]), pair.copy() if both_points else pair[:3].copy())
        return best

    def middle_station_error(self, task):
        poses = task.env.q[:, :, :3]
        remaining, tangent = middle_runway(poses[:, self.middle_nodes], poses[:, task.env.coin])
        # The eleven regrips followed by another dorsal pass spanned 27–56 mm from the tip.
        error = remaining - np.clip(remaining, 0.027, 0.056)
        return error, tangent

    def loaded_pinch_points(self, model, data):
        """Strongest compressive disk contact on each of the two actual phalanges."""
        found = {}
        force = np.zeros(6)
        for i, contact in enumerate(data.contact):
            g1, g2 = contact.geom
            if self.coin not in (g1, g2):
                continue
            geom = g2 if g1 == self.coin else g1
            digit = next((d for d in ("FF", "MF") if geom in self.surfaces[d]), None)
            if digit is None:
                continue
            mj.mj_contactForce(model, data, i, force)
            if force[0] > max(0.012, found[digit][0] if digit in found else 0):
                found[digit] = float(force[0]), int(model.geom_bodyid[geom]), contact.pos.copy()
        return found

    def ring_readiness(self, task, progress):
        """Receiver proximity while the current pinch supports the coin."""
        e = task.env
        active = (progress.stage == 7) | ((progress.stage == 1) & (progress.count >= 8))
        score = np.zeros(e.n)
        for w in np.flatnonzero(active & progress.valid):
            d = e.p.data[w]
            surface = self.nearest(e.m, d, "RF", d.xpos[e.coin])
            if surface is not None:
                returning = progress.stage[w] == 7
                held = min(e.load[w, 0], e.load[w, 4]) if returning else e.load[w, 1]
                clearance = self.ring_clearance(returning, progress.face[w], e.s[w, 0, 3:6])
                score[w] = np.exp(-abs(surface[0] - clearance) / 0.012) * min(1.0, held / 0.035)
        return score

    @staticmethod
    def ring_clearance(returning, face, axis):
        return 0.007 if returning else 0.005 * np.clip(face @ axis, 0.0, 1.0)

    def pinch_proximity(self, t, progress):
        """Closeness of both phalanx surfaces to opposite disk faces before the returned pinch."""
        e = t.env
        score = np.zeros(e.n)
        for w in np.flatnonzero((progress.stage == 6) | (progress.stage == 7)):
            d = e.p.data[w]
            center = d.xpos[e.coin]
            axis = e.s[w, 0, 3:6]
            normal = d.xmat[e.palm].reshape(3, 3) @ (axis if axis[1] >= 0 else -axis)
            near = []
            for digit, side in (("FF", 1), ("MF", -1)):
                surface = self.nearest(e.m, d, digit, center)
                if surface is None:
                    near.append(0.0)
                    continue
                gap, _, point = surface
                wrong = max(0.0, 0.0007 - side * ((point - center) @ normal))
                near.append(np.exp(-max(0.0, gap) / 0.012 - wrong / 0.005))
            score[w] = 0.7 * min(near) + 0.15 * sum(near)
        return score

    def __call__(
        self,
        t,
        p,
        action,
        rng,
        restart_centers=None,
        return_centers=None,
        hold_clamp=False,
        inward_restart=False,
    ):
        if hold_clamp and return_centers is None:
            raise ValueError("Clamp transport needs a destination in palm coordinates")
        e = t.env
        if self.inverse:
            desired_q = t.live_q.copy()
            controls = np.zeros_like(action, dtype=bool)
        active_phases = [6] if self.receive else ([4, 5] if self.carry else [1, 2, 6, 7])
        if self.carry_before_index:
            active_phases = [5, 6]
        if self.prepare_receiver:
            active_phases = [4, 5, 6]
        if self.seat:
            active_phases = [1, 2] if self.dorsal_seat else ([6, 7] if self.prepare_middle else [7])
        if restart_centers is not None:
            active_phases = [1]
        if self.stage_little:
            active_phases = [1, 2]
        if self.stage_ring:
            active_phases = [1, 7]
        if self.lift_regrip:
            active_phases = [7]
        if self.contact_pivot:
            active_phases = [1]
        if self.center_regrip:
            active_phases = [6, 7]
            station_error, distal = self.middle_station_error(t)
        for w in np.flatnonzero(np.isin(p.stage, active_phases)):
            d = e.p.data[w]
            palm = d.xmat[e.palm].reshape(3, 3)
            center = d.xpos[e.coin]
            stage = p.stage[w]
            axis = e.s[w, 0, 3:6]
            jaw_sides = {}
            transport_pair = {}
            relative_spin = None
            if self.center_regrip:
                if abs(station_error[w]) < 0.0005 or min(e.load[w, 0], e.load[w, 4]) < 0.012:
                    continue
                normal = axis
                shifts = {"FF": None, "TH": None}
            elif self.contact_pivot:
                if p.count[w] < 8 or p.cross[w]:
                    continue
                points = self.loaded_pinch_points(e.m, d)
                if len(points) != 2:
                    continue
                normal = axis
                theta = rng.uniform(0.15, 0.55)
                shifts = {"MF": None, "FF": None}
            elif self.lift_regrip:
                if min(e.load[w, :2]) < 0.012 or e.s[w, 0, 39] < 1.0:
                    continue
                normal = axis
                shifts = {"FF": None, "MF": None}
            elif self.stage_ring:
                if stage == 1 and p.count[w] < 8:
                    continue
                normal = axis
                shifts = {"RF": None}
            elif self.seat:
                normal = axis * (1 if axis[1] >= 0 else -1)
                lift = np.clip((e.s[w, 0, 39] - 0.5) * 0.0006, -0.0005, 0.006)
                if restart_centers is not None:
                    center_error = restart_centers[w] - e.s[w, 0, :3] * 0.001
                    # Straighten a newly returned pinch while the coin is still between FF/MF.
                    # Once the coin rolls over the middle finger let the dorsal policy take over.
                    recovering_tip = inward_restart and center_error[0] < -0.004 and p.face[w] @ axis > 0.55
                    if (
                        p.count[w] < 8
                        or p.cross[w]
                        or (
                            not recovering_tip
                            and (
                                t.frame - p.last[w] > 36
                                or p.origin[w, 1] - e.s[w, 0, 1] > 5
                                or p.face[w] @ axis < 0.75
                                or (normal[1] > 0.93 and abs(center_error[2]) < 0.004)
                            )
                        )
                    ):
                        continue
                    lift = np.clip(0.22 * center_error[2], -0.001, 0.004)
                if self.dorsal_seat:
                    if not p.cross[w] or p.face[w] @ axis > -0.74 or p.origin[w, 1] - e.s[w, 0, 1] < 8:
                        continue
                    lift = 0.0
                    shifts = {self.digits[stage]: 1.0, self.digits[stage + 1]: -1.0}
                else:
                    shifts = {"MF": -1.0} if stage == 6 else {"FF": 1.0, "MF": -1.0}
                    if stage == 6 and e.s[w, 0, 38] < 0.38:
                        continue
                    if return_centers is not None and np.count_nonzero((e.bits[w, 0, :, 0] & 17) == 17) >= 4:
                        # The thumb and index can overshoot the middle finger while carrying the disk.
                        # Translate their actual loaded surfaces together while the middle finger approaches.
                        shifts = {"FF": 1.0, "MF": -1.0, "TH": -1.0}
                    if hold_clamp and stage == 7:
                        # Continue to close a recently loaded pair across a brief loss of
                        # contact. The axial side is measured on each actual finger surface.
                        pair = [self.nearest(e.m, d, digit, center) for digit in ("FF", "TH")]
                        ready = min(e.negative[w, 0], e.positive[w, 1]) if axis[1] < 0 else min(
                            e.positive[w, 0], e.negative[w, 1]
                        )
                        if ready < 0.012 and all(site is not None and site[0] < 0.008 for site in pair):
                            separation = (pair[0][2] - pair[1][2]) @ (palm @ normal)
                            sign = 1.0 if separation >= 0 else -1.0
                            jaw_sides = {"FF": sign, "TH": -sign}
                            shifts = {"FF": 1.0, "MF": -1.0, "TH": -1.0}
            elif self.stage_little:
                if stage == 1 and not p.cross[w]:
                    continue
                normal = np.array([0.0, 1.0, 0.0])
                s = e.s[w, 0]
                pitch = np.clip(s[40] * 0.27, 12, 19)
                # During the first roll the little finger waits one lane beyond RF.
                # Preserve clearance; only the next roll permits it to touch the coin.
                lane = p.origin[w, 1] - (2 if stage == 1 else 1) * pitch
                height = max(2.0, p.origin[w, 2] + 3.0)
                shift = (
                    np.array([np.clip((150 - s[0]) * 0.15, -3, 3), lane - s[1] - 2.0, height - s[2]]) * 0.001
                )
                shifts = {"LF": shift}
            elif self.carry or self.receive:
                side = e.positive[w, 4] - e.negative[w, 4]
                if abs(side) < 0.004:
                    side = e.negative[w, 2] - e.positive[w, 2]
                if abs(side) < 0.004:
                    side = np.dot(d.xpos[t.ids["TH1_tip"]] - center, palm @ axis)
                normal = axis * (1 if side >= 0 else -1)
                # Bring the two touching phalanges along together. Advance only a few
                # millimetres while thumb contact forms, before crossing the palmar mid-lane.
                step = rng.uniform(0.002, 0.006) if e.load[w, 4] > 0.012 else 0.0008
                gather = np.array([np.clip((0.115 - e.s[w, 0, 0] * 0.001) * 0.22, -0.003, 0.003), step, 0.0])
                shifts = {"TH": 0.0010 * normal + gather, "RF": -0.0012 * normal + gather}
                if p.stage[w] == 5:
                    shifts["MF"] = -0.0014 * normal + gather + [0, 0.004, 0]
                if self.receive:
                    # Preserve thumb-supported motion until the index actually receives the disk.
                    # Approach the opposite face with the index while the middle finger supports it.
                    shifts = {
                        "TH": 0.0008 * normal + gather,
                        "MF": -0.0008 * normal + gather,
                        "FF": -0.0012 * normal + gather + [0, 0.002, 0],
                    }
                    if self.prepare_receiver:
                        # Pre-position the index before ring/thumb support fades. The ring remains
                        # on the opposite coin face until index and thumb have carried load together.
                        shifts["FF"] = -(0.005 if stage == 4 else 0.0012) * normal + gather
                        if e.load[w, 2] > 0.012 and e.load[w, 0] < 0.012:
                            shifts["RF"] = -0.0012 * normal + gather
                        if stage == 4:
                            shifts = {"FF": shifts["FF"]}
                    if self.thumb_transport and (stage == 6 or self.carry_before_index) and e.load[w, 4] > 0.012:
                        deficit_mm = 0.4 * e.s[w, 0, 40] - p.signed[w]
                        # Credit to index reception requires actual thumb-loaded travel.
                        # Carry the supporting pair farther before spending that travel on regrip.
                        partner = 0 if e.load[w, 0] > 0.012 else int(np.argmax(e.load[w, :3]))
                        supporting_digit = 1 + int(np.argmax(e.load[w, 1:3]))
                        early_carry = (self.carry_before_index and w % 4 >= 2 and deficit_mm > 3
                                       and e.load[w, supporting_digit] > 0.012)
                        if early_carry:
                            partner = supporting_digit
                            # Retain the existing FF spool command while MF or RF bears the disk.
                            shifts.pop("FF", None)
                        if deficit_mm > 0 and e.load[w, partner] > 0.012:
                            thumb = self.nearest(e.m, d, "TH", center)
                            other = self.nearest(e.m, d, self.digits[partner], center)
                            if thumb is not None and other is not None:
                                sign = 1.0 if (thumb[2] - other[2]) @ (palm @ axis) >= 0 else -1.0
                                transport_pair = {"TH": sign, self.digits[partner]: -sign}
                                shifts[self.digits[partner]] = np.zeros(3)
                                if self.damp_transport:
                                    coin_v, palm_v = np.empty(6), np.empty(6)
                                    mj.mj_objectVelocity(e.m, d, mj.mjtObj.mjOBJ_BODY, e.coin, coin_v, 0)
                                    mj.mj_objectVelocity(e.m, d, mj.mjtObj.mjOBJ_BODY, e.palm, palm_v, 0)
                                    relative_spin = coin_v[:3] - palm_v[:3]
            elif stage <= 2:
                normal = axis * p.parity[w] * (1 if stage == 1 else -1)
                fraction = np.clip(np.arctan2(-normal[2], -normal[1]) / np.pi, 0, 1)
                if p.cross[w] and fraction < 0.1:
                    fraction = 1.0
                giver, pivot, receiver = self.digits[stage - 1 : stage + 2]
                # Maintain the pivot while the giving phalanx rolls the disk toward the next finger.
                theta = rng.uniform(0.10, 0.42)
                c, s = np.cos(theta), np.sin(theta)
                rotated = np.array([normal[0], c * normal[1] - s * normal[2], s * normal[1] + c * normal[2]])
                lift = np.clip((0.013 - e.s[w, 0, 2] * 0.001) * 0.35, -0.003, 0.004)
                translate = np.array([0, -0.0022, lift])
                shifts = {pivot: 0.0013 * rotated + translate}
                if fraction < 0.75:
                    shifts[giver] = -0.0014 * rotated + translate + np.cross([theta, 0, 0], -0.009 * normal)
                shifts[receiver] = -0.0014 * rotated + translate + [0, -0.010 * (1 - fraction), 0.003]
            else:
                # Seat both phalanges near opposite disk faces before removing thumb support.
                normal = axis * (1 if axis[1] >= 0 else -1)
                upward = np.clip((0.006 - e.s[w, 0, 2] * 0.001) * 0.25, 0, 0.005)
                lateral = np.clip((0.022 - e.s[w, 0, 1] * 0.001) * 0.22, -0.004, 0.004)
                shifts = {
                    "MF": -0.0014 * normal + [0, lateral, upward],
                    "FF": 0.0014 * normal + [0, lateral, upward],
                }
            for digit, shift in shifts.items():
                surface = points[digit] if self.contact_pivot else self.nearest(
                    e.m, d, digit, center, both_points=self.stage_ring
                )
                if surface is None:
                    continue
                _, body, point = surface
                if self.stage_ring:
                    point, opposing = point[:3], point[3:]
                # Target the nearest part of a coin face. Preserve a real contact's
                # tangent offset inside the circular face instead of chasing its center.
                local = palm.T @ (point - center)
                tangent = local - normal * np.dot(local, normal)
                tangent *= min(1, 0.009 / max(np.linalg.norm(tangent), 1e-8))
                if self.center_regrip:
                    face = palm @ normal
                    slide = distal[w] - face * np.dot(face, distal[w])
                    travel = np.clip(0.24 * station_error[w], -0.004, 0.004)
                    side = 1.0 if local @ normal > 0 else -1.0
                    load = e.load[w, self.digits.index(digit)]
                    ease = np.clip(0.001 * (load - 0.25), -0.0005, 0.001)
                    err = slide * travel + side * ease * face
                elif self.contact_pivot:
                    # Move the giving phalanx along the circular arc about the
                    # loaded middle contact. Both the lever and the reference
                    # point come from this forecast's contact solve.
                    lever = point - points["MF"][2]
                    x = palm[:, 0]
                    radial = lever - x * (x @ lever)
                    arc = (np.cos(theta) - 1) * radial + np.sin(theta) * np.cross(x, radial)
                    side = 1.0 if local @ normal > 0 else -1.0
                    ease = np.clip((e.load[w, self.digits.index(digit)] - 0.25) * 0.00065, -0.0002, 0.001)
                    err = arc + (palm @ normal) * (side * ease)
                elif self.lift_regrip:
                    side = 1.0 if np.dot(local, normal) > 0 else -1.0
                    load = e.load[w, self.digits.index(digit)]
                    ease = np.clip((load - 0.32) * 0.0011, -0.0004, 0.0014)
                    lift = np.clip((e.s[w, 0, 39] + 1.0) * 0.00035, 0.0005, 0.005)
                    err = palm @ (np.array([0.0, 0.0, lift]) + side * normal * ease)
                elif self.stage_ring:
                    # Leave space until the returned pinch is accepted. As the disk rolls
                    # over MF, RF can close the remaining gap and carry load on the next face.
                    clearance = self.ring_clearance(stage == 7, p.face[w], axis)
                    delta = opposing - point
                    distance = np.linalg.norm(delta)
                    if distance < 1e-7 or surface[0] < 0:
                        continue
                    err = delta * (np.clip(surface[0] - clearance, -0.002, 0.007) / distance)
                elif self.seat:
                    finger = self.digits.index(digit)
                    unload = np.clip((e.load[w, finger] - 0.12) * 0.00085, -0.0004, 0.0016)
                    err = palm @ (shift * normal * unload + np.array([0, 0, lift]))
                    if self.turn_to_pinch:
                        # Roll the two phalanges in opposite directions before raising the disk.
                        # The targeted rotation is in the palm frame, independent of camera or wrist.
                        rotation = np.cross(normal, [0.0, 1.0, 0.0])
                        radial = tangent + shift * 0.006 * normal
                        turn = rng.uniform(0.32, 0.80) * np.cross(rotation, radial)
                        slide = np.clip((0.156 - e.s[w, 0, 0] * 0.001) * 0.15, -0.002, 0.005)
                        if restart_centers is not None:
                            slide = np.clip(0.22 * center_error[0], -0.003, 0.003)
                        if self.dorsal_seat:
                            slide = 0.0
                        lift_scale = 0.25 + 0.75 * abs(normal[1])
                        clearance = np.clip((e.load[w, finger] - 1.0) * 0.0005, 0.0, 0.003)
                        gather = shift * 0.0012 * normal + tangent - local
                        gather *= np.clip((surface[0] - 0.0002) / 0.003, 0.0, 1.0)
                        err = palm @ (
                            turn
                            + shift * normal * (unload + clearance)
                            + [slide, 0.0, lift * lift_scale]
                            + gather
                        )
                        if restart_centers is not None and recovering_tip:
                            # Pull both supporting surfaces toward the wrist in the
                            # disk plane. Their opposing normal components regulate
                            # the pinch while the center returns within finger reach.
                            tangent_in = np.array([-1.0, 0.0, 0.0]) + normal[0] * normal
                            pull = np.clip(-0.24 * center_error[0], 0.0005, 0.006)
                            err = palm @ (pull * tangent_in + shift * normal * unload + 0.2 * turn)
                    if return_centers is not None and digit in ("FF", "TH") and "TH" in shifts:
                        delta = return_centers[w] - e.s[w, 0, :3] * 0.001
                        transport = 0.22 * delta
                        transport *= min(1.0, 0.005 / max(np.linalg.norm(transport), 1e-9))
                        # The load-bearing jaws share the same translation until the middle is within reach.
                        err = palm @ (transport + shift * normal * unload)
                    if digit in jaw_sides:
                        # Both jaws carry the disk together. A lightly loaded jaw moves
                        # inward and a heavily loaded one backs off as MF takes the load.
                        delta = return_centers[w] - e.s[w, 0, :3] * 0.001
                        transport = delta * min(0.09, 0.002 / max(np.linalg.norm(delta), 1e-9))
                        load = min(e.load[w, 0], e.load[w, 4])
                        inward = np.clip(0.003 * (0.32 - load) + max(0.0, surface[0]), -0.0015, 0.005)
                        err = palm @ (transport - jaw_sides[digit] * normal * inward)
                else:
                    err = center + palm @ (shift + tangent) - point
                if digit in transport_pair:
                    side = transport_pair[digit]
                    load = e.load[w, self.digits.index(digit)]
                    pressure_adjust = np.clip((load - 0.25) * 0.001, -0.0006, 0.0012)
                    indexward = np.clip(0.0003 * deficit_mm, 0.0006, 0.004)
                    err = palm @ (np.array([0.0, indexward, 0.0]) + side * axis * pressure_adjust)
                    if relative_spin is not None:
                        # Counter only the tangential motion at the two supporting
                        # surfaces. All forces on the disk still come from contact.
                        brake = -0.018 * np.cross(relative_spin, point - center)
                        world_normal = palm @ axis
                        brake -= world_normal * (brake @ world_normal)
                        err += brake * min(1.0, 0.0025 / max(1e-9, np.linalg.norm(brake)))
                jac = np.zeros((3, e.m.nv))
                mj.mj_jac(e.m, d, jac, None, point, body)
                if self.lift_regrip:
                    # The metric uses a moving proximal centerline. Raising a coin
                    # by raising that entire line gives no additional dorsal clearance.
                    base, end = (t.ids[f"{digit}{i}_Link"] for i in (3, 2))
                    x_axis, dorsal = palm[:, 0], palm[:, 2]
                    span = (d.xpos[end] - d.xpos[base]) @ x_axis
                    fraction = np.clip(((center - d.xpos[base]) @ x_axis) / span, 0, 1) if abs(span) > 1e-7 else 0
                    base_jac, end_jac = np.zeros_like(jac), np.zeros_like(jac)
                    mj.mj_jacBody(e.m, d, base_jac, None, base)
                    mj.mj_jacBody(e.m, d, end_jac, None, end)
                    centerline = (1 - fraction) * base_jac + fraction * end_jac
                    jac -= np.outer(dorsal, dorsal @ centerline)
                if self.match_velocity and stage in (6, 7) and surface[0] < 0.012:
                    # The two Jacobians use the same world point; their difference includes disk spin.
                    # Lead the receiving surface for part of a control interval during the catch.
                    coin_jac = np.zeros_like(jac)
                    mj.mj_jac(e.m, d, coin_jac, None, point, e.coin)
                    lead = 0.016 * ((coin_jac - jac) @ d.qvel)
                    lead *= min(1.0, 0.004 / max(1e-9, np.linalg.norm(lead)))
                    err += lead
                joints = self.joints[digit]
                J = jac[:, joints]
                dq = J.T @ np.linalg.solve(J @ J.T + np.eye(3) * 0.000035, err)
                if self.inverse:
                    desired_q[w, joints] += rng.uniform(1.4, 3.2) * np.clip(dq, -0.35, 0.35)
                    controls[w, [k for k, (a, _) in enumerate(t.pairs) if a in joints]] = True
                    continue
                adjust = dict(zip(joints, dq))
                for k, (a, b) in enumerate(t.pairs):
                    if a in adjust:
                        delta = 0.5 * (adjust[a] + adjust[b]) if b in adjust else adjust[a]
                        action[w, k] += np.clip(delta * rng.uniform(2, 6), -0.85, 0.85)
        if self.inverse:
            # Convert the phalanx IK target into the equivalent differential spool correction
            # for the existing feedforward posture; the physical step still takes only 19 motor commands.
            zero = np.zeros_like(action)
            ordinary = t.commands(zero).reshape(e.n, 19, 2)
            desired = t.commands(zero, joint_goal=desired_q).reshape(e.n, 19, 2)
            offset = desired - ordinary
            drive = (offset[:, :, 0] - offset[:, :, 1]) / (0.002 * t.action_mm)
            action[controls] = np.clip(drive[controls] + 0.20 * action[controls], -0.985, 0.985)
        return np.clip(action, -0.985, 0.985)


def unload_little(t, stage, target, previous, rng):
    """Project the little finger's measured contact normal onto available winches."""
    env = t.env
    motors = [i for i, (label, _) in enumerate(env.pairs) if label.startswith("LF")]
    others = np.setdiff1d(np.arange(19), motors)
    for w in np.flatnonzero(stage == 4):
        data = env.p.data[w]
        gradient = np.zeros(env.m.nv)
        for contact in data.contact:
            g1, g2 = contact.geom
            if g1 == env.p.ids[2] and env.p.groups[g2] == 3:
                geom, away = g2, contact.frame[:3]
            elif g2 == env.p.ids[2] and env.p.groups[g1] == 3:
                geom, away = g1, -contact.frame[:3]
            else:
                continue
            jac = np.empty((3, env.m.nv))
            mj.mj_jac(env.m, data, jac, None, contact.pos, env.m.geom_bodyid[geom])
            gradient += away @ jac
        effect = np.array([gradient[a] + (gradient[b] if b >= 0 else 0.0) for a, b in t.pairs[motors]])
        if abs(effect).max() > 1e-8:
            opening = effect / abs(effect).max()
            blend = rng.uniform(0.45, 1.0)
            target[w, motors] = (1.0 - blend) * target[w, motors] + blend * opening
        hold = rng.uniform(0.25, 0.98)
        target[w, others] = hold * previous[w, others] + (1 - hold) * target[w, others]
    return np.clip(target, -0.99, 0.99)


def cradle_geometry(t):
    e = t.env
    # Positive face is the +normal face used by the substep contact recorder.
    normal = np.einsum(
        "nij,nj->ni", np.stack([d.xmat[e.palm].reshape(3, 3) for d in e.p.data]), e.s[:, 0, 3:6]
    )
    relative = e.q[:, t.ids["TH1_tip"], :3] - e.q[:, e.coin, :3]
    measured = np.sign(e.positive[:, 4] - e.negative[:, 4])
    side = np.where(
        abs(e.positive[:, 4] - e.negative[:, 4]) > 0.004, measured, np.sign(np.sum(relative * normal, axis=1))
    )
    toward_thumb = normal * side[:, None]
    axes = np.stack([d.xaxis[:2] for d in e.p.data])
    # Derivative of the downward component of the supporting face under a wrist rotation.
    return -toward_thumb[:, 2], -np.cross(axes, toward_thumb[:, None])[:, :, 2]


def anticipate_pickup(t, prog, action, posture, grasp_q, lanes):
    """Stage the thumb in free space and bring the loaded ring/little grip into its reach."""
    stages = prog.stage
    e = t.env
    active = (stages >= 1) & (stages <= 3) & (lanes >= 2)
    if not active.any():
        return action
    q = t.live_q.copy()
    # The thumb waits above the palmar pickup pose during dorsal transport. Once RF/LF
    # have qualified their seven-frame hold they can jointly curl toward that pose.
    thumb = [i for i, n in enumerate(t.names) if n.startswith("TH")]
    cradle = [i for i, n in enumerate(t.names) if n.startswith(("RF", "LF"))]
    frac = np.where(stages == 1, 0.45, np.where(stages == 2, 0.76, 1.0))
    target = np.broadcast_to(grasp_q, (e.n, len(grasp_q)))
    q[:, thumb] += frac[:, None] * (target[:, thumb] - q[:, thumb])
    loaded = (stages == 3) & active
    q[np.ix_(loaded, cradle)] += 0.65 * (target[np.ix_(loaded, cradle)] - q[np.ix_(loaded, cradle)])
    t.policy_frame = posture
    zero = np.zeros_like(action)
    delta = (t.commands(zero, joint_goal=q) - t.commands(zero)).reshape(e.n, 19, 2)
    stroke = (delta[:, :, 0] - delta[:, :, 1]) / (0.002 * t.action_mm)
    th = [i for i, (n, _) in enumerate(e.pairs) if n.startswith("TH")]
    rf = [i for i, (n, _) in enumerate(e.pairs) if n.startswith(("RF", "LF"))]
    amp = (0.25 + 0.73 * lanes / 11.0)[:, None]
    for ids, mask in ((th, active), (rf, loaded & (lanes % 2 == 0))):
        where = np.ix_(mask, ids)
        action[where] = (1 - amp[mask]) * action[where] + amp[mask] * np.clip(stroke[where], -0.99, 0.99)
    return action


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--surface-ik",
        action="store_true",
        help="Guide the actual nearest finger phalanx around the pivot or into opposed regrip",
    )
    p.add_argument(
        "--surface-servo",
        action="store_true",
        help="Convert a local opposing-phalanx target to a differential tendon correction",
    )
    p.add_argument(
        "--anticipate-pickup",
        action="store_true",
        help="Pre-position the thumb and transport the ring/little grip toward a measured pickup posture",
    )
    p.add_argument(
        "--continue-guide",
        type=Path,
        help="Use an already integrated continuation as a proposal for unaffected fingers",
    )
    p.add_argument(
        "--thumb-carry",
        action="store_true",
        help="Translate the contacting thumb and supporting phalanx together through the palm-side middle lane",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prefix", type=Path)
    p.add_argument(
        "--receiving-face",
        action="store_true",
        help="Choose a thumb approach using wrist gravity range and the ring finger's loaded coin face",
    )
    p.add_argument(
        "--policy",
        type=Path,
        help="Use the cyclic PPO policy for physical posture and differential stroke proposals",
    )
    p.add_argument("--start-jitter-mm", type=float)
    p.add_argument("--reset-seed", type=int)
    p.add_argument("--sample-offset", type=int, help="World index in a batched perturbation reset")
    p.add_argument("--cut", type=int)
    p.add_argument("--worlds", type=int, default=120)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--alpha", type=float, default=0.72)
    p.add_argument("--roughness", type=float, default=1.0)
    p.add_argument("--target-events", type=int, default=15)
    p.add_argument(
        "--autonomous-after",
        type=int,
        help="After this many audited events, continue solely with the frozen cyclic actor",
    )
    p.add_argument("--track-guide", type=Path)
    p.add_argument("--reference-lap", type=int, help="Guide lap to use for repeated stages (one-based)")
    p.add_argument("--roll-lead", type=int, default=0)
    p.add_argument(
        "--track-demo", type=Path, help="Measured nominal rollout.npz for physical waypoint tracking"
    )
    p.add_argument("--tempo", type=float, default=1.2)
    p.add_argument("--lift-style", action="store_true")
    p.add_argument("--regrip", action="store_true")
    p.add_argument("--pinch-bridge", action="store_true")
    p.add_argument("--grasp-ik", action="store_true")
    p.add_argument(
        "--stable-catch",
        action="store_true",
        help="Favor sustained opposing thumb and ring support at pickup",
    )
    p.add_argument("--carry-support", action="store_true")
    p.add_argument(
        "--seat-pinch",
        action="store_true",
        help="Lift both already loaded receiving phalanges while regulating their normal loads",
    )
    p.add_argument(
        "--supported-receive",
        action="store_true",
        help="Approach with the index while transporting the disk under the loaded thumb",
    )
    p.add_argument(
        "--carry-margin",
        action="store_true",
        help="Rank palm-side proposals by simultaneous thumb-loaded travel, contact duty and lane clearance",
    )
    p.add_argument("--release-style", action="store_true")
    p.add_argument(
        "--gravity-cradle",
        action="store_true",
        help="Turn the loaded thumb face toward gravity before asking the little finger to open",
    )
    p.add_argument(
        "--middle-support",
        action="store_true",
        help="Invite the middle fingertip to support the opposite side during the palmar transfer",
    )
    p.add_argument(
        "--unload-little",
        action="store_true",
        help="Separate the loaded little finger along the measured contact normal",
    )
    p.add_argument("--return-style", action="store_true")
    p.add_argument("--finish-guide", action="store_true")
    p.add_argument("--block", type=int, default=3)
    p.add_argument("--roll-style", action="store_true")
    p.add_argument(
        "--restart-template", type=Path, help="Measured guide used to shape a repeatable dorsal regrip"
    )
    p.add_argument("--restart-frame", type=int, default=846)
    p.add_argument("--noise", type=float, default=0.56)
    args = p.parse_args()
    n = args.worlds
    fan = 12
    if n % fan or n < fan or not 0 < args.alpha <= 1:
        p.error("Use groups of 12 worlds and 0 < alpha <= 1")
    if args.start_jitter_mm and not args.prefix:
        p.error("A common perturbed search root requires a prefix to initialize all branches identically")
    torch = load_torch(ROOT.parents[1] / "newton_f/.venv/lib/python3.12/site-packages")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    with wp.ScopedDevice("cpu"):
        t = CPUTask(
            SimpleNamespace(
                worlds=n, substeps=32, trace_substeps=False, reference=REFERENCE_PACK, wrist_purchase=2
            )
        )
        e = t.env
        e.set_gravity_m_s2(9.81)
        e.p.workers = args.workers
        t.action_mm = 28.08
        t.stroke_alpha = args.alpha
        t.reset(0)
        prog = Progress(t)
        raw = np.zeros((n, args.frames, 19), np.float32)
        delivered = np.zeros_like(raw) if args.autonomous_after is not None else None
        prev = np.zeros((n, 19))
        dv = np.zeros_like(t.velocity)
        recorded_posture = None
        if args.prefix:
            with np.load(args.prefix) as z:
                if args.start_jitter_mm is None:
                    args.start_jitter_mm = float(z.get("start_jitter_mm", 0.0))
                if args.reset_seed is None:
                    args.reset_seed = int(z.get("reset_seed", 0))
                if args.sample_offset is None:
                    args.sample_offset = int(z.get("sample_offset", 0))
                if float(z.get("stroke_alpha", 1.0)) != args.alpha:
                    raise ValueError("Prefix actuator filter differs")
                prefix = z["logits"][: args.cut]
                if "posture" in z:
                    recorded_posture = z["posture"][: len(prefix)].copy()
                    recorded_action = z["actions"][: len(prefix)].copy()
            # Replay a shared prefix once, including solver warm-start and cable memory.
            single = CPUTask(
                SimpleNamespace(
                    worlds=1, substeps=32, trace_substeps=False, reference=REFERENCE_PACK, wrist_purchase=2
                )
            )
            single.env.set_gravity_m_s2(9.81)
            single.action_mm = t.action_mm
            single.stroke_alpha = t.stroke_alpha
            single.reset(args.reset_seed, args.start_jitter_mm, sample_offset=args.sample_offset)
            prog = Progress(single)
            for k, v in enumerate(prefix):
                raw[:, k] = v
                old = single.velocity.copy()
                if recorded_posture is None:
                    step_action = torch.from_numpy(v[None].copy()).tanh().numpy()
                else:
                    single.policy_frame = recorded_posture[k : k + 1]
                    single.repeat_end = len(single.ref)
                    step_action = recorded_action[k : k + 1]
                single.step(step_action)
                dv = np.repeat(single.velocity - old, n, axis=0)
                prog.step(single)
            prog.select(np.zeros(n, int))
            state = single.env.p.get(0)
            cable = single.env.worlds[0].history.numpy()
            for i in range(n):
                e.p.set(i, state)
                e.worlds[i].history.assign(cable)
            for key in ("load", "positive", "negative"):
                setattr(e, key, np.repeat(getattr(single.env, key), n, axis=0))
            e.s = np.repeat(single.env.s, n, axis=0)
            t.prev = np.repeat(single.prev, n, axis=0)
            t.frame = single.frame
            e.refresh()
            t.observation()
            prev = np.tile(step_action, (n, 1))
            if not prog.valid.all():
                raise ValueError(f"Invalid physical prefix at {t.frame}")
        best_count = int(prog.count.max())
        policy = None
        if args.policy:
            from coin_winch_cycle import load_motor_policy

            ck = torch.load(args.policy, map_location="cpu", weights_only=True)
            if ck.get("local"):
                raise ValueError("Search expects a cyclic actuator policy with no local linear prior")
            policy, net = load_motor_policy(torch, ck)
            width = policy.data["sensors"].shape[1]
            lanes = np.arange(n) % fan
            inherited = np.tile(np.minimum(np.arange(args.frames), len(t.ref) - 1), (n, 1)).astype(np.int32)
            if recorded_posture is not None:
                inherited[:, : len(recorded_posture)] = recorded_posture
            t.repeat_end = len(t.ref)
        guide = np.load(
            args.track_guide
            or ROOT
            / (
                "references/coin_winch_three_laps_guide.npz"
                if args.anticipate_pickup
                else "references/coin_winch_loop_guide.npz"
            )
        )
        sample = guide["actions"]
        event_frames = guide["event_frames"].tolist()
        demo = None
        if args.track_demo:
            with np.load(args.track_demo) as rec:
                demo = rec["q_rad"]
        if args.track_guide:
            demo = guide["q_rad"]
        restart = None
        if args.restart_template:
            with np.load(args.restart_template) as template:
                k = args.restart_frame
                restart = (
                    template["q_rad"][k - 1],
                    template["reward_centers"][k] * 1000,
                    template["reward_axes"][k],
                )
        if (args.anticipate_pickup or args.autonomous_after is not None) and policy is None:
            p.error("Anticipated pickup and autonomous continuations require the spool policy")
        if args.seat_pinch and not args.anticipate_pickup:
            p.error("Palmar seating requires a per-frame spool-policy reference")
        continuation = None
        if args.continue_guide:
            if not args.anticipate_pickup:
                p.error("Continuation proposals require anticipated pickup")
            with np.load(args.continue_guide) as z:
                continuation = z["actions"].copy(), z["posture"].copy()
        if args.anticipate_pickup:
            grasp_q = guide["q_rad"][
                event_frames[3 + (args.reference_lap - 1) * 7 if args.reference_lap else 3] - 1
            ]
        best_score = {}
        wrist_down = wrist_gravity_samples(t) if args.receiving_face else None
        print("start", t.frame, "events", best_count, flush=True)
        surface_ik = SurfaceProposal(t, args.surface_servo) if args.surface_ik or args.surface_servo else None
        carry_ik = SurfaceProposal(t, True, True) if args.thumb_carry else None
        receiver_ik = SurfaceProposal(t, inverse=True, receive=True) if args.supported_receive else None
        seat_ik = SurfaceProposal(t, inverse=True, seat=True) if args.seat_pinch else None
        while t.frame < args.frames:
            st = prog.stage
            # A low-frequency proposal is blended with the previous stroke over a three-frame decision.
            local = np.maximum(0, t.frame - prog.last)
            event_index = np.where(prog.count < len(event_frames), prog.count, st)
            if args.reference_lap:
                if not 1 <= args.reference_lap <= (len(event_frames) - 1) // 7:
                    raise ValueError("Selected lap is missing in the physical guide")
                event_index = np.where(st > 0, 7 * (args.reference_lap - 1) + st, 0)
            starts = np.asarray([0] + event_frames[:-1])[event_index]
            if args.roll_lead:
                starts = starts + np.where((prog.count == 8), args.roll_lead, 0)
            phase = np.minimum(starts + local, len(sample) - 1)
            hint = sample[phase]
            spread = rng.uniform(0.18, 1.4, (n, 1)) * args.noise
            noise = rng.normal(size=(n, 19)) * spread
            first = [k for k, (nm, _) in enumerate(e.pairs) if nm.startswith(("TH", "LF"))]
            second = [k for k, (nm, _) in enumerate(e.pairs) if nm.startswith(("TH", "FF"))]
            noise[np.ix_(st <= 1, first)] *= 0.08
            noise[np.ix_(st == 2, second)] *= 0.08
            fade = rng.uniform(0.18, 0.80, (n, 1))
            target = fade * prev + (1 - fade) * hint * rng.uniform(0, 1.0, (n, 1)) + noise
            thumb = [k for k, (nm, _) in enumerate(e.pairs) if nm.startswith("TH")]
            target[np.ix_(st == 3, thumb)] += rng.uniform(0.25, 0.85, (np.sum(st == 3), 1))
            target[np.ix_(st == 7, thumb)] -= 0.17
            # Use a posture bias as one proposal during release and reseating.
            goal = t.ref[243]
            posture = goal[t.pairs[:, 0]] - t.live_q[:, t.pairs[:, 0]]
            posture[:, :4] = 0.5 * (posture[:, :4] + goal[t.pairs[:4, 1]] - t.live_q[:, t.pairs[:4, 1]])
            target += np.where(
                (st == 7)[:, None], rng.uniform(0, 0.65, (n, 1)) * np.clip(2 * posture, -1, 1), 0
            )
            target[::fan] = prev[::fan]
            target[1::fan] = hint[1::fan]
            target = np.clip(target, -0.985, 0.985)
            if args.roll_style:
                # Sustained extension/flexion and wrist rotation can unload a tight returned pinch.
                # Try correlated strokes towards physical postures seen during the first transfer.
                qref = t.ref[
                    np.minimum(
                        80, np.where(st == 2, 46, 3) + np.minimum(local // 2, 28) + rng.integers(0, 24, n)
                    )
                ]
                move = qref[:, t.pairs[:, 0]] - t.live_q[:, t.pairs[:, 0]]
                move[:, :4] = 0.5 * (move[:, :4] + qref[:, t.pairs[:4, 1]] - t.live_q[:, t.pairs[:4, 1]])
                target = np.clip(
                    target + rng.uniform(0, 1.2, (n, 1)) * np.clip(3 * move, -1, 1), -0.985, 0.985
                )
            if args.lift_style:
                lift = st == 7
                proximal = [k for k, (nm, _) in enumerate(e.pairs) if nm in ("FF3", "MF3")]
                distal = [k for k, (nm, _) in enumerate(e.pairs) if nm in ("FF2", "MF2")]
                wrist = [k for k, (nm, _) in enumerate(e.pairs) if nm == "WR1"]
                target[np.ix_(lift, proximal)] -= rng.uniform(0.0, 1.3, (lift.sum(), 1))
                target[np.ix_(lift, distal)] -= rng.uniform(-0.3, 1.15, (lift.sum(), 1))
                target[np.ix_(lift, wrist)] -= rng.uniform(-0.4, 1.0, (lift.sum(), 1))
                target = np.clip(target, -0.99, 0.99)
            if args.regrip and t.frame > 0:
                target = grasp_proposal(t, st, target, rng, True)
            if args.grasp_ik or args.receiving_face:
                target = grasp_proposal(
                    t,
                    st,
                    target,
                    rng,
                    opposed_pickup=args.stable_catch,
                    middle_support=args.middle_support,
                    face_target=receiving_face(t, wrist_down)[0] if args.receiving_face else None,
                )
            if args.release_style:
                # Open the little finger while replacing its support with the opposed thumb and ring.
                release = st == 4
                lf = [k for k, (nm, _) in enumerate(e.pairs) if nm in ("LF2", "LF3")]
                target[np.ix_(release, lf)] -= rng.uniform(0.2, 1.5, (np.sum(release), 1))
                target[np.ix_(release, thumb)] += rng.uniform(-0.2, 0.65, (np.sum(release), 1))
                target = np.clip(target, -0.985, 0.985)
            if args.return_style:
                # Guide the hand through the previously observed pickup/carry posture,
                # while the free coin must move under actual contact.
                knot = np.choose(st, [3, 46, 81, 116, 134, 156, 206, 243])
                qref = t.ref[np.minimum(knot + rng.integers(-8, 9, n), len(t.ref) - 1)]
                move = qref[:, t.pairs[:, 0]] - t.live_q[:, t.pairs[:, 0]]
                move[:, :4] = 0.5 * (move[:, :4] + qref[:, t.pairs[:4, 1]] - t.live_q[:, t.pairs[:4, 1]])
                target = np.clip(
                    target + (st >= 3)[:, None] * rng.uniform(0.1, 1.1, (n, 1)) * np.clip(2.7 * move, -1, 1),
                    -0.985,
                    0.985,
                )
            if demo is not None:
                phase = np.minimum(
                    starts + (local * args.tempo).astype(int) + rng.integers(0, 4, n),
                    np.asarray(event_frames)[event_index] - 1,
                )
                qtarget = demo[phase]
                dq = qtarget[:, t.pairs[:, 0]] - t.live_q[:, t.pairs[:, 0]]
                dq[:, :4] = 0.5 * (dq[:, :4] + qtarget[:, t.pairs[:4, 1]] - t.live_q[:, t.pairs[:4, 1]])
                b = rng.uniform(0.12, 0.93, (n, 1))
                target = np.clip(
                    b * sample[phase]
                    + (1 - b) * target
                    + rng.uniform(0.1, 0.7, (n, 1)) * np.clip(3 * dq, -1, 1),
                    -0.995,
                    0.995,
                )
            if args.finish_guide:
                advance = rng.integers(0, 17, n)
                ref = sample[np.minimum(t.frame + advance, len(sample) - 1)]
                blend = rng.uniform(0.12, 0.94, (n, 1))
                target = np.clip((1 - blend) * target + blend * ref, -0.985, 0.985)
            if restart is not None:
                match = (st == 7) | ((st == 1) & (local < 40))
                gq, _, _ = restart
                dq = gq[t.pairs[:, 0]] - t.live_q[:, t.pairs[:, 0]]
                dq[:, :4] = 0.5 * (dq[:, :4] + gq[t.pairs[:4, 1]] - t.live_q[:, t.pairs[:4, 1]])
                target = np.clip(
                    target + match[:, None] * rng.uniform(0, 0.9, (n, 1)) * np.clip(2 * dq, -1, 1),
                    -0.99,
                    0.99,
                )
            if carry_ik is not None:
                target = carry_ik(t, prog, target, rng)
            if surface_ik is not None:
                target = surface_ik(t, prog, target, rng)
            if receiver_ik is not None:
                target = receiver_ik(t, prog, target, rng)
            block = min(args.block, args.frames - t.frame)
            if args.unload_little:
                target = unload_little(t, st, target, prev, rng)
            if args.gravity_cradle:
                under, grad = cradle_geometry(t)
                turn = ((st == 3) | (st == 4)) & (under < 0.55)
                wrists = [k for k, (name, _) in enumerate(e.pairs) if name.startswith("WR")]
                ff = t.ref[710, :2] - t.live_q[:, :2]
                move = np.clip(grad + np.clip(ff, -0.7, 0.7) * rng.uniform(0.0, 0.6, (n, 1)), -1, 1)
                target[np.ix_(turn, wrists)] = np.clip(
                    target[np.ix_(turn, wrists)] + rng.uniform(0.4, 1.3, (turn.sum(), 1)) * move[turn],
                    -0.99,
                    0.99,
                )
            acc = 0.0
            for j in range(block):
                k = t.frame
                mix = min(1.0, (j + 1) / min(3, block))
                action = (1 - mix) * prev + mix * target
                raw[:, k] = np.arctanh(np.clip(action, -0.995, 0.995)).astype(np.float32)
                if policy is not None:
                    obs, posture = policy.observe(t, prog)
                    x = torch.from_numpy(obs)
                    with torch.no_grad():
                        dist, _ = net(x)
                        gain = ((x[:, width + 8 : -19].abs().amax(1) - 0.00008) / 0.045).clamp(0, 1)
                        axes = torch.from_numpy(policy.correction_mask(t, prog.stage))
                        mean = policy.command_logits(
                            x[:, -19:], policy.authority * gain[:, None] * axes * dist.mean
                        ).numpy()
                    # Several branches retain the learned posture, including a zero-noise policy candidate.
                    weight = np.choose(
                        lanes, [1.0, 1.0, 0.85, 0.7, 0.55, 0.45, 0.25, 0.0, 0.0, 0.0, 0.65, 1.0]
                    )[:, None]
                    raw[:, k] = weight * mean + (1 - weight) * raw[:, k]
                    noisy = (lanes == 1) | (lanes == 11)
                    raw[noisy, k] += 0.45 * noise[noisy]
                    inherited[:, k] = np.where(lanes <= 8, posture, np.minimum(k, len(t.ref) - 1))
                    if args.unload_little and k:
                        frozen = (prog.stage == 4) & (lanes >= 6)
                        inherited[frozen, k] = inherited[frozen, k - 1]
                    if args.gravity_cradle:
                        carry_posture = (prog.stage == 4) & (lanes >= 6) & (lanes <= 8)
                        inherited[carry_posture, k] = 710
                    t.policy_frame = inherited[:, k]
                old = t.velocity.copy()
                command = torch.from_numpy(raw[:, k].copy()).tanh().numpy()
                if args.anticipate_pickup:
                    proposed = inherited[:, k].copy()
                    if continuation is not None and k < len(continuation[0]):
                        keep = lanes >= 6
                        proposed[keep] = continuation[1][k]
                        command[keep] = continuation[0][k]
                    command = anticipate_pickup(t, prog, command, proposed, grasp_q, lanes)
                    inherited[:, k] = proposed
                    t.policy_frame = proposed
                    if seat_ik is not None:
                        seating = (prog.stage == 7) & (lanes >= 2)
                        if seating.any():
                            physical = seat_ik(t, prog, command.copy(), rng)
                            strength = 0.18 + 0.80 * lanes[seating, None] / (fan - 1)
                            command[seating] += strength * (physical[seating] - command[seating])
                    raw[:, k] = np.arctanh(np.clip(command, -0.9999999, 0.9999999))
                    # Store exactly the same float32 command as the later guide replay.
                    command = torch.from_numpy(raw[:, k].copy()).tanh().numpy()
                if args.autonomous_after is not None:
                    frozen = prog.count >= args.autonomous_after
                    if frozen.any():
                        # The continuation must be the same motor policy as independent evaluation.
                        frozen_action = torch.from_numpy(mean[frozen]).tanh().numpy()
                        exact = x[frozen, width + 8 : -19].abs().amax(1).numpy() == 0
                        if "actions" in policy.data:
                            frozen_action[exact] = policy.data["actions"][policy.last_idx[frozen][exact]]
                        command[frozen] = frozen_action
                        inherited[frozen, k] = posture[frozen]
                        t.policy_frame = inherited[:, k]
                        raw[frozen, k] = np.arctanh(np.clip(frozen_action, -0.9999999, 0.9999999))
                if delivered is not None:
                    delivered[:, k] = command
                _, travel = t.step(command)
                if policy is not None:
                    action = command
                delta = t.velocity - old
                rough = (
                    np.minimum(5.0, np.mean(abs(delta[:, 2:] - dv[:, 2:]), axis=1))
                    + 0.4 * np.minimum(5.0, np.mean(abs(delta[:, 2:]), axis=1))
                    + travel * 45
                )
                dv = delta
                prog.rough = 0.86 * prog.rough + 0.14 * rough
                val = prog.step(t)
                if args.autonomous_after is not None:
                    from coin_winch_cycle import sensors

                    preparing = (prog.count == args.autonomous_after - 1) & (prog.stage == 7)
                    if preparing.any():
                        # Return to a measured entrance that previously enabled the next two handoffs.
                        state = sensors(t, prog, policy.contact_faces)[preparing].copy()
                        face_sign = np.where(e.s[preparing, 0, 4] < 0, 1, -1)
                        state[:, 55:58] *= (face_sign * prog.parity[preparing])[:, None]
                        distance, _ = policy.starts.query(state)
                        val[preparing] -= np.minimum(distance, 18) * 3.5
                if args.seat_pinch:
                    depth = e.s[:, 0, 39]
                    pair = np.minimum(e.load[:, 0], e.load[:, 1])
                    other = e.s[:, 0, 27:34][:, 2:].max(axis=1)
                    quality = (
                        -1.9 * np.clip(depth - 1, 0, 35)
                        + 4 * np.minimum(pair / 0.04, 1)
                        - 4 * np.clip(other / 0.03, 0, 1)
                        + 5 * np.minimum(prog.hold, 7)
                    )
                    val += np.where(prog.stage == 7, quality, 0)
                if args.receiving_face:
                    val += pickup_quality(t, prog, wrist_down)
                if args.anticipate_pickup:
                    palm_center = e.s[:, 0, :3]
                    dist = np.linalg.norm(palm_center - [111.0, -16.0, -25.0], axis=1)
                    support = np.maximum(
                        np.minimum(e.positive[:, 2], e.negative[:, 3]),
                        np.minimum(e.negative[:, 2], e.positive[:, 3]),
                    )
                    val += np.where(prog.stage == 3, 6 * np.minimum(1, support / 0.12) - 0.50 * dist, 0.0)
                if args.thumb_carry:
                    lane = e.s[:, 0, 38]
                    dy = prog.signed
                    duty = np.mean((e.bits[:, 0, :, 0] & 16) != 0, axis=1)
                    gap = 1000 * np.linalg.norm(e.q[:, e.coin, :3] - e.q[:, t.ids["TH1_tip"], :3], axis=1)
                    value = 10 * duty + 0.48 * np.clip(dy, -10, 10) - 0.16 * np.minimum(gap, 80)
                    value -= 35 * np.maximum(0, lane - 0.63) * np.clip((8 - dy) / 8, 0, 1)
                    val += np.where((prog.stage == 4) | (prog.stage == 5), value, 0.0)
                if args.middle_support:
                    gap = 1000 * np.linalg.norm(e.q[:, e.coin, :3] - e.q[:, t.ids["MF1_tip"], :3], axis=1)
                    opposed = np.maximum(
                        np.minimum(e.positive[:, 1], e.negative[:, 4]),
                        np.minimum(e.negative[:, 1], e.positive[:, 4]),
                    )
                    val += np.where(
                        (prog.stage == 3) | (prog.stage == 4),
                        -0.28 * gap + 8 * np.minimum(1, opposed / 0.06),
                        0.0,
                    )
                if args.unload_little:
                    val += np.where(
                        prog.stage == 4,
                        -4 * np.log1p(e.load[:, 3] / 0.06)
                        + 4 * np.minimum(1, e.load[:, 4] / 0.08)
                        + 3 * np.minimum(1, e.load[:, 2] / 0.08),
                        0.0,
                    )
                if args.gravity_cradle:
                    under, _ = cradle_geometry(t)
                    thumb_duty = ((e.bits[:, 0, :, 0] & 16) != 0).mean(1)
                    val += np.where(
                        (prog.stage == 3) | (prog.stage == 4),
                        15 * under + 4 * thumb_duty - 2 * np.maximum(0.0, e.s[:, 0, 34] - 0.12) / 0.1,
                        0.0,
                    )
                if args.stable_catch:
                    stage = prog.stage
                    loadbits = e.bits[:, 0, :, 0]
                    thumb_duty = ((loadbits & 16) != 0).mean(1)
                    ring_duty = ((loadbits & 4) != 0).mean(1)
                    both = (((loadbits & 16) != 0) & ((loadbits & 4) != 0)).mean(1)
                    speed = np.linalg.norm(np.stack([d.qvel[-6:-3] for d in e.p.data]), axis=1)
                    maturity = 5 * thumb_duty + 4 * ring_duty + 6 * both - 4 * np.minimum(1, speed)
                    maturity -= 0.17 * np.maximum(0, -35 - e.s[:, 0, 2]) + 0.2 * np.maximum(
                        0, 96 - e.s[:, 0, 0]
                    )
                    val += np.where((stage == 3) | (stage == 4), maturity, 0.0)
                if args.pinch_bridge:
                    # Bring the middle finger to the coin before trying to lift the index pinch.
                    load = e.load
                    obj = e.q[:, e.coin, :3]
                    ff = np.linalg.norm(e.q[:, t.ids["FF1_tip"], :3] - obj, axis=1) * 1000
                    mf = np.linalg.norm(e.q[:, t.ids["MF1_tip"], :3] - obj, axis=1) * 1000
                    opposed = np.maximum(
                        np.minimum(e.negative[:, 0], e.positive[:, 1]),
                        np.minimum(e.positive[:, 0], e.negative[:, 1]),
                    )
                    both = np.minimum(1, opposed / 0.035)
                    thumb = np.minimum(1, load[:, 4] / 0.04)
                    val += np.where(
                        prog.stage == 6,
                        5 * thumb
                        - 0.25 * ff
                        - 0.16 * mf
                        + 0.2 * np.minimum(e.s[:, 0, 1], 23)
                        - 0.23 * abs(e.s[:, 0, 2] + 26),
                        0,
                    )
                    val += np.where(
                        prog.stage == 7,
                        9 * both
                        + 2 * thumb * (1 - both)
                        - 0.25 * mf
                        - 0.13 * ff
                        - 0.42 * abs(e.s[:, 0, 1] - 21)
                        - 0.23 * abs(e.s[:, 0, 0] - 130)
                        - 0.33 * abs(e.s[:, 0, 2] - (-24 + 30 * both)),
                        0,
                    )
                if restart is not None:
                    qgoal, cgoal, normal = restart
                    close = (prog.stage == 7) | ((prog.stage == 1) & ((t.frame - prog.last) < 42))
                    err = np.abs(e.s[:, 0, :3] - cgoal)
                    val += np.where(
                        close,
                        -err @ np.array([0.22, 0.28, 0.65])
                        - 3 * (1 - abs(e.s[:, 0, 3:6] @ normal))
                        - 4 * np.mean(abs(t.live_q - qgoal), axis=1)
                        - 1.2 * np.minimum(2.0, np.abs(e.load[:, 0] - 0.45)),
                        0.0,
                    )
                if args.carry_support:
                    # Favor a sustained loaded thumb through indexward displacement.
                    # A single sharp force peak can leave the coin in free flight.
                    duty = np.mean((e.bits[:, 0, :, 0] & 16) != 0, axis=1)
                    free = np.mean((e.bits[:, 0, :, 1] & 8) == 0, axis=1)
                    dy = np.minimum(12.0, prog.signed)
                    val += np.where(
                        prog.stage == 5,
                        5 * duty
                        + 2 * free
                        + 0.55 * dy
                        - 0.24 * abs(e.s[:, 0, 1] - 2)
                        - 0.10 * abs(e.s[:, 0, 2] + 22)
                        + 2 * np.minimum(1, (e.load[:, 2] + e.load[:, 5]) / 0.04),
                        0,
                    )
                if args.carry_margin:
                    # Reward motion only on substeps where the thumb actually supports the coin.
                    # The independent event audit still uses its full dwell and displacement limits.
                    s = e.s[:, 0]
                    lane, depth, hand_width = s[:, 38:41].T
                    thumb = (e.bits[:, 0, :, 0] & 16) != 0
                    clear = ((e.bits[:, 0, :, 1] & 8) == 0).mean(axis=1)
                    loaded_step = (e.dx[:, 0] * thumb).sum(axis=1)
                    moving = (prog.stage == 4) | (prog.stage == 5)
                    ratios = np.stack(
                        [
                            2 * thumb.mean(axis=1),
                            clear,
                            lane / 0.22,
                            (1 - lane) / 0.22,
                            depth / 2,
                            (s[:, 1] - prog.origin[:, 1]) / (0.25 * hand_width),
                            prog.signed / (0.10 * hand_width),
                        ]
                    )
                    margin = np.min(np.clip(ratios, -2, 1.5), axis=0)
                    progress = np.clip(prog.signed / (0.10 * hand_width), -1, 1)
                    val += np.where(
                        moving,
                        21 * margin
                        + 14 * progress
                        + 9 * np.clip(loaded_step, -1, 1)
                        - 45 * np.maximum(0, lane - 0.7) * (1 - progress),
                        0,
                    )
                    if args.supported_receive:
                        index_loaded = (e.bits[:, 0, :, 0] & 1) != 0
                        received = (thumb & index_loaded).sum(axis=1)
                        supported = np.clip(prog.signed / (0.4 * hand_width), -1, 1)
                        carry_distance = np.clip((s[:, 1] - prog.origin[:, 1]) / (0.5 * hand_width), -1, 1)
                        received_margin = np.minimum.reduce(
                            [clear, lane / 0.55, supported, carry_distance, received / 4.0]
                        )
                        val += np.where(
                            prog.stage == 6,
                            20 * received_margin
                            + 23 * supported
                            + 12 * np.clip(loaded_step, -1, 1)
                            + 6 * thumb.mean(axis=1),
                            0,
                        )
                if args.roll_style:
                    # The returned pinch is often deep between two flexed fingers. Favor unloading
                    # the giver and a supported turn before the receiver starts to squeeze.
                    a = e.s[:, 0, 3:6]
                    l = e.load
                    out = (prog.count >= 8) & (prog.stage == 1)
                    theta = np.arctan2(-a[:, 2] * prog.parity, -a[:, 1] * prog.parity)
                    val += np.where(
                        out,
                        2.5 * np.clip(theta, -0.6, 2.8)
                        - 1.5 * np.minimum(2, l[:, 0])
                        - 0.18 * abs(e.s[:, 0, 0] - (142 + 8 * np.clip(theta / np.pi, 0, 1)))
                        - 0.10 * np.maximum(0, 7 - e.s[:, 0, 2]) ** 2,
                        0,
                    )
                if args.roll_style:
                    # After a late dorsal handoff the coin can slide beyond the fingertip.
                    # Keep the next pivot on the dorsal working surface while it turns.
                    two = (prog.stage == 2) & (prog.count >= 9)
                    desired = 147.0 + 2 * np.clip((prog.origin[:, 1] - e.s[:, 0, 1]) / 20, 0, 1)
                    val += np.where(
                        two,
                        -0.43 * abs(e.s[:, 0, 0] - desired)
                        - 0.28 * abs(e.s[:, 0, 2] - 15)
                        + 2.2 * np.minimum(1.0, e.load[:, 2] / 0.045)
                        - 1.3
                        * np.minimum(2.0, e.load[:, 1])
                        * np.clip((prog.origin[:, 1] - e.s[:, 0, 1]) / 16, 0, 1),
                        0,
                    )
                if args.lift_style:
                    ae = e.s[:, 0, 4]
                    op = np.minimum(
                        np.where(ae < 0, e.negative[:, 0], e.positive[:, 0]),
                        np.where(ae < 0, e.positive[:, 1], e.negative[:, 1]),
                    )
                    val += np.where(
                        prog.stage == 7,
                        6 * np.minimum(1, op / 0.03)
                        - 0.45 * np.maximum(0, e.s[:, 0, 39] - 1)
                        - 0.10 * abs(20 - e.s[:, 0, 1]),
                        0,
                    )
                if args.regrip:
                    pinch = np.minimum(e.load[:, 0], e.load[:, 1])
                    final_stage = prog.stage == 7
                    td = np.linalg.norm(e.q[:, t.ids["MF1_tip"], :3] - e.q[:, e.coin, :3], axis=1) * 1000
                    val += np.where(
                        final_stage,
                        3 * np.minimum(1, pinch / 0.035)
                        - 0.17 * td
                        - 0.18 * abs(e.s[:, 0, 1] - 20)
                        - 0.09 * np.maximum(0, -25 - e.s[:, 0, 2]),
                        0,
                    )
                if args.grasp_ik:
                    stage = prog.stage
                    area = (stage >= 3) & (stage <= 6)
                    val += np.where(
                        area,
                        -0.35 * np.maximum(0, -32 - e.s[:, 0, 2])
                        + 2 * np.minimum(1.0, (e.load[:, 2] + e.load[:, 5]) / 0.04)
                        + 1.8 * np.minimum(1.0, e.load[:, 4] / 0.04),
                        0,
                    )
                    val += np.where(
                        (stage == 5) | (stage == 6),
                        0.35 * np.minimum(35, prog.signed) + 0.20 * np.minimum(15, e.s[:, 0, 1]),
                        0,
                    )
                if args.release_style:
                    release = prog.stage == 4
                    loadbits = e.bits[:, 0, :, 0]
                    touch = e.bits[:, 0, :, 1]
                    thumb_fraction = np.mean((loadbits & 16) != 0, axis=1)
                    little_fraction = np.mean((touch & 8) != 0, axis=1)
                    val += np.where(
                        release,
                        5 * thumb_fraction
                        - 5 * little_fraction
                        - 2 * np.minimum(2.0, e.load[:, 3])
                        + 0.15 * e.s[:, 0, 1],
                        0,
                    )
                if demo is not None:
                    f = np.minimum(
                        starts + ((local + j + 1) * args.tempo).astype(int),
                        np.asarray(event_frames)[event_index] - 1,
                    )
                    pose_err = np.mean(np.minimum(abs(t.live_q - demo[f]), 1.5), axis=1)
                    refc = guide["reward_centers"][f + 1] * 1000
                    refa = guide["reward_axes"][f + 1]
                    val -= (
                        0.38 * np.linalg.norm(e.s[:, 0, :3] - refc, axis=1)
                        + 8 * pose_err
                        + 6
                        * (
                            1
                            - (
                                abs((e.s[:, 0, 3:6] * refa).sum(1))
                                if args.reference_lap
                                else (e.s[:, 0, 3:6] * refa).sum(1)
                            )
                        )
                    )
                acc += val
            score = prog.count * 60 + acc / block - args.roughness * prog.rough
            if args.receiving_face:
                # Brief touching on the unsupported face should not eliminate all approaching alternatives.
                score -= np.where(prog.stage == 4, 47.0, 0.0)
            ids = np.flatnonzero(prog.valid)
            if not len(ids):
                break
            ranked = ids[np.argsort(-score[ids])]
            lead = ranked[0]
            count = int(prog.count[lead])
            record = score[lead] > best_score.get(count, -np.inf) + 0.3
            if record:
                best_score[count] = score[lead]
            if count > best_count or t.frame % 15 == 0 or record:
                name = (
                    f"event_{count:02d}"
                    if count > best_count
                    else (f"best_{count:02d}" if record else "frontier")
                )
                actual = torch.from_numpy(raw[lead, : t.frame].copy()).tanh().numpy()
                if delivered is not None:
                    start = len(prefix) if args.prefix else 0
                    actual[start:] = delivered[lead, start : t.frame]
                extra = {}
                if recorded_posture is not None:
                    count_prefix = len(recorded_posture)
                    actual[:count_prefix] = recorded_action
                    posture = np.minimum(np.arange(t.frame), len(t.ref) - 1)
                    posture[:count_prefix] = recorded_posture
                    extra["posture"] = posture
                if policy is not None:
                    extra["posture"] = inherited[lead, : t.frame]
                destination = args.output / f"{name}.npz"
                temporary = destination.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temporary,
                    logits=raw[lead, : t.frame],
                    actions=actual,
                    **extra,
                    action_mm=t.action_mm,
                    gravity=9.81,
                    wrist_purchase=2,
                    stroke_alpha=args.alpha,
                    reset_seed=args.reset_seed or 0,
                    start_jitter_mm=args.start_jitter_mm or 0.0,
                    sample_offset=args.sample_offset or 0,
                )
                temporary.replace(destination)
                print(
                    t.frame,
                    count,
                    "hold",
                    prog.hold[lead],
                    "score",
                    round(score[lead], 1),
                    "center",
                    e.s[lead, 0, :3].round(1),
                    "axis",
                    e.s[lead, 0, 3:6].round(2),
                    flush=True,
                )
                best_count = max(best_count, count)
            if count >= args.target_events:
                break
            chosen = []
            seen = set()
            for i in ranked:
                s = e.s[i, 0]
                key = (prog.count[i], int(s[0] / 3), int(s[1] / 2), int(s[2] / 2), int(s[5] * 8))
                if key not in seen or len(chosen) < 2:
                    chosen.append(i)
                    seen.add(key)
                if len(chosen) == n // fan:
                    break
            while len(chosen) < n // fan:
                chosen.append(int(rng.choice(chosen)))
            parent = clone_worlds(t, chosen, fan)
            prog.select(parent)
            raw = raw[parent]
            if delivered is not None:
                delivered = delivered[parent]
            if policy is not None:
                inherited = inherited[parent]
                if getattr(t, "prototype_memory", None) is not None:
                    tick, picks = t.prototype_memory
                    t.prototype_memory = tick, picks[parent]
            prev = action[parent].copy()
            dv = dv[parent].copy()
    print("finished", t.frame, "best events", best_count, flush=True)


if __name__ == "__main__":
    main()
