"""Bowden winch displacements in metres are the only inputs to these 23 hand axes."""

from pathlib import Path
import json

import newton
import numpy as np
import warp as wp

from common import FINGERS, PASSIVE
from transmission import Parameters, delivered, differential_pull, span


@wp.kernel
def pull_cables(
    q: wp.array[float],
    qd: wp.array[float],
    coords: wp.array3d[int],
    dofs: wp.array3d[int],
    params: wp.array[float],
    spans: wp.array2d[float],
    radii: wp.array[float],
    strokes: wp.array2d[float],
    history: wp.array3d[float],
    tension: wp.array2d[float],
    passive: wp.array2d[float],
    moment: wp.array3d[float],
    joint_f: wp.array[float],
):
    env, pair = wp.tid()
    a, b = coords[env, pair, 0], coords[env, pair, 1]
    i, j = dofs[env, pair, 0], dofs[env, pair, 1]
    r = radii[pair]
    qa, qb = q[a], float(0.0)
    if b >= 0:
        qb = q[b]
    tau = wp.vec2(0.0, 0.0)
    for side in range(2):
        cable = 2 * pair + side
        sign = 1.0 - 2.0 * float(side)
        arm = wp.vec2(sign * r, 0.0)
        dl = -sign * r * qa
        if b >= 0:
            if side == 0:
                fa = span(qa, spans[pair, 0], spans[pair, 1], r)
                fb = span(qb, spans[pair, 1], spans[pair, 2], r)
                dl = fa[0] + fb[0]
                arm = wp.vec2(fa[1], fb[1])
            else:
                dl = r * (qa + qb)
                arm = wp.vec2(-r, -r)
        state = delivered(
            strokes[env, cable],
            dl,
            wp.abs(qa) + wp.abs(qb),
            params,
            history[env, cable, 0],
            history[env, cable, 1],
            history[env, cable, 2],
        )
        for k in range(3):
            history[env, cable, k] = state[k]
        tension[env, cable] = state[3]
        moment[env, cable, 0] = arm[0]
        moment[env, cable, 1] = arm[1]
        tau += arm * state[3]
        if b >= 0:
            force = differential_pull(sign * r * (qa - qb), sign * r * (qd[i] - qd[j]), 800.0)
            passive[env, cable] = force
            tau += wp.vec2(-sign * r, sign * r) * force
    joint_f[i] = tau[0]
    if j >= 0:
        joint_f[j] = tau[1]


def effective_radii(pairs, wrist_purchase=1):
    """Ideal wrist pulley purchase multiplies both torque per N and stroke per radian."""
    if wrist_purchase not in (1, 2):
        raise ValueError("Wrist purchase must be 1 or 2")
    return np.array([0.022 * wrist_purchase if a.startswith("WR") else 0.006 for a, _ in pairs], np.float32)


class WinchDrive:
    def __init__(self, model, joints, geometry, worlds, wrist_purchase=1):
        self.model = model
        self.worlds = worlds
        singles = [name for name in joints if name not in PASSIVE]
        self.pairs = [(d + "2", d + "1") for d in FINGERS] + [(name, None) for name in singles]
        if len(self.pairs) != 19 or {j for pair in self.pairs for j in pair if j} != set(joints):
            raise ValueError("Expected complete coverage of the 23 hand axes")
        self.labels = [f"{a}_{b or 'single'}_{s}" for a, b in self.pairs for s in ("flex", "extend")]
        self.radii = effective_radii(self.pairs, wrist_purchase)
        self.geometry = np.array(geometry, np.float32)
        self.q = wp.clone(model.joint_q)
        self.qd = wp.clone(model.joint_qd)
        self.coord_map = self._map(model.joint_q_start.numpy(), joints)
        self.dof_map = self._map(model.joint_qd_start.numpy(), joints)
        self.coords = wp.array(self.coord_map, dtype=int)
        self.dofs = wp.array(self.dof_map, dtype=int)
        active = self.dof_map[self.dof_map >= 0]
        if (
            len(np.unique(active)) != 23 * worlds
            or np.any(model.joint_target_ke.numpy()[active])
            or np.any(model.joint_target_kd.numpy()[active])
        ):
            raise ValueError("A hand axis is shared or its position servo is enabled")
        self.params = Parameters(
            **json.loads((Path(__file__).with_name("bowden_params.json")).read_text())["actual"]
        )
        self.config = wp.array(self.params.array())
        self.geom = wp.array(self.geometry)
        self.rad = wp.array(self.radii)
        self.strokes = wp.zeros((worlds, 38))
        self.history = wp.zeros((worlds, 38, 3))
        self.tension = wp.zeros((worlds, 38))
        self.passive = wp.zeros((worlds, 8))
        self.moment = wp.zeros((worlds, 38, 2))

    def _map(self, starts, joints):
        nj = self.model.joint_count // self.worlds
        return np.array(
            [
                [[starts[w * nj + joints[name]] if name else -1 for name in pair] for pair in self.pairs]
                for w in range(self.worlds)
            ],
            np.int32,
        )

    def reset(self, selected):
        for arr in (self.history, self.strokes, self.tension, self.passive, self.moment):
            if np.all(selected):
                arr.zero_()
            else:
                val = arr.numpy()
                val[selected] = 0.0
                arr.assign(val)

    def set_strokes(self, x):
        x = np.asarray(x, np.float32)
        if (
            x.shape != (self.worlds, 38)
            or not np.isfinite(x).all()
            or np.max(abs(x)) > self.params.max_travel + 1e-7
        ):
            raise ValueError("Expected 38 finite bounded winch displacements in metres per world")
        self.strokes.assign(x)

    def apply(self, state, control, command, dt):
        newton.eval_ik(self.model, state, self.q, self.qd)
        control.joint_f.zero_()
        wp.launch(
            pull_cables,
            dim=(self.worlds, 19),
            inputs=[
                self.q,
                self.qd,
                self.coords,
                self.dofs,
                self.config,
                self.geom,
                self.rad,
                self.strokes,
                self.history,
                self.tension,
                self.passive,
                self.moment,
                control.joint_f,
            ],
        )
