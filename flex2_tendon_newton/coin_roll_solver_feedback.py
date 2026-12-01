"""Predict hand commands on a copy of the live Newton SolverMuJoCo CPU model."""

import copy
import re

import mujoco as mj
import mujoco.rollout as mr
import numpy as np


def coin_normal(q):
    w, x, y, z = q.T
    return np.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), axis=1)


class SolverFeedback:
    """Plan from observed coin motion. All predicted states belong to scratch MuJoCo data."""

    def __init__(self, model, original, archive, direct_indices, substeps, seed=1402, population=48):
        self.m = m = copy.copy(model)
        self.step = substeps
        m.opt.timestep = 1 / (30 * substeps)
        self.pop = population
        self.rng = np.random.default_rng(seed)
        self.work = [mj.MjData(m) for _ in range(4)]
        self.contact_data = mj.MjData(m)
        self.state = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS))
        self.to_live = np.array(direct_indices)
        self.from_live = np.argsort(self.to_live)
        src_names = [original.actuator(i).name for i in range(original.nu)]
        self.active = np.array([i for i, j in enumerate(self.to_live) if not src_names[j].startswith("TH")])
        self.offset = np.zeros(len(self.active))
        self.base = archive["ctrl"][:, self.to_live]
        reference, _ = mr.rollout(
            original, mj.MjData(original), archive["initial"][None], archive["ctrl"][None]
        )
        self.live_q = int(m.jnt_qposadr[np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE).item()])
        src_q = original.joint("coin").qposadr.item()
        self.coin = int(m.jnt_bodyid[np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE).item()])
        self.geom = int(np.flatnonzero(m.geom_bodyid == self.coin).item())
        self.group = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            matches = re.findall(r"(FF|MF|RF|LF|TH)[1-5]_Link", name)
            self.group.append(("FF", "MF", "RF", "LF", "TH").index(matches[-1]) if matches else 5)
        self.ref_pos = reference[0, :, 1 + src_q : 4 + src_q]
        self.ref_normal = coin_normal(reference[0, :, 4 + src_q : 8 + src_q])
        self.ref_vel = reference[0, :, -6:]

    def contacts(self, state, cmd, pair):
        m, d = self.m, self.contact_data
        mj.mj_setState(m, d, state, mj.mjtState.mjSTATE_FULLPHYSICS)
        d.ctrl[:] = cmd
        mj.mj_forward(m, d)
        axis = d.xmat[self.coin].reshape(3, 3)[:, 2]
        neg, pos = np.zeros(6), np.zeros(6)
        w = np.empty(6)
        depth = 0.0
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if self.geom not in (a, b):
                continue
            sign = 1 if a == self.geom else -1
            idx = self.group[b if sign == 1 else a]
            frame = c.frame.reshape(3, 3)
            mj.mj_contactForce(m, d, j, w)
            projection = ((w[:3] @ frame) @ axis) * (-sign)
            height = (c.pos - sign * frame[0] * c.dist * 0.5 - d.xpos[self.coin]) @ axis
            if height < -0.0006:
                neg[idx] += max(0.0, projection)
            elif height > 0.0006:
                pos[idx] += max(0.0, -projection)
            depth = max(depth, -1000 * c.dist)
        return min(neg[pair[0]], pos[pair[1]]), max(neg[pair[0]], pos[pair[1]]), depth

    def substep_cost(self, commands, frame):
        """Check the complete applied window for brief contact violation."""
        m, d = self.m, self.contact_data
        mj.mj_setState(m, d, self.state, mj.mjtState.mjSTATE_FULLPHYSICS)
        depth = 0.0
        excluded = np.zeros(self.step)
        force = np.empty(6)
        for k, cmd in enumerate(commands):
            d.ctrl[:] = cmd
            mj.mj_step(m, d)
            contacts = d.contact
            for j in np.flatnonzero((contacts.geom1 == self.geom) | (contacts.geom2 == self.geom)):
                c = contacts[j]
                a, b = c.geom
                group = self.group[b if a == self.geom else a]
                depth = max(depth, -1000 * c.dist)
                if group >= 4 or (group == 3 and frame < 42) or (group == 0 and frame > 46):
                    mj.mj_contactForce(m, d, j, force)
                    excluded[k] += np.linalg.norm(force[:3])
        peak = max(float(a.mean()) for a in np.array_split(excluded, 4))
        return 3300 * max(depth - 0.232, 0.0) + 2200 * max(peak - 0.003, 0.0)

    def plan(self, d, frame):
        m, step = self.m, self.step
        mj.mj_getState(m, d, self.state, mj.mjtState.mjSTATE_FULLPHYSICS)
        t = frame * step
        horizon = min(6 if frame >= 62 else 5, (len(self.base) - t) // step)
        steps = horizon * step
        ref = self.base[t : t + steps]
        points = np.array([step // 2 - 1, step - 1, min(2 * step, steps) - 1, steps - 1])
        weights = np.array([0.1, 0.35, 0.25, 0.3])
        blend = np.clip((np.arange(steps) + 1) / (step * 0.65), 0, 1)
        mean = self.offset.copy()
        rad = np.full(len(mean), 0.10 if frame >= 60 else 0.062)
        best = None
        for _ in range(3):
            offsets = mean + rad * self.rng.standard_normal((self.pop, len(mean)))
            offsets[0], offsets[1] = 0, self.offset
            cmds = np.broadcast_to(ref, (self.pop, *ref.shape)).copy()
            cmds[:, :, self.active] += (
                self.offset * (1 - blend)[None, :, None] + offsets[:, None, :] * blend[None, :, None]
            )
            cmds = (
                np.clip(cmds, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
                .astype(np.float32)
                .astype(np.float64)
            )
            states, _ = mr.rollout(
                m, self.work, np.tile(self.state, (self.pop, 1)), cmds, persistent_pool=True
            )
            q = 1 + self.live_q
            pos = np.linalg.norm(states[:, points, q : q + 3] - self.ref_pos[t + points], axis=-1)
            norm = coin_normal(states[:, points, q + 3 : q + 7].reshape(-1, 4)).reshape(self.pop, -1, 3)
            err = np.linalg.norm(norm - self.ref_normal[t + points], axis=-1)
            v = np.linalg.norm(states[:, points, -6:-3] - self.ref_vel[t + points, :3], axis=-1)
            cost = (weights * (pos * 1000 + 12 * err + 4 * v)).sum(1) + 0.15 * np.abs(offsets).mean(1) / 0.05
            for j in (1, 3):
                phase = frame + 1 + points[j] // step
                pair = (0, 1) if phase <= 11 else (2, 1) if 39 <= phase <= 59 else (2, 3)
                need = phase <= 11 or 39 <= phase <= 59 or phase >= 69
                for n in range(self.pop):
                    weak, strong, depth = self.contacts(states[n, points[j]], cmds[n, points[j]], pair)
                    cost[n] += (190 if j == 1 else 50) * max(depth - 0.21, 0.0)
                    if need:
                        gain = 3 if phase < 69 else 11
                        cost[n] += gain * np.exp(-weak / 0.025)
                        if phase >= 69:
                            cost[n] += 1.8 * max(0, strong - 0.30)
            shortlist = np.argsort(cost)[: max(12, self.pop // 4)]
            checked = np.full(self.pop, np.inf)
            for n in shortlist:
                checked[n] = cost[n] + self.substep_cost(cmds[n, :step], frame)
            cost = checked
            order = np.argsort(cost)
            k = order[0]
            if best is None or cost[k] < best[0]:
                best = (cost[k], cmds[k, :step].copy(), offsets[k].copy())
            elite = offsets[order[: max(4, self.pop // 6)]]
            mean = elite.mean(0)
            rad = np.maximum(0.003, 0.85 * elite.std(0))
        _, control, self.offset = best
        return control[:, self.from_live]
