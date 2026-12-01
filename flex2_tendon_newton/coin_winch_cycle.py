"""Train and evaluate a cyclic contact-conditioned Flex2 winch policy with PPO feedback."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from coin_first_handoff_ppo import load_torch
from coin_rl import make_policy
from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_cpu import CPUTask
from coin_winch_motion import drive_frame, motion_metrics, summarize, write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import optimize, write
from coin_winch_task import REFERENCE_PACK, ROOT, measurements

FORMAT = "flex2.cyclic.contact.ppo.2"
BASE_SENSORS = 103
FACE_SENSORS = BASE_SENSORS + 15
GEOMETRY_MODES = {BASE_SENSORS: False, FACE_SENSORS: True, FACE_SENSORS + 10: "surface"}
BOWDEN_SENSORS = 76  # backlash and Dahl friction memory for each of 38 driven tendons


def surface_observations(t, include_palm=False):
    """Signed gap and normal approach speed to each digit and optionally the palm shell."""
    e = t.env
    if not hasattr(e, "digit_surfaces"):
        coin = int(e.p.ids[2])
        eligible = (
            (e.m.geom_contype & e.m.geom_conaffinity[coin]) | (e.m.geom_conaffinity & e.m.geom_contype[coin])
        ) != 0
        e.digit_surfaces = [np.flatnonzero(eligible & (e.p.groups == group)) for group in range(6)]
    # The near-field channels saturate for fingers that are clear of the coin.
    groups = 6 if include_palm else 5
    values = np.zeros((e.n, groups, 2), dtype=np.float32)
    values[:, :, 0] = 1
    coin_geom = int(e.p.ids[2])
    jac_finger = np.empty((3, e.m.nv))
    jac_coin = np.empty_like(jac_finger)
    point = np.empty(6)
    for world, d in enumerate(e.p.data):
        if t.frame == 0:
            mj.mj_comPos(e.m, d)
        for digit, geoms in enumerate(e.digit_surfaces[:groups]):
            nearest = 0.024
            pair = None
            for geom in geoms:
                gap = mj.mj_geomDistance(e.m, d, geom, coin_geom, max(0.001, nearest), point)
                if gap < nearest:
                    nearest, pair, body = gap, point.copy(), int(e.m.geom_bodyid[geom])
            if pair is None:
                continue
            # Use a narrow length scale for the early warning preceding the 0.25 mm overlap limit.
            values[world, digit, 0] = np.tanh(nearest / (0.006 if digit == 5 else 0.0015))
            direction = pair[3:] - pair[:3]
            length = np.linalg.norm(direction)
            if length < 1e-9:
                continue
            normal = direction / length * (1 if nearest >= 0 else -1)
            mj.mj_jac(e.m, d, jac_finger, None, pair[:3], body)
            mj.mj_jac(e.m, d, jac_coin, None, pair[3:], e.coin)
            closing = normal @ ((jac_finger - jac_coin) @ d.qvel)
            values[world, digit, 1] = np.tanh(closing / 0.12)
    return values.reshape(e.n, 2 * groups)


def sensor_mode(width):
    if width in GEOMETRY_MODES:
        return GEOMETRY_MODES[width]
    return (GEOMETRY_MODES[width - BOWDEN_SENSORS], "bowden")


def sensor_columns(width):
    """Stable feature IDs when adding near-field geometry or cable memory to a checkpoint."""
    if width in GEOMETRY_MODES:
        return np.arange(width)
    return np.r_[np.arange(width - BOWDEN_SENSORS), max(GEOMETRY_MODES) + np.arange(BOWDEN_SENSORS)]


def task_for(worlds):
    task = CPUTask(
        SimpleNamespace(
            worlds=worlds, substeps=32, trace_substeps=True, reference=REFERENCE_PACK, wrist_purchase=2
        )
    )
    task.env.set_gravity_m_s2(9.81)
    task.env.p.workers = min(4, worlds)
    task.action_mm = 28.08
    task.repeat_end = len(task.ref)
    return task


def sensors(t, progress, contact_faces=False, *, pivot_unloaded=None):
    if isinstance(contact_faces, tuple):
        geometry = sensors(t, progress, contact_faces[0], pivot_unloaded=pivot_unloaded)
        params = t.env.drive.params
        history = np.stack([w.history.numpy()[0] for w in t.env.worlds])
        # y - x is the signed position in the play gap; z carries the Dahl hysteresis branch.
        play = (history[:, :, 1] - history[:, :, 0]) / max(params.backlash, 1e-9)
        friction = history[:, :, 2] / params.dahl_length
        return np.column_stack((geometry, play.clip(-1, 1), friction.clip(-1, 1)))
    c, a = measurements(t.env)
    # A circular coin can present either face at the beginning of a new dorsal roll.
    coin_velocity = (t.env.coin_velocity if hasattr(t.env, 'coin_velocity')
                     else np.stack([d.qvel[-6:] for d in t.env.p.data]))
    base = np.column_stack(
        (
            t.live_q * 0.75,
            t.velocity * 0.035,
            coin_velocity[:, :3] * 0.7,
            coin_velocity[:, 3:] * 0.018,
            (c - [0.14, 0, 0]) * 32.0,
            a * progress.parity[:, None] * 1.5,
            np.log1p(t.env.load) * 0.7,
            t.prev * 18.0,
        )
    ).astype(np.float32)
    if not contact_faces:
        return base
    e = t.env
    signed = (e.positive[:, :5] - e.negative[:, :5]) / (0.04 + e.positive[:, :5] + e.negative[:, :5])
    # A world-frame downward unit vector expressed in the rotating hand frame.
    down = (e.gravity_direction_palm if hasattr(e, 'gravity_direction_palm')
            else -np.stack([d.xmat[e.palm].reshape(3, 3)[2] for d in e.p.data]))
    gap = np.minimum(progress.gap / (2 * getattr(e,'substeps',32)), 1)
    if pivot_unloaded is not None:
        # On dorsal transfers the return-phase contact gap is dormant. Show the
        # fraction of last interval spent without the expected supporting digit.
        stage = progress.stage
        gap = np.select([stage == 1, stage == 2], [pivot_unloaded[:,0], pivot_unloaded[:,1]], default=gap)
    extended = np.column_stack(
        (
            base,
            signed * progress.parity[:, None],
            down,
            progress.cross * 0.7,
            np.minimum(progress.hold, 7) / 7,
            gap,
            np.clip(progress.signed / 40, -1, 1),
            np.clip((c * 1000 - progress.origin) / 30, -2, 2),
        )
    ).astype(np.float32)
    if contact_faces in ("surface", "surface_palm"):
        return np.column_stack((extended, surface_observations(t, include_palm=contact_faces == "surface_palm")))
    return extended


def regulate_opposed_pinch(t, p, error, logits, strength):
    """Ease the two loaded fingers along their measured contact normals before a dorsal pivot."""
    e = t.env
    phase = p.stage
    gap = np.amax(abs(error), axis=1)
    use = ((phase == 1) | (phase == 2)) & ~p.cross & (gap > 0.00008)
    for w in np.flatnonzero(use):
        pair = (phase[w] - 1, phase[w])
        force = min(e.load[w, pair[0]], e.load[w, pair[1]])
        if force < 0.28:
            continue
        data = e.p.data[w]
        for digit in pair:
            gradient = np.zeros(23)
            for con in data.contact:
                a, b = con.geom
                if a == e.p.ids[2] and e.p.groups[b] == digit:
                    geom, normal = b, con.frame[:3]
                elif b == e.p.ids[2] and e.p.groups[a] == digit:
                    geom, normal = a, -con.frame[:3]
                else:
                    continue
                jac = np.zeros((3, e.m.nv))
                mj.mj_jac(e.m, data, jac, None, con.pos, e.m.geom_bodyid[geom])
                gradient += normal @ jac[:, :23]
            name = ("FF", "MF", "RF")[digit]
            motors = [k for k, (n, _) in enumerate(e.pairs) if n.startswith(name)]
            axis = np.array([gradient[a] + (gradient[b] if b >= 0 else 0.0) for a, b in t.pairs[motors]])
            peak = np.max(abs(axis))
            if peak > 1e-8:
                unload = np.clip((force - 0.28) / 0.85, 0, 1.8) * np.clip(gap[w] / 0.018, 0, 1)
                logits[w, motors] += strength * unload * axis / peak


class MotorLibrary:
    def __init__(self, data):
        self.data = data
        self.contact_faces = sensor_mode(data["sensors"].shape[1])
        self.lookup_width = data["sensors"].shape[1]
        self.groups = [np.flatnonzero(data["stage"] == stage) for stage in range(8)]
        if any(len(group) == 0 for group in self.groups):
            raise ValueError("A cyclic motor library needs an observed action in all eight contact stages")
        self.trees = [cKDTree(data["sensors"][g]) for g in self.groups]
        # Each example was followed by a successful outward transfer. Exclude the final untested return.
        start = np.flatnonzero(data.get("entry", (data["stage"] == 1) & (np.r_[-1, data["stage"][:-1]] != 1)))
        self.starts = cKDTree(data["sensors"][start])
        self.phase_weight = 0.0
        self.neighbors = 1
        self.authority = 1.0
        self.continuity = 0.0
        self.digit_routing = False
        self.pinch_gain = 0.0
        self.spool_residual = False

    def command_logits(self, base, correction):
        """Optionally apply the sampled residual over the remaining physical spool travel."""
        if not self.spool_residual:
            return base + correction
        nominal = base.tanh()
        step = correction.tanh()
        action = nominal + step * (1 - step.sign() * nominal)
        # Keep zero residuals exact, including on nearly saturated prototype commands.
        return action.clamp(-0.99999994, 0.99999994).atanh().where(correction != 0, base)

    def inverse_command(self, base, target, gain):
        if not self.spool_residual:
            return (np.arctanh(np.clip(target, -0.995, 0.995)) - base) / gain
        nominal = np.tanh(base)
        delta = target - nominal
        available = 1 - np.sign(delta) * nominal
        return np.arctanh(np.clip(delta / np.maximum(available, 1e-7), -0.999999, 0.999999)) / gain

    def correction_mask(self, t, stage):
        """Residual axes for supporting, releasing and receiving digits in each measured phase."""
        if not self.digit_routing:
            return np.ones((len(stage), 19), dtype=bool)
        if not hasattr(self, "digit_masks"):
            moving = (
                "FF MF",
                "FF MF RF",
                "MF RF LF",
                "RF LF TH",
                "RF LF TH MF",
                "TH MF RF FF",
                "TH FF MF",
                "TH FF MF",
            )
            self.digit_masks = np.array(
                [
                    [name[:2] == "WR" or name[:2] in digits.split() for name, _ in t.env.pairs]
                    for digits in moving
                ]
            )
        return self.digit_masks[stage]

    def phase_distance(self, weight, lookup_width=None):
        if weight < 0:
            raise ValueError("Contact-stage age weight must be nonnegative")
        self.phase_weight = weight
        self.lookup_width = self.data["sensors"].shape[1] if lookup_width is None else lookup_width
        if not 1 <= self.lookup_width <= self.data["sensors"].shape[1]:
            raise ValueError("Motor retrieval width exceeds the observation")
        keys = self.data["sensors"][:, : self.lookup_width]
        if weight:
            clock = self.data.get("age")
            if clock is None:
                stage = self.data["stage"]
                ticks = np.arange(len(stage))
                clock = ticks - np.maximum.accumulate(
                    np.where(np.r_[True, stage[1:] != stage[:-1]], ticks, 0)
                )
            keys = np.column_stack((keys, np.minimum(clock, 90) * weight))
        self.trees = [cKDTree(keys[g]) for g in self.groups]

    def observe(self, t, p, *, retrieval_stage=None):
        s = sensors(t, p, self.contact_faces)
        motor_keys = s[:, : self.lookup_width]
        keys = (
            np.column_stack((motor_keys, np.minimum(t.frame - p.last, 90) * self.phase_weight))
            if self.phase_weight
            else motor_keys
        )
        stage = p.stage if retrieval_stage is None else retrieval_stage
        idx = np.empty(len(stage), np.int32)
        logits = np.empty((len(stage), 19), np.float32)
        for i in np.unique(stage):
            sel = stage == i
            k = min(len(self.groups[i]), self.neighbors)
            dist, near = self.trees[i].query(keys[sel], k=k)
            if k == 1:
                idx[sel] = self.groups[i][near]
                logits[sel] = self.data["logits"][idx[sel]]
            else:
                found = self.groups[i][near]
                idx[sel] = found[:, 0]
                weights = (np.maximum(dist[:, :1], 1e-8) / np.maximum(dist, 1e-8)) ** 4
                weights /= weights.sum(axis=1, keepdims=True)
                mixed = np.einsum("nk,nkj->nj", weights, self.data["logits"][found])
                logits[sel] = np.where(dist[:, :1] < 1e-7, self.data["logits"][found[:, 0]], mixed)
        if self.continuity and getattr(t, "prototype_memory", None) is not None:
            old_tick, old_index = t.prototype_memory
            if t.frame in (old_tick, old_tick + 1):
                offsets = np.array([1, 0, 2, 3]) if t.frame > old_tick else np.array([0])
                candidates = np.minimum(old_index[:, None] + offsets, len(self.data["stage"]) - 1)
                distances = np.linalg.norm(
                    motor_keys[:, None] - self.data["sensors"][candidates, : self.lookup_width], axis=2
                )
                global_distance = np.linalg.norm(
                    motor_keys - self.data["sensors"][idx, : self.lookup_width], axis=1
                )
                distances[self.data["stage"][candidates] != stage[:, None]] = np.inf
                near = np.argmin(distances, axis=1)
                best = candidates[np.arange(len(stage)), near]
                stay = (global_distance > 1e-6) & (
                    distances[np.arange(len(stage)), near] <= global_distance + self.continuity
                )
                idx[stay] = best[stay]
                logits[stay] = self.data["logits"][best[stay]]
        if self.continuity:
            t.prototype_memory = t.frame, idx.copy()
        err = s - self.data["sensors"][idx]
        if self.pinch_gain:
            regulate_opposed_pinch(t, p, err, logits, self.pinch_gain)
        if hasattr(self, "local"):
            from coin_winch_linear_feedback import difference

            local, strength = self.local
            corrected = logits.copy()
            for w in np.flatnonzero(idx < len(local["gain"])):
                k = idx[w]
                dx = difference(t.env.m, local["q"][k], local["v"][k], t.env.p.data[w])
                corrected[w] += np.clip(strength * (local["gain"][k] @ dx), -0.65, 0.65)
            logits = corrected
        self.last_idx = idx
        obs = np.column_stack((s, np.eye(8, dtype=np.float32)[stage], err, logits)).astype(np.float32)
        return obs, self.data["posture"][idx]


def replay_examples(torch, guide, contact_faces=False, collect_boundary=None):
    t = task_for(1)
    rows = []
    overlap = []
    boundaries = []
    with np.load(guide) as z:
        if (
            float(z["gravity"]),
            int(z["wrist_purchase"]),
            float(z["action_mm"]),
            float(z.get("stroke_alpha", 1)),
        ) != (9.81, 2, 28.08, 1):
            raise ValueError("Guide uses a different physical actuator setup")
        actions = z["logits"].astype(np.float32)
        actual = (
            z["actions"].astype(np.float32) if "posture" in z else torch.from_numpy(actions).tanh().numpy()
        )
        reference = (
            z["posture"].astype(np.int32)
            if "posture" in z
            else np.minimum(np.arange(len(actions)), len(t.ref) - 1)
        )
        seed = int(z.get("reset_seed", 0))
        jitter = float(z.get("start_jitter_mm", 0))
        sample_offset = int(z.get("sample_offset", 0))
    t.reset(seed, jitter, sample_offset=sample_offset)
    p = Progress(t)
    for k in range(len(actions)):
        stage = int(p.stage[0])
        rows.append((sensors(t, p, contact_faces)[0], stage, reference[k], t.frame - p.last[0]))
        if k == 0 or k == p.last[0] or k % 25 == 0:
            boundaries.append((k, t.capture_rollin(), {key: v.copy() for key, v in vars(p).items()}))
        if collect_boundary is not None:
            collect_boundary(k, t, p)
        t.policy_frame = np.array([reference[k]])
        t.step(actual[k : k + 1])
        p.step(t)
        overlap.append(t.env.s[0, 0, 34])
        if not p.valid[0]:
            raise ValueError(f"Unsafe training example at frame {t.frame}")
    boundaries.append((t.frame, t.capture_rollin(), {key: v.copy() for key, v in vars(p).items()}))
    s, stage, posture, age = map(np.stack, zip(*rows))
    successors = np.concatenate((s[1:], sensors(t, p, contact_faces)))
    entry = (stage == 1) & (np.r_[-1, stage[:-1]] != 1)
    # Credit only entries from which a dorsal handoff was actually achieved.
    start_indices = np.flatnonzero(entry)
    if len(start_indices) and not np.any(stage[start_indices[-1] :] == 2) and int(p.stage[0]) != 2:
        entry[start_indices[-1]] = False
    return dict(
        sensors=s,
        next_sensors=successors,
        next_overlap_mm=np.asarray(overlap, dtype=np.float32),
        stage=stage,
        posture=posture,
        logits=actions,
        actions=actual,
        entry=entry,
        age=age,
    ), boundaries


def build_library(torch, guides, contact_faces=False):
    examples = []
    boundaries = []
    for guide in guides:
        data, snapshots = replay_examples(torch, guide, contact_faces)
        examples.append(data)
        boundaries.extend(snapshots)
    data = {key: np.concatenate([item[key] for item in examples]) for key in examples[0]}
    # At a shared prefix prefer the primary demonstration. An identical observation
    # can have several valid future actions, but execution must select one consistently.
    keys = np.column_stack((data["stage"].astype(np.float32), data["sensors"]))
    _, keep = np.unique(keys, axis=0, return_index=True)
    keep.sort()
    return MotorLibrary({key: value[keep] for key, value in data.items()}), boundaries


def actor(torch, width, reference_input=False):
    class Feedback(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = make_policy(torch, width if reference_input else width - 19, 19)

        def forward(self, x):
            obs = x[:, :-19]
            if reference_input:
                obs = torch.cat((obs, x[:, -19:].tanh()), dim=1)
            dist, value = self.network(obs)
            return torch.distributions.Normal(dist.mean, self.network.log_std.clamp(-6, 0).exp()), value

    return Feedback()


def load_motor_policy(torch, ck):
    """Restore the motor library with all observation and actuator choices in its checkpoint."""
    if ck["format"] != FORMAT:
        raise ValueError("Expected a cyclic winch policy")
    lib = MotorLibrary({k: v.numpy() for k, v in ck["library"].items()})
    lib.phase_distance(ck.get("phase_weight", 0.0), ck.get("lookup_width"))
    for field in ("authority", "neighbors", "continuity", "digit_routing", "pinch_gain", "spool_residual"):
        setattr(lib, field, ck.get(field, getattr(lib, field)))
    if ck.get("local"):
        lib.local = ({k: v.numpy() for k, v in ck["local"].items()}, ck["local_strength"])
    width = lib.data["sensors"].shape[1]
    net = actor(torch, 2 * width + 27, ck.get("reference_input", False))
    net.load_state_dict(ck["policy"])
    return lib, net


def restore(t, p, boundary):
    if isinstance(boundary,list) and boundary and isinstance(boundary[0],(tuple,list)):
        if len(boundary)!=t.env.n or len({b[0] for b in boundary})!=1:
            raise ValueError('Mixed landings need one state per world on the same control frame')
        frame=boundary[0][0]
        if len({int(state['count'][0]) for _,_,state in boundary})!=1:
            raise ValueError('Mixed landings must start on the same handoff')
        t.restore_rollin(frame,[snap for _,snap,_ in boundary])
        for key in boundary[0][2]:
            setattr(p,key,np.concatenate([s[key] for _,_,s in boundary],axis=0))
        return
    f, snap, pstate = boundary
    t.restore_rollin(f, snap)
    for key, v in pstate.items():
        setattr(p, key, np.repeat(v, t.env.n, axis=0))


def match_spool_commands(t, act, teacher_ref, policy_ref):
    """Best attainable pairwise command at the policy's posture, including both stroke limits."""
    if teacher_ref == policy_ref:
        return act, np.ones_like(act)
    t.policy_frame = np.array([teacher_ref])
    target = t.commands(act[None]).reshape(19, 2)
    t.policy_frame = np.array([policy_ref])
    base = t.commands(np.zeros((1, 19)), limit=False).reshape(19, 2)
    return project_spool_targets(base, target, act, t.action_mm * 0.001, t.env.drive.params.max_travel)


def project_spool_targets(base, target, act, scale, limit):
    """Fit one differential command per antagonistic pair, including saturated branches."""
    flex = (target[..., 0] - base[..., 0]) / scale
    extend = (base[..., 1] - target[..., 1]) / scale
    # On each unsaturated interval the objective is quadratic. Its minimum lies
    # at a stationary point or a saturation boundary.
    candidates = np.stack(
        [
            act,
            flex,
            extend,
            (flex + extend) * 0.5,
            (limit - base[..., 0]) / scale,
            (-limit - base[..., 0]) / scale,
            (base[..., 1] - limit) / scale,
            (base[..., 1] + limit) / scale,
            np.ones_like(act),
            -np.ones_like(act),
        ]
    ).clip(-1.0, 1.0)
    stroke = np.clip(base[None] + scale * candidates[..., None] * [1.0, -1.0], -limit, limit)
    error = np.mean((stroke - target[None]) ** 2, axis=-1)
    best = np.argmin(error + 1.0e-16 * (candidates - act) ** 2, axis=0)
    confidence = 1.0 / (1.0 + np.take_along_axis(error, best[None], axis=0)[0] / 0.0015**2)
    return np.take_along_axis(candidates, best[None], axis=0)[0].astype(np.float32), confidence.astype(
        np.float32
    )


def imitate_recoveries(torch, net, lib, paths, rng, epochs, match_stroke=False):
    """Fit observed teacher corrections on verified perturbed trajectories before PPO."""
    observations, targets, weights = [], [], []
    t = task_for(1)
    width = lib.data["sensors"].shape[1]
    for path in paths:
        with np.load(path) as z:
            t.reset(int(z["reset_seed"]), float(z["start_jitter_mm"]), sample_offset=int(z["sample_offset"]))
            p = Progress(t)
            for act, reference in zip(z["actions"], z["posture"], strict=True):
                obs, selected = lib.observe(t, p)
                novelty = abs(obs[0, width + 8 : -19]).max()
                gain = lib.authority * np.clip((novelty - 0.00008) / 0.045, 0, 1)
                if gain > 0.15:
                    equivalent, weight = (
                        match_spool_commands(t, act, reference, selected[0])
                        if match_stroke
                        else (act, np.ones_like(act))
                    )
                    target = lib.inverse_command(obs[0, -19:], equivalent, gain)
                    weights.append(weight)
                    observations.append(obs[0].copy())
                    targets.append(np.clip(target, -1.7, 1.7).astype(np.float32))
                t.policy_frame = np.array([reference])
                t.step(act[None])
                p.step(t)
                if not p.valid[0]:
                    raise ValueError(f"Teacher trajectory failed physical replay at frame {t.frame}: {path}")
    if not observations:
        raise ValueError("No verified off-reference teacher samples")
    x = torch.from_numpy(np.stack(observations))
    y = torch.from_numpy(np.stack(targets))
    w = torch.from_numpy(np.stack(weights))
    if epochs:
        fit_recovery(torch, net, x, y, w, rng, epochs)
    return x, y, w


def fit_recovery(torch, net, x, y, w, rng, epochs):
    optimizer = torch.optim.Adam(net.parameters(), lr=0.00055)
    for _ in range(epochs):
        for indices in np.array_split(rng.permutation(len(x)), max(1, len(x) // 96)):
            pred, _ = net(x[indices])
            loss = (
                w[indices]
                * torch.nn.functional.smooth_l1_loss(pred.mean, y[indices], beta=0.18, reduction="none")
            ).sum() / w[indices].sum().clamp_min(1.0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7)
            optimizer.step()


def episode(
    t,
    library,
    torch,
    net,
    args,
    seed,
    *,
    train=False,
    boundary=None,
    jitter=0.0,
    save=False,
    long_episode=False,
    sample_offset=0,
    record_world=None,
):
    e = t.env
    n = e.n
    recording = 0 if save else record_world
    if recording is not None and not 0 <= recording < n:
        raise ValueError("Recorded world outside the physical batch")
    t.reset(seed, jitter, sample_offset=sample_offset)
    t.prototype_memory = None
    p = Progress(t)
    if boundary:
        restore(t, p, boundary)
    c, axis = measurements(e)
    initial = c.copy() * 1000
    initial_axis = axis.copy()
    geom = [anatomy(q, t.ids) for q in e.q]
    planner = None
    if getattr(args, "mpc_worlds", 0):
        if train:
            raise ValueError("Shooting is an evaluation option")
        from coin_winch_cycle_mpc import ContactPlanner

        planner = ContactPlanner(
            task_for(args.mpc_worlds),
            library,
            torch,
            net,
            seed,
            args.lookahead,
            args.commit,
            args.mpc_tracking,
            getattr(args, "selector", None),
            getattr(args, "carry_plan", False),
            getattr(args, "beam_stride", 0),
            getattr(args, "guided_contacts", False),
            getattr(args, "barrier_mm", 0.0),
            getattr(args, "event_plan", False),
            getattr(args, "restart_roll", False),
            getattr(args, "inverse_transition", False),
            getattr(args, "confirm_frames", 0),
            getattr(args, "ring_roll", False),
            getattr(args, "response_frames", 1),
            getattr(args, "unload_pivot", False),
            getattr(args, "receive_support", False),
            getattr(args, "handoff_lookahead", 0),
            getattr(args, "independent_plans", False),
            sample_offset,
            getattr(args, "return_margin", False),
            getattr(args, "return_lookahead", 0),
            getattr(args, "support_release", False),
            getattr(args, "transfer_load_reward", False),
            getattr(args, "transfer_from", 3),
            refine_passes=getattr(args, "refine_passes", 0),
            refine_from=getattr(args, "refine_from", 2),
            retry_thumb=getattr(args, "retry_thumb", False),
            loaded_exit=getattr(args, "loaded_exit", False),
            receiver_from=getattr(args, "receiver_from", 0),
            prepare_regrip=getattr(args, "prepare_regrip", False),
            exact_candidate=args.mpc_threshold < 0,
            pivot_gravity=getattr(args, "pivot_gravity", False),
        )
    options = getattr(args, "motor_options", None)
    if options is not None:
        options.reset(t, explore_entry=boundary is not None)
    learner = options if options is not None else (planner.selector if planner is not None else None)
    states = []
    audits = [[] for _ in range(n)]
    measured_motion = [[] for _ in range(n)]
    active = np.ones(n, bool)
    tape = []
    returns = np.zeros(n)
    steps = np.zeros(n, int)
    planned_frames = np.zeros(n, int)
    obs, index = library.observe(t, p)
    last_v = t.velocity.copy()
    last_dv = np.zeros_like(last_v)
    finger = [i for i, name in enumerate(t.names) if not name.startswith("WR")]
    initial_count = p.count.copy()
    # A late training roll-in may already have several certified laps. Its first
    # integration step must still be able to earn the next returned pinch.
    completed_at_start = np.maximum(0, (initial_count - 1) // 7)
    target_count = 1 + 7 * (completed_at_start + args.target_loops)
    progress_count = p.count.copy()
    old_shaping = None
    furthest_roll = np.zeros(n)
    last_pivot_support = np.zeros(n)
    demonstrations = [] if args.collect_guides and not train and not save else None
    previous_margin_cost = np.zeros(n)
    if getattr(args, "transfer_load_reward", False):
        from coin_winch_cycle_mpc import thumb_load_transfer

        previous_transfer = thumb_load_transfer(e.bits) if hasattr(e, "bits") else np.zeros(n)
    if getattr(args, "return_margin", False):
        from coin_winch_cycle_mpc import return_margin

        previous_receive_margin = None
    if getattr(args, "prepare_regrip", False):
        from coin_winch_cycle_mpc import regrip_margin

        previous_grip_margin = None
    if getattr(args, "receive_support", False):
        from coin_winch_cycle_mpc import receiving_support

        previous_support = None
    for k in range(args.steps if train and not long_episode else args.horizon):
        tensor = torch.from_numpy(obs)
        with torch.no_grad():
            dist, value = net(tensor)
            raw = dist.sample() if train else dist.mean
            width = library.data["sensors"].shape[1]
            error = tensor[:, width + 8 : -19].abs().amax(1)
            gain = ((error - 0.00008) / 0.045).clamp(0, 1)
            if train and boundary and k < 2:
                # Generate nearby physical states as well as exactly replayed demonstrations.
                gain = gain.clamp_min(args.boundary_exploration)
            gain = gain * library.authority
            axes = torch.from_numpy(library.correction_mask(t, p.stage))
            action = library.command_logits(tensor[:, -19:], gain[:, None] * axes * raw).tanh().numpy()
            if "actions" in library.data:
                # Preserve the recorded physical command exactly at an unperturbed prototype.
                exact = (error.numpy() == 0) & (gain.numpy() == 0)
                action[exact] = library.data["actions"][library.last_idx[exact]]
            lp = (dist.log_prob(raw) * axes).sum(-1)
        if planner:
            probe_boundary = bool(
                planner.selector and planner.selector.training and boundary is not None and k == 0
            )
            has_plan = (
                np.array([bool(planner.cache.get(w)) for w in range(n)]) if planner.event_plan else False
            )
            use_planner = active & ((error.numpy() > args.mpc_threshold) | probe_boundary | has_plan)
            planned_frames += use_planner
            for w in np.flatnonzero(use_planner):
                action[w], index[w] = planner.choose(t, p, w)
        if options is not None:
            action = options.act(t, p, obs, action, active, error.numpy())
        before = active.copy()
        if demonstrations is not None:
            demonstrations.append((action.copy(), index.copy()))
        prev = e.q[:, e.coin].copy()
        prev_c = c.copy() * 1000
        last_count = p.count.copy()
        # Select the physical feedforward posture from current sensor readings, never from episode time.
        t.policy_frame = index
        _, stroke = t.step(action)
        c, _ = measurements(e)
        shape = p.step(t)
        advanced = p.count > last_count
        if getattr(args, "trace_events", False):
            for w in np.flatnonzero(before & (advanced | ~p.valid)):
                print(
                    f"frame={t.frame} world={sample_offset + w} events={p.count[w]} valid={p.valid[w]}",
                    flush=True,
                )
        regrip = advanced & (p.stage == 1) & (last_count > 0)
        dv = t.velocity - last_v
        reward = np.zeros(n) if old_shaping is None else 0.65 * np.clip(shape - old_shaping, -3, 3)
        reward += np.where(advanced, 18.0, 0) + np.where(regrip, 70.0, 0) - 0.045
        reward -= np.minimum(1.0, np.mean(abs(dv[:, 2:] - last_dv[:, 2:]), axis=1)) * 0.23 + stroke * 15
        reward -= np.where(p.valid, 0.0, 10)
        if getattr(args, "smooth_cycle", False):
            v, v_old = t.velocity[:, finger], last_v[:, finger]
            reversal = (v * v_old < 0) & (np.minimum(abs(v), abs(v_old)) > 0.15)
            reward -= 0.035 + 1.5 * reversal.mean(axis=1)
        if getattr(args, "transfer_load_reward", False):
            transfer = thumb_load_transfer(e.bits)
            old_phase = np.where(last_count == 0, 0, (last_count - 1) % 7 + 1)
            transferring = (old_phase == 4) | (old_phase == 5)
            # Potential difference prevents repeated payment for holding RF/LF indefinitely.
            reward += np.where(transferring, 16 * (transfer - previous_transfer), 0)
            previous_transfer = transfer
        if getattr(args, "return_margin", False):
            margin = return_margin(t, p)
            receiving = (last_count > 0) & ((last_count - 1) % 7 == 5)
            if previous_receive_margin is not None:
                reward += np.where(receiving, 12 * (margin - previous_receive_margin), 0)
            previous_receive_margin = margin
        if getattr(args, "prepare_regrip", False):
            was_regripping = (last_count > 0) & ((last_count - 1) % 7 == 6)
            grip_margin = np.where(regrip, 1.15, regrip_margin(t, p))
            if previous_grip_margin is not None:
                reward += np.where(was_regripping, 18 * (grip_margin - previous_grip_margin), 0)
            previous_grip_margin = grip_margin
        if getattr(args, "receive_support", False):
            support = receiving_support(t)
            old_stage = np.where(last_count == 0, 0, (last_count - 1) % 7 + 1)
            receiving = (old_stage >= max(4, getattr(args, "receiver_from", 0))) & (old_stage <= 6)
            if previous_support is not None:
                reward += np.where(receiving, np.clip(support - previous_support, -4, 4), 0)
            previous_support = support
        if getattr(args, "restart_roll", False) or getattr(args, "ring_roll", False):
            from coin_winch_cycle_mpc import supported_roll

            rolling = (((p.stage == 1) & getattr(args, "restart_roll", False)) | (p.stage == 2)) & ~advanced
            reached = supported_roll(t, p)
            new_rotation = np.maximum(reached - furthest_roll, 0)
            reward += np.where(
                rolling, 14 * new_rotation - 0.16 * ((t.frame - p.last) > 25) * (1 - reached), 0
            )
            furthest_roll = np.where(rolling, np.maximum(reached, furthest_roll), 0)
        if getattr(args, "pivot_gravity", False):
            from coin_winch_cycle_mpc import pivot_weight_support

            rolling = ((p.stage == 1) | (p.stage == 2)) & ~advanced
            support = pivot_weight_support(t, p)
            reward += np.where(rolling, 4 * (support - last_pivot_support), 0.0)
            last_pivot_support = np.where(rolling, support, 0.0)
        if args.contact_margin:
            # A cost appears before the 0.25 mm rejection. Do not pay the policy to sit
            # outside contact: the cyclic event and support objectives still apply.
            overlap = e.s[:, 0, 34]
            margin_cost = np.minimum(4.0, np.maximum(0.0, (overlap - 0.09) / 0.16) ** 2)
            reward -= 2.0 * np.maximum(0.0, margin_cost - previous_margin_cost) + 0.12 * margin_cost
            previous_margin_cost = margin_cost
        old_shaping = shape.copy()
        old_shaping[advanced] = 0
        last_v = t.velocity.copy()
        last_dv = dv
        if regrip.any():
            dist, _ = library.starts.query(sensors(t, p, library.contact_faces)[regrip])
            reward[regrip] += 30 * np.exp(-dist / 2)
        active &= p.valid
        active &= (t.frame - p.last) <= args.max_stage_frames
        progress_count = np.where(before, p.count, progress_count)
        finished = p.count >= target_count
        active &= ~finished
        returns += np.where(before, reward, 0)
        steps += before
        if learner is not None:
            learner.reward(reward, before)
            if learner.training:
                if not active.any():
                    break
                obs, index = library.observe(t, p)
                continue
        if not train:
            records = e.rows(k + 1, t.ids, prev, prev_c)
            for w in np.flatnonzero(before):
                audits[w].append(records[w])
                measured_motion[w].append((t.velocity[w].copy(), t.prev[w].copy()))
        if recording is not None and before[recording]:
            w = recording
            states.append(drive_frame(t, w, action[w], index[w]))
        if train:
            tape.append(
                (
                    tensor,
                    raw,
                    lp,
                    value,
                    torch.from_numpy(reward.astype(np.float32)),
                    torch.from_numpy(before),
                    torch.from_numpy(active.copy()),
                    gain > 0.001,
                    axes,
                )
            )
        obs, index = library.observe(t, p)
        if not active.any():
            break
    if train:
        with torch.no_grad():
            _, bootstrap = net(torch.from_numpy(obs))
        # Preserve the PPO likelihood of the sampled latent residual. The motor map is deterministic.
        return (tape, bootstrap), dict(
            samples=int(steps.sum()),
            mean_return=float(returns.mean()),
            mean_new_events=float((progress_count - initial_count).mean()),
            max_new_laps=int(
                np.max(np.maximum(0, (progress_count - 1) // 7) - np.maximum(0, (initial_count - 1) // 7))
            ),
            long_episode=long_episode,
        )
    if learner is not None and learner.training:
        return [
            dict(
                frames=int(steps[w]),
                events_advanced=int(progress_count[w] - initial_count[w]),
                episode_return=float(returns[w]),
            )
            for w in range(n)
        ]
    reports = [
        evaluate(
            rows, initial[w], initial_axis[w], 32, requested_loops=args.target_loops, initial_anatomy=geom[w]
        )
        for w, rows in enumerate(audits)
    ]
    scores = [
        dict(
            loops=r["certified_loops"],
            events=[(ev["event"], ev["frame"]) for ev in r["events"]],
            failure=r["failure"],
            frames=int(steps[w]),
            termination=(
                "physics"
                if r["failure"]
                else "target"
                if r["certified_loops"] >= args.target_loops
                else "stage_timeout"
                if steps[w] < args.horizon
                else "horizon"
            ),
        )
        for w, r in enumerate(reports)
    ]
    for w, r in enumerate(reports):
        first = 0
        v, stroke = zip(*measured_motion[w])
        scores[w]["lap_motion"] = summarize(v, stroke, t.names, r["events"])
        stages = []
        for event in r["events"]:
            end = event["frame"]
            if end - first >= 3:
                stages.append(
                    dict(
                        event=event["event"],
                        start_frame=first,
                        end_frame=end,
                        **motion_metrics(v[first:end], stroke[first:end], t.names),
                    )
                )
            first = end
        scores[w]["stage_motion"] = stages
    if demonstrations is not None:
        u, posture = map(np.stack, zip(*demonstrations))
        for w, r in enumerate(reports):
            if len(r["events"]) < 2:
                continue
            end = r["events"][-1]["frame"]
            act = u[:end, w]
            np.savez_compressed(
                args.output / f"training_example_{w:03d}.npz",
                logits=np.arctanh(np.clip(act, -0.99999994, 0.99999994)),
                actions=act,
                posture=posture[:end, w],
                reset_seed=seed,
                start_jitter_mm=float(jitter),
                sample_offset=sample_offset + w,
                stroke_alpha=1.0,
                gravity=9.81,
                wrist_purchase=2,
                action_mm=28.08,
            )
    if options is not None and getattr(options, "common_mm", 0):
        for world, report in enumerate(scores):
            report["common_stroke_frames_over_0_01mm"] = int(options.common_frames[world])
            report["peak_requested_common_stroke_mm"] = float(options.peak_common_mm[world])
    if planner:
        for world, report in enumerate(scores):
            report["planned_frames"] = int(planned_frames[world])
            if planner.refine_passes:
                report["additional_predictions"] = planner.refinements.get(world, 0)
                report["improved_predictions"] = planner.improvements.get(world, 0)
    if recording is not None:
        w = recording
        directory = args.output if save else args.output / f"world_{w:03d}"
        write_drive_rollout(directory, t, w, states, reports[w], audits[w])
        if save:
            scores[w]["planning_calls"] = planner.calls if planner else 0
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "evaluate"))
    p.add_argument(
        "--bowden-state",
        action="store_true",
        help="Expose simulated backlash and friction history in each active cable to the PPO actor",
    )
    p.add_argument("--guide", type=Path, default=ROOT / "references/coin_winch_cyclic_guide.npz")
    p.add_argument(
        "--surface-sensors",
        action="store_true",
        help="Observe signed finger-to-coin surface gaps and normal approach speeds",
    )
    p.add_argument(
        "--lookup-width",
        type=int,
        help="Observation prefix for motor retrieval; PPO receives all physical sensor channels",
    )
    p.add_argument(
        "--variant",
        type=Path,
        action="append",
        default=[],
        help="Additional physical roll-in from a different training reset.",
    )
    p.add_argument("--boundary-exploration", type=float, default=0.18)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--reference-input",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Let the actor observe the 19 proposed differential spool actions before correcting them",
    )
    p.add_argument(
        "--rollout-teacher",
        type=Path,
        help="Frozen physical predictor that labels student-visited states before PPO",
    )
    p.add_argument(
        "--label-phases",
        type=int,
        nargs="+",
        choices=range(8),
        default=[0],
        help="0 starts at the perturbed reset. Later stages start from physical training roll-ins",
    )
    p.add_argument(
        "--previous-labels",
        type=Path,
        nargs="+",
        default=[],
        help="Accumulate labeled states from earlier training policies with the same motor library",
    )
    p.add_argument("--teacher-fraction", type=float, default=0.7)
    p.add_argument("--label-worlds", type=int, default=16)
    p.add_argument("--label-horizon", type=int, default=200)
    p.add_argument(
        "--spool-residual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply PPO corrections over remaining normalized tendon travel at saturated references",
    )
    p.add_argument(
        "--smooth-cycle",
        action="store_true",
        help="Penalize unnecessary finger velocity reversals and elapsed time at 30 Hz",
    )
    p.add_argument(
        "--return-margin",
        action="store_true",
        help="Practice physically reached return states and reward thumb-supported travel through index contact",
    )
    p.add_argument(
        "--prepare-regrip",
        action="store_true",
        help="Reward improvement in opposed index-middle contact after the thumb delivers the coin",
    )
    p.add_argument(
        "--digit-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply PPO corrections to wrist and digits participating in the measured contact phase",
    )
    p.add_argument(
        "--contact-faces",
        action="store_true",
        help="Train with signed face loads, hand-frame gravity and contact dwell progress",
    )
    p.add_argument(
        "--residual-authority",
        type=float,
        help="Scale of the learned correction to measured differential strokes",
    )
    p.add_argument(
        "--continuity",
        type=float,
        help="Prefer a neighboring action from the last selected motion when its measured state still matches",
    )
    p.add_argument(
        "--neighbors",
        type=int,
        help="Number of nearby physical demonstrations to blend outside an exact match",
    )
    p.add_argument(
        "--imitate",
        type=Path,
        nargs="+",
        default=[],
        help="Verified teacher rollouts used for supervised residual initialization before PPO",
    )
    p.add_argument(
        "--match-stroke",
        action="store_true",
        help="Distill actually delivered pairwise spool commands at the policy-selected posture",
    )
    p.add_argument("--imitation-epochs", type=int, default=18)
    p.add_argument(
        "--recovery-loss",
        type=float,
        default=0.12,
        help="Weight of one supervised correction minibatch per PPO update when teacher data are supplied",
    )
    p.add_argument("--local-feedback", type=Path, help="Optional identified tendon-space feedback prior")
    p.add_argument(
        "--pinch-gain",
        type=float,
        help="Differential spool adjustment per unit opposed pinch overload during the first half of a roll",
    )
    p.add_argument("--local-strength", type=float, default=1.0)
    p.add_argument(
        "--phase-weight",
        type=float,
        help="Distance weight for time since the last measured contact transition",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=20)
    p.add_argument("--updates", type=int, default=96)
    p.add_argument("--steps", type=int, default=56)
    p.add_argument(
        "--max-stage-frames",
        type=int,
        default=480,
        help="Stop a stalled transfer after this many 30 Hz control frames.",
    )
    p.add_argument("--horizon", type=int, default=2800)
    p.add_argument("--target-loops", type=int, default=10)
    p.add_argument(
        "--mpc-worlds", type=int, default=0, help="Optional predictive recovery population (0 uses PPO alone)"
    )
    p.add_argument("--mpc-threshold", type=float, default=0.04)
    p.add_argument("--lookahead", type=int, default=15)
    p.add_argument("--mpc-tracking", type=float, default=0.0)
    p.add_argument(
        "--carry-plan",
        action="store_true",
        help="Re-evaluate the unexecuted safe trajectory suffix at the next predictive decision",
    )
    p.add_argument(
        "--beam-stride",
        type=int,
        default=0,
        help="Branch the scratch physics worlds every N prediction steps; zero disables branching",
    )
    p.add_argument(
        "--guided-contacts",
        action="store_true",
        help="Include finger-surface and thumb-face IK among predicted tendon actions",
    )
    p.add_argument(
        "--barrier-mm",
        type=float,
        default=0.0,
        help="Predictive outward overlap threshold for minimum-change tendon correction",
    )
    p.add_argument("--commit", type=int, default=3)
    p.add_argument(
        "--inverse-transition",
        action="store_true",
        help="Propose spool actions from local finite differences of physical successors",
    )
    p.add_argument("--seed", type=int, default=15181)
    p.add_argument("--jitter-mm", type=float, default=0.4)
    p.add_argument(
        "--contact-margin",
        action="store_true",
        help="Train on pre-failure overlap and more perturbed episode starts.",
    )
    p.add_argument("--discount", type=float, help="Per 30 Hz control frame PPO reward discount")
    p.add_argument("--gae-lambda", type=float, help="Per control frame generalized advantage decay")
    p.add_argument("--std", type=float, default=0.025)
    p.add_argument("--lr", type=float, default=0.00008)
    p.add_argument(
        "--record-reset",
        type=Path,
        help="Read only a guide’s seed, jitter and initial world index for a separate training-reset replay",
    )
    evaluation_set = p.add_mutually_exclusive_group()
    evaluation_set.add_argument("--nominal-only", action="store_true")
    evaluation_set.add_argument(
        "--randomized-only",
        action="store_true",
        help="Only integrate the independent perturbed starts for this evaluation",
    )
    p.add_argument(
        "--collect-guides",
        action="store_true",
        help="Save strictly verified training examples from randomized development worlds.",
    )
    a = p.parse_args()
    if min(a.worlds, a.steps, a.updates, a.horizon, a.target_loops) < 1 or a.std <= 0 or a.jitter_mm < 0:
        p.error("Invalid training or evaluation setting")
    if not 0 <= a.boundary_exploration <= 1 or a.max_stage_frames < 1:
        p.error("Invalid reset exploration or stage timeout")
    if a.mpc_worlds < 0 or not 1 <= a.commit <= a.lookahead or min(a.mpc_threshold, a.mpc_tracking) < 0:
        p.error("Invalid predictive recovery settings")
    if a.barrier_mm and not (a.mpc_worlds and 0 < a.barrier_mm < 0.25):
        p.error("Predictive clearance must be between zero and the 0.25 mm acceptance limit")
    if a.beam_stride < 0 or (a.beam_stride and (not a.mpc_worlds or a.mpc_worlds % 4)):
        p.error("Predictive branching needs groups of four candidate worlds")
    a.output.mkdir(parents=True, exist_ok=True)
    torch = load_torch(ROOT.parents[1] / "newton_f/.venv/lib/python3.12/site-packages")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True) if a.checkpoint else None
    if a.discount is None:
        a.discount = (ck or {}).get("discount", 0.985)
    if a.gae_lambda is None:
        a.gae_lambda = (ck or {}).get("gae_lambda", 0.93)
    if not 0 < a.discount <= 1 or not 0 <= a.gae_lambda <= 1:
        p.error("Invalid PPO discount or generalized advantage decay")
    if ck and ck["format"] != FORMAT:
        raise ValueError("Incompatible cyclic policy")
    if a.mode == "train":
        inherited_mode = sensor_mode(ck["library"]["sensors"].shape[1]) if ck is not None else False
        inherited_geometry = inherited_mode[0] if isinstance(inherited_mode, tuple) else inherited_mode
        extended = "surface" if a.surface_sensors else (inherited_geometry or a.contact_faces)
        if a.bowden_state or isinstance(inherited_mode, tuple):
            extended = (extended, "bowden")
        lib, starts = build_library(torch, [a.guide, *a.variant], extended)
    else:
        if ck is None:
            p.error("Evaluation needs a checkpoint")
        lib = MotorLibrary({k: v.numpy() for k, v in ck["library"].items()})
        if a.bowden_state and not isinstance(lib.contact_faces, tuple):
            p.error("This checkpoint was trained without cable-memory inputs")
    reference_input = (
        a.reference_input if a.reference_input is not None else (ck or {}).get("reference_input", False)
    )
    if not 0 <= a.teacher_fraction <= 1 or min(a.label_worlds, a.label_horizon) < 1:
        p.error("Invalid mixed-policy labeling settings")
    lib.pinch_gain = a.pinch_gain if a.pinch_gain is not None else (ck or {}).get("pinch_gain", 0.0)
    lib.spool_residual = (
        a.spool_residual if a.spool_residual is not None else (ck or {}).get("spool_residual", False)
    )
    if lib.pinch_gain < 0:
        p.error("Pinch regulator gain must be nonnegative")
    lib.phase_distance(
        a.phase_weight if a.phase_weight is not None else (ck or {}).get("phase_weight", 0.0),
        a.lookup_width if a.lookup_width is not None else (ck or {}).get("lookup_width"),
    )
    lib.digit_routing = (
        a.digit_routing if a.digit_routing is not None else (ck or {}).get("digit_routing", False)
    )
    lib.neighbors = a.neighbors if a.neighbors is not None else (ck or {}).get("neighbors", 1)
    lib.authority = (
        a.residual_authority if a.residual_authority is not None else (ck or {}).get("authority", 1.0)
    )
    lib.continuity = a.continuity if a.continuity is not None else (ck or {}).get("continuity", 0.0)
    if lib.continuity < 0 or a.recovery_loss < 0 or a.imitation_epochs < 0:
        p.error("Continuity, recovery loss weight and pretraining epochs must be nonnegative")
    if not 0 <= lib.authority <= 2:
        p.error("Invalid PPO correction scale")
    if lib.neighbors < 1:
        p.error("At least one neighbor is required")
    if a.local_feedback:
        with np.load(a.local_feedback) as z:
            local = {k: z[k] for k in ("q", "v", "gain", "logits")}
        if not np.array_equal(local["logits"], lib.data["logits"][: len(local["logits"])]):
            raise ValueError("Physical feedback was identified on another motor library")
        lib.local = local, a.local_strength
    elif ck and ck.get("local"):
        lib.local = ({k: v.numpy() for k, v in ck["local"].items()}, ck["local_strength"])
    new_width = lib.data["sensors"].shape[1]
    net = actor(torch, 2 * new_width + 27, reference_input)
    if ck:
        weights = dict(ck["policy"])
        old_width = ck["library"]["sensors"].shape[1]
        old_prior = ck.get("reference_input", False)
        if (old_width, old_prior) != (new_width, reference_input):
            key = "network.core.0.weight"
            old = weights[key]
            expanded = torch.zeros_like(net.state_dict()[key])
            _, source, target = np.intersect1d(
                sensor_columns(old_width), sensor_columns(new_width), return_indices=True
            )
            expanded[:, target] = old[:, source]
            expanded[:, new_width : new_width + 8] = old[:, old_width : old_width + 8]
            expanded[:, new_width + 8 + target] = old[:, old_width + 8 + source]
            if old_prior and reference_input:
                expanded[:, -19:] = old[:, -19:]
            weights[key] = expanded
        net.load_state_dict(weights)
    if a.mode == "train":
        batches = []
        if a.imitate:
            batches.append(imitate_recoveries(torch, net, lib, a.imitate, rng, 0, a.match_stroke))
        if a.rollout_teacher or a.previous_labels:
            from coin_winch_dagger import label_rollout, label_signature, previous_labels

            signature = label_signature(lib)
            batches.extend(previous_labels(torch, path, signature) for path in a.previous_labels)
            if a.rollout_teacher:
                label_rng = np.random.default_rng([a.seed, 7643])
                for phase in dict.fromkeys(a.label_phases):
                    result = label_rollout(torch, net, lib, a, label_rng, starts, phase, signature)
                    if result is not None:
                        batches.append(result)
                if not batches:
                    raise ValueError("Mixed physical rollouts produced no eligible supervision")
        recovery_data = tuple(torch.cat(parts) for parts in zip(*batches, strict=True)) if batches else None
        if recovery_data:
            fit_recovery(torch, net, *recovery_data, rng, a.imitation_epochs)
        net.network.log_std.data.fill_(np.log(a.std))
        optimizer = torch.optim.Adam(net.parameters(), lr=a.lr)
        t = task_for(a.worlds)
        history = []
        regrips = [
            s
            for s in starts
            if int(s[2]["count"][0]) >= 8
            and (int(s[2]["count"][0]) - 1) % 7 == 0
            and s[0] == int(s[2]["last"][0])
        ]

        def save(i):
            out = a.output / f"ppo_{i:04d}.pt"
            temp = out.with_suffix(".tmp")
            torch.save(
                dict(
                    format=FORMAT,
                    phase_weight=lib.phase_weight,
                    lookup_width=lib.lookup_width,
                    neighbors=lib.neighbors,
                    authority=lib.authority,
                    digit_routing=lib.digit_routing,
                    pinch_gain=lib.pinch_gain,
                    spool_residual=lib.spool_residual,
                    reference_input=reference_input,
                    rollout_teacher=str(a.rollout_teacher) if a.rollout_teacher else None,
                    previous_labels=[str(path) for path in a.previous_labels],
                    label_phases=a.label_phases if a.rollout_teacher else [],
                    continuity=lib.continuity,
                    local={k: torch.from_numpy(v) for k, v in lib.local[0].items()}
                    if hasattr(lib, "local")
                    else None,
                    local_strength=lib.local[1] if hasattr(lib, "local") else 0.0,
                    policy=net.state_dict(),
                    library={k: torch.from_numpy(v) for k, v in lib.data.items()},
                    update=i,
                    seed=a.seed,
                    guides=[str(a.guide), *(str(v) for v in a.variant)],
                    contact_margin=a.contact_margin,
                    return_margin=a.return_margin,
                    prepare_regrip=a.prepare_regrip,
                    smooth_cycle=a.smooth_cycle,
                    discount=a.discount,
                    gae_lambda=a.gae_lambda,
                    matched_stroke=a.match_stroke,
                    imitation_guides=[str(g) for g in a.imitate],
                    imitation_samples=len(recovery_data[0]) if recovery_data else 0,
                ),
                temp,
            )
            temp.replace(out)

        save(0)
        for i in range(1, a.updates + 1):
            long_episode = i % 12 == 0
            jitter = a.jitter_mm * rng.random()
            if a.contact_margin:
                jitter = a.jitter_mm * (0.1 + 0.9 * rng.random()) * min(1.0, 0.15 + 2.0 * i / a.updates)
            if i % 4 == 0 or (a.contact_margin and i % 4 == 2):
                b = None
            else:
                pool = regrips if regrips and i % 4 in (1, 2) else starts
                if a.return_margin and i % 4 == 3:
                    pool = [
                        s
                        for s in starts
                        if int(s[2]["count"][0]) and (int(s[2]["count"][0]) - 1) % 7 in (4, 5, 6)
                    ] or pool
                b = pool[int(rng.integers(len(pool)))]
            data, row = episode(
                t,
                lib,
                torch,
                net,
                a,
                int(rng.integers(2**30)),
                train=True,
                boundary=b,
                jitter=0 if b else (np.r_[0.0, np.repeat(jitter, a.worlds - 1)] if long_episode else jitter),
                long_episode=long_episode,
            )
            optimize(torch, net, optimizer, data, rng, a.discount, a.gae_lambda)
            if recovery_data and a.recovery_loss:
                x, y, w = recovery_data
                batch = rng.choice(len(x), size=min(128, len(x)), replace=False)
                pred, _ = net(x[batch])
                error = torch.nn.functional.smooth_l1_loss(pred.mean, y[batch], beta=0.18, reduction="none")
                auxiliary = a.recovery_loss * (w[batch] * error).sum() / w[batch].sum().clamp_min(1.0)
                optimizer.zero_grad()
                auxiliary.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7)
                optimizer.step()
            history.append(dict(update=i, start=b[0] if b else 0, **row))
            if i == 1 or i % 8 == 0 or i == a.updates:
                save(i)
                write(a.output / "training.json", history)
                print(history[-1], flush=True)
    else:
        t = task_for(1)
        if a.record_reset and not a.nominal_only:
            p.error("Record a designated training reset in a separate --nominal-only evaluation")
        reset = dict(seed=a.seed, jitter=0.0, sample_offset=0)
        if a.record_reset:
            with np.load(a.record_reset) as z:
                reset = dict(
                    seed=int(z["reset_seed"]),
                    jitter=float(z["start_jitter_mm"]),
                    sample_offset=int(z["sample_offset"]),
                )
        nom = None if a.randomized_only else episode(t, lib, torch, net, a, save=True, **reset)[0]
        if nom is not None:
            print(nom, flush=True)
        varied_task = t if a.nominal_only else task_for(a.worlds)
        rand = [] if a.nominal_only else episode(varied_task, lib, torch, net, a, a.seed, jitter=a.jitter_mm)
        write(
            a.output / "evaluation.json",
            dict(
                backend="cpu",
                gravity=9.81,
                substeps=32,
                checkpoint=str(a.checkpoint),
                seed=a.seed,
                jitter_mm=a.jitter_mm,
                target_loops=a.target_loops,
                planning_worlds=a.mpc_worlds,
                carry_plan=a.carry_plan,
                lookahead=a.lookahead,
                commit=a.commit,
                beam_stride=a.beam_stride,
                guided_contacts=a.guided_contacts,
                barrier_mm=a.barrier_mm,
                inverse_transition=a.inverse_transition,
                mpc_tracking=a.mpc_tracking,
                phase_weight=lib.phase_weight,
                neighbors=lib.neighbors,
                authority=lib.authority,
                spool_residual=lib.spool_residual,
                reference_input=reference_input,
                digit_routing=lib.digit_routing,
                continuity=lib.continuity,
                pinch_gain=lib.pinch_gain,
                local_feedback=str(a.local_feedback) if a.local_feedback else None,
                local_strength=lib.local[1] if hasattr(lib, "local") else 0.0,
                servo_ke_max=t.gains()[0],
                servo_kd_max=t.gains()[1],
                commanded_tendons=38,
                passive_tendons=8,
                recorded_reset=reset if nom is not None else None,
                recorded_reset_source=str(a.record_reset) if a.record_reset else None,
                nominal=nom,
                randomized=rand,
                max_direct_servo_force=max(t.env.servo_force_peak, varied_task.env.servo_force_peak),
                max_applied_force_on_free_coin=max(t.env.coin_input_peak, varied_task.env.coin_input_peak),
            ),
        )


if __name__ == "__main__":
    main()
