"""Train one policy from the initial FF/MF clamp through all four dorsal handoffs."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import warp as wp
from coin_first_handoff_ppo import load_torch, save_checkpoint
from coin_pinch_bridge import CLAMP_FORCE, measurements
from coin_rl import HOLD_FRAMES, CoinPhysics, perturbations, write_json
from coin_route import capture, place_coin
from coin_validation import FPS, GROUPS, ROOT
from scipy.spatial.transform import Rotation

DIGITS = ("FF", "MF", "RF", "LF")
JOINTS = ("WR1", "WR2", "FF4", "FF3", "MF4", "MF3", "RF4", "RF3", "LF4", "LF3", "LF5")
ACTIONS = JOINTS + tuple(f"{d}_{s}_mm" for d in DIGITS for s in ("flexor", "extensor"))
PAIR = np.array([[0, 1], [1, 2], [2, 3], [1, 2], [0, 1]])
# The stable anatomical face order alternates across each finger gap.
POSITIVE_LEFT = np.array([False, True, False, True, False])
PIVOT = np.array([0, 1, 2, 2, 1])
SIGN = np.array([0, -1, -1, 1, 1])
TRAVEL = np.array([1, 12, 10, 10, 12]) / 1000.0
OTHER = np.array([[2, 3, 4, 5, 6], [0, 3, 4, 5, 6], [0, 1, 4, 5, 6], [0, 3, 4, 5, 6], [2, 3, 4, 5, 6]])
DEMO_FIRST = "pinch_bridge_grip_feedback_paired"
DEMO_SECOND = "edge_catch_probe_flow"
START_FRAME = 2
GAMMA = 0.99
KNOTS = 55
WIDTH = len(ACTIONS)
FORMAT = "flex2.full_cycle_ppo.v1"


class Route:
    """Keep contact evidence and one-way milestones. This object never issues an action."""

    def __init__(self, center, axis, stage=0):
        self.n = len(center)
        self.ids = np.arange(self.n)
        self.stage = np.full(self.n, stage, int)
        self.origin = center.copy()
        self.initial_z = center[:, 2].copy()
        self.axis0 = axis.copy()
        self.age = np.zeros(self.n, int)
        self.hold = np.zeros(self.n, int)
        self.crossed = np.zeros(self.n, bool)
        self.done = np.zeros(self.n, bool)
        self.failure = np.full(self.n, "", dtype="U24")
        self.milestones = np.zeros((self.n, 5), int)
        self.potential = np.zeros(self.n)
        self.peak_turn = np.zeros((self.n, 5))
        self.peak_hold = np.zeros((self.n, 5), int)
        self.ever_crossed = np.zeros((self.n, 5), bool)

    def measure(self, center, axis, v, load, minus, plus):
        s, i = self.stage, self.ids
        a, b = PAIR[s].T
        clamp = np.where(
            POSITIVE_LEFT[s], np.minimum(plus[i, a], minus[i, b]), np.minimum(minus[i, a], plus[i, b])
        )
        upright = np.abs(axis[:, 2])
        travel = SIGN[s] * (center[:, 1] - self.origin[:, 1])
        cosine = np.clip(np.sum(axis * self.axis0, axis=1), -1.0, 1.0)
        turn = np.degrees(np.arccos(cosine))
        supported = (np.maximum(load[i, a], load[i, b]) >= CLAMP_FORCE) | (load[i, PIVOT[s]] >= CLAMP_FORCE)
        # Outbound first crosses the middle finger downwards, second upwards.
        crossing = (
            np.where((s == 1) | (s == 4), -axis[:, 2], axis[:, 2])
            >= np.where((s == 1) | (s == 4), 0.65, 0.55)
        ) & (load[i, PIVOT[s]] > CLAMP_FORCE)
        geometry = (self.crossed | crossing) & (turn >= 150.0) & (travel >= TRAVEL[s])
        facing = np.where(POSITIVE_LEFT[s], axis[:, 1] > 0.55, axis[:, 1] < -0.55)
        clean = load[i[:, None], OTHER[s]].max(axis=1) < 0.004
        qualified = (
            (clamp >= CLAMP_FORCE)
            & clean
            & facing
            & (upright <= np.where(s == 0, 0.26, 0.31))
            & ((s == 0) | geometry)
        )
        # A completed final cycle ends in a stationary pinch.
        qualified &= (s != 4) | (np.abs(v[:, 2]) <= 0.05)
        return clamp, travel, turn, supported, crossing, qualified

    def update(self, frame, center, axis, v, load, minus, plus, peak_load, low_z, overlap):
        s, i = self.stage.copy(), self.ids
        live = ~self.done
        before = self.potential.copy()
        clamp, travel, turn, supported, crossing, qualified = self.measure(
            center, axis, v, load, minus, plus
        )
        forbidden = peak_load[:, 4:].max(axis=1) >= 0.004
        # The far finger cannot support an outward or return transfer.
        forbidden |= ((s == 0) | (s == 1) | (s == 4)) & (peak_load[:, 3] >= 0.004)
        forbidden |= ((s == 2) | (s == 3)) & (peak_load[:, 0] >= 0.004)
        dropped = low_z < self.initial_z - 0.040
        bad = live & (forbidden | dropped | (overlap >= 0.25))
        self.failure[bad] = np.select(
            [dropped, forbidden], ["drop", "excluded_contact"], default="penetration"
        )[bad]
        valid = live & ~bad
        self.crossed |= valid & (s > 0) & crossing
        self.ever_crossed[i, s] |= self.crossed & valid
        self.hold = np.where(valid & qualified, self.hold + 1, 0)
        self.peak_hold[i, s] = np.maximum(self.peak_hold[i, s], self.hold)
        self.peak_turn[i, s] = np.maximum(self.peak_turn[i, s], np.where(valid & supported, turn, 0.0))
        length = np.where(s == 0, 3, HOLD_FRAMES)
        reached = valid & (self.hold >= length)
        angle = np.clip(turn / 150.0, 0.0, 1.0)
        distance = np.clip(travel / TRAVEL[s], 0.0, 1.0)
        pressure = np.clip(clamp / 0.12, 0.0, 1.0)
        # Reward a supported turn, movement into the right gap, and braking only near a real two-sided catch.
        brake = np.clip(1.0 - np.abs(v[:, 2]) / 0.18, 0.0, 1.0) * np.clip(
            1.0 - np.linalg.norm(v[:, 3:], axis=1) / 25.0, 0.0, 1.0
        )
        potential = np.where(
            s == 0,
            0.7 * pressure + 0.8 * self.hold / length,
            supported * (1.8 * angle + 1.3 * distance)
            + 0.6 * self.crossed
            + angle * distance * pressure * (1.0 + 0.8 * brake)
            + 1.5 * self.hold / length,
        )
        self.age += valid
        self.milestones[i[reached], s[reached]] = frame
        success = reached & (s == 4)
        self.done |= bad | success
        advance = reached & ~success
        self.stage[advance] += 1
        self.origin[advance] = center[advance]
        self.axis0[advance] = axis[advance]
        self.age[advance] = self.hold[advance] = 0
        self.crossed[advance] = False
        # Rebase the potential at a new stage and zero it at terminal failure.
        self.potential = np.where(advance | self.done, 0.0, potential)
        shaping = GAMMA * self.potential - before
        events = np.choose(s, [1.0, 8.0, 12.0, 10.0, 20.0]) * reached
        return np.where(live, events - 4.0 * bad, 0.0), np.where(live, shaping, 0.0)


class Controls:
    def __init__(self, env, base):
        self.env = env
        self.j = [env.joints[name] for name in JOINTS]
        self.base = np.asarray(base, dtype=np.float32)
        labels = [env.labels[k % env.nb].rsplit("/", 1)[-1] for k in env.drive.ids.numpy()]
        self.motors = np.stack(
            [
                np.flatnonzero(np.array(labels) == f"{d}_{s}_forearm_winch")
                for d in DIGITS
                for s in ("flexor", "extensor")
            ],
            axis=1,
        )
        if self.motors.shape != (env.n, 8):
            raise ValueError("Unexpected tendon motor ordering")
        self.lo = env.model.joint_limit_lower.numpy()[self.j]
        self.hi = env.model.joint_limit_upper.numpy()[self.j]
        self.scale = np.r_[np.radians([35, 30, 30, 50, 30, 50, 30, 50, 30, 50, 25]), np.full(8, 16.0)]
        self.center = np.r_[self.base[self.j], np.zeros(8)]

    def from_record(self, row):
        # Convert the archived distal target angles to their equivalent native flexor winch travel.
        # Both guide motors inherit the virtual winding before their individual signed offsets.
        cmd = np.asarray(row["joint_target_q"])
        spools = []
        for d in DIGITS:
            k = [self.env.joints[d + j] for j in ("2", "1")]
            virtual = 1000 * np.clip(self.env.drive.radius * cmd[k].sum(), 0.0, self.env.drive.stroke)
            prefix = {"LF": "little", "RF": "ring"}.get(d, "")
            spools.extend(
                [
                    virtual - float(row.get(prefix + "_flexor_payout_mm", 0.0)),
                    virtual - float(row.get(prefix + "_extensor_mm", 0.0)),
                ]
            )
        return np.clip((np.r_[cmd[self.j], spools] - self.center) / self.scale, -0.99, 0.99)

    def reset(self):
        self.previous = np.zeros((self.env.n, WIDTH))
        self.env.drive.travel_offsets.zero_()

    def apply(self, actions, *, time_fraction=1.0):
        dest = self.center + self.scale * actions
        prev = self.center + self.scale * self.previous
        per_frame = np.r_[np.full(len(JOINTS), np.radians(260) / FPS), np.full(8, 80.0 / FPS)]
        limit = per_frame * np.asarray(time_fraction)[..., None]
        value = prev + np.clip(dest - prev, -limit, limit)
        value[:, : len(JOINTS)] = np.clip(value[:, : len(JOINTS)], self.lo, self.hi)
        cmd = np.tile(self.base, (self.env.n, 1))
        cmd[:, self.j] = value[:, : len(JOINTS)]
        for d in DIGITS:
            cmd[:, [self.env.joints[d + "2"], self.env.joints[d + "1"]]] = 0.0
        offsets = np.zeros(self.motors.size, np.float32)
        offsets[self.motors] = 0.001 * value[:, len(JOINTS) :]
        self.env.drive.travel_offsets.assign(offsets)
        self.previous = (value - self.center) / self.scale
        return cmd


def observation(route, center, axis, v, loads, minus, plus, previous):
    return np.clip(
        np.column_stack(
            (
                np.eye(5)[route.stage],
                np.minimum(route.age / (FPS * 1.8), 1.0),
                (center - [0.145, 0.0, 0.012]) / 0.035,
                (center - route.origin) / 0.025,
                axis,
                v[:, :3] / 0.22,
                v[:, 3:] / 15.0,
                np.tanh(5 * loads[:, :4]),
                np.tanh(6 * minus[:, :4]),
                np.tanh(6 * plus[:, :4]),
                route.crossed,
                route.hold / HOLD_FRAMES,
                previous,
            )
        ),
        -5.0,
        5.0,
    ).astype(np.float32)


def policy(torch, nobs):
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.knots = torch.nn.Parameter(torch.zeros(5, KNOTS, WIDTH))
            self.body = torch.nn.Sequential(
                torch.nn.Linear(nobs, 96), torch.nn.Tanh(), torch.nn.Linear(96, 64), torch.nn.Tanh()
            )
            self.actor = torch.nn.Linear(64, WIDTH)
            self.critic = torch.nn.Linear(64, 1)
            self.log_std = torch.nn.Parameter(torch.full((WIDTH,), -2.9))
            torch.nn.init.zeros_(self.actor.weight)
            torch.nn.init.zeros_(self.actor.bias)

        def forward(self, x):
            stage = x[:, :5].argmax(dim=1)
            t = x[:, 5] * (KNOTS - 1)
            k = t.long().clamp(0, KNOTS - 1)
            mu = torch.lerp(
                self.knots[stage, k], self.knots[stage, (k + 1).clamp(max=KNOTS - 1)], (t - k)[:, None]
            )
            hidden = self.body(x)
            return torch.distributions.Normal(
                mu + self.actor(hidden), self.log_std.clamp(-4.0, -0.7).exp()
            ), self.critic(hidden).squeeze(1)

    return Policy()


def demonstrator_initialization(torch, net, controls, root):
    # Fit the policy only once. No stored demonstration actions are read during on-policy rollouts.
    samples = {}
    obs, labels = [], []
    for stage, name, begin in [(0, DEMO_FIRST, START_FRAME), (2, DEMO_SECOND, 0)]:
        d = json.loads((root / name / "trajectory.json").read_bytes())
        if not d["summary"]["passed"]:
            raise ValueError("A demonstration must have passed its original physical handoff test")
        rows = d["frames"][begin:]
        route = Route(
            np.array([rows[0]["coin_center_palm_mm"]]) * 0.001, np.array([rows[0]["face_axis_palm"]]), stage
        )
        previous = controls.from_record(rows[0])[None, :]
        for j, (a, b) in enumerate(itertools.pairwise(rows)):
            pos = np.array([a["coin_center_palm_mm"]]) * 0.001
            axis = np.array([a["face_axis_palm"]])
            v = np.array([a["body_qd"][controls.env.coin]])
            load, m, p = [
                np.array([[a[key][g] for g in GROUPS]])
                for key in ("group_load_N", "face_force_minus_N", "face_force_plus_N")
            ]
            if j:
                route.update(
                    j,
                    pos,
                    axis,
                    v,
                    load,
                    m,
                    p,
                    load,
                    pos[:, 2],
                    np.array([max(a["shell_overlap_mm"].values())]),
                )
            if route.done[0] or route.stage[0] > (1 if stage == 0 else 2):
                break
            target = controls.from_record(b)
            obs.append(observation(route, pos, axis, v, load, m, p, previous)[0])
            labels.append(target)
            samples.setdefault((int(route.stage[0]), int(min(route.age[0], KNOTS - 1))), []).append(target)
            previous = target[None, :]
    with torch.no_grad():
        for s in range(3):
            keys = sorted(k for phase, k in samples if phase == s)
            if not keys:
                raise ValueError(f"No eligible demonstration commands for stage {s}")
            ys = np.array([np.mean(samples[s, k], axis=0) for k in keys])
            net.knots[s].copy_(
                torch.from_numpy(
                    np.arctanh(np.stack([np.interp(np.arange(KNOTS), keys, y) for y in ys.T], axis=1))
                )
            )
        # Reverse commands are an initial guess only. All reverse rewards come from fresh dynamics.
        for back, forward in ((3, 2), (4, 1)):
            end = max(k for phase, k in samples if phase == forward)
            net.knots[back].copy_(net.knots[forward, (end - torch.arange(KNOTS)).clamp(min=0)])
    x = torch.tensor(np.asarray(obs))
    y = torch.tensor(np.array(labels), dtype=torch.float32)
    opt = torch.optim.Adam([*net.body.parameters(), *net.actor.parameters()], lr=0.0004)
    for _ in range(70):
        dist, _ = net(x)
        loss = (torch.tanh(dist.mean) - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {
        "trajectories": [DEMO_FIRST, DEMO_SECOND],
        "samples": len(obs),
        "action_rmse": float(loss.detach().sqrt()),
    }


def min_force(env, a, b, positive_left):
    if positive_left:
        return np.minimum(env.positive[:, a], env.negative[:, b])
    return np.minimum(env.negative[:, a], env.positive[:, b])


def rollout(
    env, record, controls, net, torch, starts, explore, shaped, record_video=False, curriculum=None, entry=0,
    *, handoff_policy=None, snapshots=None
):
    first = curriculum[entry] if entry else record["frames"][START_FRAME]
    start_pair = PAIR[max(0, entry - 1)]
    controls.reset()
    if snapshots is None:
        direction = place_coin(env, first, starts, pair=tuple(DIGITS[i] for i in start_pair))
        controls.previous[:] = controls.from_record(first)
    else:
        if entry or handoff_policy is None:
            raise ValueError("Measured snapshots require a handoff policy and no isolated-entry override")
        direction = np.full(env.n, -1.)
        handoff_policy.restore(env, controls, snapshots)
    confirmed = np.full(env.n, entry == 0)
    start_streak = np.zeros(env.n, int)
    center, axis = measurements(env)
    route = Route(center, axis, stage=entry)
    if handoff_policy is not None:
        handoff_policy.begin(env, route, snapshots)
    initial_overlap = env.shell_overlap_series([{"body_q": q} for q in env.q])
    route.done = initial_overlap >= 0.25
    route.failure[route.done] = "penetration"
    xyz = env.q[:, env.coin, :3].copy()
    start_y = center[:, 1].copy()
    total = np.zeros(env.n)
    components = np.zeros((env.n, 3))
    actions_used = np.zeros(env.n, int)
    tape = []
    histories = [[] for _ in starts] if record_video else None

    def log(frame, command, overlap, peaks, low):
        rows = capture(env, frame / FPS, command, xyz, start_y, direction, ["grip"] * env.n)
        for i, row in enumerate(rows):
            if frame > actions_used[i]:
                continue
            row.update(
                cycle_stage=int(route.stage[i]),
                cycle_milestones=route.milestones[i].tolist(),
                cycle_hold_s=max(0, int(route.hold[i]) - 1) / FPS,
                cycle_done=bool(route.done[i]),
                cycle_failure=str(route.failure[i]),
                policy_action=controls.previous[i].tolist(),
                face_axis_palm=axis[i].tolist(),
                coin_center_palm_mm=(1000 * center[i]).tolist(),
                peak_window_N=peaks[i].tolist(),
                min_window_height_mm=1000 * low[i],
                face_force_minus_N=dict(zip(GROUPS, env.negative[i].tolist())),
                face_force_plus_N=dict(zip(GROUPS, env.positive[i].tolist())),
                shell_overlap_mm={"maximum": float(overlap[i])},
            )
            histories[i].append(row)

    if record_video:
        log(0, np.tile(controls.base, (env.n, 1)), initial_overlap, env.load, center[:, 2])
    horizon = min(env.horizon, 48) if entry else env.horizon
    for frame in range(1, horizon + 1):
        live = ~route.done
        if not live.any():
            break
        v = env.qd[:, env.coin]
        x = torch.from_numpy(
            observation(route, center, axis, v, env.load, env.negative, env.positive, controls.previous)
        )
        with torch.no_grad():
            dist, value = net(x)
            raw = dist.sample() if explore else dist.mean
            action = torch.tanh(raw).numpy()
            logp = dist.log_prob(raw).sum(-1)
        if handoff_policy is not None:
            action = handoff_policy.act(env, route, x, action, live, center, axis)
        last = controls.previous.copy()
        commanded = np.where(live[:, None], action, last)
        fast = live & (route.stage == 2) if getattr(handoff_policy, "fast_reflex", False) else None
        if fast is not None and fast.any():
            cmd = controls.apply(commanded, time_fraction=np.where(fast, 0.25, 1.0))
        else:
            cmd = controls.apply(commanded)
        loads = []
        low = center[:, 2].copy()
        for window in range(4):
            if window and fast is not None and fast.any():
                target = handoff_policy.reflex_target(env, center, axis, commanded, fast)
                cmd = controls.apply(target, time_fraction=np.where(fast, 0.25, 0.0))
            env.advance(cmd, control_divisions=4)
            center, axis = measurements(env)
            low = np.minimum(low, center[:, 2])
            loads.append((env.load, env.up, env.negative, env.positive))
        peaks = np.maximum.reduce([a[0] for a in loads])
        env.load, env.up, env.negative, env.positive = (np.mean(col, axis=0) for col in zip(*loads))
        overlap = env.shell_overlap_series([{"body_q": q} for q in env.q])
        if entry:
            a, b = start_pair
            correct = (min_force(env, a, b, POSITIVE_LEFT[entry - 1]) >= CLAMP_FORCE) & (
                abs(axis[:, 2]) <= 0.31
            )
            start_streak = np.where(correct, start_streak + 1, 0)
            confirmed |= start_streak >= 2
        old_potential = route.potential.copy()
        events, potential = route.update(
            frame,
            center,
            axis,
            env.qd[:, env.coin],
            env.load,
            env.negative,
            env.positive,
            peaks,
            low,
            overlap,
        )
        if entry:
            route.crossed &= confirmed
            route.hold[~confirmed] = 0
            invalid = live & ~route.done & ~confirmed & (frame >= 6)
            route.failure[invalid] = "unverified_start"
            route.done |= invalid | (route.milestones[:, entry] > 0)
            events[invalid] -= 4.0
        # At both task and time boundaries there is no successor potential.
        terminal = route.done | (frame == horizon)
        potential[terminal & live] = -old_potential[terminal & live]
        effort = -0.03 * np.square(controls.previous - last).mean(axis=1) * live
        comp = np.column_stack([events, potential, effort])
        components += comp
        reward = events + shaped * potential + effort
        if handoff_policy is not None:
            handoff_policy.observe(route, center, axis, env, events, effort, live)
        total += reward
        actions_used += live
        if explore:
            tape.append((x, raw, logp, value, reward.copy(), live.copy(), route.done.copy()))
        if record_video:
            log(frame, cmd, overlap, peaks, low)
    trials = [
        {
            "entry_stage": entry,
            "entry_confirmed": bool(confirmed[i]),
            "milestone_frames": route.milestones[i].tolist(),
            "outward": bool(not entry and snapshots is None and route.milestones[i, 2]),
            "cycle": bool(not entry and snapshots is None and route.milestones[i, 4]),
            "failure": str(
                route.failure[i]
                or (
                    "auxiliary_hold"
                    if entry and route.milestones[i, entry]
                    else "cycle"
                    if route.milestones[i, 4]
                    else "timeout"
                )
            ),
            "frames": int(actions_used[i]),
            "peak_turn_deg": route.peak_turn[i].tolist(),
            "peak_hold_frames": route.peak_hold[i].tolist(),
            "crossed": route.ever_crossed[i].tolist(),
            "reward": float(total[i]),
            "reward_terms": components[i].tolist(),
        }
        for i in range(env.n)
    ]
    return trials, tape, histories


def learn(torch, net, opt, tape):
    x, raw, logp, val, reward, live, done = zip(*tape)
    v = torch.stack(val)
    rewards = torch.tensor(np.array(reward), dtype=torch.float32)
    alive = torch.from_numpy(np.asarray(live))
    cont = torch.from_numpy(~np.asarray(done))
    adv = torch.zeros_like(v)
    tail = torch.zeros_like(v[0])
    # Finite-horizon retrieval task: timeout has zero bootstrap.
    for t in reversed(range(len(v))):
        vn = v[t + 1] if t + 1 < len(v) else torch.zeros_like(v[t])
        delta = rewards[t] + GAMMA * vn * cont[t] - v[t]
        tail = adv[t] = (delta + GAMMA * 0.95 * cont[t] * tail) * alive[t]
    ret = (adv + v)[alive]
    a = adv[alive]
    a = (a - a.mean()) / (a.std(unbiased=False) + 1e-6)
    x, raw, lp = (torch.stack(col)[alive] for col in (x, raw, logp))
    kl = 0.0
    for _ in range(5):
        for ids in torch.randperm(len(x)).split(128):
            dist, pred = net(x[ids])
            ratio = (dist.log_prob(raw[ids]).sum(-1) - lp[ids]).exp()
            loss = (
                -torch.minimum(ratio * a[ids], ratio.clamp(0.8, 1.2) * a[ids]).mean()
                + 0.25 * (pred - ret[ids]).square().mean()
                - 0.0002 * dist.entropy().sum(-1).mean()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
        with torch.no_grad():
            d = net(x)[0].log_prob(raw).sum(-1) - lp
            kl = float((d.exp() - 1.0 - d).mean())
        if kl > 0.035:
            break
    return {"decisions": len(x), "approx_kl": kl}


def summarize(trials):
    flags = np.array([np.array(r["milestone_frames"]) > 0 for r in trials])
    return {
        "n": len(trials),
        "milestones": flags.sum(0).tolist(),
        "middle_cross": sum(r["crossed"][1] for r in trials),
        "mean_first_turn": float(np.mean([r["peak_turn_deg"][1] for r in trials])),
        "mean_reward": float(np.mean([r["reward"] for r in trials])),
        "mean_terms": np.mean([r["reward_terms"] for r in trials], axis=0).tolist(),
        "mean_seconds": float(np.mean([r["frames"] for r in trials]) / FPS),
        "failures": {
            k: sum(r["failure"] == k for r in trials) for k in sorted({t["failure"] for t in trials})
        },
    }


def audit_record(path):
    """Re-score one full physics replay directly from transforms and the logged physical contact windows."""
    d = json.loads(path.read_bytes())
    rows = d["frames"]
    if not d["settings"].get("full_cycle_ppo") or not np.allclose(
        [r["t"] for r in rows], np.arange(len(rows)) / FPS
    ):
        raise ValueError("Expected a continuous, full-start PPO recording")
    labels = [x.rsplit("/", 1)[-1] for x in d["body_labels"]]
    q = np.array([r["body_q"] for r in rows])
    if not np.all(np.isfinite(q)) or not np.allclose(np.linalg.norm(q[:, :, 3:], axis=2), 1.0, atol=2.0e-4):
        raise ValueError("Invalid rigid-body frame")
    palm = q[:, labels.index("WR2_Link")]
    coin = q[:, labels.index("training_coin")]
    inv = Rotation.from_quat(palm[:, 3:]).inv()
    centers = inv.apply(coin[:, :3] - palm[:, :3]) * 1000.0
    axes = (inv * Rotation.from_quat(coin[:, 3:])).apply([0.0, 0.0, 1.0])
    if not np.allclose(centers, [r["coin_center_palm_mm"] for r in rows], atol=1.0e-4) or not np.allclose(
        axes, [r["face_axis_palm"] for r in rows], atol=1.0e-5
    ):
        raise ValueError("Coin-palm transforms differ from recorded measurements")
    stage = ref = streak = 0
    crossings = False
    milestones = [0] * 5
    reason = "penetration" if rows[0]["shell_overlap_mm"]["maximum"] >= 0.25 else "timeout"
    if reason == "penetration" and len(rows) != 1:
        raise ValueError("Invalid initial overlap did not terminate the replay")
    for i, row in enumerate(rows[1:], 1):
        peak = row["peak_window_N"]
        if row["min_window_height_mm"] < centers[0, 2] - 40.0:
            reason = "drop"
        elif max(peak[4:] + [peak[3 if stage in (0, 1, 4) else 0]]) >= 0.004:
            reason = "excluded_contact"
        elif row["shell_overlap_mm"]["maximum"] >= 0.25:
            reason = "penetration"
        else:
            load = row["group_load_N"]
            axis = axes[i]
            left, right = [DIGITS[k] for k in PAIR[stage]]
            af, bf = (
                ("face_force_plus_N", "face_force_minus_N")
                if stage in (1, 3)
                else ("face_force_minus_N", "face_force_plus_N")
            )
            grip = min(row[af][left], row[bf][right]) >= CLAMP_FORCE
            clean = all(f < 0.004 for k, f in load.items() if k not in (left, right))
            facing = axis[1] > 0.55 if stage in (1, 3) else axis[1] < -0.55
            if stage:
                orient = -axis[2] if stage in (1, 4) else axis[2]
                crossings |= (
                    orient >= (0.65 if stage in (1, 4) else 0.55)
                    and load[DIGITS[PIVOT[stage]]] > CLAMP_FORCE
                )
                traveled = (centers[i, 1] - centers[ref, 1]) * (1 if stage >= 3 else -1)
                geometry = (
                    crossings
                    and axes[ref] @ axis <= np.cos(np.deg2rad(150))
                    and traveled >= 1000 * TRAVEL[stage]
                )
            else:
                geometry = True
            slow = stage != 4 or abs(row["body_qd"][labels.index("training_coin")][2]) <= 0.05
            held = (
                grip
                and clean
                and facing
                and geometry
                and slow
                and abs(axis[2]) <= (0.31 if stage else 0.26)
            )
            streak = streak + 1 if held else 0
            if streak >= (HOLD_FRAMES if stage else 3):
                milestones[stage] = i
                if stage == 4:
                    reason = "cycle"
                else:
                    stage += 1
                    ref = i
                    streak = 0
                    crossings = False
        if milestones != row["cycle_milestones"] or stage != row["cycle_stage"]:
            raise ValueError(f"Milestone differs at frame {i}")
        if reason != "timeout" and i != len(rows) - 1:
            raise ValueError("The recording continued past termination")
    summary = d["summary"]
    if (
        milestones != summary["milestone_frames"]
        or reason != summary["failure"]
        or summary["frames"] != len(rows) - 1
    ):
        raise ValueError("Independent physical score differs from the saved result")
    return {"frames": len(rows), "milestones": milestones, "outcome": reason}


def validation_rank(score):
    steps = score["milestones"]
    return steps[4], steps[2], steps[1], score["middle_cross"], score["mean_first_turn"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", type=Path, default=ROOT / "outputs/coin_validation")
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--audit",
        type=Path,
        help="Verify a saved full-episode trajectory from body transforms and contact measures",
    )
    ap.add_argument("--torch-site", type=Path)
    ap.add_argument("--worlds", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=180)
    ap.add_argument(
        "--batches",
        type=int,
        default=5,
        help="Batches per reward arm per round; repeat full, outward, return, return, full",
    )
    ap.add_argument("--seed", type=int, default=917303)
    ap.add_argument("--validation-seed", type=int, default=917317)
    ap.add_argument("--test-seed", type=int, default=917333)
    ap.add_argument("--evaluate", type=Path)
    ap.add_argument(
        "--resume", action="store_true", help="Resume the two training arms in the same run directory"
    )
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="Evaluate the selected checkpoint on two independent test batches",
    )
    args = ap.parse_args()
    if args.audit:
        print(json.dumps(audit_record(args.audit)))
        return
    if not args.output:
        ap.error("Supply --output for a run")
    if (
        args.worlds < 2
        or args.horizon < 60
        or args.batches < 1
        or len({args.seed, args.validation_seed, args.test_seed, args.test_seed + 1}) != 4
    ):
        ap.error("Choose distinct seeds, at least 2 worlds, 60 frames and one training batch")
    if args.validate_only != bool(args.evaluate):
        ap.error("Use --evaluate PATH with --validate-only")
    args.windowed_load = args.measure_faces = True
    args.deterministic = False
    args.triangle_capacity_per_world = 4096
    args.substeps = 64
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        cleanup.callback(os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f"Training or evaluation is already running in {root}")
        run(args, ap, root)


def run(args, ap, root):
    if args.resume and (args.evaluate or not (root / "report.json").exists()):
        ap.error("--resume needs an existing training report")
    if not args.resume and (root / "report.json").exists():
        ap.error("Choose a fresh output directory to preserve previous results")
    torch = load_torch(args.torch_site)
    torch.manual_seed(args.seed)
    wp.config.kernel_cache_dir = str(ROOT / ".runtime/warp_cache")
    wp.config.enable_backward = False
    record = json.loads((args.sources / DEMO_FIRST / "trajectory.json").read_bytes())
    second = json.loads((args.sources / DEMO_SECOND / "trajectory.json").read_bytes())
    if not record["summary"]["passed"] or not second["summary"]["passed"]:
        raise ValueError("Curriculum requires measured successful clamp poses")
    curriculum = {2: record["frames"][-1], 3: second["frames"][-1], 4: record["frames"][-1]}
    rng = np.random.default_rng(args.seed)
    starts = lambda seed: perturbations(np.random.default_rng(seed), args.worlds, 0.18, 0.35)
    val_starts = starts(args.validation_seed)

    def save_eval(label, net, offsets, shaped=True, keep=False):
        folder = root / label
        # Reuse only an already committed held-out evaluation of these weights and starts.
        digest = hashlib.sha256()
        for tensor in net.state_dict().values():
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        fingerprint = digest.hexdigest()
        if args.resume and label.startswith("test_") and (folder / "evaluation.json").is_file():
            old = json.loads((folder / "evaluation.json").read_bytes())
            if (
                old.get("policy_sha256") == fingerprint
                and old["offsets"] == offsets.tolist()
                and (not keep or (folder / "trajectory.json").is_file())
            ):
                return old["summary"]
        trials, _, history = rollout(env, record, ctrl, net, torch, offsets, False, shaped, keep)
        folder.mkdir(exist_ok=True)
        stat = summarize(trials)
        if keep:

            def rank(r):
                return (
                    r["cycle"],
                    r["outward"],
                    sum(bool(v) for v in r["milestone_frames"]),
                    r["crossed"][1],
                    r["peak_turn_deg"][1],
                    r["reward"],
                )

            best = max(range(len(trials)), key=lambda i: rank(trials[i]))
            meta = {
                k: record[k]
                for k in (
                    "body_labels",
                    "coin_mass_g",
                    "coin_radius_mm",
                    "coin_bevel_mm",
                    "support_centers",
                )
            }
            write_json(
                folder / "trajectory.json",
                meta
                | {
                    "fps": FPS,
                    "frames": history[best],
                    "summary": trials[best],
                    "world": best,
                    "settings": record["settings"]
                    | {
                        "full_cycle_ppo": True,
                        "coin_bridge": False,
                        "continuous_route": False,
                        "knuckle_roll": False,
                    },
                },
            )
        write_json(
            folder / "evaluation.json",
            {"summary": stat, "offsets": offsets.tolist(), "trials": trials, "policy_sha256": fingerprint},
        )
        print(label, json.dumps(stat), flush=True)
        return stat

    with wp.ScopedDevice("cuda:0"):
        env = CoinPhysics(args, record)
        ctrl = Controls(env, record["frames"][START_FRAME]["joint_target_q"])
        # Observation dimension follows the physical state builder.
        dimension = 5 + 1 + 3 + 3 + 3 + 6 + 12 + 2 + WIDTH
        net = policy(torch, dimension)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        logs = {
            "config": config,
            "actions": ACTIONS,
            "rounds": [],
            "physics_resets_per_episode": 1,
            "stages": ["FF/MF start", "MF/RF", "RF/LF outward", "MF/RF return", "FF/MF return"],
        }
        if args.evaluate:
            saved = torch.load(args.evaluate, weights_only=True, map_location="cpu")
            if (saved["format"], saved["actions"]) != (FORMAT, list(ACTIONS)):
                raise ValueError("Unexpected policy format")
            net.load_state_dict(saved["network"])
        else:
            sparse = policy(torch, dimension)

            def checkpoint(model, path, k):
                save_checkpoint(
                    torch,
                    {"format": FORMAT, "actions": list(ACTIONS), "network": model.state_dict(), "round": k},
                    path,
                )

            opt = [torch.optim.Adam(m.parameters(), lr=0.00018) for m in (net, sparse)]
            restart_path = root / "restart.pt"
            pending = [[], []]
            if args.resume:
                logs = json.loads((root / "report.json").read_bytes())
                for key in (
                    "sources",
                    "worlds",
                    "horizon",
                    "batches",
                    "seed",
                    "test_seed",
                    "validation_seed",
                    "triangle_capacity_per_world",
                    "substeps",
                    "deterministic",
                ):
                    if config[key] != logs["config"][key]:
                        ap.error(f"Resume requires matching {key}")
                if "contact_capacity" in logs and "held_out_trained" in logs:
                    print("Already evaluated", root / "report.json")
                    return
                if list(ACTIONS) != logs["actions"]:
                    raise ValueError("Cannot resume an incompatible action interface")
                k = len(logs["rounds"])
                # The round report is the commit point, even if a previous process refreshed
                # a best-weight alias just before an interruption.
                for alias, field, arm in (
                    ("policy.pt", "best_round", "shaped"),
                    ("control.pt", "best_control_round", "sparse"),
                    ("trained.pt", "best_trained_round", "shaped"),
                ):
                    if field not in logs:
                        continue
                    chosen = logs[field]
                    source = root / f"round_{chosen:02}_{arm}/policy.pt" if chosen else root / "initial.pt"
                    selected = torch.load(source, weights_only=True, map_location="cpu")
                    if selected["round"] != chosen:
                        raise ValueError(f"Committed checkpoint round disagrees for {alias}")
                    save_checkpoint(torch, selected, root / alias)
                saved = (
                    torch.load(restart_path, weights_only=True, map_location="cpu")
                    if restart_path.is_file()
                    else None
                )
                if saved:
                    if saved["round"] not in (k, k + 1) or saved["round"] < 1:
                        raise ValueError("Training snapshot and report disagree on the round")
                    if saved["round"] == k and len(saved["updates"][0]) != args.batches:
                        raise ValueError("Last committed round has an incomplete snapshot")
                    for model, optim, weights, state in zip(
                        (net, sparse), opt, saved["models"], saved["optimizers"], strict=True
                    ):
                        model.load_state_dict(weights)
                        optim.load_state_dict(state)
                    if saved["round"] == k + 1:
                        pending = saved["updates"]
                    rng.bit_generator.state = saved["rng"]
                else:
                    for arm, model in (("shaped", net), ("sparse", sparse)):
                        path = root / f"round_{k:02}_{arm}/policy.pt" if k else root / "initial.pt"
                        model.load_state_dict(
                            torch.load(path, weights_only=True, map_location="cpu")["network"]
                        )
                    for row in logs["rounds"]:
                        for u in row["updates"][0]:
                            if int(rng.integers(2**31)) != u["seed"]:
                                raise ValueError("Round seeds differ from the saved run")
                    progress_path = root / "progress.json"
                    old = json.loads(progress_path.read_bytes()) if progress_path.is_file() else {}
                    discarded = len(old["batches"][0]) if old.get("round") == k + 1 else 0
                    if discarded:
                        write_json(root / f"interrupted_round_{k + 1:02}.json", old)
                    logs.setdefault("recovery", []).append(
                        {"after_round": k, "replayed_pairs": discarded, "adam": "initialized for both arms"}
                    )
                    write_json(root / "report.json", logs)
                print("Resuming", k + 1, "completed batch pairs", len(pending[0]), flush=True)
            else:
                logs["initialization"] = demonstrator_initialization(torch, net, ctrl, args.sources)
                sparse.load_state_dict(net.state_dict())
                checkpoint(net, root / "initial.pt", 0)
                logs["initial"] = save_eval("initial", net, val_starts)
                logs.update(best_round=0, best_control_round=0)
                checkpoint(net, root / "policy.pt", 0)
                checkpoint(sparse, root / "control.pt", 0)
                write_json(root / "report.json", logs)
                k = 0
            base = logs["initial"]
            shaped_history = [base] + [row["shaped"] for row in logs["rounds"]]
            control_history = [base] + [row["sparse"] for row in logs["rounds"]]
            best = validation_rank(shaped_history[logs["best_round"]])
            best_sparse = validation_rank(control_history[logs["best_control_round"]])
            best_trained = validation_rank(shaped_history[logs["best_trained_round"]]) if k else None
            high = max(row["milestones"][4] for row in shaped_history)
            stale = logs["rounds"][-1]["stale"] if k else 0
            while stale < 3 and logs.get("stop") != "validated_candidate":
                k += 1
                updates = pending
                pending = [[], []]
                for b in range(len(updates[0]), args.batches):
                    seed = int(rng.integers(2**31))
                    offsets = starts(seed)
                    entry = (0, 2, 3, 4, 0)[b % 5]
                    for j, model in enumerate((net, sparse)):
                        torch.manual_seed(seed + 7)
                        trials, tape, _ = rollout(
                            env,
                            record,
                            ctrl,
                            model,
                            torch,
                            offsets,
                            True,
                            j == 0,
                            curriculum=curriculum,
                            entry=entry,
                        )
                        upd = learn(torch, model, opt[j], tape) | {
                            "episodes": summarize(trials),
                            "entry_stage": entry,
                            "seed": seed,
                        }
                        updates[j].append(upd)
                        print(
                            "PPO",
                            k,
                            b + 1,
                            ("shaped", "sparse")[j],
                            upd["decisions"],
                            upd["episodes"]["milestones"],
                            flush=True,
                        )
                    save_checkpoint(
                        torch,
                        {
                            "round": k,
                            "updates": updates,
                            "rng": rng.bit_generator.state,
                            "models": [model.state_dict() for model in (net, sparse)],
                            "optimizers": [o.state_dict() for o in opt],
                        },
                        restart_path,
                    )
                    write_json(root / "progress.json", {"round": k, "batches": updates})
                shaped_score = save_eval(f"round_{k:02}_shaped", net, val_starts)
                sparse_score = save_eval(f"round_{k:02}_sparse", sparse, val_starts, False)
                checkpoint(net, root / f"round_{k:02}_shaped/policy.pt", k)
                checkpoint(sparse, root / f"round_{k:02}_sparse/policy.pt", k)
                v = shaped_score["milestones"]
                key = validation_rank(shaped_score)
                if best_trained is None or key > best_trained:
                    best_trained = key
                    logs["best_trained_round"] = k
                    checkpoint(net, root / "trained.pt", k)
                sparse_key = validation_rank(sparse_score)
                if sparse_key > best_sparse:
                    best_sparse = sparse_key
                    logs["best_control_round"] = k
                    checkpoint(sparse, root / "control.pt", k)
                if key > best:
                    best = key
                    checkpoint(net, root / "policy.pt", k)
                    logs["best_round"] = k
                stale = 0 if (v[4] - high) / args.worlds >= 0.05 else stale + 1
                high = max(high, v[4])
                logs["rounds"].append(
                    {
                        "round": k,
                        "shaped": shaped_score,
                        "sparse": sparse_score,
                        "updates": updates,
                        "stale": stale,
                    }
                )
                logs["stop"] = "validation_plateau" if stale >= 3 else "running"
                write_json(root / "report.json", logs)
                from plot_coin_cycle_ppo import plot

                plot(logs, root / "learning_curve.png")
                if v[4] == args.worlds:
                    # Full validation success still requires both independent tests.
                    checks = [
                        save_eval(f"candidate_{k}_{j}", net, starts(args.test_seed + 10 * k + j))
                        for j in range(2)
                    ]
                    if all(c["milestones"][4] == args.worlds for c in checks):
                        logs["stop"] = "validated_candidate"
                        break
            net.load_state_dict(
                torch.load(root / "policy.pt", weights_only=True, map_location="cpu")["network"]
            )
        logs["held_out"] = [
            save_eval(f"test_{j + 1}", net, starts(args.test_seed + j), keep=True) for j in range(2)
        ]
        if not args.evaluate:
            for name, weight, shaping in [
                ("control", "control.pt", False),
                ("initial", "initial.pt", True),
                ("trained", "trained.pt", True),
            ]:
                if name == "trained" and logs["best_round"] == logs["best_trained_round"]:
                    logs["held_out_trained"] = logs["held_out"]
                    continue
                if name == "initial" and logs["best_round"] == 0:
                    logs["held_out_initial"] = logs["held_out"]
                    continue
                net.load_state_dict(
                    torch.load(root / weight, weights_only=True, map_location="cpu")["network"]
                )
                logs["held_out_" + name] = [
                    save_eval(
                        f"test_{name}_{j + 1}",
                        net,
                        starts(args.test_seed + j),
                        shaping,
                        keep=name in ("trained", "control"),
                    )
                    for j in range(2)
                ]
                write_json(root / "report.json", logs)
        logs["contact_capacity"] = {
            "limit": env.triangle_capacity,
            "observed": env.capacity_peak.numpy().tolist(),
        }
        write_json(root / "report.json", logs)


if __name__ == "__main__":
    main()
