"""Train and evaluate the Flex2 all-winch PPO on the dorsal roll and palmar return task."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from coin_first_handoff_ppo import load_torch
from coin_rl import make_policy
from coin_roll_loop_verify import evaluate, anatomy
from coin_winch_task import Task, OUTPUT, REFERENCE, ROOT, measurements

FORMAT = "flex2.full_winch.ppo.v1"


def winch_policy(torch, width, reference_length, phases=0, anchored=False, phase_window=0):
    core = make_policy(torch, width, 19)
    if not phases:
        return core

    class PhasePolicy(torch.nn.Module):
        """Phase-indexed tendon feedforward and PPO observation feedback."""

        def __init__(self):
            super().__init__()
            self.core = core
            self.timing = torch.nn.Parameter(torch.zeros((phases, 19)), requires_grad=not anchored)
            if anchored:
                self.register_buffer("reference_obs", torch.zeros((phases, width)))

        def forward(self, x):
            dist, value = self.core(x)
            phase = torch.round(x[:, -3] * reference_length).long().clamp(min=0)
            bias = self.timing[phase.clamp(max=phases - 1)] * (phase < phases)[:, None]
            correction = dist.mean
            if anchored and phase_window:
                # Contact and face normal identify whether the handoff leads or lags the nominal clock.
                # Interpolate adjacent demonstrations only when their sensor match improves.
                here = phase.clamp(max=phases - 1)
                offsets = torch.arange(-phase_window, phase_window + 1, device=x.device)
                neighbors = (here[:, None] + offsets).clamp(0, phases - 1)
                ref = self.reference_obs[neighbors]
                err = (x[:, None, :] - ref).abs()
                distance = (
                    err[:, :, 49:52].mean(2)
                    + 0.65 * err[:, :, 52:59].mean(2)
                    + 0.3 * err[:, :, 46:49].mean(2)
                    + 0.12 * err[:, :, :23].mean(2)
                )
                nearest = distance.argmin(1, keepdim=True)
                best = neighbors.gather(1, nearest).squeeze(1)
                improvement = distance[:, phase_window] - distance.gather(1, nearest).squeeze(1)
                mix = (0.65 * improvement / (0.018 + distance[:, phase_window])).clamp(0, 0.65)
                bias = bias + ((phase < phases) * mix)[:, None] * (self.timing[best] - bias)
            if anchored:
                deviation = (x - self.reference_obs[phase.clamp(max=phases - 1)]).abs().amax(dim=1)
                gain = ((deviation - 0.0001) / 0.06).clamp(0.0, 1.0)
                correction = correction * torch.where(phase < phases, gain, 1.0)[:, None]
            return torch.distributions.Normal(
                correction + bias, self.core.log_std.clamp(-6.0, 0.3).exp()
            ), value

    return PhasePolicy()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def trial(task, torch, net, args, seed, *, train=False, offset=0.0, prefix=0, horizon=845, save=False):
    e = task.env
    target_loops = getattr(args, "target_loops", 3)
    repeat = getattr(args, "repeat_tail", None)
    task.policy_frame = None
    motor_rollin = train and prefix > 0 and getattr(args, "tendon_curriculum", False)
    motion = getattr(args, "motion_reward", False)
    if motor_rollin:
        # Bring every hidden mechanical state, including cable play, load and coin velocity, through the prefix.
        x = task.reset(seed)
        noise = np.random.default_rng(seed).uniform(-1, 1, (e.n, 19)) * float(offset) / task.action_mm
        last_dv = None
        cached = getattr(task, "rollin_states", {})
        start = max((i for i in cached if i <= prefix - 2), default=0)
        if start:
            x = task.restore_rollin(start, cached[start])
        for tick in range(start, prefix):
            base = task.rollin_action[tick]
            cmd = np.broadcast_to(base, (e.n, 19))
            if tick >= prefix - 2:
                cmd = np.clip(cmd + noise, -1.0, 1.0)
            old_v = task.velocity
            x, _ = task.step(cmd)
            last_dv = task.velocity - old_v
            if hasattr(task, "rollin_states") and tick + 1 <= prefix - 2 and tick + 1 not in cached:
                cached[tick + 1] = task.capture_rollin()
    else:
        x = task.reset(seed, offset)
        last_dv = None
    initial_c, initial_a = measurements(e)
    initial_c = initial_c.astype(float) * 1000
    initial_anatomy = [anatomy(q, task.ids) for q in e.q]
    last = e.q[:, e.coin].copy()
    last_local = initial_c.copy()
    n = e.n
    live = np.ones(n, bool)
    if save and not train and np.all(np.asarray(offset) == 0):
        # The nominal episode has identical initial states, policy and deterministic dynamics.
        live[1:] = False
    audit_rows = [[] for _ in range(n)]
    events = np.zeros(n, int)
    qualified = np.zeros(n, int)
    best_hold = np.zeros(n, int)
    opposed_peak = np.zeros(n)
    tension_peak = np.zeros(n)
    torque_peak = np.zeros(n)
    force_peak = np.zeros(n)
    archive = []
    steps = np.zeros(n, int)
    tape = []
    last_reward = np.zeros(n)
    result = [None] * n
    previous_event = np.zeros(n, int)
    restarts = np.zeros(n, int)
    finger = [i for i, name in enumerate(task.names) if not name.startswith("WR")]
    for k in range(1, horizon + 1):
        obs = torch.from_numpy(x)
        with torch.no_grad():
            dist, val = net(obs)
            raw = dist.sample() if train else dist.mean
            action = raw.tanh().numpy()
            lp = dist.log_prob(raw).sum(-1)
        active = live.copy()
        old_v = task.velocity
        x, delta = task.step(action)
        dv = task.velocity - old_v
        c, a = measurements(e)
        f = min(task.frame, len(task.ref) - 1)
        loads = e.load
        neg = e.negative
        pos = e.positive
        grip = np.minimum(neg[:, 0], pos[:, 1]) if initial_a[0, 1] < 0 else np.minimum(pos[:, 0], neg[:, 1])
        opp = np.maximum(np.minimum(neg[:, :3], pos[:, 1:4]), np.minimum(pos[:, :3], neg[:, 1:4]))
        guide = getattr(task, "reward_guide", None)
        target = guide if guide is not None and task.frame < len(guide.centers) else task
        f = min(task.frame, len(target.centers) - 1)
        ref_j = min(prefix, len(target.centers) - 1)
        refpos = target.centers[f] - target.centers[ref_j] + initial_c * 0.001
        error = np.linalg.norm((c - refpos) * 1000, axis=1)
        align = np.clip(np.sum(a * target.axes[f], axis=1), -1.0, 1.0)
        # Match the phase-specific support pattern. Include the thumb during the palmar return.
        support = np.minimum(loads[:, :5] / 0.06, 1.0)
        ref_support = np.minimum(target.loads[f, :5] / 0.06, 1.0)
        force_error = np.mean(np.abs(support - ref_support), axis=1)
        reward = (
            1.4 * np.exp(-error / 12)
            + 1.6 * align
            - 1.1 * force_error
            - 0.045 * np.minimum(error, 80.0)
            - 16 * delta
        )
        if motion:
            # Values are measured from the hand after integration (30 Hz). Cap the
            # cost of a single contact impact so that acquiring the coin still pays.
            accel = np.sqrt(np.mean((30 * dv[:, finger]) ** 2, axis=1))
            jerk = (
                np.zeros(n)
                if last_dv is None
                else np.sqrt(np.mean((900 * (dv[:, finger] - last_dv[:, finger])) ** 2, axis=1))
            )
            reversal = np.where(
                old_v[:, finger] * task.velocity[:, finger] < 0,
                np.minimum(abs(old_v[:, finger]), abs(task.velocity[:, finger])),
                0,
            ).mean(axis=1)
            reward -= (
                0.20 * np.minimum(accel / 30, 3)
                + 0.40 * np.minimum(jerk / 1100, 3)
                + 0.9 * np.minimum(reversal, 1)
                + 0.12 * np.minimum(delta * 1000 / 4, 3)
            )
        last_dv = dv
        if 10 < f < 47 and not motion:
            # Opposite coin normals are distinct stages of the same half turn.
            # Pay for crossing over the loaded middle finger and acquiring the receiver.
            reward += 2.0 * np.minimum(1.0, loads[:, 1] / 0.035) * np.clip(-a[:, 2], 0, 1)
            reward += 2.0 * np.minimum(1.0, opp[:, 1] / 0.035) * np.clip(a[:, 1], 0, 1)
        if 47 <= f <= 81 and not motion:
            reward += 2.0 * np.minimum(1.0, loads[:, 2] / 0.035) * np.clip(a[:, 2], 0, 1)
            reward += 2.0 * np.minimum(1.0, opp[:, 2] / 0.035) * np.clip(-a[:, 1], 0, 1)
        reward -= 0.03 * np.maximum(loads.max(1) - 8.0, 0)
        if f <= 6:
            reward += 2.0 * np.clip(grip / 0.02, 0, 1) - 1.2 * (loads[:, 2:].max(1) >= 0.004)
        elif f < 47 and not motion:
            reward += 0.8 * np.minimum(1.0, loads[:, 1] / 0.035) + 1.3 * np.minimum(1.0, opp[:, 1] / 0.035)
        elif f < 82 and not motion:
            reward += 0.8 * np.minimum(1.0, loads[:, 2] / 0.035) + 1.3 * np.minimum(1.0, opp[:, 2] / 0.035)
        proper = (
            (grip >= 0.012) & (loads[:, 2:].max(1) < 0.004) & (abs(a[:, 2]) <= 0.26) & (abs(a[:, 1]) > 0.55)
        )
        qualified = np.where(proper & live, qualified + 1, 0)
        best_hold = np.maximum(qualified, best_hold)
        opposed_peak = np.where(active, np.maximum(opposed_peak, grip), opposed_peak)
        T, forces = task.forces()
        tension_peak = np.where(active, np.maximum(tension_peak, T.max(1)), tension_peak)
        torque_peak = np.where(active, np.maximum(torque_peak, np.abs(forces).max(1)), torque_peak)
        force_peak = np.where(active, np.maximum(force_peak, loads.max(1)), force_peak)
        steps += active
        if save:
            archive.append(
                (
                    e.q[0].copy(),
                    task.prev[0].copy(),
                    T[0].copy(),
                    forces[0].copy(),
                    *task.recorded_drive(),
                    loads[0].copy(),
                    task.live_q[0].copy(),
                    task.velocity[0].copy(),
                    action[0].copy(),
                )
            )
        if e.winch_samples is not None and not motor_rollin:
            rows = e.winch_samples.rows(k, task.ids, last, last_local)
            for w in np.flatnonzero(active):
                audit_rows[w].append(rows[w])
                report = evaluate(
                    audit_rows[w],
                    initial_c[w],
                    initial_a[w],
                    e.substeps,
                    requested_loops=target_loops,
                    initial_anatomy=initial_anatomy[w],
                )
                result[w] = report
                new = len(report["events"]) - events[w]
                if new:
                    for reached in report["events"][events[w] :]:
                        if repeat and reached["event"] == "return_FF_MF" and task.frame >= repeat[1]:
                            if task.policy_frame is None:
                                task.repeat_end = repeat[1]
                                task.policy_frame = np.full(n, min(task.frame, repeat[1] - 1))
                            task.policy_frame[w] = repeat[0]
                            restarts[w] += 1
                        reward[w] += 8.0 if reached["event"] == "initial_FF_MF" else 55.0
                        if motion:
                            elapsed = max(1, reached["frame"] - previous_event[w])
                            reward[w] += 14.0 / (1.0 + elapsed / 24.0)
                            if reached["event"] == "return_FF_MF":
                                reward[w] += 35.0 * min(3, report["certified_loops"])
                            previous_event[w] = reached["frame"]
                events[w] += new
                if report["failure"] or report["certified_loops"] >= target_loops:
                    live[w] = False
                    if report["failure"]:
                        reward[w] -= 4.0
            last = e.q[:, e.coin].copy()
            last_local = c * 1000
            if repeat and task.frame >= repeat[1]:
                if task.policy_frame is None:
                    task.repeat_end = repeat[1]
                    task.policy_frame = np.full(n, repeat[1] - 1)
                x = task.observation()
        else:
            # Exploration keeps rollouts after an imperfect initial clamp to learn recovery;
            # full-start evaluation uses the strict verifier and ends at first disqualification.
            lost = (error > 90) | (c[:, 2] < -0.068)
            reward -= 3.0 * lost
            live &= ~lost
        last_reward += np.where(active, reward, 0.0)
        if train:
            tape.append(
                (
                    obs,
                    raw,
                    lp,
                    val,
                    torch.as_tensor(reward, dtype=torch.float32),
                    torch.from_numpy(active),
                    torch.from_numpy(live.copy()),
                )
            )
        if not live.any():
            break
    scores = []
    for w, report in enumerate(result):
        scores.append(
            dict(
                world=w,
                frames=int(steps[w]),
                feedback_restarts=int(restarts[w]),
                events=[(z["event"], z["frame"]) for z in report["events"]] if report else [],
                loops=report["certified_loops"] if report else None,
                failure=report["failure"] if report else None,
                max_initial_grip_streak=int(best_hold[w]),
                max_initial_opposed_N=float(opposed_peak[w]),
                peak_active_tendon_N=float(tension_peak[w]),
                peak_abs_joint_Nm=float(torque_peak[w]),
                peak_coin_contact_N=float(force_peak[w]),
                reward=float(last_reward[w]),
            )
        )
    if save:
        pose, motor, T, tau, passive, moment, load, q, qd, action = map(np.stack, zip(*archive))
        np.savez_compressed(
            args.output / "rollout.npz",
            initial_body_q=task.initial_poses[0],
            body_q=pose,
            body_labels=e.labels,
            hand_joints=task.names,
            q_rad=q,
            qd_rad_s=qd,
            ppo_action=action,
            motor_m=motor,
            tendon_N=T,
            passive_N=passive,
            moment_arms_m=moment,
            joint_Nm=tau,
            contact_N=load,
            cable_labels=e.drive.labels,
            dof_indices=e.drive.dof_map[0],
            radius_m=e.drive.radii,
        )
        write(args.output / "frames.json", audit_rows[0])
        write(args.output / "audit.json", result[0])
    if train:
        with torch.no_grad():
            _, bootstrap = net(torch.from_numpy(x))
        return (tape, bootstrap), scores
    return tape, scores


def optimize(torch, net, opt, tape, rng, gamma=0.985, gae_lambda=0.93):
    tape, future = tape
    adv = 0.0
    xs = []
    ac = []
    lp = []
    vs = []
    ad = []
    controls = []
    axes = []
    for x, a, old, v, r, mask, alive, *influence in reversed(tape):
        adv = r + gamma * future * alive - v + gamma * gae_lambda * adv * alive
        xs.append(x[mask])
        ac.append(a[mask])
        lp.append(old[mask])
        vs.append((v + adv)[mask])
        ad.append(adv[mask])
        controls.append(influence[0][mask] if influence else torch.ones_like(mask[mask]))
        if len(influence) > 1:
            axes.append(influence[1][mask])
        future = v
    x, a, old, returns, adv = map(torch.cat, (xs, ac, lp, vs, ad))
    controls = torch.cat(controls)
    axis_mask = torch.cat(axes) if axes else None
    effective = adv[controls]
    if len(effective):
        adv = (adv - effective.mean()) / (effective.std(unbiased=False) + 1e-6)
    for _ in range(4):
        for idx in np.array_split(rng.permutation(len(adv)), max(1, len(adv) // 96)):
            d, v = net(x[idx])
            logp, ent = d.log_prob(a[idx]), d.entropy()
            if axis_mask is not None:
                logp, ent = logp * axis_mask[idx], ent * axis_mask[idx]
            ratio = (logp.sum(-1) - old[idx]).exp()
            weight = controls[idx]
            policy_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
            entropy = ent.sum(-1)
            loss = ((policy_loss - 0.001 * entropy) * weight).sum() / weight.sum().clamp_min(1)
            loss += 0.3 * torch.nn.functional.smooth_l1_loss(v, returns[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7)
            opt.step()
    return len(adv)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "evaluate"))
    p.add_argument(
        "--repeat-tail",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="After a verified return, rearm this policy segment without resetting physics.",
    )
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--backend", choices=("cpu", "vbd", "mujoco-warp"), default="cpu")
    p.add_argument("--mujoco-contacts", action=argparse.BooleanOptionalAction, default=None,
                   help="For MuJoCo Warp, use its built-in collision detection on the GPU")
    p.add_argument("--start-from-rollout", type=Path,
                   help="Use the stationary poses in an existing rollout.npz as the nominal GPU reset")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--reward-trace",
        type=Path,
        help="Measured tendon run directory to use for phase-specific training rewards",
    )
    p.add_argument(
        "--warm-trajectory",
        type=Path,
        help="Initialize learnable policy phase logits from a tendon-only demonstration",
    )
    p.add_argument("--learning-rate", type=float, default=0.00055)
    p.add_argument(
        "--exploration-std",
        type=float,
        help="Set initial Gaussian policy standard deviation in pre-tanh units",
    )
    p.add_argument(
        "--anchor-reference",
        action="store_true",
        help="Preserve nominal tendon feedforward while PPO learns feedback on deviations",
    )
    p.add_argument("--save-every", type=int, default=8)
    p.add_argument("--updates", type=int, default=48)
    p.add_argument("--worlds", type=int, default=12)
    p.add_argument("--substeps", type=int, default=32)
    p.add_argument(
        "--target-loops",
        type=int,
        default=3,
        help="Stop evaluation after this many strictly certified loops or at the first failure.",
    )
    p.add_argument("--horizon", type=int, default=900)
    p.add_argument("--batch-frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=46321)
    p.add_argument("--jitter-mm", type=float, default=0.4)
    p.add_argument("--gravity", type=float)
    p.add_argument("--action-mm", type=float)
    p.add_argument("--wrist-purchase", type=int, choices=(1, 2))
    p.add_argument(
        "--wrist-gravity-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use a measured 0.246 Nm WR1 load at Earth gravity to pre-tension the wrist winch.",
    )
    p.add_argument(
        "--pay-out",
        action="store_true",
        help="Fully pay out all active winches; passive differential cables remain engaged.",
    )
    p.add_argument(
        "--nominal-only", action="store_true", help="Evaluate only the unperturbed full-start episode."
    )
    p.add_argument(
        "--cut-cables",
        action="store_true",
        help="Disconnect all active tendons while retaining spool commands and the passive differential.",
    )
    p.add_argument(
        "--phase-window",
        type=int,
        help="Sensor-based phase correction radius in control frames (0 disables).",
    )
    p.add_argument(
        "--stroke-alpha", type=float, help="Applied spool command filter at 30 Hz (1 passes through)."
    )
    p.add_argument(
        "--motion-reward",
        action="store_true",
        help="Reward faster certified stages and repeat laps; penalize finger acceleration, jerk, reversals and spool travel.",
    )
    p.add_argument("--strict-train", action="store_true")
    p.add_argument(
        "--tendon-curriculum",
        action="store_true",
        help="Alternate full starts with continuously integrated tendon roll-ins to each recorded handoff.",
    )
    p.add_argument(
        "--torch-site", type=Path, default=ROOT.parents[1] / "newton_f/.venv/lib/python3.12/site-packages"
    )
    args = p.parse_args()
    if (
        args.worlds < 1
        or args.substeps < 16
        or args.substeps % 16
        or args.target_loops < 1
        or args.horizon < 1
        or args.batch_frames < 1
        or args.updates < 1
    ):
        p.error("Worlds and horizons must be positive and substeps a positive multiple of 16")
    args.all_winch = True
    args.windowed_load = True
    args.measure_faces = True
    args.deterministic = True
    args.triangle_capacity_per_world = 16384
    args.trace_substeps = args.mode == "evaluate" or args.strict_train
    args.output.mkdir(parents=True, exist_ok=True)
    torch = load_torch(args.torch_site)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu") if args.checkpoint else {}
    if args.mujoco_contacts is None:
        args.mujoco_contacts = args.backend == 'mujoco-warp' and ck.get('mujoco_contacts', False)
    if args.mujoco_contacts and args.backend != 'mujoco-warp':
        p.error('--mujoco-contacts applies to the MuJoCo Warp backend')
    if args.backend != 'cpu' and args.start_from_rollout is None and ck.get('start_from_rollout'):
        args.start_from_rollout = Path(ck['start_from_rollout'])
    if args.backend == 'cpu' and args.start_from_rollout:
        p.error('The CPU benchmark already restores its recorded integration state')
    if args.warm_trajectory and (args.checkpoint or args.mode != "train"):
        p.error("A warm-trajectory initializes a new training run.")
    guide = np.load(args.warm_trajectory, allow_pickle=False) if args.warm_trajectory else None
    if guide is not None:
        if args.gravity is None:
            args.gravity = float(guide["gravity"])
        if args.action_mm is None:
            args.action_mm = float(guide["action_mm"]) * (1.0 if "logits" in guide else 1.08)
        if args.wrist_purchase is None:
            args.wrist_purchase = int(guide["wrist_purchase"])
        guide_alpha = float(guide.get("stroke_alpha", 1.0))
        if args.stroke_alpha is None:
            args.stroke_alpha = guide_alpha
        if args.stroke_alpha != guide_alpha:
            p.error("Guide actuator filter must match.")
        if args.wrist_purchase != int(guide["wrist_purchase"]):
            p.error("Guide wrist geometry must match.")
    if (
        args.save_every < 1
        or args.learning_rate <= 0
        or (args.exploration_std is not None and args.exploration_std <= 0)
    ):
        p.error("Invalid optimization setting")
    for name, default in (
        ("phase_window", 0),
        ("stroke_alpha", 1.0),
        ("action_mm", 9.0),
        ("wrist_purchase", 1),
        ("wrist_gravity_bias", False),
        ("gravity", 9.81),
    ):
        if getattr(args, name) is None:
            setattr(args, name, ck.get(name, default))
    if (
        not np.isfinite([args.gravity, args.action_mm, args.jitter_mm]).all()
        or min(args.gravity, args.jitter_mm) < 0
        or not 0 <= args.phase_window <= 12
        or not 0 < args.stroke_alpha <= 1
        or args.action_mm <= 0
    ):
        p.error("Gravity and jitter must be nonnegative and action travel positive.")
    from coin_winch_cpu import CPUTask

    with wp.ScopedDevice("cpu" if args.backend == "cpu" else "cuda:0"):
        task = (CPUTask if args.backend == "cpu" else Task)(args)
        task.stroke_alpha = args.stroke_alpha
        task.action_mm = args.action_mm
        task.pay_out = args.pay_out
        if args.cut_cables:
            material = task.env.drive.params.array()
            material[9] = 0.0  # Distal tension cap in the physical kernel; retain the controller calibration.
            task.env.drive.config.assign(material)
        task.env.set_gravity_m_s2(args.gravity)
        task.wrist_bias = 0.246 * args.gravity / 9.81 if args.wrist_gravity_bias else 0.0
        if args.reward_trace:
            from types import SimpleNamespace

            if args.reward_trace.is_file():
                with np.load(args.reward_trace, allow_pickle=False) as trace:
                    task.reward_guide = SimpleNamespace(
                        **{k: trace["reward_" + k] for k in ("centers", "axes", "loads")}
                    )
                    task.skill_events = list(
                        zip(trace["event_names"].tolist(), trace["event_frames"].tolist(), strict=True)
                    )
            else:
                rows = json.loads((args.reward_trace / "frames.json").read_text())
                task.reward_guide = SimpleNamespace(
                    centers=np.vstack(
                        (task.centers[0], [np.array(r["center_palm_mm"]) * 0.001 for r in rows])
                    ),
                    axes=np.vstack((task.axes[0], [r["axis_palm"] for r in rows])),
                    loads=np.vstack((task.loads[0], [r["loads"] for r in rows])),
                )
                events = json.loads((args.reward_trace / "audit.json").read_text())["events"]
                task.skill_events = [(event["event"], event["frame"]) for event in events]
        obs = task.reset(args.seed)
        phases = len(guide["actions"]) if guide is not None else ck.get("phases", 0)
        if args.repeat_tail and (
            args.mode != "evaluate" or not 0 <= args.repeat_tail[0] < args.repeat_tail[1] <= phases
        ):
            p.error("Repeat-window endpoints must be valid frames in an evaluated phase policy.")
        task.extend_phase_clock = phases > len(task.ref)
        anchored = ck.get("anchored", args.anchor_reference)
        if anchored and not phases:
            p.error("Anchored training needs a tendon guide or an anchored checkpoint")
        if args.phase_window and not anchored:
            p.error("Phase matching needs an anchored measured reference")
        net = winch_policy(torch, obs.shape[1], len(task.ref), phases, anchored, args.phase_window)
        opt = torch.optim.Adam(net.parameters(), lr=args.learning_rate)
        if guide is not None:
            travel = guide["actions"] * float(guide["action_mm"]) / args.action_mm
            if travel.shape != (phases, 19) or not np.isfinite(travel).all() or np.max(abs(travel)) >= 1.0:
                p.error("Choose --action-mm larger than the largest demonstration displacement.")
            with torch.no_grad():
                if "logits" in guide and args.action_mm == float(guide["action_mm"]):
                    net.timing.copy_(torch.from_numpy(guide["logits"]))
                else:
                    net.timing.copy_(torch.from_numpy(np.arctanh(travel)))

        if args.tendon_curriculum and args.backend == "cpu":
            task.rollin_states = {}
        if guide is not None and anchored:
            sample = task.reset(args.seed)
            for frame, raw in enumerate(net.timing.detach()):
                net.reference_obs[frame].copy_(torch.from_numpy(sample[0]))
                commands = np.broadcast_to(raw.tanh().numpy(), (task.env.n, 19))
                sample, _ = task.step(commands)
                if hasattr(task, "rollin_states"):
                    task.rollin_states[frame + 1] = task.capture_rollin()

        def checkpoint(it):
            path = args.output / f"ppo_{it:04}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    format=FORMAT,
                    training_backend=args.backend,
                    mujoco_contacts=args.mujoco_contacts,
                    start_from_rollout=str(args.start_from_rollout.resolve()) if args.start_from_rollout else None,
                    policy=net.state_dict(),
                    labels=task.env.drive.labels,
                    motion_reward=args.motion_reward,
                    stroke_alpha=args.stroke_alpha,
                    phase_window=args.phase_window,
                    gravity=args.gravity,
                    action_mm=args.action_mm,
                    wrist_purchase=args.wrist_purchase,
                    wrist_gravity_bias=args.wrist_gravity_bias,
                    phases=phases,
                    anchored=anchored,
                    reference_length=len(task.ref),
                    update=it,
                    seed=args.seed,
                ),
                tmp,
            )
            tmp.replace(path)

        if args.checkpoint:
            if ck["format"] != FORMAT or ck["labels"] != task.env.drive.labels:
                raise ValueError("Incompatible winch policy")
            if phases and ck.get("reference_length") != len(task.ref):
                raise ValueError("Phase clock mismatch")
            net.load_state_dict(ck["policy"])
        if args.exploration_std is not None:
            with torch.no_grad():
                (net.core if phases else net).log_std.fill_(np.log(args.exploration_std))
        if guide is not None:
            checkpoint(0)
        if args.tendon_curriculum:
            if args.mode != "train" or not anchored or not args.reward_trace or not task.skill_events:
                p.error(
                    "Tendon curriculum needs an anchored guide or checkpoint and a measured --reward-trace"
                )
            task.rollin_action = net.timing.detach().tanh().numpy()
            if max(f for _, f in task.skill_events) > len(task.rollin_action):
                p.error("The reward trace extends beyond the supplied winch guide")
        start = perf_counter()
        history = []
        if args.mode == "train":
            for it in range(1, args.updates + 1):
                prefix = 0
                skill = "full_start"
                if args.tendon_curriculum and it % 4:
                    ordinal = (it - 1) - (it - 1) // 4
                    skill, end = task.skill_events[ordinal % len(task.skill_events)]
                    prefix = max(0, end - int(rng.integers(4, 22)))
                horizon = args.batch_frames if it % 12 else args.horizon
                tape, rows = trial(
                    task,
                    torch,
                    net,
                    args,
                    int(rng.integers(2**30)),
                    train=True,
                    offset=args.jitter_mm * rng.random(),
                    prefix=prefix,
                    horizon=horizon,
                )
                count = optimize(torch, net, opt, tape, rng)
                history.append(
                    dict(
                        update=it,
                        prefix=prefix,
                        skill=skill,
                        samples=count,
                        mean_return=float(np.mean([r["reward"] for r in rows])),
                        longest_pinch=max(r["max_initial_grip_streak"] for r in rows),
                        strict_stage_rates={
                            name: float(np.mean([any(e[0] == name for e in r["events"]) for r in rows]))
                            for name in ("initial_FF_MF", "out_MF_RF", "out_RF_LF", "return_FF_MF")
                        }
                        if args.strict_train and not (args.tendon_curriculum and prefix > 0)
                        else None,
                        tendon_N=max(r["peak_active_tendon_N"] for r in rows),
                        seconds=perf_counter() - start,
                    )
                )
                if it % args.save_every == 0 or it == args.updates:
                    checkpoint(it)
                    write(args.output / "training.json", history)
                    print(history[-1], flush=True)
        else:
            _, nominal = trial(task, torch, net, args, args.seed, horizon=args.horizon, save=True)
            randomized = []
            if not args.nominal_only:
                _, randomized = trial(
                    task, torch, net, args, args.seed, offset=args.jitter_mm, horizon=args.horizon
                )
            e = task.env
            write(
                args.output / "evaluation.json",
                dict(
                    backend=args.backend,
                    mujoco_contacts=args.mujoco_contacts,
                    start_from_rollout=str(args.start_from_rollout) if args.start_from_rollout else None,
                    repeat_tail=args.repeat_tail,
                    target_loops=args.target_loops,
                    motion_reward=args.motion_reward,
                    stroke_alpha=args.stroke_alpha,
                    phase_window=args.phase_window,
                    gravity=args.gravity,
                    seed=args.seed,
                    action_mm=args.action_mm,
                    wrist_purchase=args.wrist_purchase,
                    wrist_gravity_bias=args.wrist_gravity_bias,
                    checkpoint=str(args.checkpoint),
                    cut_cables=args.cut_cables,
                    pay_out=args.pay_out,
                    substeps=args.substeps,
                    jitter_mm=args.jitter_mm,
                    commanded_tendons=38,
                    passive_tendons=8,
                    servo_ke_max=task.gains()[0],
                    servo_kd_max=task.gains()[1],
                    max_direct_servo_force=getattr(e, "servo_force_peak", None),
                    max_applied_force_on_free_coin=getattr(e, "coin_input_peak", None),
                    nominal=nominal[0],
                    randomized=randomized,
                ),
            )
            print(nominal[0], flush=True)


if __name__ == "__main__":
    main()
