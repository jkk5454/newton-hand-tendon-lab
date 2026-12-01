"""Continuous free-coin task. The old joint trajectory supplies an imitation reference only."""

import json
import numpy as np
from scipy.spatial.transform import Rotation
import newton

from coin_rl import CoinPhysics
from coin_validation import ROOT
from coin_pinch_bridge import measurements

OUTPUT = ROOT / "outputs/coin_validation/bowden_loop_ppo"
REFERENCE = ROOT / "outputs/coin_validation/palmar_loop_ppo/long_replay/native"


REFERENCE_PACK = ROOT / "references/coin_winch_task.npz"


def reference_data(path):
    if path.is_file() or (path == REFERENCE and not (path / "executed.npz").exists()):
        with np.load(path if path.is_file() else REFERENCE_PACK, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    with np.load(path / "executed.npz") as data:
        state = data["state"]
        q = np.vstack((data["initial"][None, 1:24], state[:, 1:24]))
        names = data["actuators"]
        bodies = data["body_leaf_labels"]
    rows = json.loads((path / "frames.json").read_text())
    report = json.loads((path / "report.json").read_text())
    events = json.loads((path / "loop_audit.json").read_text())["events"]
    return dict(
        q=q,
        names=names,
        bodies=bodies,
        centers=np.array([report["initial_center_mm"]] + [r["center_palm_mm"] for r in rows]) * 0.001,
        axes=np.array([report["initial_axis"]] + [r["axis_palm"] for r in rows]),
        loads=np.array([[0.0] * 7] + [r["loads"] for r in rows]),
        event_frames=np.array([e["frame"] for e in events]),
    )


def contact_scene():
    data = json.loads((ROOT / "assets/coin_vertical_pinch_ff_mf.json").read_text())
    keep = [j for j, name in enumerate(data["body_labels"]) if not name.endswith("_forearm_winch")]
    data["body_labels"] = [data["body_labels"][j] for j in keep]
    data["frames"][0]["body_q"] = [data["frames"][0]["body_q"][j] for j in keep]
    data["settings"].update(contact_model="backed", resolution=64, kh=2e7, mu=0.7, coin_contact_ke=200000.0)
    data["coin_bevel_mm"] = 0.15
    return data


def full_strokes(actions):
    """Represent differential-only commands with zero common travel, preserving measured coactivation."""
    if actions.shape[-1] == 38:
        return actions
    if actions.shape[-1] != 19:
        raise ValueError("Expected 19 differential or 38 differential and common strokes")
    return np.concatenate((actions, np.zeros_like(actions)), axis=-1)


def recorded_start_poses(path, body_labels):
    """Map a single stationary nominal recording to the dynamic Newton bodies."""
    with np.load(path, allow_pickle=False) as tape:
        names = tape['body_labels'].tolist()
        indices = []
        for label in body_labels:
            leaf = label.rsplit('/', 1)[-1]
            matches = [i for i, name in enumerate(names)
                       if name.rsplit('/', 1)[-1] == leaf or name.endswith('_' + leaf)]
            if len(matches) != 1:
                raise ValueError(f'Expected a unique recorded body matching {label}')
            indices.append(matches[0])
        result = tape['initial_body_q'][indices].astype(np.float32)
    if result.shape != (len(indices), 7) or not np.isfinite(result).all():
        raise ValueError('Invalid recorded body poses')
    return result


class Task:
    def __init__(self, args):
        data = contact_scene()
        self.env = e = CoinPhysics(args, data)
        self.seed_pose = np.array(data["frames"][0]["body_q"], np.float32)
        if getattr(args, 'start_from_rollout', None):
            self.seed_pose = recorded_start_poses(args.start_from_rollout, e.labels)
        self.names = list(e.joints)
        self.ids = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(e.labels)}
        self.load_reference(args.reference)
        self.jq = e.model.joint_q_start.numpy()[[e.joints[n] for n in self.names]]
        self.jv = e.model.joint_qd_start.numpy()[[e.joints[n] for n in self.names]]
        self.pairs = np.array(
            [[self.names.index(a), self.names.index(b) if b else -1] for a, b in e.drive.pairs]
        )
        self.radius = e.drive.radii
        pose_buffer = e.model.state()
        pose = np.broadcast_to(self.seed_pose, (e.n, e.nb, 7)).copy()
        pose_buffer.body_q.assign(pose.reshape(-1, 7))
        pose_buffer.body_qd.zero_()
        newton.eval_ik(e.model, pose_buffer, e.drive.q, e.drive.qd)
        self.base = e.drive.q.numpy().reshape(e.n, -1)[0, self.jq].copy()
        self.mask = np.ones(e.n, bool)
        self.kp = np.array([1.8 if n.startswith("WR") else 0.16 for n in self.names])
        self.kd = np.array([0.045 if n.startswith("WR") else 0.006 for n in self.names])

    def load_reference(self, path):
        data = reference_data(path)
        self.ref = data["q"][:, [data["names"].tolist().index(n) for n in self.names]]
        self.centers, self.axes, self.loads = (data[k] for k in ("centers", "axes", "loads"))
        self.events = [{"frame": int(i)} for i in data["event_frames"]]
        return data["bodies"].tolist()

    def forces(self):
        return self.env.drive.tension.numpy(), self.env.control.joint_f.numpy().reshape(self.env.n, -1)

    def recorded_drive(self):
        return self.env.drive.passive.numpy()[0], self.env.drive.moment.numpy()[0]

    def gains(self):
        return float(self.env.model.joint_target_ke.numpy().max()), float(
            self.env.model.joint_target_kd.numpy().max()
        )

    def angles(self):
        e = self.env
        newton.eval_ik(e.model, e.state, e.drive.q, e.drive.qd)
        return (
            e.drive.q.numpy().reshape(e.n, -1)[:, self.jq],
            e.drive.qd.numpy().reshape(e.n, -1)[:, self.jv],
        )

    def reset(self, seed, noise_mm=0.0):
        e = self.env
        pose = np.broadcast_to(self.seed_pose, (e.n, e.nb, 7)).copy()
        if noise_mm:
            rng = np.random.default_rng(seed)
            off = rng.uniform(-noise_mm, noise_mm, (e.n, 3)) * 0.001
            off[:, 2] *= 0.25
            pose[:, e.coin, :3] += Rotation.from_quat(pose[:, e.palm, 3:]).apply(off)
        e.reset_physics(pose, np.zeros((e.n, e.nb, 6), np.float32), self.mask)
        self.prev = np.zeros((e.n, 38), np.float32)
        self.initial_poses = pose.copy()
        self.frame = 0
        self.policy_frame = None
        return self.observation()

    def observation(self):
        e = self.env
        c, a = measurements(e)
        q, qd = self.angles()
        clock = getattr(self, "policy_frame", None)
        f = min(self.frame, len(self.ref) - 1) if clock is None else np.minimum(clock, len(self.ref) - 1)
        self.live_q, self.velocity = q, qd
        phase = self.frame if getattr(self, "extend_phase_clock", False) else f
        phase = np.broadcast_to(phase if clock is None else clock, (e.n,))
        return np.clip(
            np.column_stack(
                (
                    (q - self.base - self.ref[f] + self.ref[0]) / 0.35,
                    qd / 8,
                    (c - self.centers[f]) / 0.025,
                    a,
                    np.log1p(e.load),
                    self.prev / 0.03,
                    np.column_stack((phase / len(self.ref), np.sin(phase / 16), np.cos(phase / 16))),
                )
            ),
            -6,
            6,
        ).astype(np.float32)

    def commands(self, action, *, joint_goal=None, limit=True):
        e = self.env
        p = e.drive.params
        r = self.radius
        q, qd = self.live_q, self.velocity
        clock = getattr(self, "policy_frame", None)
        ref_index = (
            min(self.frame + 1, len(self.ref) - 1)
            if clock is None
            else np.minimum(clock + 1, len(self.ref) - 1)
        )
        goal = self.base + self.ref[ref_index] - self.ref[0] if joint_goal is None else joint_goal
        demand = (goal - q) * self.kp - self.kd * qd
        # Initial static load measured with mj_forward. It only biases spool travel.
        wrist = self.names.index("WR1")
        demand[:, wrist] += getattr(self, "wrist_bias", 0.0) * np.cos(q[:, wrist])
        a, b = self.pairs.T
        bend = np.abs(q[:, a])
        dl = np.empty((e.n, 19, 2))
        arms = np.broadcast_to(r, (e.n, 19)).copy()
        dl[:, :, 0] = -q[:, a] * r
        dl[:, :, 1] = q[:, a] * r
        qa = q[:, a[:4]]
        qb = q[:, b[:4]]

        def span(angle, left, right):
            radius = r[:4]
            length = np.sqrt(
                np.maximum(
                    1e-10,
                    left**2
                    + right**2
                    + 2 * left * right * np.cos(angle)
                    + 2 * radius**2 * (1 - np.cos(angle))
                    - 2 * radius * (left + right) * np.sin(angle),
                )
            )
            arm = (
                (left * right - radius**2) * np.sin(angle) + radius * (left + right) * np.cos(angle)
            ) / length
            return length - left - right, arm

        g = e.drive.geometry.T
        da, ra = span(qa, g[0], g[1])
        db, rb = span(qb, g[1], g[2])
        dl[:, :4, 0] = da + db
        dl[:, :4, 1] = (qa + qb) * r[:4]
        arms[:, :4] = (ra + rb) * 0.5
        bend[:, :4] += np.abs(qb)
        torque = demand[:, a].copy()
        torque[:, :4] = (torque[:, :4] + demand[:, b[:4]]) * 0.5
        desired = np.stack(
            [np.maximum(0, torque) / np.maximum(arms, 0.002), np.maximum(0, -torque) / r], axis=2
        )
        eta = np.exp(-p.mu * (p.wrap + p.wrap_gain * bend))
        stroke = (
            (np.minimum(p.max_force, desired + 0.18) / eta[:, :, None] - p.preload) / p.stiffness
            + p.slack
            - dl
        )
        # PPO commands signed differential tendon travel for each of the 19 antagonist pairs.
        if action.shape not in ((e.n, 19), (e.n, 38)):
            raise ValueError("Expected 19 differential strokes, optionally followed by 19 common strokes")
        offset = action[:, :19, None] * np.array([1.0, -1.0]) * self.action_mm * 0.001
        if action.shape[1] == 38:
            # Pull both strands of a pair together. Individual spool travel limits still apply.
            offset += action[:, 19:, None].astype(float) * self.action_mm * 0.001
        commands = (stroke + offset).reshape(e.n, 38)
        if limit:
            commands = np.clip(commands, -p.max_travel, p.max_travel)
        return commands.astype(np.float32)

    def step(self, action):
        return self.step_spools(self.commands(action))

    def step_spools(self, cmd, *, active_worlds=None):
        """Advance one physical control frame from 38 spool positions in metres."""
        alpha = getattr(self, "stroke_alpha", 1.0)
        if alpha < 1.0:
            cmd = self.prev + alpha * (cmd - self.prev)
        if getattr(self, "pay_out", False):
            cmd[:] = -self.env.drive.params.max_travel
        if active_worlds is None:
            self.env.advance(cmd)
        else:
            # Completed CPU worlds can retire. The remaining trajectories retain
            # the same 32 physical substeps, contact history and previous motor commands.
            self.env.advance(cmd, indices=active_worlds)
            previous = self.prev.copy()
            previous[active_worlds] = cmd[active_worlds]
            cmd = previous
        self.frame += 1
        if getattr(self, "policy_frame", None) is not None:
            advanced = np.minimum(self.policy_frame + 1, self.repeat_end - 1)
            if active_worlds is None:
                self.policy_frame = advanced
            else:
                self.policy_frame[active_worlds] = advanced[active_worlds]
        delta = np.mean(np.abs(cmd - self.prev), axis=1)
        self.prev = cmd
        return self.observation(), delta
