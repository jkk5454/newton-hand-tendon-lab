"""Short-horizon shooting for unfamiliar contact states of the cyclic winch policy."""

from dataclasses import dataclass

import numpy as np

from coin_winch_motion_search import (
    Progress,
    clone_worlds,
    SurfaceProposal,
    grasp_proposal,
    receiving_face,
    pickup_quality,
    wrist_gravity_samples,
)


def supported_roll(task, progress):
    """Measure dorsal rotation and displacement only while the pivot finger bears load."""
    s = task.env.s[:, 0]
    pivot = np.clip(progress.stage, 1, 2)
    load = task.env.load[np.arange(len(s)), pivot]
    turn = np.arccos(np.clip((progress.face * s[:, 3:6]).sum(axis=1), -1, 1)) / np.pi
    travel = np.clip((progress.origin[:, 1] - s[:, 1]) / 18, 0, 1)
    return (0.7 * turn + 0.3 * travel) * np.minimum(1, load / 0.025)


def pivot_weight_support(task, progress):
    """Credit rotation carried by the pivot and penalize downward slip under weak support."""
    e = task.env
    s = e.s[:, 0]
    pivot = np.clip(progress.stage, 1, 2)
    weight = -e.m.opt.gravity[2] * e.m.body_mass[e.coin]
    if weight <= 0:
        return np.zeros(len(s))
    lift = np.clip(s[np.arange(len(s)), 60 + pivot] / weight, 0, 1)
    # The two stored free-joint positions bracket the whole 32-substep control interval.
    downward = np.clip((s[:, 43] - s[:, 50]) / (32 * e.m.opt.timestep * 0.22), 0, 1)
    return lift * supported_roll(task, progress) - (1.0 - lift) * downward


def thumb_load_transfer(bits):
    """Reward little-finger clearance only during substeps with measured thumb support."""
    thumb = (bits[:, 0, :, 0] & 16) != 0
    little_clear = (bits[:, 0, :, 1] & 8) == 0
    return 0.3 * thumb.mean(axis=1) + 0.7 * (thumb & little_clear).mean(axis=1)


def exit_thumb_support(bits, stage):
    """Usable thumb substeps at pickup, or after the little finger releases the coin."""
    supported = (bits[:, 0, :, 0] & 16) != 0
    if stage == 4:
        supported &= np.all((bits[:, 0, :, 1] & 8) == 0, axis=1)[:, None]
    return supported.mean(axis=1)


def receiving_support(t):
    """Score early index approach under thumb load, then simultaneous support on opposing faces."""
    e = t.env
    gap = np.linalg.norm(e.q[:, t.ids["FF1_tip"], :3] - e.q[:, e.coin, :3], axis=1)
    bits = e.bits[:, 0, :, 0]
    thumb = (bits & 16) != 0
    overlap = (thumb & ((bits & 1) != 0)).mean(axis=1)
    opposed = np.maximum(
        np.minimum(e.positive[:, 0], e.negative[:, 4]), np.minimum(e.negative[:, 0], e.positive[:, 4])
    )
    return (
        4 * np.exp(-np.maximum(0, gap - 0.013) / 0.026) * thumb.mean(axis=1)
        + 7 * overlap
        + 4 * np.minimum(1, opposed / 0.065)
    )


def carry_window(t, p):
    """Minimum simultaneous margin for two frames of thumb-supported mid-palm travel."""
    e = t.env
    s = e.s[:, 0]
    bits = e.bits[:, 0]
    width = np.maximum(s[:, 40], 1e-6)
    lane = s[:, 38]
    travel = (s[:, 1] - p.origin[:, 1]) / width
    thumb = ((bits[:, :, 0] & 16) != 0).sum(axis=1) / 16
    clear = ((bits[:, :, 1] & 8) == 0).all(axis=1)
    amounts = np.stack(
        [lane / 0.22, (1 - lane) / 0.22, s[:, 39] / 2, travel / 0.25, p.signed / (0.1 * width), thumb, clear],
        axis=1,
    )
    limits = np.clip(amounts, -1, 1)
    return limits.min(axis=1) + 0.15 * limits.mean(axis=1)


def return_margin(t, p):
    """Simultaneous margins for the verifier's thumb-to-index contact event."""
    e = t.env
    s = e.s[:, 0]
    bits = e.bits[:, 0]
    width = np.maximum(s[:, 40], 1e-6)
    travel = (s[:, 1] - p.origin[:, 1]) / width
    overlap = ((bits[:, :, 0] & 17) == 17).sum(axis=1)
    clear = ((bits[:, :, 1] & 8) == 0).all(axis=1)
    margins = np.column_stack(
        (s[:, 38] / 0.55, travel / 0.5, p.signed / (0.4 * width), overlap / 4, clear.astype(float))
    )
    limited = np.clip(margins, -1, 1)
    # A surplus of index pressure cannot compensate for travel without thumb support.
    return limited.min(axis=1) + 0.15 * limited.mean(axis=1)


def regrip_margin(t, p):
    """Geometry and simultaneous opposed loads needed for the returned index-middle pinch."""
    e = t.env
    s = e.s[:, 0]
    left_negative = s[:, 4] < 0
    opposed = np.minimum(
        np.where(left_negative, e.negative[:, 0], e.positive[:, 0]),
        np.where(left_negative, e.positive[:, 1], e.negative[:, 1]),
    )
    width = np.maximum(s[:, 40], 1e-6)
    travel = (s[:, 1] - p.origin[:, 1]) / width
    other = s[:, 29:34].max(axis=1)
    clean = 1 - np.log1p(np.maximum(0, other - 0.004) / 0.035)
    margins = np.stack(
        [
            opposed / 0.012,
            (1 - np.abs(s[:, 5])) / 0.74,
            np.abs(s[:, 4]) / 0.55,
            s[:, 38] / 0.55,
            travel / 0.5,
            1 + (2 - s[:, 39]) / 40,
            clean,
        ],
        axis=1,
    )
    limits = np.clip(margins, -1, 1)
    return 0.6 * limits.min(axis=1) + 0.55 * limits.mean(axis=1)


def completed_handoffs(data, stage_number):
    """Return physically joined guide segments ending in the next verified contact phase."""
    if "next_sensors" not in data:
        raise ValueError("Handoff templates require physical successors")
    stage = data["stage"]
    joined = np.all(data["next_sensors"][:-1] == data["sensors"][1:], axis=1)
    rows = np.flatnonzero((stage[:-1] == stage_number) & joined)
    segments = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    return [s for s in reversed(segments) if len(s) >= 2 and stage[s[-1] + 1] == stage_number % 7 + 1]


def completed_ring_passes(data):
    return completed_handoffs(data, 2)


class TendonTransition:
    """Find local spool corrections from measured one-frame responses of the free coin and hand."""

    weights = np.r_[
        np.full(23, 1.2),
        np.full(23, 0.55),
        np.full(3, 1.5),
        np.full(3, 1.5),
        [12.0, 18.0, 18.0],
        np.full(3, 4.0),
        np.full(7, 0.6),
    ]

    def __init__(self, library, response_frames=1, unload_pivot=False):
        from coin_winch_cycle import task_for

        if "next_sensors" not in library.data:
            raise ValueError("Rebuild the motor library with its measured successor states")
        self.data = library.data
        self.response_frames = response_frames
        self.unload_pivot = unload_pivot
        self.joined = np.r_[np.all(self.data["next_sensors"][:-1] == self.data["sensors"][1:], axis=1), False]
        self.task = task_for(39)
        self.task.reset(0)

    @classmethod
    def difference(cls, observation, penetration, target, reference_overlap):
        state = (observation[:, :65] - target[..., :65]) * cls.weights
        # Leave clearance before the hard contact audit, including when the exemplar was close to it.
        limit = np.minimum(reference_overlap + 0.035, 0.19)
        return np.column_stack((state, 9 * np.maximum(penetration - limit, 0)))

    @staticmethod
    def pivot_error(observed, initial, loads, phase, angle, frames):
        """Ease the trailing digit, keep the pivot loaded and turn toward the receiving digit."""
        tail, pivot, receiver = phase - 1, phase, phase + 1
        indices = [53, 54, 56, 57, 58 + tail, 58 + pivot, 58 + receiver]
        target = initial[indices].copy()
        turn = min(0.10 * frames, max(0.0, np.pi - angle))
        y, z = target[2:4].copy()
        target[2:4] = [np.cos(turn) * y - np.sin(turn) * z, np.sin(turn) * y + np.cos(turn) * z]
        target[0] -= 0.00075 * frames * 32
        wanted = [
            max(0.008, loads[tail] * (0.58**frames)),
            np.clip(loads[pivot], 0.08, 0.60),
            max(loads[receiver], 0.065 if angle > 1.55 else 0.0),
        ]
        target[4:] = 0.7 * np.log1p(wanted)
        return (observed[:, indices] - target) * [16.0, 12.0, 5.0, 5.0, 8.0, 6.0, 5.0]

    @staticmethod
    def corrections(error, step):
        jac = ((error[1:20] - error[20:]) / step[:, None]).T
        u, singular, vh = np.linalg.svd(jac, full_matrices=False)
        projected = u.T @ error[0]
        moves = [-(vh.T @ (projected * singular / (singular**2 + weight))) for weight in (0.04, 0.4, 4.0)]
        return [d / max(1.0, np.max(abs(d)) / 0.55) for d in moves]

    def proposals(self, live, p, world, reference, posture, baseline):
        from coin_winch_cycle import sensors

        t = self.task
        t.policy_frame = None
        t.restore_rollin(live.frame, live.capture_rollin(world))
        progress = Progress(t)
        for key, v in vars(p).items():
            setattr(progress, key, np.repeat(v[world : world + 1], 39, axis=0))
        t.policy_frame = np.full(39, posture)
        directions = 0.075 * np.eye(19)
        command = np.clip(baseline + np.vstack((np.zeros((1, 19)), directions, -directions)), -1, 1)
        step = np.diag(command[1:20] - command[20:])
        perturb = command - command[:1]
        errors = []
        pivot_errors = []
        phase = int(p.stage[world])
        unloading = self.unload_pivot and (phase == 2 or (phase == 1 and p.count[world] >= 8))
        if unloading:
            initial = sensors(t, progress)[0]
            loads = live.env.load[world]
            angle = np.arccos(np.clip(p.face[world] @ live.env.s[world, 0, 3:6], -1.0, 1.0))
        # The later handoffs require time for the moving pivot to transmit the stroke to the coin.
        count = self.response_frames if phase >= 2 or unloading else 1
        for j in range(count):
            t.step(command)
            progress.step(t)
            observed = sensors(t, progress)
            errors.append(
                self.difference(
                    observed,
                    t.env.s[:, 0, 34],
                    self.data["next_sensors"][reference],
                    self.data["next_overlap_mm"][reference],
                )
            )
            if unloading:
                pivot_errors.append(self.pivot_error(observed, initial, loads, phase, angle, j + 1))
            if j + 1 == count or not self.joined[reference]:
                break
            reference += 1
            t.policy_frame = np.full(39, self.data["posture"][reference])
            command = np.clip(self.data["actions"][reference] + (0.7 ** (j + 1)) * perturb, -1, 1)
        error = np.column_stack(errors)
        moves = self.corrections(error, step)
        if pivot_errors:
            moves.extend(self.corrections(np.column_stack([0.18 * error, *pivot_errors]), step))
        return np.asarray(moves)


@dataclass
class Forecast:
    memory: list
    reached: np.ndarray
    survived: np.ndarray
    first_event: np.ndarray
    single_handoff: bool
    best: int
    merit: tuple
    features: np.ndarray | None
    labels: tuple | None

    def suffix(self, frame, lane):
        return {
            frame + j: (int(stage[lane]), action[lane], int(posture[lane]), coin[lane], joints[lane])
            for j, (stage, action, posture, coin, joints) in enumerate(self.memory)
        }


class ContactPlanner:
    def __init__(
        self,
        simulator,
        library,
        torch,
        actor,
        seed,
        horizon=15,
        commit=3,
        tracking=0.0,
        selector=None,
        carry_plan=False,
        beam_stride=0,
        guided_contacts=False,
        barrier_mm=0.0,
        event_plan=False,
        restart_roll=False,
        inverse_transition=False,
        confirm_frames=0,
        ring_roll=False,
        response_frames=1,
        unload_pivot=False,
        receive_support=False,
        handoff_lookahead=0,
        independent_plans=False,
        world_offset=0,
        return_support_margin=False,
        return_lookahead=0,
        support_release=False,
        transfer_load_reward=False,
        transfer_from=3,
        *,
        refine_passes=0,
        refine_from=2,
        retry_thumb=False,
        loaded_exit=False,
        receiver_from=0,
        prepare_regrip=False,
        exact_candidate=False,
        pivot_gravity=False,
    ):
        self.task = simulator
        self.lib = library
        self.torch = torch
        self.actor = actor
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.world_offset = world_offset
        self.return_support_margin = return_support_margin
        self.rng_by_world = {} if independent_plans else None
        self.horizon = horizon
        self.commit = commit
        self.tracking = tracking
        self.selector = selector
        self.task.reset(0)
        self.cache = {}
        self.suffix = {}
        self.carry_plan = carry_plan or event_plan
        self.event_plan = event_plan
        if confirm_frames < 0 or confirm_frames >= horizon or (confirm_frames and not event_plan):
            raise ValueError("Contact confirmation needs an event plan and time after the handoff")
        self.confirm_frames = confirm_frames
        self.ring_roll = ring_roll
        self.ring_passes = completed_ring_passes(library.data) if ring_roll else []
        self.handoff_lookahead = handoff_lookahead
        self.return_lookahead = return_lookahead
        self.support_release = support_release
        self.transfer_load_reward = transfer_load_reward
        self.transfer_from = transfer_from
        if refine_passes < 0 or not 1 <= refine_from <= 7 or (refine_passes and not event_plan):
            raise ValueError(
                "Refinement requires an event plan, a nonnegative pass count and a contact phase"
            )
        self.refine_passes = refine_passes
        self.refine_from = refine_from
        self.retry_thumb = retry_thumb
        self.loaded_exit = loaded_exit
        self.receiver_from = receiver_from
        self.prepare_regrip = prepare_regrip
        self.exact_candidate = exact_candidate
        self.pivot_gravity = pivot_gravity
        self.refinements = {}
        self.improvements = {}
        self.seating = (
            SurfaceProposal(
                simulator,
                inverse=True,
                seat=True,
                turn_to_pinch=True,
                prepare_middle=prepare_regrip,
                match_velocity=prepare_regrip,
            )
            if return_lookahead or prepare_regrip
            else None
        )
        self.last_forecast = {}
        self.phase_passes = (
            {phase: completed_handoffs(library.data, phase) for phase in range(1, 8)}
            if handoff_lookahead or return_lookahead
            else {}
        )
        self.restart_roll = restart_roll
        self.transition = (
            TendonTransition(library, response_frames, unload_pivot) if inverse_transition else None
        )
        self.beam_stride = beam_stride
        self.barrier_mm = barrier_mm
        self.surface = SurfaceProposal(simulator) if guided_contacts else None
        self.down = wrist_gravity_samples(simulator) if guided_contacts else None
        self.carry_surface = SurfaceProposal(simulator, True, True) if guided_contacts else None
        self.receiver = (
            SurfaceProposal(simulator, inverse=True, receive=True, prepare_receiver=True)
            if receive_support
            else None
        )
        self.safe_through = {}
        self.calls = 0

    def thumb_transfer(self, progress, action, posture):
        """Keep the supporting cables loaded until thumb and ring carry opposing coin faces."""
        from coin_winch_cycle import project_spool_targets
        from coin_winch_motion_search import unload_little

        t = self.task
        e = t.env
        t.policy_frame = posture
        base = t.commands(np.zeros_like(action), limit=False).reshape(e.n, 19, 2)
        hold, _ = project_spool_targets(
            base, t.prev.reshape(e.n, 19, 2), action, t.action_mm * 0.001, e.drive.params.max_travel
        )
        grasp = grasp_proposal(t, progress.stage, hold.copy(), self.rng, opposed_pickup=True)
        opposed = np.maximum(
            np.minimum(e.negative[:, 4], e.positive[:, 2]), np.minimum(e.positive[:, 4], e.negative[:, 2])
        )
        thumb_ticks = np.count_nonzero(e.bits[:, 0, :, 0] & 16, axis=1)
        ready = (progress.stage == 4) & (opposed >= 0.012) & (thumb_ticks >= 16)
        proposal = unload_little(t, np.where(ready, 4, 0), grasp, hold, self.rng)
        variants = np.arange(e.n) % 4
        use = ((progress.stage == 3) | (progress.stage == 4)) & (variants >= 2)
        blend = np.where(variants[use] == 2, 0.4, 0.9)[:, None]
        action[use] += blend * (proposal[use] - action[use])

    def future_outcomes(self, progress, initial_count, eligible):
        """Measure the candidate endpoints with the frozen motor before scratch worlds are reused."""
        t = self.task
        score = 3.0 * (progress.count - initial_count).astype(float)
        for j in range(self.selector.credit_frames):
            if not np.any(eligible & progress.valid):
                break
            obs, posture = self.lib.observe(t, progress)
            width = self.lib.data["sensors"].shape[1]
            x = self.torch.from_numpy(obs)
            with self.torch.no_grad():
                dist, _ = self.actor(x)
                err = x[:, width + 8 : -19].abs().amax(1)
                gain = ((err - 0.00008) / 0.045).clamp(0, 1) * self.lib.authority
                mask = self.torch.from_numpy(self.lib.correction_mask(t, progress.stage))
                action = self.lib.command_logits(x[:, -19:], gain[:, None] * mask * dist.mean).tanh().numpy()
                exact = err.numpy() == 0
                if "actions" in self.lib.data:
                    action[exact] = self.lib.data["actions"][self.lib.last_idx[exact]]
            old_count = progress.count.copy()
            old_velocity = t.velocity.copy()
            t.policy_frame = posture
            _, travel = t.step(action)
            progress.step(t)
            advanced = progress.count > old_count
            handoff = 3 * advanced + 5 * (advanced & (progress.stage == 1))
            rough = np.minimum(1, np.abs(t.velocity[:, 2:] - old_velocity[:, 2:]).mean(axis=1))
            score += (0.99**j) * progress.valid * (0.10 + handoff - 0.02 * rough - 0.5 * travel)
        return score

    def choose(self, live, progress, world):
        remaining = self.cache.get(world, [])
        stage = int(progress.stage[world])
        e = live.env
        old_plan = self.suffix.get(world, {})
        current = old_plan.get(live.frame)
        if current is not None and (
            current[0] != stage
            or np.linalg.norm(e.q[world, e.coin, :3] - current[3]) > 0.0003
            or np.max(abs(live.live_q[world] - current[4])) > 0.012
        ):
            old_plan = {}
            remaining = []
        if remaining and remaining[0][:2] == (live.frame, stage):
            _, _, action, posture = remaining.pop(0)
            return action, posture
        if self.rng_by_world is not None:
            if world not in self.rng_by_world:
                self.rng_by_world[world] = np.random.default_rng([self.seed, self.world_offset + world])
            self.rng = self.rng_by_world[world]
        event_count = int(progress.count[world])
        old_count, old_tick = self.last_forecast.get(world, (-1, -1))
        forecast = (
            self.return_lookahead if self.return_lookahead and stage in (6, 7) else self.handoff_lookahead
        )
        deep = (
            forecast
            and event_count >= 2
            and (old_count != event_count or live.frame - old_tick >= max(8, forecast // 3))
        )
        if deep:
            self.last_forecast[world] = event_count, live.frame
        horizon = forecast if deep else self.horizon
        stride = (self.beam_stride or 5) if deep else self.beam_stride
        refine = self.refine_passes if stage >= self.refine_from else 0
        confirm = max(self.confirm_frames, 4) if refine else self.confirm_frames
        horizon = max(horizon, self.horizon + confirm) if refine else horizon
        if self.loaded_exit and stage in (3, 4):
            confirm = max(confirm, 3)
            horizon = max(horizon, self.horizon + confirm)
        state = live.capture_rollin(world)
        inverse_responses = {}

        def predict(plan):
            return self.forecast(
                live, progress, world, state, stage, plan, horizon, stride, deep, confirm, inverse_responses
            )

        candidate = predict(old_plan)
        for attempt in range(refine):
            if candidate.reached.any():
                break
            # Preserve the strongest physically integrated command sequence in lane zero.
            # Every other pass also tries fresh proposals from the identical live state.
            plan = candidate.suffix(live.frame, candidate.best) if attempt % 2 == 0 else old_plan
            alternative = predict(plan)
            self.refinements[world] = self.refinements.get(world, 0) + 1
            if alternative.merit > candidate.merit:
                candidate = alternative
                self.improvements[world] = self.improvements.get(world, 0) + 1
        best = candidate.best
        if self.selector is not None:
            best = self.selector.choose(world, candidate.features)
            if candidate.labels is not None:
                self.selector.label(world, *candidate.labels)
        seq = [(int(st[best]), a[best], int(idx[best])) for st, a, idx, _, _ in candidate.memory]
        commit = len(seq) if self.event_plan and candidate.reached[best] else min(self.commit, len(seq))
        if candidate.single_handoff and candidate.reached[best]:
            commit = min(commit, int(candidate.first_event[best]) + 1 + confirm)
        self.cache[world] = [(live.frame + j, *seq[j]) for j in range(1, commit)]
        if self.carry_plan:
            self.suffix[world] = candidate.suffix(live.frame, best)
        self.safe_through[world] = live.frame + int(candidate.survived[best])
        self.calls += 1
        return seq[0][1:]

    def forecast(
        self, live, progress, world, state, stage, old_plan, horizon, stride, deep, confirm, inverse_responses
    ):
        pred = self.task
        n = pred.env.n
        pred.policy_frame = None
        pred.restore_rollin(live.frame, state)
        memory = getattr(live, "prototype_memory", None)
        pred.prototype_memory = (memory[0], np.full(n, memory[1][world])) if memory is not None else None
        p = Progress(pred)
        for key, v in vars(progress).items():
            setattr(p, key, np.repeat(v[world : world + 1], n, axis=0))
        initial_count = p.count.copy()
        first_event = np.full(n, -1, dtype=int)
        require_thumb = self.loaded_exit and stage in (3, 4)
        thumb_streak = np.zeros(n, dtype=int)
        previous = live.prev[world]
        direction = self.rng.normal(size=(n, 19))
        strength = self.rng.uniform(0.04, 0.78, (n, 1))
        direction[0] = 0
        target_noise = direction * strength
        if self.barrier_mm and stage in (1, 2):
            # Probe coordinated spreading, lifting and bending of the three participating digits.
            # Keep the remaining motors at the frozen actor's command in these candidates.
            fingers = ("FF", "MF", "RF", "LF")[stage - 1 : stage + 2]
            for w in range(1, n):
                if w % 4 == 0:
                    continue
                suffix = ("4", "3", "2")[(w - 1) % 3]
                sign = 1.0 if (w // 3) % 2 else -1.0
                v = np.zeros(19)
                for k, (name, _) in enumerate(pred.env.pairs):
                    if name == fingers[0] + suffix:
                        v[k] = sign
                    if name == fingers[1] + suffix:
                        v[k] = -sign if suffix == "4" else sign
                    if name == fingers[2] + suffix and w % 4 == 3:
                        v[k] = 0.4 * sign
                target_noise[w] = v * (0.06 + 0.36 * (w / n))
        first_perturb = np.linalg.norm(target_noise, axis=1)
        score = np.zeros(n)
        survived = np.zeros(n, int)
        overlap = np.zeros(n)
        spool = np.zeros(n)
        memory = []
        guide = self.lib.data
        segments = self.phase_passes[stage] if deep else (self.ring_passes if stage == 2 else [])
        if self.restart_roll:
            age = guide["age"]
            entries = np.flatnonzero(guide["entry"])
            lengths = np.array([np.argmax(np.r_[age[k + 1 :] <= age[k:-1], True]) + 1 for k in entries])
        if self.tracking:
            from coin_winch_cycle import sensors
        for j in range(horizon):
            retrieval = p.stage
            if self.retry_thumb and stage == 4:
                # Revisiting a motor primitive leaves the physical event audit untouched.
                bits = pred.env.bits[:, 0, :, 0]
                recover = (
                    (retrieval == 4)
                    & (pred.frame - p.last >= 2)
                    & (np.count_nonzero(bits & 16, axis=1) < 4)
                    & (np.count_nonzero(bits & 12, axis=1) >= 4)
                    & (np.arange(n) % 4 >= 2)
                )
                retrieval = np.where(recover, 3, retrieval)
            obs, idx = self.lib.observe(pred, p, retrieval_stage=retrieval)
            successor_ref = self.lib.last_idx
            if self.tracking and j == 0:
                start = self.lib.last_idx.copy()
            x = self.torch.from_numpy(obs)
            with self.torch.no_grad():
                dist, _ = self.actor(x)
                d = self.lib.data["sensors"].shape[1]
                mismatch = x[:, d + 8 : -19].abs().amax(1)
                g = ((mismatch - 0.00008) / 0.045).clamp(0, 1)
                axes = self.torch.from_numpy(self.lib.correction_mask(pred, retrieval))
                raw = self.lib.command_logits(
                    x[:, -19:], self.lib.authority * g[:, None] * axes * dist.mean
                ).numpy()
            if self.tracking:
                ref = np.minimum(start + j, len(guide["stage"]) - 1)
                guided = (np.arange(n) % 3 != 0) & (p.stage == guide["stage"][ref])
                raw[guided] = guide["logits"][ref[guided]]
                idx[guided] = guide["posture"][ref[guided]]
            if segments:
                if j == 0:
                    close = []
                    for segment in segments:
                        gap = (guide["sensors"][segment, :65] - obs[0, :65]) * TendonTransition.weights
                        close.append(segment[np.argmin(np.linalg.norm(gap, axis=1))])
                    close = np.asarray(close)
                    gap = (guide["sensors"][close, :65] - obs[0, :65]) * TendonTransition.weights
                    nearest = np.argsort(np.linalg.norm(gap, axis=1))[:4]
                    pick = self.rng.choice(nearest, n)
                    ends = np.array([s[-1] for s in segments])[pick]
                    starts = np.minimum(close[pick] + self.rng.choice([0, 1, 3, 6], n), ends)
                sample = np.minimum(starts + j, ends)
                use = (np.arange(n) % 4 >= 2) & (p.stage == stage)
                raw[use] = guide["logits"][sample[use]]
                idx[use] = guide["posture"][sample[use]]
                successor_ref = np.where(use, sample, successor_ref)
            if self.restart_roll and stage == 1:
                if j == 0:
                    # Include different successful dorsal starts and different lead times.
                    error = np.linalg.norm(guide["sensors"][entries] - obs[0, :d], axis=1)
                    close = np.argsort(error)[: min(4, len(error))]
                    templ = self.rng.choice(close, n)
                    offset = self.rng.choice([0, 3, 6, 10, 16, 24], n)
                ref = entries[templ] + np.minimum(offset + j, lengths[templ] - 1)
                guided = (np.arange(n) % 4 >= 2) & (p.stage == 1)
                idx[guided] = guide["posture"][ref[guided]]
                raw[guided] = guide["logits"][ref[guided]]
            if j % 4 == 3:
                target_noise = 0.7 * target_noise + 0.30 * self.rng.normal(size=(n, 19)) * strength
                target_noise[0] = 0
            action = np.tanh(raw + target_noise).astype(np.float32)
            if self.transition is not None:
                if j == 0:
                    baseline = np.tanh(raw[0])
                    reference, posture = int(self.lib.last_idx[0]), int(idx[0])
                    # Each retry starts at the identical physical state. Reuse its measured
                    # stroke response only when both the proposed command and its target match.
                    key = (reference, posture, baseline.tobytes())
                    if key not in inverse_responses:
                        inverse_responses[key] = self.transition.proposals(
                            live, progress, world, reference, posture, baseline
                        )
                    corrections = inverse_responses[key]
                    group = np.arange(n) % 6
                    move = corrections[group % 3] * np.where(group < 3, 0.5, 1.0)[:, None]
                    if len(corrections) == 6:
                        direct = np.arange(n) % 4 >= 2
                        move[direct] = corrections[3 + group[direct] % 3]
                    move[np.arange(n) % 4 == 0] = 0
                if j < 3:
                    guided = np.arange(n) % 4 != 0
                    action[guided] = np.clip(np.tanh(raw[guided]) + (0.7**j) * move[guided], -1, 1)
            if self.surface is not None and j % 4 == 0:
                physical = self.surface(pred, p, action.copy(), self.rng)
                if np.any((p.stage >= 2) & (p.stage <= 4)):
                    physical = grasp_proposal(
                        pred, p.stage, physical, self.rng, face_target=receiving_face(pred, self.down)[0]
                    )
                if np.any((p.stage == 4) | (p.stage == 5)):
                    physical = self.carry_surface(pred, p, physical, self.rng)
                mask = (np.arange(n) % 4 == 2) | (np.arange(n) % 4 == 3)
                target_noise[mask] = np.arctanh(np.clip(physical[mask], -0.985, 0.985)) - raw[mask]
                action[mask] = physical[mask]
            if self.receiver is not None and stage >= self.receiver_from and j % 3 == 0:
                receiving = (p.stage >= 4) & (p.stage <= 6)
                if receiving.any():
                    pred.policy_frame = idx
                    proposal = self.receiver(pred, p, action.copy(), self.rng)
                    rows = receiving & (np.arange(n) % 4 >= 2)
                    amount = np.where(np.arange(n)[rows] % 2 == 0, 0.35, 0.8)
                    action[rows] += amount[:, None] * (proposal[rows] - action[rows])
            seating_phase = (p.stage == 7) | (self.prepare_regrip & (p.stage == 6))
            if self.seating is not None and stage in (6, 7) and np.any(seating_phase):
                pred.policy_frame = idx
                proposal = self.seating(pred, p, action.copy(), self.rng)
                rows = seating_phase & (np.arange(n) % 4 >= 2)
                blend = np.where(np.arange(n)[rows] % 2, 0.85, 0.4)
                action[rows] += blend[:, None] * (proposal[rows] - action[rows])
            if (
                self.support_release
                and self.transfer_from <= stage <= 4
                and np.any((p.stage == 3) | (p.stage == 4))
            ):
                self.thumb_transfer(p, action, idx)
            candidate = old_plan.get(live.frame + j)
            if candidate is not None:
                old_stage, old_action, old_posture, _, _ = candidate
                reuse = (p.stage == old_stage) & (np.arange(n) < max(1, n // 3))
                idx[reuse] = old_posture
                action[reuse] = np.clip(old_action + 0.12 * target_noise[reuse], -0.995, 0.995)
                if reuse[0]:
                    action[0] = old_action
            if self.exact_candidate and mismatch[0].item() == 0 and "actions" in guide:
                # One physically integrated option preserves the original floating-point
                # stroke at an exact observation. PPO may choose any eligible option.
                ref0 = self.lib.last_idx[0]
                action[0] = guide["actions"][ref0]
                idx[0] = guide["posture"][ref0]
            if self.carry_plan or j < self.commit:
                memory.append(
                    (
                        p.stage.copy(),
                        action.copy(),
                        idx.copy(),
                        pred.env.q[:, pred.env.coin, :3].copy() if self.carry_plan else None,
                        pred.live_q.copy() if self.carry_plan else None,
                    )
                )
            pred.policy_frame = idx
            pred.step(action)
            shape = p.step(pred)
            if self.surface is not None and np.any((p.stage >= 2) & (p.stage <= 4)):
                shape += pickup_quality(pred, p, self.down)
            active = p.valid
            survived += active
            if self.selector is not None or self.barrier_mm:
                overlap = np.maximum(overlap, pred.env.s[:, 0, 34])
                spool += np.mean(abs(pred.prev - previous), axis=1) * 1000
            # Rank by survival first, then actual stage events, then physical progress and proximity
            # to usable demonstrated hand/contact states. Never write to the live environment.
            total = shape - 1.6 * np.minimum(np.linalg.norm(obs[:, d + 8 : -19], axis=1), 8)
            if self.pivot_gravity and stage in (1, 2):
                rolling = (p.stage == 1) | (p.stage == 2)
                total += np.where(rolling, 26 * pivot_weight_support(pred, p), 0.0)
            if self.receiver is not None and stage >= self.receiver_from:
                total += np.where((p.stage >= 4) & (p.stage <= 6), receiving_support(pred), 0)
            if self.retry_thumb and stage == 4:
                loaded = pred.env.bits[:, 0, :, 0]
                th = (loaded & 16) != 0
                ring_or_little = (loaded & 12) != 0
                # Reward sustained thumb load and handoff overlap. Little-only survival
                # by itself cannot raise the score.
                support = 10 * th.mean(axis=1) + 8 * (th & ring_or_little).mean(axis=1)
                total += np.where(p.stage == 4, support, 0.0)
            if self.transfer_load_reward and self.transfer_from <= stage <= 5:
                total += np.where((p.stage == 4) | (p.stage == 5), 16 * thumb_load_transfer(pred.env.bits), 0)
            if self.prepare_regrip and stage in (6, 7):
                if np.any((p.stage == 6) | (p.stage == 7)):
                    total += 14 * self.seating.pinch_proximity(pred, p)
                total += np.where(p.stage == 7, 18 * regrip_margin(pred, p), 0.0)
            if self.return_support_margin and stage == 6:
                total += np.where(p.stage == 6, 24 * return_margin(pred, p), 24)
            if self.transition is not None:
                from coin_winch_cycle import sensors

                err = self.transition.difference(
                    sensors(pred, p),
                    pred.env.s[:, 0, 34],
                    guide["next_sensors"][successor_ref],
                    guide["next_overlap_mm"][successor_ref],
                )
                total -= 3 * np.linalg.norm(np.clip(err, -4, 4), axis=1)
            if self.restart_roll or (segments and stage in (1, 2)):
                rolling = ((p.stage == 1) & self.restart_roll) | (p.stage == 2)
                total += np.where(rolling, 22 * supported_roll(pred, p), 0)
            if self.tracking:
                target = np.minimum(ref + 1, len(guide["stage"]) - 1)
                err = sensors(pred, p, self.lib.contact_faces) - guide["sensors"][target]
                # Palm-frame coin center and face normal at this point of a measured pass.
                # These weights distinguish a missed finger from harmless hand posture error.
                distance = 13 * np.linalg.norm(err[:, 52:55], axis=1) + 4 * np.linalg.norm(
                    err[:, 55:58], axis=1
                )
                distance += 2 * np.mean(abs(err[:, :23]), axis=1)
                total -= self.tracking * np.where(p.stage == guide["stage"][target], distance, 0)
            total -= 0.12 * np.minimum(3, np.mean(abs(pred.prev - previous), axis=1) * 100)
            score += np.where(active, total, 0)
            if require_thumb:
                duty = exit_thumb_support(pred.env.bits, stage)
                landed = active & (p.count > initial_count)
                thumb_streak = np.where(landed & (duty >= 0.5), thumb_streak + 1, 0)
                score += np.where(landed, 15 * duty, 0.0)
            first_event = np.where((first_event < 0) & (p.count > initial_count), j, first_event)
            reached = active & (first_event >= 0) & (j - first_event >= confirm)
            if require_thumb:
                reached &= thumb_streak >= 3
            if deep:
                reached &= p.count >= initial_count + 2
            if self.event_plan and reached.any():
                break
            if not active.any():
                break
            if stride and (j + 1) % stride == 0 and j + 1 < horizon:
                # Keep the physically integrated parents and their distinct tendon histories.
                # Diversify using palm-frame coin location, orientation and handoff progress.
                ids = np.flatnonzero(active)
                accepted = np.where(thumb_streak >= 3, p.count, initial_count) if require_thumb else p.count
                ranked = ids[np.lexsort((score[ids] / (survived[ids] + 1), shape[ids], accepted[ids]))[::-1]]
                pose = pred.env.s[:, 0]
                keys = np.column_stack((p.count, np.floor(pose[:, :3] / 2.5), np.floor(pose[:, 4:6] * 9)))
                _, first = np.unique(keys[ranked], axis=0, return_index=True)
                ordered = np.r_[ranked[np.sort(first)], np.delete(ranked, np.sort(first))]
                chosen = np.resize(ordered, n // 4)[: n // 4]
                parent = clone_worlds(pred, chosen, 4)
                p.select(parent)
                first_event = first_event[parent]
                thumb_streak = thumb_streak[parent]
                if self.transition is not None:
                    move = move[parent]
                if self.restart_roll and stage == 1:
                    templ, offset = templ[parent], offset[parent]
                if segments:
                    starts, ends = starts[parent], ends[parent]
                if pred.prototype_memory is not None:
                    tick, picks = pred.prototype_memory
                    pred.prototype_memory = tick, picks[parent]
                if self.tracking:
                    start = start[parent]
                memory = [tuple(v[parent] if v is not None else None for v in frame) for frame in memory]
                score, survived, overlap, spool, first_perturb = (
                    v[parent] for v in (score, survived, overlap, spool, first_perturb)
                )
                strength = self.rng.uniform(0.08, 0.82, (n, 1))
                target_noise = self.rng.normal(size=(n, 19)) * strength
                target_noise[::4] = 0
            previous = pred.prev.copy()
        single_handoff = bool(deep and not reached.any())
        if single_handoff:
            reached = p.valid & (first_event >= 0) & (j - first_event >= confirm)
        if require_thumb:
            reached &= thumb_streak >= 3
        score /= survived + 1
        labels = features = None
        physical = p.count - initial_count
        if require_thumb:
            # A transient brush still appears in the independent event audit. Its reward as a
            # candidate handoff depends on the load that remains at the end of the prediction.
            physical = np.where(thumb_streak >= 3, physical, 0)
        preferred = reached if self.event_plan else np.zeros(n, bool)
        best = int(np.lexsort((score, physical, survived, preferred))[-1])
        merit = (bool(preferred[best]), int(survived[best]), int(physical[best]), float(score[best]))
        if self.barrier_mm and self.selector is None and stage in (0, 1, 2):
            # Intervene only if the nominal prediction loses physical admissibility or clearance.
            # A candidate advancing a verified handoff always wins against an equally safe stalled one.
            if survived[0] == horizon and overlap[0] <= self.barrier_mm:
                best = 0
            else:
                cost = first_perturb + 10 * np.maximum(0, overlap / self.barrier_mm - 1)
                best = np.lexsort((-cost, p.count - initial_count, survived))[-1]
        elif self.selector is not None:
            e = pred.env
            score_relative = np.clip((score - np.median(score)) / (np.std(score) + 0.3), -3, 3)
            features = np.column_stack(
                (
                    survived / horizon,
                    np.clip(physical, 0, 3),
                    score_relative,
                    np.minimum(overlap / 0.25, 2.0),
                    np.clip(spool / (min(self.commit, j + 1) + horizon), 0, 10) * 0.2,
                    np.log1p(e.load[:, :6]),
                    (e.positive[:, :5] - e.negative[:, :5]) / (0.04 + e.positive[:, :5] + e.negative[:, :5]),
                    e.s[:, 0, :3] / 100.0,
                    e.s[:, 0, 3:6] * p.parity[:, None],
                    np.minimum(p.hold, 7) / 7.0,
                    np.minimum(p.gap, 64) / 64.0,
                    np.clip(p.signed / 40.0, -1, 1),
                    p.cross,
                    np.eye(8)[np.full(n, stage)],
                )
            ).astype(np.float32)
            if self.event_plan and reached.any():
                # The categorical policy chooses among paths that passed the next contact audit.
                # Keep the candidate dimension fixed for PPO minibatches.
                features[~reached, 0] = -1.0
            if getattr(self.selector, "credit_frames", 0) and stage >= getattr(
                self.selector, "specialize_from", 0
            ):
                eligible = features[:, 0] >= features[:, 0].max() - 1e-6
                if eligible.sum() > 1:
                    labels = self.future_outcomes(p, initial_count, eligible), eligible
        return Forecast(memory, reached, survived, first_event, single_handoff, best, merit, features, labels)
