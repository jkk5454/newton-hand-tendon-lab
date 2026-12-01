"""Label mixed teacher/student physical rollouts with attainable differential spool commands."""

import hashlib

import numpy as np

from coin_winch_choice_ppo import frozen_planner
from coin_winch_cycle import project_spool_targets, restore, task_for
from coin_winch_motion_search import Progress
from coin_winch_ppo import write


def label_signature(lib):
    digest = hashlib.sha256()
    for name in ("sensors", "stage", "age", "posture", "logits", "actions"):
        value = np.ascontiguousarray(lib.data[name])
        digest.update(str((name, value.shape, str(value.dtype))).encode())
        digest.update(value)
    settings = (
        lib.authority,
        lib.digit_routing,
        lib.spool_residual,
        lib.neighbors,
        lib.phase_weight,
        lib.pinch_gain,
        lib.continuity,
        lib.lookup_width,
    )
    digest.update(repr(settings).encode())
    if hasattr(lib, "local"):
        arrays, strength = lib.local
        digest.update(repr(strength).encode())
        for name in sorted(arrays):
            digest.update(np.ascontiguousarray(arrays[name]))
    return digest.hexdigest()


def previous_labels(torch, path, signature):
    with np.load(path) as saved:
        if saved["actuator_signature"].item() != signature:
            raise ValueError(f"Stored targets refer to different tendon commands: {path}")
        return tuple(torch.from_numpy(saved[k]) for k in ("observations", "targets", "weights"))


def label_rollout(torch, motor, lib, args, rng, starts, phase, signature):
    saved = torch.load(args.rollout_teacher, weights_only=True, map_location="cpu")
    seed = int(rng.integers(2**30))
    expert, _, planner = frozen_planner(torch, saved, seed)
    t = task_for(args.label_worlds)
    t.reset(seed, args.jitter_mm)
    p = Progress(t)
    if phase:
        entries = [
            b
            for b in starts
            if b[2]["count"][0]
            and (int(b[2]["count"][0]) - 1) % 7 + 1 == phase
            and (phase != 1 or b[2]["count"][0] >= 8)
        ]
        if not entries:
            raise ValueError(f"No physically reached training boundary for phase {phase}")
        restore(t, p, entries[int(rng.integers(len(entries)))])
    start_frame = t.frame
    start_event = int(p.count[0])
    width = lib.data["sensors"].shape[1]
    expert_memory = None
    data = [], [], []
    stage_labels = np.zeros(8, int)
    expert_controls = np.zeros_like(stage_labels)
    student_controls = np.zeros_like(stage_labels)
    for _ in range(args.label_horizon):
        active = np.flatnonzero(p.valid)
        if not len(active):
            break
        obs, student_posture = lib.observe(t, p)
        tensor = torch.from_numpy(obs)
        error = np.abs(obs[:, width + 8 : -19]).max(axis=1)
        gain = lib.authority * np.clip((error - 0.00008) / 0.045, 0, 1)
        mask = lib.correction_mask(t, p.stage)
        with torch.no_grad():
            dist, _ = motor(tensor)
            residual = torch.from_numpy(gain[:, None] * mask) * dist.mean
            student = lib.command_logits(tensor[:, -19:], residual).tanh().numpy()
        if "actions" in lib.data:
            exact = (error == 0) & (gain == 0)
            student[exact] = lib.data["actions"][lib.last_idx[exact]]

        # Libraries can differ. Keep their motion-continuity indices separate on the same live state.
        student_memory = getattr(t, "prototype_memory", None)
        t.prototype_memory = expert_memory
        expert.observe(t, p)
        expert_memory = getattr(t, "prototype_memory", None)
        teacher_action, teacher_posture = student.copy(), student_posture.copy()
        for w in active:
            teacher_action[w], teacher_posture[w] = planner.choose(t, p, w)
        t.prototype_memory = student_memory
        t.policy_frame = teacher_posture
        target = t.commands(teacher_action).reshape(-1, 19, 2)
        t.policy_frame = student_posture
        base = t.commands(np.zeros_like(student), limit=False).reshape(-1, 19, 2)
        attainable, confidence = project_spool_targets(
            base, target, teacher_action, 0.001 * t.action_mm, t.env.drive.params.max_travel
        )
        same = teacher_posture == student_posture
        attainable[same], confidence[same] = teacher_action[same], 1
        for w in active:
            if gain[w] > 0.15 and planner.safe_through[w] - t.frame >= min(3, planner.horizon):
                y = lib.inverse_command(obs[w, -19:], attainable[w], gain[w])
                data[0].append(obs[w])
                data[1].append(np.clip(y, -1.7, 1.7))
                data[2].append(confidence[w] * mask[w])
                stage_labels[p.stage[w]] += 1
        follow = rng.random(t.env.n) < args.teacher_fraction
        np.add.at(expert_controls, p.stage[active[follow[active]]], 1)
        np.add.at(student_controls, p.stage[active[~follow[active]]], 1)
        for w in active[~follow[active]]:
            # A different executed action invalidates the unexecuted expert plan from that state.
            planner.suffix.pop(w, None)
            planner.cache.pop(w, None)
        t.policy_frame = np.where(follow, teacher_posture, student_posture)
        t.step(np.where(follow[:, None], teacher_action, student))
        p.step(t)
    write(
        args.output / f"rollout_phase_{phase}.json",
        dict(
            seed=seed,
            start_frame=start_frame,
            start_event=start_event,
            from_initial_reset=not bool(phase),
            jitter_mm=args.jitter_mm,
            horizon=args.label_horizon,
            worlds=t.env.n,
            teacher=str(args.rollout_teacher),
            teacher_fraction=args.teacher_fraction,
            labels_per_stage=stage_labels.tolist(),
            teacher_actions=expert_controls.tolist(),
            student_actions=student_controls.tolist(),
            final_event_counts=p.count.tolist(),
        ),
    )
    if not data[0]:
        return None
    dataset = dict(
        zip(
            ("observations", "targets", "weights"),
            [np.asarray(a, dtype=np.float32) for a in data],
            strict=True,
        )
    )
    np.savez_compressed(args.output / f"rollout_phase_{phase}.npz", actuator_signature=signature, **dataset)
    return tuple(torch.from_numpy(v) for v in dataset.values())
