"""Collect physically measured alternatives for training the full-handoff PPO selector."""

import numpy as np

from coin_winch_cycle import restore, sensors, task_for
from coin_winch_motion_search import Progress
from coin_winch_handoff_options import observations


class OptionOutcomes:
    def __init__(self, book, boundaries, seed, jitter_mm, *, sense_initial_pinch=False):
        self.book = book
        self.boundaries = boundaries
        self.seed = seed
        self.jitter_mm = jitter_mm
        self.sense_initial_pinch = sense_initial_pinch
        self.root = task_for(1)
        self.scratch = {}
        self.frontier = []
        self.examples = []

    def origin(self, update, branch, rng):
        if branch == 0:
            return dict(seed=int(np.random.SeedSequence([self.seed, update, 37]).generate_state(1)[0]),
                        boundary=None, history=[])
        if self.frontier and (update % 3 or not self.boundaries):
            # Try to finish the following handoff on the very same free-coin state.
            return self.frontier.pop()
        return dict(seed=0, boundary=int(rng.integers(len(self.boundaries))), history=[])

    def measure(self, origin):
        t = self.root
        t.reset(origin["seed"], self.jitter_mm)
        p = Progress(t)
        if origin["boundary"] is not None:
            restore(t, p, self.boundaries[origin["boundary"]])
        book = self.book
        for option, duration in origin["history"]:
            indices = book["start"][option] + np.minimum(np.arange(duration), book["length"][option] - 1)
            for k in indices:
                t.policy_frame = book["posture"][k:k + 1]
                t.step(book["actions"][k:k + 1])
                p.step(t)
        if not p.valid[0]:
            raise ValueError("The saved winning stroke failed from its original physical reset")
        count, phase = int(p.count[0]), int(p.stage[0])
        target = max(1 if self.sense_initial_pinch else 2, count + 1)
        expected = origin.get("expected_count", count)
        if count != expected:
            raise ValueError("The replayed contact sequence diverged")
        x = observations(sensors(t, p, True), p.stage)[0]
        ids = np.flatnonzero(book["phase"] == phase)
        n = len(ids)
        if n not in self.scratch:
            self.scratch[n] = task_for(n)
            self.scratch[n].reset(0)
        batch = self.scratch[n]
        progress = Progress(batch)
        snapshot = (t.frame, t.capture_rollin(), {k: v.copy() for k, v in vars(p).items()})
        restore(batch, progress, snapshot)
        active = np.ones(n, bool)
        landings = np.zeros(n, int)
        jerk = np.zeros(n)
        last = batch.velocity[:, 2:].copy()
        last_delta = np.zeros_like(last)
        for step in range(1, int(book["length"][ids].max()) + 7):
            k = book["start"][ids] + np.minimum(step - 1, book["length"][ids] - 1)
            batch.policy_frame = book["posture"][k]
            batch.step(book["actions"][k])
            progress.step(batch)
            velocity = batch.velocity[:, 2:]
            dv = velocity - last
            jerk += active * np.square(dv - last_delta).mean(1)
            last, last_delta = velocity.copy(), dv
            passed = active & progress.valid & (progress.count >= target)
            landings[passed] = step
            active &= progress.valid & ~passed & (step < book["length"][ids] + 6)
            if not active.any():
                break
        good = np.flatnonzero(landings)
        if len(good):
            # When several options complete the same transfer, favor shorter, smoother motion.
            cost = landings[good] / 30 + 0.1 * np.sqrt(jerk[good] / landings[good])
            pref = np.zeros(len(book["phase"]), np.float32)
            weights = np.exp(-(cost - cost.min()))
            pref[ids[good]] = weights / weights.sum()
            self.examples.append((x, pref))
            if len(origin["history"]) < 21:
                for i in good[np.argsort(cost)[:2][::-1]]:
                    self.frontier.append(dict(seed=origin["seed"], boundary=origin["boundary"],
                                              expected_count=target, history=[*origin["history"], (int(ids[i]), int(landings[i]))]))
        return dict(start_count=count, root_seed=origin["seed"], training_boundary=origin["boundary"],
                    previous_strokes=len(origin["history"]), candidates=n, reached=int(len(good)),
                    winning_frames=landings[good].tolist(), winning_programs=ids[good].tolist())

    def fit(self, torch, policy, optimizer, rng):
        if not self.examples:
            return
        sample = rng.choice(len(self.examples), min(48, len(self.examples)), replace=False)
        states, labels = zip(*(self.examples[i] for i in sample), strict=True)
        dist, _ = policy(torch.from_numpy(np.stack(states)))
        loss = -(torch.from_numpy(np.stack(labels)) * dist.logits).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.6)
        optimizer.step()

    def state(self, torch):
        return dict(frontier=self.frontier, examples=[tuple(torch.from_numpy(v) for v in pair) for pair in self.examples])

    def load(self, state):
        self.frontier = state["frontier"]
        self.examples = [tuple(v.numpy() for v in pair) for pair in state["examples"]]
