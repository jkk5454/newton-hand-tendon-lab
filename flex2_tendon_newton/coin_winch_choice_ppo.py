"""Train PPO to choose tendon actions from short Newton-exported dynamics predictions."""

import argparse
from pathlib import Path

import numpy as np

from coin_first_handoff_ppo import load_torch
from coin_winch_cycle import load_motor_policy, episode, replay_examples, task_for
from coin_winch_ppo import write
from coin_winch_task import ROOT

FORMAT = "flex2.winch.lookahead.ppo.1"
GAMMA = 0.988
WIDTH = 34


def make_selector(torch, learned_gain=1.0, extra_channels=0, ranking_prior_weight=1.0):
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(WIDTH, 48), torch.nn.Tanh(), torch.nn.Linear(48, 32), torch.nn.Tanh()
            )
            self.logit = torch.nn.Linear(32, 1)
            self.value = torch.nn.Linear(64, 1)
            torch.nn.init.zeros_(self.logit.weight)
            torch.nn.init.zeros_(self.logit.bias)
            self.grip = None
            if extra_channels:
                with torch.random.fork_rng(devices=[]):
                    self.grip = torch.nn.Linear(extra_channels, 32, bias=False)
                    torch.nn.init.zeros_(self.grip.weight)

        def forward(self, x):
            if self.grip is None:
                h = self.encoder(x)
            else:
                # Preserve the learned encoder and the final eight phase indicators.
                old = torch.cat((x[..., : WIDTH - 8], x[..., -8:]), dim=-1)
                h = self.encoder(old) + self.grip(x[..., WIDTH - 8 : -8]).tanh()
            # A rollout that failed earlier than another cannot be a safer near-term action.
            eligible = x[:, :, 0] >= x[:, :, 0].amax(1, keepdim=True) - 1e-6
            logits = learned_gain * self.logit(h).squeeze(-1)
            logits = logits + (4 * ranking_prior_weight) * x[:, :, 1] + (1.1 * ranking_prior_weight) * x[:, :, 2]
            distribution = torch.distributions.Categorical(logits=logits.masked_fill(~eligible, -1e8))
            value = self.value(torch.cat((h.mean(1), h.amax(1)), dim=1)).squeeze(-1)
            return distribution, value

    return Network()


class Selector:
    def __init__(
        self,
        torch,
        net,
        training,
        credit_frames=0,
        early_policy=None,
        specialize_from=0,
        gamma=GAMMA,
        gae_lambda=0.94,
        use_action_masks=False,
    ):
        self.torch, self.net, self.training = torch, net, training
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.use_action_masks = use_action_masks
        self.records = {}
        self.decisions = self.alternatives = self.changed = 0
        self.credit_frames = credit_frames if training else 0
        self.early_policy = early_policy
        self.specialize_from = specialize_from
        self.labeled = 0
        self.stage_decisions = np.zeros(8, dtype=int)
        self.stage_predictions = np.zeros((8, 2), dtype=int)

    def choose(self, world, features):
        x = self.torch.from_numpy(np.clip(features, -10, 10))
        with self.torch.no_grad():
            phase = int(np.argmax(features[0, -8:]))
            specialist = phase >= self.specialize_from
            actor = self.net if specialist else self.early_policy
            d, v = actor(x[None])
            greedy = d.logits.argmax(-1)
            eligible = x[:, 0] >= x[:, 0].max() - 1e-6
            prior = (4 * x[:, 1] + 1.1 * x[:, 2]).masked_fill(~eligible, -1e8).argmax()
            self.decisions += 1
            self.alternatives += int(eligible.sum().item() > 1)
            self.changed += int(greedy.item() != prior.item())
            self.stage_decisions[phase] += 1
            predicted = float(x[eligible, 1].max())
            self.stage_predictions[phase] += np.array([predicted >= 1, predicted >= 2])
            a = d.sample() if self.training and specialist else greedy
            if self.training and specialist:
                self.records.setdefault(world, []).append(
                    [x, a.item(), d.log_prob(a).item(), v.item(), 0.0, 0, self.torch.zeros(len(x))]
                )
        return a.item()

    def counts(self):
        return dict(
            decisions=self.decisions,
            multiple_candidates=self.alternatives,
            changed_by_learned_head=self.changed,
            future_outcome_labels=self.labeled,
            decisions_by_phase=self.stage_decisions.tolist(),
            predictions_of_one_or_two_events=self.stage_predictions.tolist(),
        )

    def label(self, world, outcomes, eligible):
        if np.ptp(outcomes[eligible]) < 0.15:
            return
        weights = np.zeros(len(outcomes), np.float32)
        weights[eligible] = np.exp((outcomes[eligible] - outcomes[eligible].max()) / 0.6)
        self.records[world][-1][-1] = self.torch.from_numpy(weights / weights.sum())
        self.labeled += 1

    def reward(self, r, live):
        if self.training:
            for w in np.flatnonzero(live):
                if w in self.records:
                    row = self.records[w][-1]
                    row[4] += self.gamma ** row[5] * float(r[w])
                    row[5] += 1

    def update(self, opt, rng):
        t = self.torch
        rows = []
        for trajectory in self.records.values():
            next_v = adv = 0.0
            for x, a, lp, v, r, n, preference in reversed(trajectory):
                discount = self.gamma**n
                adv = r + discount * next_v - v + discount * self.gae_lambda**n * adv
                rows.append((x, a, lp, adv, adv + v, preference))
                next_v = v
        if not rows:
            return 0
        samples, choices, logs, advantages, returns, preferences = zip(*rows)
        preferences = t.stack(preferences)
        x = t.stack(samples)
        a = t.stack(choices) if t.is_tensor(choices[0]) else t.tensor(choices)
        old = t.tensor(logs)
        ret = t.tensor(returns, dtype=t.float32)
        adv = t.tensor(advantages, dtype=t.float32)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        for _ in range(4):
            for idx in np.array_split(rng.permutation(len(rows)), max(1, len(rows) // 48)):
                d, v = self.net(x[idx])
                if self.use_action_masks:
                    # A phase can control only a subset of independent Gaussian motors.
                    mask = preferences[idx]
                    logp = (d.base_dist.log_prob(a[idx])*mask).sum(-1)
                    entropy = (d.base_dist.entropy()*mask).sum(-1)
                else:
                    logp, entropy = d.log_prob(a[idx]), d.entropy()
                ratio = (logp - old[idx]).exp()
                loss = -t.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                loss += 0.2 * t.nn.functional.smooth_l1_loss(v, ret[idx]) - 0.015 * entropy.mean()
                if self.labeled:
                    target = preferences[idx]
                    loss -= 0.4 * (target * d.logits).sum() / target.sum().clamp_min(1)
                opt.zero_grad()
                loss.backward()
                t.nn.utils.clip_grad_norm_(self.net.parameters(), 0.6)
                opt.step()
        return len(rows)


def frozen_planner(torch, saved, seed, offset=0):
    """Restore the predictive actor for a new independent planning stream on an observed state."""
    from coin_winch_cycle_mpc import ContactPlanner

    if saved["format"] != FORMAT:
        raise ValueError("Rollout teacher requires a frozen predictive PPO checkpoint")
    expert, expert_motor = load_motor_policy(torch, saved["base"])
    selector = make_selector(torch, saved.get("learned_gain", 1.0))
    selector.load_state_dict(saved["selector"])
    early = None
    if saved.get("specialize_from"):
        early = make_selector(torch, saved["early_gain"])
        early.load_state_dict(saved["early_policy"])
    settings = {
        k: saved[k]
        for k in (
            "carry_plan",
            "beam_stride",
            "guided_contacts",
            "event_plan",
            "restart_roll",
            "inverse_transition",
            "confirm_frames",
            "ring_roll",
            "response_frames",
            "unload_pivot",
            "receive_support",
            "handoff_lookahead",
            "return_lookahead",
            "support_release",
            "transfer_load_reward",
            "transfer_from",
            "refine_passes",
            "refine_from",
            "retry_thumb",
            "loaded_exit",
            "receiver_from",
            "prepare_regrip",
            "pivot_gravity",
        )
        if k in saved
    }
    planner = ContactPlanner(
        task_for(saved["mpc_worlds"]),
        expert,
        torch,
        expert_motor,
        seed,
        saved["lookahead"],
        saved["commit"],
        selector=Selector(
            torch, selector, False, early_policy=early, specialize_from=saved.get("specialize_from", 0)
        ),
        independent_plans=True,
        world_offset=offset,
        tracking=saved.get("mpc_tracking", 0.0),
        return_support_margin=saved.get("return_margin", False),
        exact_candidate=saved.get("mpc_threshold", 0.003) < 0,
        **settings,
    )
    return expert, expert_motor, planner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument(
        "--transfer-from",
        type=int,
        choices=(3, 4),
        help="Start transfer-specific predictions before (3) or after (4) verified thumb pickup",
    )
    parser.add_argument(
        "--transfer-load-reward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Credit little-finger clearance during substeps when the thumb actually carries load",
    )
    parser.add_argument(
        "--support-release",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offer physical thumb/ring support and delayed little-finger release to PPO",
    )
    parser.add_argument(
        "--specialize-from",
        type=int,
        choices=range(8),
        help="Freeze the earlier contact decisions and train a separate PPO selector from this phase",
    )
    parser.add_argument("--discount", type=float, help="Per physical control frame reward discount")
    parser.add_argument(
        "--gae-lambda", type=float, help="Per physical control frame generalized advantage decay"
    )
    parser.add_argument(
        "--practice-phases",
        type=int,
        choices=range(1, 8),
        nargs="+",
        help="Sample training roll-ins from these measured phases when specializing a selector",
    )
    parser.add_argument("--guided-contacts", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--refine-passes",
        type=int,
        help="Additional physical predictions per decision when an exit remains unconfirmed",
    )
    parser.add_argument(
        "--refine-from",
        type=int,
        choices=range(1, 8),
        help="First contact phase using repeated predictions and four exit frames",
    )
    parser.add_argument(
        "--retry-thumb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offer thumb reacquisition when the ring or little finger carries the coin alone",
    )
    parser.add_argument(
        "--loaded-exit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require three consecutive thumb-loaded control frames in predicted pickup and release",
    )
    parser.add_argument(
        "--receiver-from",
        type=int,
        choices=(0, 4, 5, 6),
        help="Begin index-receiving proposals at this live phase; zero preserves the original forecast",
    )
    parser.add_argument(
        "--prepare-regrip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Approach the opposite coin face with the middle finger during index reception",
    )
    parser.add_argument(
        "--pivot-gravity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Score dorsal progress with measured vertical pivot reaction and downward disk velocity",
    )
    parser.add_argument("--base", type=Path, default=ROOT / "references/coin_winch_recovery_policy.pt")
    parser.add_argument(
        "--transfer-base",
        type=Path,
        help="Train the existing candidate selector on a new frozen cyclic motor policy",
    )
    parser.add_argument("--variant", type=Path, action="append", default=[])
    parser.add_argument(
        "--return-curriculum",
        action="store_true",
        help="Sample physically reached, perturbed second-handoff and palmar states during training",
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--smooth-cycle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train for shorter complete motion with fewer measured finger reversals",
    )
    parser.add_argument(
        "--return-margin",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reward simultaneous reach, thumb-supported travel and measured index overlap",
    )
    parser.add_argument(
        "--independent-plans",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep each physical rollout's candidate RNG independent of batch size and ordering",
    )
    parser.add_argument(
        "--world-offset",
        type=int,
        default=0,
        help="First physical perturbation index in an independent evaluation shard",
    )
    parser.add_argument(
        "--randomized-only", action="store_true", help="Evaluate only the perturbed physical rollouts"
    )
    parser.add_argument(
        "--return-lookahead",
        type=int,
        help="Deeper forecasts with tendon-driven fingertip seating when index receives or regrips",
    )
    parser.add_argument(
        "--handoff-lookahead",
        type=int,
        help="Periodically look through two contact events with a branched physics forecast",
    )
    parser.add_argument(
        "--receive-support",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Approach with the index before ring and thumb unload on the palmar return",
    )
    parser.add_argument(
        "--credit-frames",
        type=int,
        default=0,
        help="During training, label short predictions by additional physical frames after the choice",
    )
    parser.add_argument(
        "--learned-gain",
        type=float,
        help="Scale the learned PPO preference relative to the analytic score, in both training and evaluation",
    )
    parser.add_argument(
        "--unload-pivot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Try unloading the trailing digit while maintaining measured pivot support",
    )
    parser.add_argument(
        "--selector-prior-only",
        action="store_true",
        help="Evaluate the same physical candidates with only the original analytic ranking",
    )
    parser.add_argument(
        "--response-frames",
        type=int,
        help="Measure delayed stroke response on consecutive physical samples after the first beat",
    )
    parser.add_argument(
        "--ring-roll",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Condition second-beat proposals on verified ring-pivot trajectories",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        help="Require this many additional valid physics frames after a proposed handoff",
    )
    parser.add_argument(
        "--inverse-transition",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Give the PPO selector physically tested one-step inverse tendon proposals",
    )
    parser.add_argument(
        "--restart-roll",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reward supported rotational advances and train from the last returned pinch",
    )
    parser.add_argument(
        "--collect-guides",
        action="store_true",
        help="Save physically integrated successful stage prefixes for a designated teacher cohort",
    )
    parser.add_argument(
        "--event-plan",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Commit a physically predicted sequence through the next contact event",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guide", type=Path, default=ROOT / "references/coin_winch_cyclic_guide.npz")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument(
        "--trace-events",
        action="store_true",
        help="Print physical phase transitions and failures as they occur",
    )
    parser.add_argument(
        "--record-world",
        type=int,
        help="Save body poses and cable telemetry for this perturbed evaluation world",
    )
    parser.add_argument("--mpc-worlds", type=int)
    parser.add_argument("--lookahead", type=int)
    parser.add_argument("--commit", type=int)
    parser.add_argument(
        "--beam-stride",
        type=int,
        help="Frames between branching predicted tendon trajectories; zero disables branching",
    )
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=0.00065)
    parser.add_argument("--target-loops", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=360)
    parser.add_argument(
        "--full-every",
        type=int,
        default=0,
        help="Interval between continuous whole-task PPO rollouts from the initial pinch",
    )
    parser.add_argument("--full-horizon", type=int, default=3600)
    parser.add_argument(
        "--reset-fraction",
        type=float,
        default=None,
        help="Fraction of random initial pinches in the perturbed return curriculum",
    )
    parser.add_argument("--max-stage-frames", type=int, default=480)
    parser.add_argument(
        "--mpc-threshold",
        type=float,
        help="Trigger prediction above this observation mismatch. A negative value plans every active frame",
    )
    parser.add_argument("--mpc-tracking", type=float, default=0.0)
    parser.add_argument("--carry-plan", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--jitter-mm", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=88107)
    a = parser.parse_args()
    if a.record_world is not None and (a.mode != "evaluate" or not 0 <= a.record_world < a.worlds):
        parser.error("Choose a world in the randomized evaluation batch")
    if a.selector_prior_only and a.mode != "evaluate":
        parser.error("The selection ablation is an evaluation setting")
    if a.credit_frames < 0 or (a.credit_frames and a.mode != "train"):
        parser.error("Future-outcome labels are available during training only")
    a.output.mkdir(parents=True, exist_ok=True)
    torch = load_torch(ROOT.parents[1] / "newton_f/.venv/lib/python3.12/site-packages")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    saved = torch.load(a.weights, weights_only=True, map_location="cpu") if a.weights else None
    if a.discount is None:
        a.discount = (saved or {}).get("discount", GAMMA)
    if a.gae_lambda is None:
        a.gae_lambda = (saved or {}).get("gae_lambda", 0.94)
    if not 0 < a.discount <= 1 or not 0 <= a.gae_lambda <= 1:
        parser.error("Invalid PPO discount or generalized advantage decay")
    if a.specialize_from is None:
        a.specialize_from = (saved or {}).get("specialize_from", 0)
    if a.practice_phases is None:
        same_specialization = a.specialize_from == (saved or {}).get("specialize_from", 0)
        a.practice_phases = (saved or {}).get("practice_phases", []) if same_specialization else []
    if a.practice_phases and (not a.specialize_from or min(a.practice_phases) < a.specialize_from):
        parser.error("Practice phases must lie in the trainable selector range")
    if a.specialize_from and saved is None:
        parser.error("A trained selector is needed to preserve the earlier handoffs")
    old_split = (saved or {}).get("specialize_from", 0)
    resume_all_phases = old_split and a.specialize_from == 0 and a.mode == "train"
    if old_split and a.specialize_from != old_split and not resume_all_phases:
        parser.error("The phase split must match the trained specialist checkpoint")
    if a.learned_gain is None:
        a.learned_gain = (saved or {}).get("learned_gain", 1.0)
    if not np.isfinite(a.learned_gain) or a.learned_gain <= 0:
        parser.error("The learned ranking gain must be finite and positive")
    if a.event_plan is None:
        a.event_plan = (saved or {}).get("event_plan", False)
    if a.loaded_exit is None:
        a.loaded_exit = (saved or {}).get("loaded_exit", False)
    if a.loaded_exit and not a.event_plan:
        parser.error("Loaded exit needs an event plan")
    if a.retry_thumb is None:
        a.retry_thumb = (saved or {}).get("retry_thumb", False)
    if a.refine_passes is None:
        a.refine_passes = (saved or {}).get("refine_passes", 0)
    if a.refine_from is None:
        a.refine_from = (saved or {}).get("refine_from", 2)
    if a.refine_passes < 0 or (a.refine_passes and not a.event_plan):
        parser.error("Additional predictions require an event plan and a nonnegative pass count")
    if a.ring_roll is None:
        a.ring_roll = (saved or {}).get("ring_roll", False)
    if a.support_release is None:
        a.support_release = (saved or {}).get("support_release", False)
    if a.transfer_load_reward is None:
        a.transfer_load_reward = (saved or {}).get("transfer_load_reward", False)
    if a.transfer_from is None:
        a.transfer_from = (saved or {}).get("transfer_from", 3)
    if a.prepare_regrip is None:
        a.prepare_regrip = (saved or {}).get("prepare_regrip", False)
    if a.pivot_gravity is None:
        a.pivot_gravity = (saved or {}).get("pivot_gravity", False)
    if a.receiver_from is None:
        a.receiver_from = (saved or {}).get("receiver_from", 0)
    if a.receive_support is None:
        a.receive_support = (saved or {}).get("receive_support", False)
    if a.smooth_cycle is None:
        a.smooth_cycle = (saved or {}).get("smooth_cycle", False)
    if a.return_margin is None:
        a.return_margin = (saved or {}).get("return_margin", False)
    if a.independent_plans is None:
        a.independent_plans = (saved or {}).get("independent_plans", False)
    if a.world_offset < 0 or (a.world_offset and (a.mode != "evaluate" or not a.independent_plans)):
        parser.error("An evaluation shard needs independent planning and a nonnegative offset")
    if a.randomized_only and a.mode != "evaluate":
        parser.error("Randomized-only applies to frozen evaluation")
    if a.return_lookahead is None:
        a.return_lookahead = (saved or {}).get("return_lookahead", 0)
    if a.handoff_lookahead is None:
        a.handoff_lookahead = (saved or {}).get("handoff_lookahead", 0)
    if a.inverse_transition is None:
        a.inverse_transition = (saved or {}).get("inverse_transition", False)
    if a.response_frames is None:
        a.response_frames = (saved or {}).get("response_frames", 1) if a.inverse_transition else 1
    if a.unload_pivot is None:
        a.unload_pivot = a.inverse_transition and (saved or {}).get("unload_pivot", False)
    if a.confirm_frames is None:
        a.confirm_frames = (saved or {}).get("confirm_frames", 0)
    if a.restart_roll is None:
        a.restart_roll = (saved or {}).get("restart_roll", False)
    for option, default in (
        ("mpc_worlds", 24),
        ("lookahead", 12),
        ("commit", 3),
        ("beam_stride", 0),
        ("mpc_threshold", 0.003),
    ):
        if getattr(a, option) is None:
            setattr(a, option, (saved or {}).get(option, default))
    if (
        min(a.worlds, a.mpc_worlds, a.updates, a.horizon, a.target_loops, a.commit) < 1
        or not a.commit <= a.lookahead
        or a.beam_stride < 0
        or a.return_lookahead < 0
        or (a.return_lookahead and (not a.event_plan or a.return_lookahead < a.lookahead or a.mpc_worlds % 4))
        or a.handoff_lookahead < 0
        or (
            a.handoff_lookahead
            and (not a.event_plan or a.handoff_lookahead < a.lookahead or a.mpc_worlds % 4)
        )
        or not 1 <= a.response_frames <= a.lookahead
        or (a.response_frames > 1 and not a.inverse_transition)
        or (a.unload_pivot and not a.inverse_transition)
        or a.confirm_frames < 0
        or a.confirm_frames >= a.lookahead
        or (a.confirm_frames and not a.event_plan)
        or (a.beam_stride and a.mpc_worlds % 4)
        or a.full_every < 0
        or a.full_horizon < 1
        or (a.reset_fraction is not None and not 0 <= a.reset_fraction <= 1)
    ):
        parser.error("Invalid world count, duration or lookahead")
    if a.guided_contacts is None:
        a.guided_contacts = (saved or {}).get("guided_contacts", False)
    if a.carry_plan is None:
        a.carry_plan = (saved or {}).get("carry_plan", False)
    if saved and saved["format"] != FORMAT:
        raise ValueError("Invalid lookahead policy checkpoint")
    if a.mode == "evaluate" and saved is None:
        parser.error("Evaluation requires trained weights")
    ck = saved["base"] if saved else torch.load(a.base, weights_only=True, map_location="cpu")
    if a.transfer_base:
        if not saved or a.mode != "train":
            parser.error("Base transfer requires trained selector weights in training mode")
        ck = torch.load(a.transfer_base, weights_only=True, map_location="cpu")
    lib, motor = load_motor_policy(torch, ck)
    net = make_selector(torch, a.learned_gain)
    if saved:
        net.load_state_dict(saved["early_policy"] if resume_all_phases else saved["selector"])
    early = None
    early_gain = (saved or {}).get("early_gain", (saved or {}).get("learned_gain", a.learned_gain))
    if a.specialize_from:
        early = make_selector(torch, early_gain)
        early.load_state_dict(saved.get("early_policy") or saved["selector"])
        early.eval()

    if a.selector_prior_only:
        with torch.no_grad():
            net.logit.weight.zero_()
            net.logit.bias.zero_()
            if early is not None:
                early.logit.weight.zero_()
                early.logit.bias.zero_()
    a.contact_margin = True
    if a.collect_guides and a.mode != "evaluate":
        parser.error("Collect teacher prefixes from a frozen policy")
    if a.mode == "evaluate":
        a.selector = Selector(torch, net, False, early_policy=early, specialize_from=a.specialize_from)
        t = task_for(1)
        nom = None if a.randomized_only else episode(t, lib, torch, motor, a, a.seed, save=True)[0]
        nominal_selection = a.selector.counts()
        a.selector = Selector(torch, net, False, early_policy=early, specialize_from=a.specialize_from)
        varied_task = task_for(a.worlds)
        varied = episode(
            varied_task,
            lib,
            torch,
            motor,
            a,
            a.seed,
            jitter=a.jitter_mm,
            record_world=a.record_world,
            sample_offset=a.world_offset,
        )
        metadata = dict(
            backend="cpu",
            gravity=9.81,
            substeps=32,
            checkpoint=str(a.weights),
            seed=a.seed,
            independent_plans=a.independent_plans,
            world_offset=a.world_offset,
            jitter_mm=a.jitter_mm,
            target_loops=a.target_loops,
            nominal=nom,
            randomized=varied,
            recorded_world=a.record_world,
            specialize_from=a.specialize_from,
            spool_residual=lib.spool_residual,
            reference_input=ck.get("reference_input", False),
            selector_prior_only=a.selector_prior_only,
            nominal_selection=nominal_selection,
            randomized_selection=a.selector.counts(),
            learned_gain=a.learned_gain,
            commanded_tendons=38,
            passive_tendons=8,
            servo_ke_max=t.gains()[0],
            servo_kd_max=t.gains()[1],
            max_direct_servo_force=max(t.env.servo_force_peak, varied_task.env.servo_force_peak),
            max_applied_force_on_free_coin=max(t.env.coin_input_peak, varied_task.env.coin_input_peak),
            planning_worlds=a.mpc_worlds,
            mpc_threshold=a.mpc_threshold,
            event_plan=a.event_plan,
            restart_roll=a.restart_roll,
            confirm_frames=a.confirm_frames,
            ring_roll=a.ring_roll,
            support_release=a.support_release,
            transfer_load_reward=a.transfer_load_reward,
            transfer_from=a.transfer_from,
            refine_passes=a.refine_passes,
            refine_from=a.refine_from,
            retry_thumb=a.retry_thumb,
            loaded_exit=a.loaded_exit,
            receiver_from=a.receiver_from,
            prepare_regrip=a.prepare_regrip,
            pivot_gravity=a.pivot_gravity,
            receive_support=a.receive_support,
            return_margin=a.return_margin,
            smooth_cycle=a.smooth_cycle,
            handoff_lookahead=a.handoff_lookahead,
            return_lookahead=a.return_lookahead,
            response_frames=a.response_frames,
            unload_pivot=a.unload_pivot,
            inverse_transition=a.inverse_transition,
            carry_plan=a.carry_plan,
            beam_stride=a.beam_stride,
            guided_contacts=a.guided_contacts,
            lookahead=a.lookahead,
            commit=a.commit,
        )
        write(a.output / "evaluation.json", metadata)
        if a.record_world is not None:
            fields = {k: v for k, v in metadata.items() if k not in ("nominal", "randomized")}
            write(
                a.output / f"world_{a.record_world:03d}" / "evaluation.json",
                dict(**fields, result=varied[a.record_world], cohort="../evaluation.json"),
            )
        print(
            "nominal",
            nom["loops"] if nom is not None else None,
            "randomized",
            [r["loops"] for r in varied],
            flush=True,
        )
        return
    _, snapshots = replay_examples(torch, a.guide, lib.contact_faces)
    boundaries = [s for s in snapshots if s[0] == int(s[2]["last"][0]) and s[0] > 0]
    varied = []
    for path in a.variant:
        _, samples = replay_examples(torch, path, lib.contact_faces)
        varied.extend(samples)
    late = [row for row in varied if int(row[2]["count"][0]) >= 4]
    if a.receive_support:
        late = [row for row in varied if (int(row[2]["count"][0]) - 1) % 7 + 1 in (4, 5, 6)]
    pivot = [row for row in varied if 2 <= int(row[2]["count"][0]) <= 4]
    if a.ring_roll:
        pivot = [row for row in varied if (int(row[2]["count"][0]) - 2) % 7 == 0]
    if a.return_curriculum and (not late or not pivot):
        parser.error("Missing physical perturbed return/pivot curriculum")
    opt = torch.optim.Adam(net.parameters(), lr=a.learning_rate)
    task = task_for(a.worlds)
    short_horizon = a.horizon
    log = []
    for i in range(1, a.updates + 1):
        a.selector = Selector(
            torch,
            net,
            True,
            a.credit_frames,
            early_policy=early,
            specialize_from=a.specialize_from,
            gamma=a.discount,
            gae_lambda=a.gae_lambda,
        )
        boundary = boundaries[rng.integers(len(boundaries))] if i % 3 == 0 else None
        if a.return_curriculum and i % 3:
            pool = late if i % 3 == 2 else pivot
            boundary = pool[int(rng.integers(len(pool)))]
        elif a.return_curriculum:
            boundary = None
        if a.return_curriculum and a.reset_fraction is not None:
            if rng.random() < a.reset_fraction:
                boundary = None
            else:
                pool = late if rng.random() < 0.5 else pivot
                boundary = pool[int(rng.integers(len(pool)))]
        if a.return_margin and boundary is not None and i % 3:
            receivers = [
                s for s in boundaries if int(s[2]["count"][0]) and (int(s[2]["count"][0]) - 1) % 7 in (5, 6)
            ]
            if receivers:
                boundary = receivers[int(rng.integers(len(receivers)))]
        if a.specialize_from and boundary is not None:
            specialists = [
                item
                for item in (*boundaries, *varied)
                if item[2]["count"][0]
                and (int(item[2]["count"][0]) - 1) % 7 + 1
                in (a.practice_phases or range(a.specialize_from, 8))
            ]
            if not specialists:
                raise ValueError("No physical roll-in for the selected contact stages")
            boundary = specialists[int(rng.integers(len(specialists)))]
        full = bool(a.full_every and i % a.full_every == 0)
        if a.restart_roll and a.specialize_from <= 1 and i % 4 in (1, 3):
            regrips = [
                s for s in boundaries if int(s[2]["count"][0]) >= 8 and (int(s[2]["count"][0]) - 1) % 7 == 0
            ]
            if regrips:
                boundary = regrips[-1] if i % 4 == 1 else regrips[int(rng.integers(len(regrips)))]
        a.horizon = a.full_horizon if full else short_horizon
        if full:
            boundary = None
        seed = int(rng.integers(2**30))
        jitter = a.jitter_mm * rng.uniform(0.3, 1)
        if full:
            jitter = np.r_[0.0, np.repeat(jitter, a.worlds - 1)]
        reports = episode(task, lib, torch, motor, a, seed, jitter=jitter, boundary=boundary)
        decisions = a.selector.update(opt, rng)
        row = dict(
            update=i,
            seed=seed,
            decisions=decisions,
            selection=a.selector.counts(),
            samples=sum(r["frames"] for r in reports),
            start=boundary[0] if boundary else 0,
            full_episode=full,
            full_laps=max(0, (max(r["events_advanced"] for r in reports) - 1) // 7) if full else None,
            mean_events=float(np.mean([r["events_advanced"] for r in reports])),
            max_events=max(r["events_advanced"] for r in reports),
            mean_return=float(np.mean([r["episode_return"] for r in reports])),
        )
        log.append(row)
        print(row, flush=True)
        if i == 1 or i % 4 == 0 or i == a.updates:
            name = a.output / f"choice_{i:04d}.pt"
            tmp = name.with_suffix(".tmp")
            torch.save(
                dict(
                    format=FORMAT,
                    base=ck,
                    selector=net.state_dict(),
                    early_policy=early.state_dict() if early is not None else None,
                    early_gain=early_gain,
                    practice_phases=a.practice_phases,
                    specialize_from=a.specialize_from,
                    learned_gain=a.learned_gain,
                    training_credit_frames=a.credit_frames,
                    discount=a.discount,
                    gae_lambda=a.gae_lambda,
                    return_curriculum=a.return_curriculum,
                    event_plan=a.event_plan,
                    restart_roll=a.restart_roll,
                    confirm_frames=a.confirm_frames,
                    ring_roll=a.ring_roll,
                    support_release=a.support_release,
                    transfer_load_reward=a.transfer_load_reward,
                    transfer_from=a.transfer_from,
                    refine_passes=a.refine_passes,
                    refine_from=a.refine_from,
                    retry_thumb=a.retry_thumb,
                    loaded_exit=a.loaded_exit,
                    receiver_from=a.receiver_from,
                    prepare_regrip=a.prepare_regrip,
                    pivot_gravity=a.pivot_gravity,
                    receive_support=a.receive_support,
                    return_margin=a.return_margin,
                    smooth_cycle=a.smooth_cycle,
                    independent_plans=a.independent_plans,
                    handoff_lookahead=a.handoff_lookahead,
                    return_lookahead=a.return_lookahead,
                    response_frames=a.response_frames,
                    unload_pivot=a.unload_pivot,
                    inverse_transition=a.inverse_transition,
                    training_guides=[str(a.guide), *(str(v) for v in a.variant)],
                    update=i,
                    seed=a.seed,
                    mpc_worlds=a.mpc_worlds,
                    lookahead=a.lookahead,
                    carry_plan=a.carry_plan,
                    beam_stride=a.beam_stride,
                    guided_contacts=a.guided_contacts,
                    commit=a.commit,
                    mpc_threshold=a.mpc_threshold,
                    mpc_tracking=a.mpc_tracking,
                ),
                tmp,
            )
            tmp.replace(name)
            write(a.output / "training.json", log)


if __name__ == "__main__":
    main()
