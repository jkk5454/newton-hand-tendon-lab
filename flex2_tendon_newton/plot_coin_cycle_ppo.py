"""Plot full-start training and paired validation curves from coin_cycle_ppo.py."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager


def extract(report):
    rounds = report["rounds"]
    episodes = [0]
    arms = {}
    for row in rounds:
        episodes.append(episodes[-1] + sum(batch["episodes"]["n"] for batch in row["updates"][0]))
    for j, name in enumerate(("shaped", "sparse")):
        scores = [report["initial"]] + [row[name] for row in rounds]
        validation = {
            "initial_grip": [100 * v["milestones"][0] / v["n"] for v in scores],
            "first": [100 * v["milestones"][1] / v["n"] for v in scores],
            "outward": [100 * v["milestones"][2] / v["n"] for v in scores],
            "cycle": [100 * v["milestones"][4] / v["n"] for v in scores],
            "crossed": [100 * v["middle_cross"] / v["n"] for v in scores],
            "turn": [v["mean_first_turn"] for v in scores],
            "return": [sum(v["mean_terms"]) for v in scores],
        }
        training = []
        for row in rounds:
            batches = [b["episodes"] for b in row["updates"][j] if b["entry_stage"] == 0]
            training.append(
                float(
                    np.average(
                        [sum(b["mean_terms"]) for b in batches],
                        weights=[b["n"] for b in batches],
                    )
                )
            )
        arms[name] = {"validation": validation, "training_return": training}
    return {
        "episodes": episodes,
        "arms": arms,
        "validation_worlds": report["initial"]["n"],
    }


def paired_holdout(report, root):
    """Compare independent runs on exactly the same full-start position/tilt perturbations."""
    groups = {
        "initial": "test_{}" if report["best_round"] == 0 else "test_initial_{}",
        "progress_reward": "test_{}"
        if report["best_trained_round"] == report["best_round"]
        else "test_trained_{}",
        "milestones_only": "test_control_{}",
    }
    samples = {}
    common_offsets = None
    for arm, template in groups.items():
        offsets, trials = [], []
        for batch in (1, 2):
            record = json.loads((root / template.format(batch) / "evaluation.json").read_bytes())
            if record["summary"]["n"] != len(record["trials"]) or len(record["offsets"]) != len(
                record["trials"]
            ):
                raise ValueError(f"Inconsistent evaluation counts for {arm}")
            offsets.extend(record["offsets"])
            trials.extend(record["trials"])
        if common_offsets is None:
            common_offsets = offsets
        if offsets != common_offsets or len({tuple(o) for o in offsets}) != len(offsets):
            raise ValueError(f"Unpaired or duplicate held-out starts for {arm}")
        if any(t["entry_stage"] != 0 for t in trials):
            raise ValueError("An auxiliary episode was counted as a full start")
        samples[arm] = trials

    def events(t):
        frames = t["milestone_frames"]
        if bool(frames[4]) != t["cycle"] or bool(frames[2]) != t["outward"]:
            raise ValueError("Full-start stage labels disagree")
        return [
            bool(frames[0]),
            t["crossed"][1],
            bool(frames[1]),
            bool(frames[2]),
            bool(frames[3]),
            bool(frames[4]),
        ]

    flags = {arm: np.array([events(t) for t in trials]) for arm, trials in samples.items()}
    comparison = {}
    for arm, trials in samples.items():
        delta = flags[arm].astype(int) - flags["milestones_only"].astype(int)
        comparison[arm] = {
            "passed_counts": flags[arm].sum(0).tolist(),
            "paired_improvements_over_milestones": (delta > 0).sum(0).tolist(),
            "paired_regressions_against_milestones": (delta < 0).sum(0).tolist(),
            "failures": dict(Counter(t["failure"] for t in trials)),
            "mean_supported_first_turn_deg": float(np.mean([t["peak_turn_deg"][1] for t in trials])),
            "reached_150deg_with_support": sum(t["peak_turn_deg"][1] >= 150 for t in trials),
            "any_first_qualifying_hold_frame": sum(t["peak_hold_frames"][1] > 0 for t in trials),
            "longest_first_qualifying_hold_frames": max(t["peak_hold_frames"][1] for t in trials),
        }
    return {
        "independent_full_starts_per_arm": len(common_offsets),
        "event_order": [
            "initial_grip",
            "crossed_middle",
            "held_middle_ring",
            "reached_ring_little",
            "returned_middle_ring",
            "completed_cycle",
        ],
        "selected_rounds": {
            "initial": 0,
            "progress_reward": report["best_trained_round"],
            "milestones_only": report["best_control_round"],
        },
        "comparison": comparison,
    }


def plot(report, output):
    data = extract(report)
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    x = data["episodes"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.82, bottom=0.12, hspace=0.5, wspace=0.36)
    fig.suptitle("Xynova 四指翻币  |  全程 PPO 学习曲线", y=0.98, fontsize=19)
    fig.text(
        0.5,
        0.92,
        f"每轮使用同一组 {data['validation_worlds']} 个扰动起点验证，所有评估均从食指与中指夹币开始",
        ha="center",
        fontsize=11,
    )
    for name, label, color in [
        ("shaped", "里程碑＋动作进度奖励", "#167f78"),
        ("sparse", "里程碑奖励", "#b1662e"),
    ]:
        arm = data["arms"][name]
        v = arm["validation"]
        for ax, key in zip(
            axes.flat,
            ("turn", "crossed", "first", "training_return", "outward", "cycle"),
            strict=True,
        ):
            is_training = key == "training_return"
            ax.plot(
                x[1:] if is_training else x,
                arm[key] if is_training else v[key],
                marker="o" if name == "shaped" else "x",
                markersize=7,
                linestyle="-" if name == "shaped" else "--",
                color=color,
                label=label,
                markerfacecolor="none",
            )
    for ax, title, ylabel in zip(
        axes.flat,
        [
            "验证 · 第一拍受支撑的最大转角",
            "验证 · 有支撑地翻过中指",
            "验证 · 中指与无名指接稳",
            "采样 · 完整起点回合的平均回报",
            "验证 · 无名指与小指接稳",
            "验证 · 完成四次连续交接",
        ],
        [
            "跨起点平均转角 (°)",
            "占验证起点 (%)",
            "首拍成功率 (%)",
            "统一奖励口径 (分/回合)",
            "去程成功率 (%)",
            "往返成功率 (%)",
        ],
    ):
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xlabel("单组累计训练回合数")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 1].set_ylim(-3, 103)
    axes[1, 1].set_ylim(-3, 103)
    axes[1, 2].set_ylim(-3, 103)
    axes[0, 2].set_ylim(
        -0.5,
        max(
            10.0,
            max(max(a["validation"]["first"]) for a in data["arms"].values()) + 2.0,
        ),
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.085,
        0.028,
        "训练曲线含探索噪声，两组均按里程碑、动作进度和动作变化三项合计重算回报。验证使用均值动作。",
        fontsize=10,
    )
    pending = output.with_suffix(".partial.png")
    fig.savefig(pending, dpi=150)
    plt.close(fig)
    pending.replace(output)
    return data


def gravity_holdout_comparison(report, root):
    arms = ("curriculum", "fixed")
    common_offsets = None
    weights = {"final": {arm: [root / f"test_{arm}_{i}.json" for i in (1, 2)] for arm in arms}}
    early = {arm: [root / f"round1_holdout_{arm}/test_{i}/evaluation.json" for i in (1, 2)] for arm in arms}
    if all(path.exists() for paths in early.values() for path in paths):
        weights["round_1"] = early
    results = {}
    for checkpoint, paths in weights.items():
        group = {}
        first = {}
        for arm in arms:
            batches = [json.loads(path.read_bytes()) for path in paths[arm]]
            offsets = [v for batch in batches for v in batch["offsets"]]
            if common_offsets is None:
                common_offsets = offsets
            trials = [t for batch in batches for t in batch["trials"]]
            if offsets != common_offsets or len(set(map(tuple, offsets))) != len(trials):
                raise ValueError("The gravity comparison requires matched unique test starts")
            passed = np.array([t["milestone_frames"] for t in trials]) > 0
            first[arm] = passed[:, 1]
            next_turn = [t["peak_turn_deg"][2] for t, held in zip(trials, first[arm]) if held]
            group[arm] = {
                "episodes": len(trials),
                "milestone_counts": passed.sum(0).tolist(),
                "second_turn_with_support_deg_after_first_catch": next_turn,
                "outcomes": dict(Counter(t["failure"] for t in trials)),
            }
        group["first_catch_pairs"] = {
            "both": int((first["curriculum"] & first["fixed"]).sum()),
            "curriculum_only": int((first["curriculum"] & ~first["fixed"]).sum()),
            "fixed_only": int((~first["curriculum"] & first["fixed"]).sum()),
        }
        results[checkpoint] = group
    return {
        "gravity_m_s2": 9.81,
        "seeds": report["settings"]["heldout_seeds"],
        "stages": report["settings"]["stages"],
        "weights": results,
    }


def plot_gravity(report, output):
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    fig.suptitle("Xynova 手背翻币  |  渐增重力与固定重力 PPO", fontsize=17)
    updates = report["updates"]
    rounds = report["rounds"]
    n = report["settings"]["worlds"]
    x = np.arange(len(rounds) + 1)
    for arm, name, color, marker in [
        ("curriculum", f"从 {report['settings']['schedule_m_s2'][0]:g} m/s² 逐步增加", "#167f78", "o"),
        ("fixed", "始终使用 9.81 m/s²", "#b1662e", "x"),
    ]:
        kw = {
            "color": color,
            "label": name,
            "marker": marker,
            "markersize": 7,
            "fillstyle": "none",
        }
        scores = [report["baseline"]["9.81"]] + [row[arm] for row in rounds]
        axes[0, 0].plot(
            [row["update"] for row in updates],
            [row[arm]["gravity_m_s2"] for row in updates],
            **kw,
        )
        axes[0, 1].plot(x, [100 * s["middle_cross"] / s["n"] for s in scores], **kw)
        axes[1, 0].plot(x, [100 * s["milestones"][1] / s["n"] for s in scores], **kw)
        axes[1, 1].plot(x, [100 * s["milestones"][4] / s["n"] for s in scores], **kw)
    axes[0, 0].set(xlabel="PPO 更新批次", ylabel="向下加速度 (m/s²)", title="训练中实际下发的重力")
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=9)
    for ax, title in zip(
        (axes[0, 1], axes[1, 0], axes[1, 1]),
        ("在中指支撑下翻过指背", "中指与无名指接稳（首拍）", "四次连续交接并返回起点"),
    ):
        ax.set(
            title=title,
            xlabel="训练轮次（0 为共同起始策略）",
            ylabel=f"正常重力验证成功率（%，每轮 {n} 次）",
            xticks=x,
            ylim=(-3, 103),
        )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    pending = output.with_suffix(".partial.png")
    fig.savefig(pending, dpi=150)
    plt.close(fig)
    pending.replace(output)


def plot_two_handoffs(report, output):
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), layout="constrained")
    fig.suptitle("Xynova 手背翻币  |  第二拍专项 PPO", fontsize=17)
    updates = [u for u in report["updates"] if not u["full_start"]]
    ax = axes[0]
    ax.scatter(
        [u["batch"] for u in updates],
        [u.get("measured_first", u["score"])["max_second_turn_deg"] for u in updates],
        s=20,
        color="#167f78",
        label="该批受支撑的最大转角",
    )
    ax.axhline(150, ls="--", lw=1, color="#6c6c6c", label="交接要求 150°")
    ax.set(xlabel="PPO 更新批次", ylabel="第二拍转角（°）", ylim=(-5, 185), title="从实测中无夹姿附近练习")
    ax = axes[1]
    batches = report["settings"]["batches_per_round"]
    for source, label, marker in (
        ("measured_first", "首拍实测夹姿", "o"),
        ("isolated_receiver", "独立示例中段", "s"),
        ("on_policy_ring_cross", "策略越过无名指后", "^"),
    ):
        xs, rates = [], []
        for round_row in report["rounds"]:
            k = round_row["round"]
            groups = [
                u[source] if source in u else u["score"]
                for u in updates
                if (k - 1) * batches < u["batch"] <= k * batches
                and (source in u or (source == "measured_first" and "isolated_receiver" not in u))
            ]
            n = sum(g["episodes"] for g in groups)
            if n:
                xs.append(k)
                rates.append(100 * sum(g["second_hold"] for g in groups) / n)
        if xs:
            ax.plot(xs, rates, label=label, marker=marker)
    ax.set(
        xlabel="训练轮次",
        ylabel="第二拍接稳率（%）",
        title="不同训练起点的接币结果",
        xticks=[r["round"] for r in report["rounds"]],
    )
    ax.set_ylim(-1, max(10, ax.get_ylim()[1]))
    scores = [report["baseline"]] + [r["score"] for r in report["rounds"]]
    labels = ["基线"] + [f"第 {r['round']} 轮" for r in report["rounds"]]
    if "heldout" in report:
        scores += report["heldout"]
        labels += [f"独立 {i + 1}" for i in range(len(report["heldout"]))]
    x = np.arange(len(scores))
    ax = axes[2]
    for i, (name, label) in enumerate(
        (("first", "首拍接稳"), ("ring_cross", "第二拍越过无名指"), ("two_handoffs", "两拍接稳"))
    ):
        ax.bar(
            x + (i - 1) * 0.24,
            [100 * s[name] / s["episodes"] for s in scores],
            width=0.21,
            label=label,
            color=("#65778a", "#b1662e", "#167f78")[i],
        )
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="占食中起点（%）",
        ylim=(0, 100),
        title="正常重力下连续积分",
        xlabel="验证轮次与独立测试批次",
    )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(loc="best", frameon=False, fontsize=9)
    pending = output.with_suffix(".partial.png")
    fig.savefig(pending, dpi=150)
    plt.close(fig)
    pending.replace(output)


def plot_handoff_timing(record, output):
    """Show geometry and opposite-face loads from the same unmodified test trajectory."""
    first = record["summary"]["milestone_frames"][1]
    if not first:
        return
    rows = record["frames"][first:]
    t = np.array([r["t"] for r in rows])
    normals = np.array([r["face_axis_palm"] for r in rows])
    turn = np.degrees(np.arccos(np.clip(normals @ normals[0], -1, 1)))
    ring = np.array([r["face_force_minus_N"]["RF"] for r in rows])
    little = np.array([r["face_force_plus_N"]["LF"] for r in rows])
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(9, 5.6), layout="constrained")
    fig.suptitle("第一批独立测试  |  首拍接稳后的币面与夹力")
    a.plot(t, turn, "o-", color="#167f78", label="相对首拍夹稳姿态的转角")
    a.axhline(150, ls="--", color="#777777", label="角度门槛 150°")
    a.set(ylabel="转角（°）", ylim=(-5, 185))
    b.plot(t, ring, "o-", color="#815124", label="无名指 · 负侧币面")
    b.plot(t, little, "s-", color="#28669a", label="小指 · 正侧币面")
    b.axhline(0.012, ls="--", color="#777777", label="单侧夹力门槛 0.012 N")
    b.set_yscale("symlog", linthresh=0.012)
    b.set_yticks([0, 0.012, 0.05, 0.2, 1], ["0", "0.012", "0.05", "0.2", "1"])
    b.set(ylabel="平均接触力（N）", xlabel="从食中夹姿起步的仿真时间（s）")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    pending = output.with_suffix(".partial.png")
    fig.savefig(pending, dpi=150)
    plt.close(fig)
    pending.replace(output)


def plot_intercept_ablation(report, output):
    from matplotlib.colors import LinearSegmentedColormap

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    arms = report["arms"]
    n = arms["reference"]["episodes"]
    titles = ("原时序", "小指提前", "接币逐帧修正", "提前＋逐帧")
    groups = ("reference", "early", "per_frame", "both")
    metrics = ("first", "ring_cross", "geometry", "opposition", "simultaneous", "strict_frame", "two")
    labels = (
        "首拍接稳",
        "越过无名指",
        "转角、横移\n均达标",
        "双侧夹力\n达标",
        "几何与夹力\n同帧达标",
        "完整判据\n至少一帧",
        "连续两拍\n均接稳",
    )
    cells = np.array([[arms[g]["counts"][m] for m in metrics] for g in groups])
    fig, ax = plt.subplots(figsize=(11.8, 4.2))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.69, bottom=0.19)
    fig.text(0.04, 0.92, "Xynova 手背翻币  |  提前移动小指、加快接币修正有何影响？", fontsize=17)
    fig.text(
        0.04,
        0.83,
        f"每组在相同的 {n} 个食中夹姿上验证，格内为达到该条件的起点数。重力 9.81 m/s²。",
        fontsize=10,
    )
    colors = LinearSegmentedColormap.from_list("catch_counts", ["#f4f7f6", "#147772"])
    vmax = max(1, cells.max())
    ax.imshow(cells, cmap=colors, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), value in np.ndenumerate(cells):
        ax.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            fontsize=14,
            color="white" if value / vmax > 0.60 else "#153b3c",
        )
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_yticks(np.arange(len(titles)), titles)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    fig.text(
        0.04,
        0.06,
        "第二拍的几何门槛为 150° 和 10 mm，夹力门槛为两侧各 0.012 N。接稳需要连续 7 帧满足完整接触判据。",
        fontsize=9,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_support_comparison(folder, rounds):
    """Show like-for-like frozen evaluations and actual full-start catches over time."""
    reference = json.loads((folder / "reference.json").read_bytes())
    latest = rounds[-1]
    fig = plt.figure(figsize=(10, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.2, 1))
    for col, (ref_key, key, title) in enumerate(
        (
            ("full", "validation", "食指与中指夹姿起步"),
            ("measured_first", "measured_first", "实测中指与无名指夹姿起步"),
        )
    ):
        ax = fig.add_subplot(grid[0, col])
        labels = ["首拍夹稳", "触及无名指翻转判据", "向上托币翻至 120°", "随后小指接触", "第二拍夹稳"]
        keys = ["first", "ring_cross", "upward_120", "later_little_face", "held"]
        if col:
            labels, keys = labels[1:], keys[1:]
        positions = np.arange(len(keys))
        for label, data, shift, color in (
            ("原策略", reference[ref_key], -0.18, "#597284"),
            ("新 PPO", latest[key], 0.18, "#178477"),
        ):
            bars = ax.barh(positions + shift, [data[k] for k in keys], 0.32, label=label, color=color)
            ax.bar_label(bars, padding=3, fontsize=9)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(
            0, max(5, max(reference[ref_key][k] for k in keys), max(latest[key][k] for k in keys)) * 1.17
        )
        ax.set(xlabel=f"达到条件的回合数（每组 {latest[key]['episodes']} 次）", title=title)
        ax.legend(frameon=False, loc="lower right")
        ax.spines[["right", "top"]].set_visible(False)
    ax = fig.add_subplot(grid[1, :])
    xs = [r["round"] for r in rounds]
    for key, label, marker in (
        ("first", "首拍夹稳", "o"),
        ("upward_120", "向上托币翻至 120°", "^"),
        ("full", "完整两拍", "s"),
    ):
        ax.plot(xs, [r["validation"][key] for r in rounds], marker=marker, label=label)
    if len(xs) <= 10:
        ax.set_xticks(xs)
        ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set(xlabel="PPO 训练轮次", ylabel="达到条件的回合数", title="从食中夹姿连续运行的冻结验证")
    ax.set_ylim(bottom=-0.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"Xynova 无名指承重与小指接币 · 第 {latest['round']} 轮")
    temp = folder / "learning_curve.partial.png"
    fig.savefig(temp, dpi=140)
    plt.close(fig)
    temp.replace(folder / "learning_curve.png")


def plot_spin_learning(folder, current_round):
    from matplotlib.ticker import MaxNLocator

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(font)
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    start = max(1, current_round - 49)
    directory = folder / "metrics"
    rounds = [
        json.loads((directory / f"validation_{k:07d}.json").read_bytes())
        for k in range(start, current_round + 1)
    ]
    protocol = json.loads((folder / "protocol.json").read_bytes())
    if protocol["format"] == "flex2.support_transfer.v1":
        plot_support_comparison(folder, rounds)
        return
    batches_per_round = len(protocol["train_schedule"])
    updates = [
        json.loads((directory / f"update_{u:07d}.json").read_bytes())
        for u in range((start - 1) * batches_per_round + 1, current_round * batches_per_round + 1)
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    x = [r["round"] for r in rounds]
    for key, label, marker in (("first", "中指与无名指接稳", "o"), ("full", "连续两拍接稳", "s")):
        left.plot(
            x,
            [100 * r["validation"][key] / r["validation"]["episodes"] for r in rounds],
            marker=marker,
            label=label,
        )
    left.set(title="食中起步 · 冻结策略验证", xlabel="训练轮次", ylabel="成功率（%）", ylim=(-2, 102))
    if len(x) <= 8:
        left.set_xticks(x)
        left.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    else:
        left.xaxis.set_major_locator(MaxNLocator(integer=True))
    left.legend(frameon=False)
    for key, label in (
        ("measured_first", "实测首拍终态"),
        ("full", "食中起点"),
        ("receiver", "混合接币练习"),
    ):
        selected = [u for u in updates if u["source"] == key]
        right.plot(
            [u["update"] for u in selected],
            [u["physics"]["supported_120deg_spin_median_rad_s"] for u in selected],
            marker="o",
            label=label,
        )
    right.set(
        title="训练中首次受支撑越过 120° 时的角速度", xlabel="PPO 更新次数", ylabel="角速度中位数（rad/s）"
    )
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.set_ylim(bottom=0)
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Xynova 手背翻币 · 正常重力长期训练（第 {start} 至 {current_round} 轮）")
    temp = folder / "learning_curve.partial.png"
    fig.savefig(temp, dpi=140)
    plt.close(fig)
    temp.replace(folder / "learning_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes())
    if report.get("format") in ("flex2.spin_ppo.v1", "flex2.support_transfer.v1"):
        status = json.loads(args.report.with_name("status.json").read_bytes())
        if not status["validated_rounds"]:
            parser.error("The first validation is still pending")
        plot_spin_learning(args.report.parent, status["validated_rounds"])
    elif "arms" in report and "test_seeds" in report.get("protocol", {}):
        if not report.get("complete"):
            parser.error("The four independent test arms must finish before plotting")
        plot_intercept_ablation(report, args.report.with_name("paired_outcomes.png"))
    elif not report.get("rounds"):
        parser.error("At least one completed training and validation round is required")
    elif "auxiliary_catches" in report.get("settings", {}):
        plot_two_handoffs(report, args.report.with_name("learning_curve.png"))
        example = args.report.parent / "holdout_1" / "trajectory.json"
        if example.exists():
            plot_handoff_timing(
                json.loads(example.read_bytes()), args.report.with_name("holdout_contact_timing.png")
            )
    elif "schedule_m_s2" in report.get("settings", {}):
        plot_gravity(report, args.report.with_name("learning_curve.png"))
        if report.get("complete"):
            comparison = gravity_holdout_comparison(report, args.report.parent)
            output = args.report.with_name("paired_holdout.json")
            pending = output.with_suffix(".partial.json")
            pending.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
            pending.replace(output)
    else:
        plot(report, args.report.with_name("learning_curve.png"))
    if "held_out_trained" in report and "held_out_initial" in report and "held_out_control" in report:
        summary = paired_holdout(report, args.report.parent)
        out = args.report.with_name("paired_holdout.json")
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
