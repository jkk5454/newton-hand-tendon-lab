"""Export verified Flex2 hand poses and test a fixed roll under initial coin perturbations."""

import argparse
import contextlib
import io
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from coin_roll_shooting import FPS, Shooting, audit, native_quat, pose_rotation
from scipy.spatial.transform import Rotation


def read(directory):
    config = json.loads((directory / "report.json").read_bytes())
    trial = Shooting(
        config["substeps_per_frame"], config["stiffness"], threads=1, contact_time=config["contact_time"]
    )
    return trial, np.load(directory / "shooting.npz")


def export(directory):
    trial, archive = read(directory)
    raw = json.loads((directory / "audit.json").read_bytes())
    milestones = raw["score"]["milestones"]
    if not milestones[2] or raw["score"]["end_replay_max_qpos_difference"] > 1e-10:
        raise ValueError("Only export a verified continuous outward roll")
    source = trial.source
    d, m = trial.data[0], trial.model
    model_ids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, s) for s in trial.ref_labels]
    visible = np.array(model_ids) >= 0
    if any("winch" not in name for name, k in zip(trial.ref_labels, model_ids) if k == -1):
        raise ValueError("Every hand link and the coin must have measured poses")
    frames = []
    for i, state in enumerate(np.vstack((archive["initial"], archive["state"]))):
        mj.mj_setState(m, d, state, mj.mjtState.mjSTATE_FULLPHYSICS)
        mj.mj_kinematics(m, d)
        bodies = np.array(source["frames"][0]["body_q"])
        ids = np.array(model_ids)[visible]
        bodies[visible] = np.column_stack((d.xpos[ids], np.roll(d.xquat[ids], -1, axis=1)))
        group = raw["groups"]
        row = raw["frames"][i - 1] if i else {k: [0.0] * len(group) for k in ("up_N", "minus_N", "plus_N")}
        normal = d.xmat[trial.coin_body].reshape(3, 3)[:, 2] @ d.xmat[trial.palm].reshape(3, 3)
        frames.append(
            {
                "t": float(state[0]),
                "body_q": bodies.tolist(),
                "coin_pose": bodies[trial.ref_labels.index("training_coin")].tolist(),
                "face_axis_palm": normal.tolist(),
                "support_N": dict(zip(group, row["up_N"])),
                "face_force_minus_N": dict(zip(group, row["minus_N"])),
                "face_force_plus_N": dict(zip(group, row["plus_N"])),
            }
        )
    doc = {
        "physics_label": "MuJoCo 关节驱动",
        "settings": source["settings"],
        "hidden_bodies": [name for name, k in zip(trial.ref_labels, model_ids) if k == -1],
        "fps": FPS,
        "body_labels": source["body_labels"],
        "frames": frames,
        "summary": {
            "milestone_frames": milestones,
            "provenance": "uninterrupted_mujoco_joint_servos",
            "more_frames": len(frames) - 1 - milestones[2],
        },
    }
    (directory / "ovrtx_trajectory.json").write_text(json.dumps(doc, separators=(",", ":")))


def export_newton(directory):
    """Use the Newton state and measured force samples, with the existing Flex2 display meshes."""
    from coin_roll_shooting import FIRST
    from coin_validation import GROUPS

    report = json.loads((directory / "report.json").read_bytes())
    milestones = report["route_milestones"]
    if not (0 < milestones[0] < milestones[1] < milestones[2]) or report["free_coin_inputs"]:
        raise ValueError("Expected a continuous outward roll of the free coin")
    rows = json.loads((directory / "frames.json").read_bytes())
    template = json.loads(FIRST.read_bytes())
    with np.load(directory / "executed.npz", allow_pickle=False) as recording:
        poses = recording["body_q"]
        labels = [str(label).split("/")[-1] for label in recording["body_labels"]]
    if len(poses) != len(rows) + 1 or len(set(labels)) != len(labels):
        raise ValueError("Incomplete or ambiguous Newton pose recording")
    shown = template["body_labels"]
    visible = [i for i, label in enumerate(shown) if "winch" not in label]
    measured = [labels.index(shown[i].split("/")[-1]) for i in visible]
    coin, palm = (labels.index(name) for name in ("training_coin", "WR2_Link"))
    frames = []
    for i, pose in enumerate(poses):
        body_q = np.array(template["frames"][0]["body_q"])
        body_q[visible] = pose[measured]
        normal = (Rotation.from_quat(pose[palm, 3:]).inv() * Rotation.from_quat(pose[coin, 3:])).apply(
            [0, 0, 1]
        )
        row = (
            rows[i - 1]
            if i
            else {key: [0.0] * len(GROUPS) for key in ("up_N", "negative_N", "positive_N")}
        )
        if i and not np.allclose(row["axis_palm"], normal, atol=1e-6):
            raise ValueError(f"Newton pose and contact samples disagree at frame {i}")
        frames.append(
            {
                "t": i / FPS,
                "body_q": body_q.tolist(),
                "coin_pose": pose[coin].tolist(),
                "face_axis_palm": normal.tolist(),
                "support_N": dict(zip(GROUPS, row["up_N"], strict=True)),
                "face_force_minus_N": dict(zip(GROUPS, row["negative_N"], strict=True)),
                "face_force_plus_N": dict(zip(GROUPS, row["positive_N"], strict=True)),
            }
        )
    data = {
        "physics_label": "Newton SolverMuJoCo (CPU)",
        "settings": template["settings"],
        "body_labels": shown,
        "hidden_bodies": [s for s in shown if "winch" in s],
        "fps": FPS,
        "frames": frames,
        "summary": {
            "milestone_frames": milestones,
            "provenance": "continuous_newton_solver_mujoco_cpu",
            "more_frames": len(rows) - milestones[2],
        },
    }
    (directory / "ovrtx_trajectory.json").write_text(json.dumps(data, separators=(",", ":")))


def evaluate(pair):
    directory, offset, angle = pair
    trial, archive = read(directory)
    initial = archive["initial"].copy()
    coin = 1 + trial.coin_adr
    initial[coin : coin + 3] += offset
    if np.any(angle):
        initial[coin + 3 : coin + 7] = native_quat(
            Rotation.from_rotvec(angle) * pose_rotation(initial[coin + 3 : coin + 7])
        )
    # All actuator samples are held fixed across evaluations.
    ctrl = archive["ctrl"]
    trajectory = trial.simulate(ctrl[None], initial[None])[0, trial.substeps - 1 :: trial.substeps]
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)
        np.savez(p / "shooting.npz", initial=initial, ctrl=ctrl, state=trajectory)
        with contextlib.redirect_stdout(io.StringIO()):
            result = audit(trial, p)
    return dict(
        offset_world_mm=(offset * 1000).tolist(),
        rotation_vector_world_deg=np.degrees(angle).tolist(),
        **result,
    )


def validate(directory, count):
    groups = []
    rng = np.random.default_rng(17113)
    for mm, deg in [(0, 0), (0.025, 0.10), (0.10, 0.25), (0.25, 0.5)]:
        n = 1 if mm == 0 else count
        # Uniform independent directions and magnitudes, bounded by the specified radii.
        dirs = rng.normal(size=(n, 2, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        dirs *= rng.uniform(0, 1, size=(n, 2, 1))
        cases = [(directory, v[0] * mm / 1000, v[1] * np.radians(deg)) for v in dirs]
        with ProcessPoolExecutor(4) as workers:
            episodes = list(workers.map(evaluate, cases))
        first = sum(int(r["milestones"][1] > 0) for r in episodes)
        full = sum(int(r["milestones"][2] > 0) for r in episodes)
        groups.append(
            {
                "max_offset_mm": mm,
                "max_rotation_deg": deg,
                "episodes": n,
                "first": first,
                "full": full,
                "results": episodes,
            }
        )
        (directory / "open_loop_robustness.json").write_text(
            json.dumps(
                {
                    "seed": 17113,
                    "gravity": 9.81,
                    "controls": "fixed archived hand commands",
                    "all_groups": groups,
                },
                indent=2,
            )
        )
        print(mm, deg, n, first, full, flush=True)


def compare(directory, feedback):
    baseline = json.loads((directory / "open_loop_robustness.json").read_bytes())["all_groups"]
    archive = np.load(directory / "shooting.npz")
    trial, _ = read(directory)
    adr = 1 + trial.coin_adr
    groups = {}
    for report in sorted(feedback.glob("*/report.json")):
        case = json.loads(report.read_bytes())
        audit_path = report.parent / "audit.json"
        if not audit_path.exists():
            continue
        group, idx = case.get("perturbation_group", 1), case["case"]
        source = baseline[group]["results"][idx]
        expected = archive["initial"].copy()
        expected[adr : adr + 3] += np.array(source["offset_world_mm"]) * 0.001
        expected[adr + 3 : adr + 7] = native_quat(
            Rotation.from_rotvec(np.radians(source["rotation_vector_world_deg"]))
            * pose_rotation(expected[adr + 3 : adr + 7])
        )
        actual = np.load(report.parent / "shooting.npz")
        np.testing.assert_array_equal(actual["initial"], expected)
        result = json.loads(audit_path.read_bytes())["score"]
        if result["end_replay_max_qpos_difference"] > 1e-10:
            raise ValueError(f"Recorded state failed continuous replay: {report.parent}")
        key = f"group_{group}_" + ("development" if group == 1 and idx < 4 else "evaluation")
        record = groups.setdefault(
            key,
            {
                "n": 0,
                "fixed_first": 0,
                "fixed_full": 0,
                "feedback_first": 0,
                "feedback_full": 0,
                "episodes": [],
            },
        )
        record["n"] += 1
        for name, values in (("fixed", source), ("feedback", result)):
            record[name + "_first"] += int(values["milestones"][1] > 0)
            record[name + "_full"] += int(values["milestones"][2] > 0)
        record["episodes"].append({"case": idx, "path": str(audit_path), "milestones": result["milestones"]})
    (feedback / "paired_evaluation.json").write_text(
        json.dumps({"groups": groups, "gravity_m_s2": 9.81}, indent=2)
    )
    for k, v in groups.items():
        print(k, {field: count for field, count in v.items() if field != "episodes"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--test", type=int, default=0)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--newton", action="store_true", help="Export measured SolverMuJoCo poses")
    args = parser.parse_args()
    if args.newton:
        export_newton(args.directory)
    elif args.compare:
        compare(args.directory, args.compare)
    elif args.test:
        validate(args.directory, args.test)
    else:
        export(args.directory)
