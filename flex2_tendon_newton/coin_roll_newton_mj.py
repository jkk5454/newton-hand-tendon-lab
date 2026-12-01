"""Replay archived Flex2 joint commands through Newton's public MJCF importer and SolverMuJoCo."""

import argparse
import importlib.util
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import newton
import numpy as np
import warp as wp
from coin_cycle_ppo import Route
from coin_roll_loop_verify import anatomy, mask_telemetry, orientation_error
from coin_roll_loop_verify import evaluate as evaluate_loops
from coin_roll_shooting import RESULTS, hand_scene
from coin_validation import GROUPS
from scipy.spatial.transform import Rotation


def leaf(name):
    return str(name).split("/")[-1]


def run(args, on_frame=None):
    """Run one live Newton episode; on_frame(compiled_model,data) receives the initial state and every 30 Hz endpoint."""
    opts = {
        "output": None,
        "commands": None,
        "source": None,
        "frames": None,
        "warp_site": None,
        "hull_vertices": None,
        "feedback": False,
        "planner_factory": None,
        "feedback_seed": 83117,
        "population": 64,
    }
    opts.update(vars(args))
    args = SimpleNamespace(**opts)
    if args.warp_site is None and importlib.util.find_spec("mujoco_warp") is None:
        site = (
            RESULTS.parents[3]
            / "newton"
            / ".venv"
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        if (site / "mujoco_warp").is_dir():
            args.warp_site = site
    if args.warp_site is not None and str(args.warp_site) not in sys.path:
        sys.path.append(str(args.warp_site))
    if args.output is None:
        with tempfile.TemporaryDirectory(prefix="flex2-newton-") as temp:
            return _run(args, on_frame, Path(temp), False)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    return _run(args, on_frame, out, True)


def _run(args, on_frame, out, persist):
    command_archive = None
    if args.commands is not None:
        command_archive = np.load(args.commands, allow_pickle=False)
    if args.source is not None:
        source = Path(args.source)
        meta = json.loads((source / "report.json").read_bytes())
        archive = np.load(source / "shooting.npz", allow_pickle=False)
    elif command_archive is not None:
        archive = command_archive
        missing = {"substeps", "stiffness", "contact_time", "initial", "ctrl"} - set(archive.files)
        if missing:
            raise ValueError(f"Standalone command file is missing physical input fields: {sorted(missing)}")
        meta = {
            "substeps_per_frame": int(archive["substeps"]),
            "stiffness": float(archive["stiffness"]),
            "contact_time": float(archive["contact_time"]),
        }
    else:
        raise ValueError("Pass either a source run or a standalone command archive.")
    control_archive = command_archive if command_archive is not None else archive
    if args.commands and (
        args.feedback or not np.array_equal(control_archive["initial"], archive["initial"])
    ):
        raise ValueError("Recorded command replay requires the same single initial state and no replanning.")
    nsub = meta["substeps_per_frame"]
    original = hand_scene(1 / (30 * nsub), meta["stiffness"], meta["contact_time"])
    xml = out / "input.xml"
    mj.mj_saveLastXML(str(xml), original)
    doc = ET.parse(xml)
    sensor = doc.getroot().find("sensor")
    if sensor is not None:
        doc.getroot().remove(sensor)
    # MuJoCo omits the authored default zero gap when serializing MJCF. Newton
    # otherwise supplies its own 0.1 m broadphase gap for shapes without this field.
    for geom in doc.findall(".//worldbody//geom"):
        geom.set("gap", geom.get("gap", "0"))
    doc.write(xml, encoding="unicode")
    wp.config.kernel_cache_dir = str(RESULTS.parent.parent / ".runtime/warp_cache")
    wp.config.enable_backward = False
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    override = args.hull_vertices
    if override is None and "hull_vertices" in control_archive.files:
        override = int(control_archive["hull_vertices"])
    hull_vertices = override or int(np.max(original.mesh_vertnum)) + 1
    b.add_mjcf(str(xml), ctrl_direct=True, enable_self_collisions=True, mesh_maxhullvert=hull_vertices)
    model = b.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        update_data_interval=1000000,
        kinematic_switchable_roots=False,
        enable_multiccd=not bool(int(original.opt.disableflags) & int(mj.mjtDisableBit.mjDSBL_MULTICCD)),
        save_to_mjcf=str(out / "exported.xml") if persist else None,
    )
    m, d = solver.mj_model, solver.mj_data
    if persist:
        mj.mj_saveModel(m, str(out / "solver_model.mjb"), None)
    names = [original.actuator(i).name for i in range(original.nu)]
    print(
        "model",
        original.nq,
        m.nq,
        original.ngeom,
        m.ngeom,
        original.nbody,
        m.nbody,
        original.nu,
        m.nu,
        flush=True,
    )
    if "actuators" in control_archive.files and control_archive["actuators"].tolist() != names:
        raise ValueError("Actuator order differs from the command archive")
    direct_indices = [
        names.index(m.joint(int(m.actuator_trnid[i, 0])).name.rsplit("_", 1)[-1]) for i in range(m.nu)
    ]
    original_bodies = [original.body(i).name for i in range(original.nbody)]

    def source_name(exported):
        matches = [n for n in original_bodies if exported == n or exported.endswith("_" + n)]
        if not matches:
            raise ValueError(exported)
        return max(matches, key=len)

    state, other, control = model.state(), model.state(), model.control()
    # A single initial state for the real physical rollout.
    initial = archive["initial"]
    q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
    starts = model.joint_q_start.numpy()
    ds = model.joint_qd_start.numpy()
    for j, label in enumerate(model.joint_label):
        name = leaf(label)
        if name in names:
            q[starts[j]] = initial[1 + original.joint(name).qposadr.item()]
            qd[ds[j]] = initial[1 + original.nq + original.joint(name).dofadr.item()]
        elif name == "coin" or (model.joint_type.numpy()[j] == int(newton.JointType.FREE)):
            adr = 1 + original.joint("coin").qposadr.item()
            q[starts[j] : starts[j] + 3] = initial[adr : adr + 3]
            q[starts[j] + 3 : starts[j] + 7] = np.roll(initial[adr + 3 : adr + 7], -1)
            if np.any(initial[-6:]):
                raise ValueError(
                    "This replay adapter currently expects the benchmark's stationary coin start"
                )
    # Populate the benchmark's initial joint state once. With sparse state push,
    # Newton's public reset transfers these authored defaults to its CPU backend.
    model.joint_q.assign(q)
    model.joint_qd.assign(qd)
    solver.reset(state, flags=newton.StateFlags.JOINT_Q | newton.StateFlags.JOINT_QD)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    mj.mj_forward(m, d)
    print(
        "initial backend joint error",
        float(np.max(np.abs(d.qpos - initial[1 : 1 + original.nq]))),
        flush=True,
    )
    if not np.allclose(d.qpos, initial[1 : 1 + original.nq], atol=1e-6):
        raise ValueError("Newton initial qpos mismatch")
    planner = None
    if args.planner_factory is not None:
        planner = args.planner_factory(m, original, archive, direct_indices, nsub)
    elif args.feedback:
        from coin_roll_solver_feedback import SolverFeedback

        planner = SolverFeedback(
            m, original, archive, direct_indices, nsub, seed=args.feedback_seed, population=args.population
        )
    ids = {source_name(m.body(i).name): i for i in range(m.nbody)}
    coin = ids["training_coin"]
    coin_geom = int(np.flatnonzero(m.geom_bodyid == coin)[0])
    newton_bodies = {leaf(n): i for i, n in enumerate(model.body_label)}
    force = np.zeros(6)

    def measurement(s):
        qs = s.body_q.numpy()
        p = qs[newton_bodies["WR2_Link"]]
        c = qs[newton_bodies["training_coin"]]
        rot = Rotation.from_quat(p[3:]).inv()
        return rot.apply(c[:3] - p[:3])[None], (rot * Rotation.from_quat(c[3:])).apply((0, 0, 1))[None]

    def forces():
        out = np.zeros((4, len(GROUPS)))
        depth = 0.0
        axis = d.xmat[coin].reshape(3, 3)[:, 2]
        for k, con in enumerate(d.contact):
            ga, gb = con.geom
            if coin_geom not in (ga, gb):
                continue
            obj = gb if ga == coin_geom else ga
            hand = source_name(m.body(int(m.geom_bodyid[obj])).name)
            g = next(
                (i for i, name in enumerate(GROUPS[:4]) if hand.startswith(name)),
                4 if hand.startswith("TH") else 5 if hand.startswith("WR2") else 6,
            )
            mj.mj_contactForce(m, d, k, force)
            f = (force[:3] @ con.frame.reshape(3, 3)) * (-1 if ga == coin_geom else 1)
            n = con.frame[:3] * (1 if ga == coin_geom else -1)
            pt = con.pos - n * con.dist * 0.5
            h = (pt - d.xpos[coin]) @ axis
            out[0, g] += np.linalg.norm(f)
            out[1, g] += f[2]
            if h < -0.0006:
                out[2, g] += max(0.0, f @ axis)
            if h > 0.0006:
                out[3, g] += max(0.0, -f @ axis)
            depth = max(depth, -con.dist * 1000)
        return out, depth

    center, axis = measurement(state)
    initial_anatomy = anatomy(state.body_q.numpy(), newton_bodies)
    initial_center = center[0].copy()
    initial_axis = axis[0].copy()
    route = Route(center, axis)
    poses = [state.body_q.numpy().copy()] if persist else []
    if persist:
        initial_solver_state = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(m, d, initial_solver_state, mj.mjtState.mjSTATE_INTEGRATION)
        np.save(out / "initial_solver_state.npy", initial_solver_state)
    if on_frame is not None:
        on_frame(m, d)
    controls = control_archive["ctrl"].reshape(-1, nsub, original.nu)
    dt = 1 / (30 * nsub)
    free_joint = int(m.body_jntadr[coin])
    q_index = int(m.jnt_qposadr[free_joint])
    v_index = int(m.jnt_dofadr[free_joint])
    coin_coordinates = slice(q_index, q_index + 7)
    last_integrated_coin = d.qpos[coin_coordinates].copy()
    rows = []
    actual_commands = []
    actual_states = []
    for i, frame in enumerate(controls[: args.frames], 1):
        if planner is not None:
            frame = planner.plan(d, i - 1)
        if np.shape(frame) != (nsub, original.nu) or not np.isfinite(frame).all():
            raise ValueError("Invalid physical actuator frame")
        actual_commands.append(np.asarray(frame, dtype=np.float32).copy())
        windows = []
        depth = 0.0
        low = float(center[0, 2])
        frame_start_coin = d.qpos[coin_coordinates].copy()
        indexward_step_delta_mm = []
        max_position_error = max_rotation_error = max_position_jump = max_rotation_jump = 0.0
        for cmd in frame:
            pre_coin = d.qpos[coin_coordinates].copy()
            max_position_jump = max(
                max_position_jump, 1000 * np.linalg.norm(pre_coin[:3] - last_integrated_coin[:3])
            )
            max_rotation_jump = max(
                max_rotation_jump, orientation_error(pre_coin[3:], last_integrated_coin[3:])
            )

            control.mujoco.ctrl.assign(np.asarray(cmd[direct_indices], np.float32))
            solver.step(state, other, control, None, dt)
            state, other = other, state
            last_integrated_coin = d.qpos[coin_coordinates].copy()
            expected_xyz = pre_coin[:3] + dt * d.qvel[v_index : v_index + 3]
            expected_quat = pre_coin[3:].copy()
            mj.mju_quatIntegrate(expected_quat, d.qvel[v_index + 3 : v_index + 6], dt)
            max_position_error = max(
                max_position_error, 1000 * np.linalg.norm(expected_xyz - last_integrated_coin[:3])
            )
            max_rotation_error = max(
                max_rotation_error, orientation_error(expected_quat, last_integrated_coin[3:])
            )
            sample, dep = forces()
            windows.append(sample)
            depth = max(depth, dep)
            previous_y = float(center[0, 1])
            center, axis = measurement(state)
            indexward_step_delta_mm.append(float(1000.0 * (center[0, 1] - previous_y)))
            low = min(low, float(center[0, 2]))
        if persist:
            poses.append(state.body_q.numpy().copy())
        actual_states.append(np.r_[float(d.time), d.qpos, d.qvel])
        loads, up, neg, pos = np.mean(windows, axis=0)[:, None, :]
        peak = np.array([part[:, 0].mean(0) for part in np.array_split(np.array(windows), 4)]).max(0)[None]
        v = state.body_qd.numpy()[newton_bodies["training_coin"]][None]
        route.update(i, center, axis, v, loads, neg, pos, peak, np.array([low]), np.array([depth]))
        rows.append(
            {
                "frame": i,
                "center_palm_mm": (center[0] * 1000).tolist(),
                "axis_palm": axis[0].tolist(),
                "loads": loads[0].tolist(),
                "negative_N": neg[0].tolist(),
                "positive_N": pos[0].tolist(),
                "up_N": up[0].tolist(),
                "peak_window_N": peak[0].tolist(),
                "min_height_mm": low * 1000,
                "max_overlap_mm": depth,
                "loop_measurement": {
                    **anatomy(state.body_q.numpy(), newton_bodies),
                    **mask_telemetry(np.asarray(windows)[:, 0]),
                    "first_solver_step": (i - 1) * nsub + 1,
                    "last_solver_step": i * nsub,
                    "time_s": float(d.time),
                    "coin_start_xyz_wxyz": frame_start_coin.tolist(),
                    "indexward_step_delta_mm": indexward_step_delta_mm,
                    "max_position_integrator_error_mm": float(max_position_error),
                    "max_rotation_integrator_error_rad": float(max_rotation_error),
                    "max_boundary_position_jump_mm": float(max_position_jump),
                    "max_boundary_rotation_jump_rad": float(max_rotation_jump),
                },
                "milestones": route.milestones[0].tolist(),
                "failure": route.failure[0],
            }
        )
        if on_frame is not None:
            # Refresh visualization transforms after force measurement; no integration is performed here.
            mj.mj_kinematics(m, d)
            on_frame(m, d)
        if persist and i % 10 == 0:
            print(i, rows[-1]["milestones"], rows[-1]["failure"], flush=True)
    report = {
        "backend": "newton.solvers.SolverMuJoCo(use_mujoco_cpu=True)",
        "input": str(args.source),
        "frames": len(rows),
        "integrated_steps": len(rows) * nsub,
        "pose_initializations": 1,
        "free_coin_inputs": 0,
        "gravity_world_m_s2": m.opt.gravity.tolist(),
        "route_milestones": route.milestones[0].tolist(),
        "failure": str(route.failure[0]),
        "peak_hold": route.peak_hold[0].tolist(),
        "initial_center_mm": (1000 * initial_center).tolist(),
        "initial_axis": initial_axis.tolist(),
        "model_dict": {
            "nq": [original.nq, m.nq],
            "nv": [original.nv, m.nv],
            "geom": [original.ngeom, m.ngeom],
            "body": [original.nbody, m.nbody],
            "actuators": [original.nu, m.nu],
        },
    }
    loop_result = evaluate_loops(
        rows, initial_center * 1000, initial_axis, nsub, initial_anatomy=initial_anatomy
    )
    report["closed_loops"] = loop_result["certified_loops"]
    report["loop_next_required"] = loop_result["next_required"]
    report["loop_failure"] = loop_result["failure"]
    if persist:
        (out / "loop_audit.json").write_text(json.dumps(loop_result, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(
            out / "executed.npz",
            initial=initial,
            ctrl=np.asarray(actual_commands).reshape(-1, m.nu),
            state=actual_states,
            direct_indices=direct_indices,
            substeps=nsub,
            stiffness=meta["stiffness"],
            contact_time=meta["contact_time"],
            hull_vertices=hull_vertices,
            actuators=names,
            body_q=poses,
            body_labels=list(model.body_label),
            body_leaf_labels=[leaf(name) for name in model.body_label],
        )
    report.update(
        command_file=str(args.commands) if args.commands else None,
        mesh_maxhullvert=hull_vertices,
        controller=f"receding-horizon {type(planner).__name__}"
        if planner is not None
        else ("saved actual Newton actuator commands" if args.commands else "archived actuator commands"),
        source_servo_to_compiled_order=direct_indices,
    )
    if persist:
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (out / "frames.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(report, flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=RESULTS / "roll_newton_mj_cpu")
    ap.add_argument(
        "--frames", type=int, default=None, help="Limit physical frames (default: entire command archive)"
    )
    ap.add_argument(
        "--warp-site",
        type=Path,
        default=None,
        help="Optional existing compatible mujoco-warp site-packages directory",
    )
    ap.add_argument(
        "--commands",
        type=Path,
        help="Replay actual commands from a previous executed.npz while re-integrating from source initial state",
    )
    ap.add_argument(
        "--hull-vertices",
        type=int,
        default=None,
        help="0 preserves all source collision hull vertices; set 64 to reproduce the common importer default",
    )
    ap.add_argument("--feedback", action="store_true")
    ap.add_argument("--feedback-seed", type=int, default=83117)
    ap.add_argument("--population", type=int, default=64)
    run(ap.parse_args())
