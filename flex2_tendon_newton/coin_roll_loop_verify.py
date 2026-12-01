"""Verify repeated four-finger dorsal rolls and thumb-mediated palmar returns in a single physical episode."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30
DIGITS = ("FF", "MF", "RF", "LF")
FF, MF, RF, LF, TH, PALM, BASE = range(7)
CATCH = 0.012
RELEASED = 0.004
HOLD = 7
STAGES = (
    "initial_FF_MF",
    "out_MF_RF",
    "out_RF_LF",
    "thumb_pickup",
    "little_release",
    "palmar_carry",
    "index_receives",
    "return_FF_MF",
)
# The four lateral MCP centers anchor the transverse coordinate. The proximal
# segments anchor the changing local level of the knuckles at the coin's longitudinal position.
ANATOMY = tuple(f"{digit}{k}_Link" for digit in DIGITS for k in (3, 2))


def return_pickup_frame(events, frame):
    """Find the thumb pickup for the current return at this point in one episode."""
    for event in reversed(events):
        if event["frame"] > frame:
            continue
        if event["event"] == "thumb_pickup":
            return event["frame"]
        if event["event"] in ("out_RF_LF", "return_FF_MF"):
            break
    raise ValueError(f"No active thumb return at frame {frame}")


def anatomy(poses, indices):
    """Coordinates in WR2: +Y toward the index, +Z dorsal, palmar depth positive under flexing fingers."""
    p = poses[indices["WR2_Link"]]
    ids = [indices[k] for k in ANATOMY]
    inv = Rotation.from_quat(p[3:]).inv()
    joints = inv.apply(poses[ids, :3] - p[:3]).reshape(4, 2, 3) * 1000.0
    coin = inv.apply(poses[indices["training_coin"], :3] - p[:3]) * 1000.0
    base, end = joints[:, 0], joints[:, 1]
    segment = end - base
    t = np.clip((coin[0] - base[:, 0]) / np.where(abs(segment[:, 0]) > 1e-6, segment[:, 0], 1e-6), 0.0, 1.0)
    spines = base + t[:, None] * segment
    order = np.argsort(spines[:, 1])
    level = np.interp(coin[1], spines[order, 1], spines[order, 2])
    width = base[FF, 1] - base[LF, 1]
    if width < 20:
        raise ValueError("Unexpected right-hand MCP lateral coordinate convention")
    return {
        "indexward_lane": float((coin[1] - base[LF, 1]) / width),
        "palmar_depth_mm": float(level - coin[2]),
        "mcp_width_mm": float(width),
    }


def mask_telemetry(loads):
    bits = 1 << np.arange(7)
    return {
        "loaded_bits": ((loads >= CATCH) @ bits).tolist(),
        "contact_bits": ((loads >= RELEASED) @ bits).tolist(),
    }


def orientation_error(qa, qb):
    """Shortest distance in radians between two unit quaternions in the same convention."""
    chord = min(np.linalg.norm(qa - qb), np.linalg.norm(qa + qb))
    return float(4 * np.arcsin(np.clip(chord / 2, 0.0, 1.0)))


def continuous_solver_sample(obs,frame,substeps):
    """The same physical integration trace must connect every measured step and frame."""
    return (obs is not None and obs["first_solver_step"]==(frame-1)*substeps+1
            and obs["last_solver_step"]==frame*substeps and abs(obs["time_s"]-frame/FPS)<=1e-7
            and obs["max_position_integrator_error_mm"]<=.001 and obs["max_rotation_integrator_error_rad"]<=1e-4
            and obs["max_boundary_position_jump_mm"]<=.001 and obs["max_boundary_rotation_jump_rad"]<=1e-4)


def evaluate(rows, initial_center, initial_axis, substeps, *, requested_loops=2, initial_anatomy=None):
    if requested_loops < 1:
        raise ValueError("A positive target loop count is required")
    thresholds = {
        "force_N": CATCH,
        "released_below_N": RELEASED,
        "pair_hold_frames": HOLD,
        "penetration_below_mm": 0.25,
        "max_unsupported_return_s": 2 / FPS,
        "minimum_palmar_depth_mm": 2.0,
        "max_palmar_depth_of_restarted_dorsal_pinch_mm": 2.0,
        "latest_initial_three_frame_clamp": 6,
        "mid_lane_fraction": [0.22, 0.78],
        "minimum_thumb_carry_span_fraction": 0.25,
        "minimum_thumb_loaded_span_at_palmar_witness": 0.10,
        "minimum_index_return_span_fraction": 0.50,
        "minimum_thumb_loaded_return_span_fraction": 0.40,
        "minimum_index_receive_lane_fraction": 0.55,
        "minimum_substep_coincidence_fraction": 1 / 8,
        "continuity_translation_tolerance_mm": 0.001,
        "continuity_rotation_tolerance_rad": 1e-4,
    }
    stage = 0
    parity = 1 if initial_axis[1] < 0 else -1
    hold = 0
    previous_parity = 1
    outward_streak = [0, 0]
    hold_forces = []
    origin = np.array(initial_center)
    face = np.array(initial_axis)
    initial_height = float(origin[2])
    crossed = False
    cross_frame = None
    cycle_events = []
    completed = []
    events = []
    fail = None
    excluded_contact = None
    uncertified = False
    gap = 0
    source_y = 0.0
    reached_return = False
    pending_parity = 1
    best = {
        "thumb_overlap_steps": 0,
        "max_thumb_indexward_mm": None,
        "max_loaded_palmar_depth_mm_in_mid_lane": None,
        "index_thumb_overlap_steps": 0,
        "longest_unsupported_return_steps": 0,
    }
    thumb_signed_mm = 0.0
    seen = 0

    def add_event(name, k, point, **info):
        event = {
            "loop_number": len(completed) + 1,
            "event": name,
            "frame": k,
            "t_s": k / FPS,
            "center_palm_mm": point.tolist(),
            **info,
        }
        events.append(event)
        cycle_events.append(event)

    initial_geometric_match = (
        abs(initial_axis[1]) > 0.55
        and abs(initial_axis[2]) <= 0.26
        and (
            initial_anatomy is None
            or (initial_anatomy["indexward_lane"] >= 0.55 and initial_anatomy["palmar_depth_mm"] <= 2.0)
        )
    )
    if not initial_geometric_match:
        fail = {"frame": 0, "reason": "not_dorsal_index_middle_start"}
    for k, row in enumerate(rows, 1):
        if fail is not None:
            break
        if k > 6 and stage == 0:
            fail = {"frame": k - 1, "reason": "unverified_initial_index_middle_clamp"}
            break

        if row["frame"] != k:
            raise ValueError("Nonconsecutive frame numbers")
        seen = k
        c = np.asarray(row["center_palm_mm"], float)
        axis = np.asarray(row["axis_palm"], float)
        peak = np.asarray(row["peak_window_N"], float)
        load = np.asarray(row["loads"], float)
        pos = np.asarray(row["positive_N"], float)
        neg = np.asarray(row["negative_N"], float)
        if (
            c.shape != (3,)
            or axis.shape != (3,)
            or not np.isfinite(np.r_[c, axis, row["min_height_mm"], row["max_overlap_mm"]]).all()
            or abs(np.linalg.norm(axis) - 1.0) > 1.0e-4
            or any(
                v.shape != (7,) or not np.isfinite(v).all() or (v < 0.0).any() for v in (peak, load, neg, pos)
            )
        ):
            raise ValueError(f"Invalid contact or pose measurement at frame {k}")
        obs = row.get("loop_measurement")
        if obs is None:
            uncertified = True
        elif not continuous_solver_sample(obs,k,substeps):
            fail = {"frame": k, "reason": "discontinuous_live_coin_state"}
            break
        if row["max_overlap_mm"] >= 0.25:
            fail = {"frame": k, "reason": "coin_penetration", "mm": row["max_overlap_mm"]}
            break
        if peak[BASE] >= RELEASED:
            fail = {"frame": k, "reason": "nonhand_support"}
            break
        if stage <= 2:
            if row["min_height_mm"] < initial_height - 40.0:
                fail = {"frame": k, "reason": "outward_drop"}
                break
            if max(peak[TH:].max(), peak[LF if stage in (0, 1) else FF]) >= RELEASED:
                fail = {"frame": k, "reason": "outward_excluded_contact"}
                outer = LF if stage in (0, 1) else FF
                groups = [i for i in (outer, TH, PALM) if peak[i] >= RELEASED]
                names = (*DIGITS, "TH", "palm")
                excluded_contact = dict(frame=k, phase=STAGES[stage], threshold_N=RELEASED,
                    peak_window_N={names[i]: float(peak[i]) for i in groups},
                    mean_N={names[i]: float(load[i]) for i in groups})
                if obs is not None and "contact_bits" in obs:
                    touch = np.asarray(obs["contact_bits"], int)
                    excluded_contact["contact_ticks"] = {
                        names[i]: int(np.count_nonzero(touch & (1 << i))) for i in groups}
                    excluded_contact["frame_substeps"] = substeps
                break
            metric = axis * parity
            a, b = stage, stage + 1
            left_plus = (stage == 1) == (parity == 1)
            opposed = min((pos if left_plus else neg)[a], (neg if left_plus else pos)[b])
            angle = float(np.degrees(np.arccos(np.clip(face @ axis, -1.0, 1.0))))
            travel = float(origin[1] - c[1])
            if (
                stage
                and metric[2] * (-1 if stage == 1 else 1) >= (0.65 if stage == 1 else 0.55)
                and load[stage] > CATCH
            ):
                if not crossed:
                    cross_frame = k
                crossed = True
            geo = not stage or (crossed and angle >= 150 and travel >= (12 if stage == 1 else 10))
            clean = max(load[i] for i in range(7) if i not in (a, b)) < RELEASED
            qualified = bool(
                clean
                and opposed >= CATCH
                and geo
                and abs(metric[2]) <= (0.31 if stage else 0.26)
                and metric[1] * (1 if stage == 1 else -1) > 0.55
            )
            hold = hold + 1 if qualified else 0
            if stage in (1, 2):
                outward_streak[stage-1] = max(outward_streak[stage-1], hold)
            hold_forces = hold_forces + [float(opposed)] if qualified else []
            needed = HOLD if stage else 3
            if hold >= needed:
                add_event(
                    STAGES[stage],
                    k,
                    c,
                    pair=[DIGITS[a], DIGITS[b]],
                    held_since=k - needed + 1,
                    flip_deg=angle,
                    minimum_opposed_force_over_hold_N=min(hold_forces),
                    index_to_little_travel_mm=travel,
                    pivot_crossing_frame=cross_frame,
                )
                hold_forces = []
                origin = c.copy()
                face = axis.copy()
                stage += 1
                hold = 0
                crossed = False
                cross_frame = None
                if stage == 3:
                    thumb_signed_mm = 0.0
                    source_y = float(c[1])
                    gap = 0
            continue
        reached_return = True
        if obs is None:
            break
        loaded = np.asarray(obs["loaded_bits"], int)
        contact = np.asarray(obs["contact_bits"], int)
        if (
            len(loaded) != substeps
            or len(contact) != substeps
            or np.any(loaded & ~contact)
            or np.any(contact > 127)
            or np.any(loaded < 0)
        ):
            raise ValueError("Invalid substep hand contact masks")
        for mask in loaded:
            gap = 0 if (mask & 63) else gap + 1
            best["longest_unsupported_return_steps"] = max(best["longest_unsupported_return_steps"], gap)
            if gap > 2 * substeps:
                break
        if gap > 2 * substeps:
            fail = {
                "frame": k,
                "reason": "unsupported_coin_during_return",
                "unsupported_s": gap / (substeps * FPS),
            }
            break
        thumb = (loaded & (1 << TH)) != 0
        dy = np.asarray(obs.get("indexward_step_delta_mm", []), float)
        if len(dy) != substeps or not np.isfinite(dy).all():
            uncertified = True
            break
        if stage >= 4:
            thumb_signed_mm += float(np.sum(dy[thumb]))
        ulnar_pair = (loaded & ((1 << RF) | (1 << LF))) != 0
        little_released = not np.any(contact & (1 << LF))
        thumb_dwell = thumb.sum() >= substeps / 2
        thumb_ff = int(np.count_nonzero(thumb & ((loaded & (1 << FF)) != 0)))
        thumb_ulnar = int(np.count_nonzero(thumb & ulnar_pair))
        co_steps = max(1, int(np.ceil(substeps / 8)))
        span = obs["mcp_width_mm"]
        travel = float(c[1] - source_y)
        lane = obs["indexward_lane"]
        depth = obs["palmar_depth_mm"]
        if thumb_dwell:
            m = best["max_thumb_indexward_mm"]
            best["max_thumb_indexward_mm"] = travel if m is None else max(m, travel)
            if 0.22 <= lane <= 0.78:
                m = best["max_loaded_palmar_depth_mm_in_mid_lane"]
                best["max_loaded_palmar_depth_mm_in_mid_lane"] = depth if m is None else max(m, depth)
        best["thumb_overlap_steps"] = max(best["thumb_overlap_steps"], thumb_ulnar)
        best["index_thumb_overlap_steps"] = max(best["index_thumb_overlap_steps"], thumb_ff)
        witness = {
            "indexward_mm": travel,
            "lane": lane,
            "palmar_depth_mm": depth,
            "signed_indexward_travel_while_thumb_loaded_mm": thumb_signed_mm,
            "thumb_load_N": float(load[TH]),
            "thumb_world_up_N": row.get("up_N", [None] * 7)[TH],
            "coincident_thumb_RF_or_LF_substeps": thumb_ulnar,
            "coincident_thumb_FF_substeps": thumb_ff,
            "little_released_all_substeps": little_released,
        }
        if stage == 3:
            qualified = thumb_ulnar >= co_steps
            needed = 1
        elif stage == 4:
            qualified = little_released and thumb_dwell
            needed = 2
        elif stage == 5:
            qualified = (
                little_released
                and thumb_dwell
                and 0.22 <= lane <= 0.78
                and depth >= 2.0
                and travel >= 0.25 * span
                and thumb_signed_mm >= 0.10 * span
            )
            needed = 2
        elif stage == 6:
            qualified = (
                little_released
                and thumb_ff >= co_steps
                and lane >= 0.55
                and travel >= 0.5 * span
                and thumb_signed_mm >= 0.40 * span
            )
            needed = 1
        else:
            # A coin has two equivalent faces. Learn the next outward polarity
            # from a real opposite-face FF/MF pinch and require it to stay fixed.
            pending_parity = 1 if axis[1] < 0 else -1
            if hold and pending_parity != previous_parity:
                hold = 0
                hold_forces = []
            previous_parity = pending_parity
            opposing = min(
                (neg if pending_parity == 1 else pos)[FF], (pos if pending_parity == 1 else neg)[MF]
            )
            qualified = (
                opposing >= CATCH
                and abs(axis[2]) <= 0.26
                and abs(axis[1]) > 0.55
                and lane >= 0.55
                and travel >= 0.5 * span
                and depth <= 2.0
                and peak[2:].max() < RELEASED
            )
            needed = HOLD
            hold_forces = hold_forces + [float(opposing)] if qualified else []
            if hold_forces:
                witness["minimum_opposed_force_over_hold_N"] = min(hold_forces)
        hold = hold + 1 if qualified else 0
        if hold < needed:
            continue
        add_event(STAGES[stage], k, c, held_since=k - needed + 1, **witness)
        hold = 0
        if stage == 7:
            completed.append(
                {"number": len(completed) + 1, "ends_at_frame": k, "events": cycle_events.copy()}
            )
            cycle_events = []
            hold_forces = []
            stage = 1
            parity = pending_parity
            origin = c.copy()
            face = axis.copy()
            initial_height = float(c[2])
            crossed = False
            cross_frame = None
            gap = 0
        else:
            stage += 1
    return {
        "schema": "flex2.dorsal_palmar_coin_loop.v1",
        "geometry_definition": "WR2 coordinates. Signed palmar depth is the z height of the four proximal bone centerlines interpolated at the coin x and y minus coin z. Indexward lane is 0 at the LF MCP and 1 at the FF MCP.",
        "thumb_transport_definition": "Signed indexward motion sums the measured palm-relative coin displacement of individual physics substeps while the thumb load is >=0.012 N; it indicates load concurrent with travel.",
        "requested_loops": requested_loops,
        "certified_loops": 0 if uncertified else len(completed),
        "meets_target": not uncertified and len(completed) >= requested_loops,
        "completed_loop_details": completed,
        "outward_two_beat_count": sum(p["event"] == "out_RF_LF" for p in events),
        "next_required": STAGES[stage],
        "subsequent_outward_first_handoffs": sum(
            e["event"] == "out_MF_RF" and e["loop_number"] > 1 for e in events
        ),
        "subsequent_complete_outward_passes": sum(
            e["event"] == "out_RF_LF" and e["loop_number"] > 1 for e in events
        ),
        "active_streak_frames": hold,
        "events": events,
        "current_loop_events": cycle_events,
        "failure": fail,
        "outward_excluded_contact": excluded_contact,
        "frames_analyzed": seen,
        "substep_telemetry_complete": not uncertified,
        "return_requires_new_measurements": bool(uncertified and reached_return),
        "diagnostics": {**best, "current_thumb_loaded_signed_indexward_mm": thumb_signed_mm},
        "longest_qualified_outward_streak": outward_streak,
        "thresholds": thresholds,
    }


def audit_directory(folder, requested_loops=2):
    folder = Path(folder)
    report = json.loads((folder / "report.json").read_bytes())
    if (
        report.get("pose_initializations") != 1
        or report.get("free_coin_inputs") != 0
        or "SolverMuJoCo" not in report.get("backend", "")
    ):
        raise ValueError("Expected a native one-initialization, unforced free-coin episode")
    if any(report.get(k) for k in ("resets", "seam_frame", "state_restores", "teleports")):
        raise ValueError("Episode reports a state insertion")
    rows = json.loads((folder / "frames.json").read_bytes())
    with np.load(folder / "executed.npz", allow_pickle=False) as f:
        substeps = int(f["substeps"])
        body = f["body_q"]
        labels = f["body_leaf_labels"].tolist()
        reduced = f["state"]
        if (
            len(body) != len(rows) + 1
            or len(reduced) != len(rows)
            or len(f["ctrl"]) != substeps * len(rows)
            or report["integrated_steps"] != len(f["ctrl"])
        ):
            raise ValueError("Pose and command archives are not a single uninterrupted episode")
        if not np.allclose(reduced[:, 0], np.arange(1, len(rows) + 1) / FPS, rtol=0.0, atol=1e-7):
            raise ValueError("Simulation time was reset or skipped")
        if not np.isfinite(body).all() or np.max(abs(np.linalg.norm(body[:, :, 3:], axis=2) - 1)) > 2e-4:
            raise ValueError("Invalid native rigid poses")
        ids = {name: i for i, name in enumerate(labels)}
        palm = body[:, ids["WR2_Link"]]
        coin = body[:, ids["training_coin"]]
        local = Rotation.from_quat(palm[:, 3:]).inv()
        centers = local.apply(coin[:, :3] - palm[:, :3]) * 1000.0
        axes = (local * Rotation.from_quat(coin[:, 3:])).apply([0, 0, 1])
        adr = 1 + len(f["actuators"])
        pos = np.vstack((f["initial"][adr : adr + 3], reduced[:, adr : adr + 3]))
        quat = np.roll(
            np.vstack((f["initial"][adr + 3 : adr + 7], reduced[:, adr + 3 : adr + 7])), -1, axis=1
        )
        if (
            not np.allclose(coin[:, :3], pos, atol=5e-7, rtol=2 * np.finfo(np.float32).eps)
            or np.max(abs(np.abs(np.sum(coin[:, 3:] * quat, axis=1)) - 1)) > 1e-5
        ):
            raise ValueError("Saved free joint and independent native body observations disagree")
        for i, row in enumerate(rows, 1):
            if not np.allclose(centers[i], row["center_palm_mm"], atol=1e-4, rtol=0.0) or not np.allclose(
                axes[i], row["axis_palm"], atol=1e-5, rtol=0.0
            ):
                raise ValueError(f"Recorded pose does not agree with native bodies at frame {i}")
            obs = row.get("loop_measurement")
            if obs:
                first = np.asarray(obs["coin_start_xyz_wxyz"])
                last = coin[i - 1]
                if (
                    not np.allclose(first[:3], last[:3], atol=5e-7, rtol=2 * np.finfo(np.float32).eps)
                    or orientation_error(np.roll(first[3:], -1), last[3:]) > 1e-4
                ):
                    raise ValueError(f"A jump separates native frame {i} from the preceding endpoint")
                if (
                    "indexward_step_delta_mm" in obs
                    and abs(sum(obs["indexward_step_delta_mm"]) - (centers[i, 1] - centers[i - 1, 1])) > 1e-4
                ):
                    raise ValueError(f"Substep lateral travel disagrees with native poses on frame {i}")
                geometry = anatomy(body[i], ids)
                if any(abs(obs[k] - v) > 1e-4 for k, v in geometry.items()):
                    raise ValueError(f"Invalid palmar projection at frame {i}")
    return evaluate(
        rows,
        centers[0],
        axes[0],
        substeps,
        requested_loops=requested_loops,
        initial_anatomy=anatomy(body[0], ids),
    )


def receiver_gaps(folder, events):
    """Measure actual collision surfaces at the saved frame endpoints after each thumb pickup."""
    import mujoco

    pickups = [event for event in events if event["event"] == "thumb_pickup"]
    if not pickups:
        return []
    folder = Path(folder)
    model = mujoco.MjModel.from_binary_path(str(folder / "solver_model.mjb"))
    data = mujoco.MjData(model)
    labels = [model.body(int(i)).name for i in model.geom_bodyid]
    palm = next(i for i in range(model.nbody) if model.body(i).name.endswith("_WR2_Link"))
    coin = next(i for i, label in enumerate(labels) if label.endswith("_training_coin"))
    index_segments = tuple(f"_FF{j}_Link" for j in range(1, 5))
    index = [i for i, label in enumerate(labels) if label.endswith(index_segments)]
    with np.load(folder / "executed.npz", allow_pickle=False) as archive:
        states = archive["state"]
    summaries = []
    for pickup in pickups:
        first = pickup["frame"]
        last = next(
            (event["frame"] for event in events if event["event"] == "return_FF_MF" and event["frame"] > first),
            len(states),
        )
        history = []
        for frame in range(first, last + 1):
            state = states[frame - 1]
            data.qpos[:] = state[1 : 1 + model.nq]
            mujoco.mj_kinematics(model, data)
            points = np.empty(6)
            shape = min(index, key=lambda i: mujoco.mj_geomDistance(model, data, coin, i, 0.5, None))
            distance = mujoco.mj_geomDistance(model, data, coin, shape, 0.5, points)
            delta = (points[3:] - points[:3]) @ data.xmat[palm].reshape(3, 3)
            history.append(
                {
                    "frame": frame,
                    "signed_surface_gap_mm": float(distance * 1000),
                    "nearest_index_segment": labels[shape].rsplit("_", 2)[-2],
                    "coin_to_index_vector_in_WR2_mm": (delta * 1000).tolist(),
                }
            )
        summaries.append(
            {
                "loop_number": pickup["loop_number"],
                "first": history[0],
                "minimum": min(history, key=lambda value: value["signed_surface_gap_mm"]),
                "last": history[-1],
            }
        )
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--receiver-gaps", action="store_true", help="Measure real index-to-coin collision hull gaps after thumb pickup"
    )
    ap.add_argument(
        "--reintegrate",
        action="store_true",
        help="Re-run native solver from only the archived initial state and physical controls",
    )
    args = ap.parse_args()
    if args.reintegrate:
        from coin_roll_newton_mj import run

        with tempfile.TemporaryDirectory(prefix="flex2-loop-audit-") as tmp:
            fresh = Path(tmp)
            run(SimpleNamespace(commands=args.run / "executed.npz", output=fresh))
            with np.load(args.run / "executed.npz") as old, np.load(fresh / "executed.npz") as new:
                if not np.array_equal(old["state"], new["state"]):
                    raise ValueError("Fresh integration did not reproduce every saved physical frame")
            result = audit_directory(fresh, args.loops)
            if args.receiver_gaps:
                result["index_receiver_surface"] = receiver_gaps(fresh, result["events"])
            result["independent_physical_reintegration"] = True
    else:
        result = audit_directory(args.run, args.loops)
        if args.receiver_gaps:
            result["index_receiver_surface"] = receiver_gaps(args.run, result["events"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
