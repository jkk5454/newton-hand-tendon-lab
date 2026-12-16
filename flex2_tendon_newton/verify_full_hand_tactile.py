"""Validate native Flex2 taxel references, individual presses and recorded poses."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorTactile

from common import ROOT
from full_hand_tactile import FullHandTactile
from hydro import material
from tacta_geometry import add_tacta_contacts
from tactile_skin import load_full_hand_pads

BALL_RADIUS = 0.04
STATUS = SensorTactile.Status


def build_audit_model():
    pads = load_full_hand_pads()
    builder = newton.ModelBuilder()
    bodies = {pad.parent_link: builder.add_body(label=pad.parent_link) for pad in pads.values()}
    shapes, pad_bodies, names = add_tacta_contacts(
        builder, bodies, SimpleNamespace(tactile_1_9=True, kh=2e7, mu=0.7))
    ball = builder.add_body(label="ball")
    cfg = material(resolution=64)
    cfg.margin = 0
    sphere = builder.add_shape_sphere(ball, radius=BALL_RADIUS, cfg=cfg, label="ball_surface")
    model = builder.finalize()
    pairs = [(shape, sphere) for shape in shapes]
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit",
                                        shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i))
    hand = FullHandTactile(model, pipeline, names, pairs)
    return hand, model.state(), pad_bodies, ball


def verify_presses(hand, state, ball, out):
    levels_mm = np.array([-0.5, 0.4, 0.8, -0.5])
    count = sum(sensor.taxel_count for sensor in hand.sensors)
    if len(hand.sensors) != 15 or count != 312:
        raise ValueError(f"Expected the complete Flex2 right hand, got {len(hand.sensors)} modules and {count} taxels")
    depth = np.zeros((count, len(levels_mm)), np.float32)
    status = np.zeros(depth.shape, np.int32)
    poses = np.zeros_like(state.body_q.numpy())
    poses[:, 6] = 1
    metrics = {}
    pads = load_full_hand_pads()
    for (name, (start, end)), sensor in zip(hand.slices.items(), hand.sensors, strict=True):
        pad = pads[name]
        for i, (point, normal) in enumerate(zip(pad.points, pad.normals, strict=True)):
            for k, level in enumerate(levels_mm):
                poses[ball, :3] = point + (BALL_RADIUS - 0.001 * level) * normal
                state.body_q.assign(poses)
                sensor.update(state)
                depth[start + i, k] = sensor.deformation.numpy()[0, i]
                status[start + i, k] = sensor.status.numpy()[0, i]
        metrics[name] = {
            "taxels": end - start,
            "valid_references": int(sensor._reference_valid.numpy().sum()),
            "max_reference_offset_mm": float(np.abs(sensor._reference_offset.numpy()).max() * 1000),
        }
    clear = (status[:, [0, 3]] == int(STATUS.NONE)).all(1) & (depth[:, [0, 3]] == 0).all(1)
    pressed = (status[:, 1:3] == int(STATUS.HIT)).all(1)
    monotonic = (depth[:, 1] > 0) & (depth[:, 2] > depth[:, 1])
    passed = clear & pressed & monotonic & np.isfinite(depth).all(1)
    for name, (start, end) in hand.slices.items():
        metrics[name]["passes"] = int(passed[start:end].sum())
    offsets = np.concatenate([sensor._reference_offset.numpy()[0] for sensor in hand.sensors])
    np.savez_compressed(out / "presses.npz", levels_mm=levels_mm, deformation_m=depth,
                        status=status, passed=passed, reference_offset_m=offsets,
                        module_names=list(pads), module_id=np.repeat(np.arange(len(pads)), [len(p.points) for p in pads.values()]),
                        local_m=np.concatenate([p.points for p in pads.values()]),
                        local_normal=np.concatenate([p.normals for p in pads.values()]))
    return {
        "modules": metrics, "taxels": count, "passes": int(passed.sum()),
        "levels_mm": levels_mm.tolist(), "failed_indices_zero_based": np.flatnonzero(~passed).tolist(),
        "resolved_depth_range_mm": [[float(d.min() * 1000), float(d.max() * 1000)]
                                    for d in (depth[:, k][status[:, k] == int(STATUS.HIT)] for k in (1, 2)) if d.size],
    }


def replay(recordings, tag, hand, state, pad_bodies, ball, out):
    folder = recordings / tag
    source = folder / "grasp.npz"
    meta = json.loads((folder / "grasp.json").read_text())
    pads = load_full_hand_pads()
    with np.load(source) as data:
        np.testing.assert_array_equal(data["module_names"], list(hand.slices))
        poses = state.body_q.numpy()
        old_bodies = []
        for i, (name, (start, end)) in enumerate(hand.slices.items()):
            mask = np.flatnonzero(data["module_id"] == i)
            np.testing.assert_array_equal(mask, np.arange(start, end))
            np.testing.assert_allclose(data["local_m"][mask], pads[name].points, rtol=0, atol=1e-8)
            if data["link_names"][i] != pads[name].parent_link:
                raise ValueError(f"{name}: incompatible parent link in {source}")
            old_bodies.append(np.unique(data["body_id"][mask]).item())
        times = data["t_s"]
        if data["body_pose_xyzw"].shape[0] != len(times) or not len(times):
            raise ValueError(f"Missing poses or time samples in {source}")
        depth = np.empty((len(times), len(data["module_id"])), dtype=np.float32)
        status = np.empty(depth.shape, np.int32)
        for i, frame in enumerate(data["body_pose_xyzw"]):
            poses[pad_bodies] = frame[old_bodies]
            poses[ball] = frame[meta["object_id"]]
            state.body_q.assign(poses)
            depth[i], status[i] = hand.read(state)
    if not np.isfinite(depth).all():
        raise ValueError(f"Non-finite deformation in {tag}")
    active = np.zeros_like(status, dtype=bool)
    latch = np.zeros(depth.shape[1], dtype=bool)
    for i, reading in enumerate(depth):
        latch = (status[i] == int(STATUS.HIT)) & ((reading > 0.00020) | (latch & (reading > 0.00010)))
        active[i] = latch
    np.savez_compressed(out / (tag + ".npz"), t_s=times, deformation_m=depth, status=status, contact=active,
                        module_names=list(pads), module_id=np.repeat(np.arange(len(pads)), [len(p.points) for p in pads.values()]))
    hits = status == int(STATUS.HIT)
    misses = (status & int(STATUS.GEOMETRIC_MISS)) != 0
    flags = {flag.name: int(np.count_nonzero(status & int(flag))) for flag in STATUS}
    return {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "frames": len(times), "taxels": depth.shape[1], "flags": flags, "NONE": int(np.sum(status == 0)),
        "peak_active": int(active.sum(axis=1).max()), "peak_resolved_depth_mm": float(depth[hits].max(initial=0) * 1000),
        "ever_active": int(active.any(0).sum()),
        "modules_with_hit": [name for name, (start, end) in hand.slices.items() if hits[:, start:end].any()],
        "geometric_miss_indices_zero_based": np.flatnonzero(misses.any(0)).tolist(),
        "geometric_miss_lower_bound_range_mm": (
            [float(depth[misses].min() * 1000), float(depth[misses].max() * 1000)] if misses.any() else []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=ROOT.parent / "dexhand-newton-tactile/outputs/comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wp.set_device("cuda:0")
    hand, state, pad_bodies, ball = build_audit_model()
    presses = verify_presses(hand, state, ball, args.output)
    summary = {
        "newton": newton.__version__, "warp": wp.__version__, "gpu": wp.get_device().name,
        "pad_resolution": 128, "ball_resolution": 64, "kh_Pa_per_m": 2e7,
        "ball_radius_m": BALL_RADIUS, "skin_thickness_m": 0.0015, "reference_search_m": 0.0005,
        "contact_on_off_mm": [0.20, 0.10], "taxel_slices": hand.slices, "presses": presses,
        "replays": {tag: replay(args.recordings, tag, hand, state, pad_bodies, ball, args.output)
                    for tag in ("fingers", "palm")},
    }
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    if presses["passes"] != presses["taxels"] or any(r["flags"]["NO_REFERENCE"] for r in summary["replays"].values()):
        raise RuntimeError("Full-hand tactile validation failed; see validation.json")
    print(f'{len(hand.sensors)} modules, {presses["passes"]} complete press cycles passed')


if __name__ == "__main__":
    main()
