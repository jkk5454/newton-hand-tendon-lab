"""Check thumb contact retention, pad motion, release, and penetration."""

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


OUTPUT = Path(__file__).resolve().parent / "outputs/thumb_contact"


def measure(path, *, baseline=False):
    data = json.loads(path.read_text())
    rows = data["history"]
    assert len(rows) == data["frames"] == 210, path
    assert data["contact"]["thumb_control"] == ("pose" if baseline else "contact"), path
    if not baseline:
        assert data["contact"]["thumb_backing_mu"] == data["contact"]["mu"] == .7, path
    hold = [row["thumb"] for row in rows if 2.5 <= row["t"] <= 3.5]
    gap = np.array([row["surface_gap_mm"] for row in hold])
    load = np.array([row["support_normal_load_N"] for row in hold])
    speed = np.array([row["pad_tangent_speed_mm_s"] for row in hold])
    pad = np.array([row["pad_point_world_m"] for row in hold])
    end_distance = np.array([row["distance_to_end_mm"] for row in hold])
    assert all(np.isfinite(values).all() for values in (gap, load, speed, pad, end_distance)), path
    displacement = pad - pad[0]
    radius = pad[0] - np.asarray(data["contact"].get("cylinder_center_m", [.365, 0, .052]))
    radius[1] = 0
    normal = radius / np.linalg.norm(radius)
    tangent_displacement = displacement - (displacement @ normal)[:, None] * normal
    penetration = max(row["penetration"]["max_mm"] for row in rows)
    metrics = {
        "hold_contact_fraction": float(np.mean(gap <= .05)),
        "hold_max_surface_gap_mm": float(gap.max()),
        "hold_min_support_normal_load_N": float(load.min()),
        "hold_mean_support_normal_load_N": float(load.mean()),
        "hold_mean_hydro_force_N": float(np.mean([row["hydro_force_N"] for row in hold])),
        "hold_pad_max_tangent_displacement_mm": float(np.linalg.norm(tangent_displacement, axis=1).max() * 1000),
        "hold_pad_tangent_speed_p95_mm_s": float(np.percentile(speed, 95)),
        "hold_pad_min_distance_to_end_mm": float(end_distance.min()),
        "max_hand_penetration_mm": penetration,
        "released_thumb_surface_gap_mm": rows[-1]["thumb"]["surface_gap_mm"],
    }
    assert penetration < .6 and rows[-1]["penetration"]["max_mm"] == 0.0, (path, metrics)
    assert metrics["released_thumb_surface_gap_mm"] > 10.0, (path, metrics)
    if baseline:
        assert metrics["hold_max_surface_gap_mm"] > 3.0, (path, metrics)
    else:
        assert metrics["hold_contact_fraction"] == 1.0 and load.min() > .005, (path, metrics)
        assert metrics["hold_pad_max_tangent_displacement_mm"] < .6, (path, metrics)
        assert metrics["hold_pad_min_distance_to_end_mm"] > 2.0, (path, metrics)
    return metrics


def main():
    report = {
        "baseline": measure(OUTPUT / "baseline/vbd_bowden_on_hydro.json", baseline=True),
        "vbd_bowden": measure(OUTPUT / "vbd_bowden_on_hydro_ovrtx.json"),
        "xpbd_bowden": measure(OUTPUT / "xpbd_bowden_on_hydro.json"),
        "vbd_native": measure(OUTPUT / "vbd_hydro.json"),
    }
    manual = json.loads((OUTPUT / "manual/vbd_bowden_on_hydro.json").read_text())
    assert manual["frames"] == len(manual["history"]) == 105
    assert manual["contact"]["thumb_backing_mu"] == .7
    manual_hold = [row["thumb"] for row in manual["history"] if row["t"] >= 2.5]
    assert max(row["surface_gap_mm"] for row in manual_hold) <= .05
    assert min(row["support_normal_load_N"] for row in manual_hold) > .005
    assert max(row["penetration"]["max_mm"] for row in manual["history"]) < .6
    report["manual"] = {"frames": manual["frames"], "hold_contact_fraction": 1.0}
    viewer = json.loads((OUTPUT / "viewer/vbd_bowden_on_hydro_ovrtx.json").read_text())
    assert viewer["frames"] == 3 and viewer["rendering"]["renderer"] == "OVRTX"
    assert viewer["contact"]["thumb_control"] == "contact"
    report["viewer"] = {"frames": 3, "renderer": "OVRTX"}
    for name in ("vbd_render", "xpbd", "baseline", "native", "manual", "viewer"):
        log = (OUTPUT / f"{name}.log").read_text().lower()
        assert not any(s in log for s in ("traceback", "error:", "overflowed", "overflow:")), name
    with imageio.get_reader(OUTPUT / "grasp_thumb_ovrtx.mp4") as video:
        assert video.count_frames() == 210
        first, closed = video.get_data(0), video.get_data(89)
        assert first.std() > 10 and np.abs(first.astype(float) - closed).mean() > 1
    report["passed"] = True
    (OUTPUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
