"""Check real OVRTX videos, simulation telemetry and the tendon-off control."""
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from validate import inspect

ROOT = Path(__file__).resolve().parent


def main():
    results = {}
    for tag in ("xpbd", "vbd", "xpbd_no_tendons"):
        data, metrics = inspect(ROOT / f"outputs/{tag}_ovrtx.json")
        assert data["rendering"]["renderer"] == "OVRTX"
        assert data["rendering"]["scene"] == "OVStage"
        assert data["rendering"]["warp_version"] == "1.19.0"
        assert data["native_tendon_count"] == (0 if "no_tendons" in tag else 8)
        if "no_tendons" not in tag:
            assert min(metrics["closed_pair_sum_deg_FF_LF_MF_RF"]) > 85
            assert metrics["open_max_abs_passive_deg"] < 9
        log = (ROOT / f"outputs/{tag}_ovrtx.log").read_text()
        assert "Traceback" not in log and "ERROR:" not in log
        path = ROOT / f"outputs/shadow_hand_{tag}_ovrtx.mp4"
        reader = imageio.get_reader(path)
        try:
            assert reader.count_frames() == data["frames"] == 210
            assert reader.get_meta_data()["size"] == (1120, 800)
            first, closed = reader.get_data(0), reader.get_data(89)
            assert first.std() > 10, "Blank or unlit render"
            delta = float(np.mean(np.abs(first.astype(float) - closed.astype(float))))
            assert delta > 1, "Rendered hand did not move"
            metrics["open_closed_image_mean_abs_difference"] = delta
        finally:
            reader.close()
        old = json.loads((ROOT / f"outputs/{tag}.json").read_text())
        q_old = np.array([row["q"] for row in old["history"][:data["frames"]]])
        q_new = np.array([row["q"] for row in data["history"]])
        metrics["max_joint_difference_from_gl_rad"] = float(np.abs(q_new - q_old).max())
        metrics["frames"] = data["frames"]
        metrics["rendering"] = data["rendering"]
        metrics["pass"] = True
        results[tag] = metrics
    delta = (np.array(results["xpbd"]["closed_pair_sum_deg_FF_LF_MF_RF"]) -
             np.array(results["xpbd_no_tendons"]["closed_pair_sum_deg_FF_LF_MF_RF"]))
    assert delta.min() > 100
    result_path = ROOT / "outputs/ovrtx_validation.json"
    result_path.write_text(json.dumps(results, indent=2))
    print(f"PASS: three 210-frame OVRTX videos; tendon-off difference >= {delta.min():.1f} deg")
    print(result_path)


if __name__ == "__main__":
    main()
