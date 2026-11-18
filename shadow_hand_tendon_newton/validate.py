"""Check recorded motion and the tendon-off ablation for both native solvers."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def inspect(path):
    data = json.loads(path.read_text())
    h = data["history"]
    t = np.array([row["t"] for row in h])
    q = np.array([row["passive"] for row in h])
    phase = t % 7
    # joint order is FF, LF, MF, RF, each J2/J1; averages over steady holds.
    closed = (phase >= 3.0) & (phase <= 3.4)
    opened = (phase >= 6.4) & (phase <= 6.9)
    assert closed.any() and opened.any(), "Record at least one complete 7-second cycle"
    close_pairs = q[closed].reshape(-1, 4, 2).sum(axis=2).mean(axis=0)
    open_error = np.abs(q[opened]).max()
    gaps = np.array([row["joint_gap_m"] for row in h])
    tension = np.array([row["tension"] for row in h])
    assert data["finite"] and np.isfinite(q).all() and np.isfinite(tension).all()
    assert np.max(gaps) < 0.001, f"Joint separation {np.max(gaps)} m"
    assert len(data["passive_joint_position_stiffness"]) == 8
    assert not any(data["passive_joint_position_stiffness"])
    assert data["direct_joint_drive_count"] == 16
    return data, {"closed_pair_sum_deg_FF_LF_MF_RF": np.degrees(close_pairs).tolist(),
                  "open_max_abs_passive_deg": float(np.degrees(open_error)),
                  "max_joint_gap_mm": float(np.max(gaps) * 1000),
                  "max_tensile_force_N": float(np.max(tension)) if tension.size else 0.0}


def main():
    summaries = {}
    for solver in ("xpbd", "vbd"):
        for tag in (solver, solver + "_no_tendons"):
            log = (ROOT / f"outputs/{tag}.log").read_text()
            assert "ERROR:" not in log and "Traceback" not in log, f"Solver error in {tag}.log"
        data, metrics = inspect(ROOT / f"outputs/{solver}.json")
        _, baseline = inspect(ROOT / f"outputs/{solver}_no_tendons.json")
        assert data["native_tendon_count"] == 8
        assert min(metrics["closed_pair_sum_deg_FF_LF_MF_RF"]) > 85
        assert metrics["open_max_abs_passive_deg"] < 9
        delta = np.array(metrics["closed_pair_sum_deg_FF_LF_MF_RF"]) - baseline["closed_pair_sum_deg_FF_LF_MF_RF"]
        assert np.min(delta) > 20, f"Tendon-off ablation did not reduce curling: {delta}"
        metrics["tendon_off_closed_pair_sum_deg"] = baseline["closed_pair_sum_deg_FF_LF_MF_RF"]
        metrics["gain_over_tendon_off_deg"] = delta.tolist()
        metrics["frames"] = data["frames"]
        metrics["pass"] = True
        summaries[solver] = metrics
    path = ROOT / "outputs/validation.json"
    path.write_text(json.dumps(summaries, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
