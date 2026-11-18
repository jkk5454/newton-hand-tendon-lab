"""Validate complete contact runs and the OVRTX artifact without rerunning physics."""
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/hydro_bowden"


def inspect(tag, directory=OUT):
    data = json.loads((directory / f"{tag}.json").read_text())
    rows = data["history"]
    assert data["finite"] and data["frames"] == len(rows) == 210, tag
    assert data["dt"] <= 1 / 3840 + 1e-10
    assert data["contact"]["mode"] == "hydro"
    assert data["direct_joint_drive_count"] == 16
    assert data["passive_joint_position_stiffness"] == [0.0] * 8
    assert np.isfinite(np.array([r["q"] for r in rows])).all()
    assert np.isfinite(np.array([r["tension"] for r in rows])).all()
    gaps = np.array([r["joint_gap_m"] for r in rows])
    counts = np.array([r["hydro"]["contact_count"] for r in rows])
    forces = np.array([r["hydro"]["max_body_force_N"] for r in rows])
    assert np.isfinite(gaps).all() and gaps.max() < .001
    assert np.isfinite(forces).all() and forces.max() > .01
    capacity = data['contact'].get('rigid_contact_capacity', 16384)
    assert counts.max() > 16 and counts.max() < capacity
    reopened = float(np.abs(np.degrees([r["passive"] for r in rows if r["t"] >= 6.5])).max())
    assert reopened < 10, (tag, reopened)
    if data["transmission"] == "bowden":
        assert data["native_tendon_count"] == 0
        assert data["bowden"]["compensation"]
        assert not data["bowden"]["identified_from_hardware"]
        direct = [i for i, name in enumerate(data["joint_names"]) if name not in data["passive_joint_names"]]
        force = np.array([r["bowden"]["joint_f_Nm"] for r in rows])
        assert np.isfinite(force).all() and np.all(force[:, direct] == 0)
        tension = np.array([r["tension"] for r in rows])
        assert tension.shape == (210, 8) and tension.min() >= 0
        assert tension.max() <= data["bowden"]["actual"]["max_force"] + 1e-6
    else:
        assert data["native_tendon_count"] == 8
    return {"frames": len(rows), "max_contacts": int(counts.max()), "contact_capacity":capacity,
            "max_body_force_N": float(forces.max()), "max_joint_gap_mm": float(gaps.max()*1000),
            "reopened_max_abs_deg": reopened, "pass": True}


def main():
    results = {tag: inspect(tag) for tag in (
        "xpbd_bowden_on_hydro", "vbd_bowden_on_hydro", "vbd_hydro", "vbd_bowden_on_hydro_ovrtx")}
    data = json.loads((OUT / "vbd_bowden_on_hydro_ovrtx.json").read_text())
    assert data["rendering"]["renderer"] == "OVRTX" and data["rendering"]["scene"] == "OVStage"
    reader = imageio.get_reader(OUT / "grasp_ovrtx.mp4")
    try:
        assert reader.count_frames() == 210 and reader.get_meta_data()["size"] == (1120, 800)
        first, closed = reader.get_data(0), reader.get_data(89)
        assert first.std() > 10
        change = float(np.abs(first.astype(float)-closed.astype(float)).mean())
        assert change > 1
        results["video"] = {"frames": 210, "open_closed_image_difference": change, "pass": True}
    finally:
        reader.close()
    for name in ("native_hydro.log", "xpbd_combined.log", "vbd_combined.log", "grasp_ovrtx.log"):
        log = (OUT / name).read_text().lower()
        assert all(bad not in log for bad in ("traceback", "error:", "overflowed", "overflow:")), name
    checks = json.loads((OUT / "checks_all.json").read_text())
    assert checks["hydro"]["pass"] and checks["bowden"]["pass"]
    assert checks["benchmark"]["environments"] == 10000
    results["numerical_checks"] = checks
    provenance = json.loads((ROOT / "provenance.json").read_text())
    for name, sha in provenance["asset_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    results["original_assets_unchanged"] = True
    (OUT / "validation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
