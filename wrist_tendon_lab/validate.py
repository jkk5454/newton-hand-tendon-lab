"""Validate geometry, locked-winch dynamics, and native cable actuation."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"


def load(hand, solver, off=False):
    if hand == "shadow":
        tag = f"{solver}{'_no_tendons' if off else ''}_wrist_sweep"
        path = OUTPUT / "shadow" / f"{tag}.json"
    else:
        tag = f"flex2_wrist_{solver}{'_off' if off else ''}"
        path = ROOT.parent / "flex2_tendon_newton/outputs" / f"{tag}.json"
    return json.loads(path.read_text())


def passive_names(hand):
    if hand == "shadow":
        return [f"rh_{f}J{i}" for f in ("FF", "MF", "RF", "LF") for i in (2, 1)]
    return [f"{f}{i}" for f in ("FF", "MF", "RF", "LF") for i in (2, 1)]


def joints(data, names):
    order = data.get("joint_names", data.get("names"))
    q = np.asarray([r["q"] for r in data["history"]])
    return q[:, [order.index(name) for name in names]]


def summarize(hand, solver):
    native, off = load(hand, solver), load(hand, solver, True)
    for data, expected_tendons in ((native, 8), (off, 0)):
        assert data["frames"] == len(data["history"]) == 120
        assert data.get("native_tendon_count", data.get("native_tendons")) == expected_tendons
        assert max(r["joint_gap_m"] for r in data["history"]) < .001
        assert data.get("passive_joint_position_stiffness", data.get("passive_position_stiffness")) == [0.0] * 8

    geoms = [r["wrist_tendons"] for r in native["history"]]
    travel = np.asarray([g["winch_travel_m"] for g in geoms])
    tension = np.asarray([g["tension_out_N"] for g in geoms])
    tension_range = np.ptp(tension, axis=0).max()
    assert np.isfinite(tension).all() and tension.min() >= 0.0 and tension_range > .05
    assert np.abs(travel).max() < 1e-6
    route = native["wrist_routing"]
    scan_summary = {}
    for name, scan in zip(route["joint_names"], route["geometry_scan"], strict=True):
        length_change = np.ptp(scan["bridge_length_m"], axis=0).max() * 1000
        bend_change = np.degrees(np.ptp(scan["wrist_bend_rad"], axis=0).max())
        arm_change = np.ptp(scan["moment_arm_m_per_rad"], axis=0).max() * 1000
        assert length_change > .5 and bend_change > 1 and arm_change > .1
        scan_summary[name] = {"length_range_mm": float(length_change), "bend_range_deg": float(bend_change),
                              "moment_arm_range_mm_per_rad": float(arm_change)}
    passive = passive_names(hand)
    q, q_off = joints(native, passive), joints(off, passive)
    delta = np.degrees(q - q_off)
    passive_range = np.degrees(np.ptp(q, axis=0).max())
    wrist = joints(native, route["joint_names"])
    wrist_off = joints(off, route["joint_names"])
    assert np.isfinite(delta).all() and np.abs(delta).max() > 2 and passive_range > 2
    return {
        "geometry": scan_summary,
        "max_locked_winch_motion_mm": float(np.abs(travel).max() * 1000),
        "max_wrist_outgoing_tension_N": float(tension.max()),
        "wrist_outgoing_tension_range_N": float(tension_range),
        "max_passive_difference_against_no_cable_deg": float(np.abs(delta).max()),
        "passive_range_deg": float(passive_range),
        "no_cable_passive_range_deg": float(np.degrees(np.ptp(q_off, axis=0).max())),
        "max_wrist_difference_against_no_cable_deg": float(np.degrees(np.abs(wrist-wrist_off).max())),
        "max_joint_gap_mm": max(r["joint_gap_m"] for r in native["history"]) * 1000,
    }


def summarize_actuation(hand, solver):
    if hand == "shadow":
        path = OUTPUT / "shadow" / f"{solver}_wrist_pinhole.json"
    else:
        tag = "flex2_wrist_cycle" if solver == "xpbd" else f"flex2_wrist_cycle_{solver}"
        path = ROOT.parent / "flex2_tendon_newton/outputs" / f"{tag}.json"
    d = json.loads(path.read_text())
    assert d["frames"] == (210 if hand == "shadow" else 240)
    assert d.get("native_tendon_count", d.get("native_tendons")) == 8
    travel = np.array([r["wrist_tendons"]["winch_travel_m"] for r in d["history"]])
    q = joints(d, passive_names(hand))
    assert np.isfinite(q).all() and travel.max() > .005
    assert np.degrees(np.ptp(q, axis=0).max()) > 15
    assert max(r["joint_gap_m"] for r in d["history"]) < .001
    return {"frames": d["frames"], "max_winch_travel_mm": float(travel.max()*1000),
            "passive_range_deg": float(np.degrees(np.ptp(q, axis=0).max()))}


def main():
    report = {
        hand: {**{solver: summarize(hand, solver) for solver in ("xpbd", "vbd")},
               "actuation": {solver: summarize_actuation(hand, solver) for solver in ("xpbd", "vbd")}}
        for hand in ("shadow", "flex2")
    }
    report["passed"] = True
    (OUTPUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
