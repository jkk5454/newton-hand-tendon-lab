"""Compare matched finite-radius probes on the recorded Flex2 grasp trajectories."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import tempfile

import genesis as gs
import numpy as np
import torch
import warp as wp

from compare_genesis import BASE, bench, load_poses, make_scene, skin, unpack
from sphere_probes import SphereDepthProbes
from tactile import Layout, Readout


def replay(tag, scene, sensors, probes, out, data, info):
    frames, sites = data["depth_m"].shape
    genesis_d, newton_d = (np.empty((frames, sites), np.float32) for _ in range(2))
    genesis_c, newton_c = (np.empty((frames, sites), bool) for _ in range(2))
    skin_contact = np.empty((frames, len(sensors)), bool)
    scene.sim._sensor_manager.reset()
    probes.reset()
    for i in range(frames):
        load_poses(scene, data, info, [i], verbose=False)
        for mask, depth, contact in sensors:
            genesis_d[i, mask] = depth.read().cpu().numpy().ravel()
            genesis_c[i, mask] = contact.read().cpu().numpy().ravel()
        poses = wp.array(data["body_pose_xyzw"][i:i+1], dtype=wp.transform, device=probes.device)
        probes.read(poses, info["object_id"])
        newton_d[i] = probes.depth.numpy()[0]
        newton_c[i] = probes.active.numpy()[0]
        skin_contact[i] = probes.touching.numpy()[0]
    if not np.isfinite(newton_d).all() or not np.isfinite(genesis_d).all() or not np.any(genesis_c):
        raise ValueError(f"Invalid signal in {tag}")
    np.savez_compressed(out/f"{tag}.npz", t_s=data["t_s"], module_id=data["module_id"],
                        module_names=data["module_names"], rest_world_m=data["rest_world_m"],
                        local_m=data["local_m"], module_radius_m=probes.radii.numpy(),
                        newton_skin_contact=skin_contact, newton_depth_m=newton_d, newton_contact=newton_c,
                        genesis_depth_m=genesis_d, genesis_contact=genesis_c,
                        original_depth_m=data["depth_m"], original_contact=data["contact"])
    difference = np.abs(genesis_d.astype(float) - newton_d.astype(float))
    union = (genesis_c | newton_c).sum()
    both = genesis_c & newton_c
    results = dict(taxel_frames=int(genesis_c.size), active_union_taxel_frames=int(union),
                   mismatching_contact_bits=int((genesis_c != newton_c).sum()),
                   contact_iou=float(both.sum()/union), max_abs_error_mm=float(1000*difference.max()),
                   rmse_mm=float(1000*np.sqrt(np.mean(difference**2))))
    if "probe_contact" in data:
        np.testing.assert_array_equal(data["probe_contact"], newton_c)
        np.testing.assert_array_equal(data["probe_depth_m"], newton_d)
        results["live_newton_equals_warp_replay"] = True
    for name, depth, contact in (("original", data["depth_m"], data["contact"]),
                                 ("newton", newton_d, newton_c), ("genesis", genesis_d, genesis_c)):
        counts = contact.sum(axis=1)
        peak = int(counts.argmax())
        results[name] = dict(peak_active=int(counts[peak]), first_peak_s=float(data["t_s"][peak]),
                             peak_depth_mm=float(depth.max())*1000,
                             peak_depth_s=float(data["t_s"][np.unravel_index(depth.argmax(), depth.shape)[0]]),
                             active_by_module_at_first_peak={
                                 str(m):int(contact[peak,data["module_id"] == j].sum())
                                 for j,m in enumerate(data["module_names"])})
    (out/f"{tag}.json").write_text(json.dumps(results, indent=2)+"\n")
    print(tag, results["newton"]["peak_active"], results["genesis"]["peak_active"],
          "mismatches", results["mismatching_contact_bits"], flush=True)


def measure(batch, out, live_recording=None):
    if live_recording:
        with np.load(live_recording/"grasp.npz") as recording:
            data = dict(recording)
        required = {"body_pose_xyzw", "body_twist_com", "probe_contact", "probe_depth_m"}
        if not required.issubset(data):
            raise ValueError("Record the live grasp with --record-motion and --finite-probes")
        info = json.loads((live_recording/"grasp.json").read_text())
    else:
        data, info = unpack("palm")
    settings = Readout(**info["readout"])
    layout = Layout(list(data["module_names"]), list(data["link_names"]), data["local_m"], data["local_normal"],
                    data["module_id"], data["body_id"])
    engine = Path(gs.__file__).resolve()
    if engine != BASE.parents[3]/"tactile-genesis/Genesis/genesis/__init__.py":
        raise RuntimeError(f"Select the Tactile Genesis paper environment; imported {engine}")
    gs.init(backend=gs.cuda, logging_level="warning")
    wp.config.kernel_cache_dir = str(BASE.parents[1]/".cache/warp")
    with tempfile.TemporaryDirectory() as directory:
        scene, sensors, radii = make_scene(data, batch, Path(directory), None, contact_settings=settings,
                                           sphere_radius=info["sphere_radius_m"])
        probes = SphereDepthProbes(layout, "cuda:0", info["sphere_radius_m"], skin, batch, settings)
        np.testing.assert_allclose(radii, probes.radii.numpy(), rtol=1e-7)
        if live_recording:
            replay("live-palm-paired", scene, sensors, probes, out, data, info)
            return
        # At B=1 time the first maximum-coverage palm frame from the previous native recording.
        frames = (29 + 37*np.arange(batch)) % len(data["t_s"])
        load_poses(scene, data, info, frames)
        poses = wp.array(data["body_pose_xyzw"][frames], dtype=wp.transform, device=probes.device)
        target = info["object_id"]
        probes.read(poses, target)
        for mask, depth, contact in sensors:
            np.testing.assert_allclose(probes.depth.numpy()[:, mask], depth.read().cpu().numpy().reshape(batch,-1),
                                       atol=2.e-7, rtol=0.)
        def genesis_detect_read():
            scene.sim.rigid_solver._kernel_detect_collision()
            scene.sim._sensor_manager.step()
        timings = {}
        for scope, update in (("newton_detect_read", lambda: probes.read(poses, target)),
                              ("genesis_detect_read", genesis_detect_read),
                              ("newton_read", lambda: probes.sample(poses, target)),
                              ("genesis_read", scene.sim._sensor_manager.step)):
            timings[scope] = bench(update)
            print(scope, batch, timings[scope]["sync_ms"], flush=True)
        result = dict(batch=batch, frames=frames.tolist(), scene="palm", gpu=torch.cuda.get_device_name(),
                      newton=metadata.version("newton"), genesis=gs.__version__, warp=wp.__version__,
                      genesis_sensor_sha256=hashlib.sha256((engine.parent/"engine/sensors/kinematic_tactile.py").read_bytes()).hexdigest(),
                      input_sha256={s: hashlib.sha256((BASE/s/"grasp.npz").read_bytes()).hexdigest()
                                    for s in ("palm", "fingers")}, timings=timings)
        (out/f"timing-{batch}.json").write_text(json.dumps(result, indent=2)+"\n")
        if batch == 1:
            other, other_info = unpack("fingers")
            for key in ("module_names","body_id","module_id","local_m","local_normal"):
                np.testing.assert_array_equal(data[key], other[key])
            for key in ("sphere_radius_m","readout","object_id"):
                assert info[key] == other_info[key]
            replay("palm", scene, sensors, probes, out, data, info)
            replay("fingers", scene, sensors, probes, out, other, other_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1,256), required=True)
    parser.add_argument("--out", type=Path, default=BASE/"aligned-probes")
    parser.add_argument("--verify-live-palm", type=Path,
                        help="Verify a live Newton palm recording with --finite-probes and --record-motion")
    args = parser.parse_args()
    if args.verify_live_palm and args.batch != 1:
        parser.error("--verify-live-palm uses sequential replay at --batch 1")
    args.out.mkdir(parents=True, exist_ok=True)
    measure(args.batch, args.out, args.verify_live_palm)
