"""Flex2 whole-hand tactile sandbox and live tendon-driven grasp recorder."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from tactile import Layout, SurfaceTaxels

PROJECT = Path(__file__).resolve().parent
DEFAULT_HAND = PROJECT.parent / "flex2_tendon_newton"


def hand_args(grasp):
    return SimpleNamespace(scene="grasp" if grasp else "gestures", reference="grasp", drive="bowden",
                           gravity=0.0, self_collision=True, object="fixed", contact_geometry="tacta",
                           solver="vbd", iterations=40, fps=30, substeps=128, wrist_sweep=False,
                           compensation="on", coupling=800.0, radius=0.006, bowden_config=None,
                           kh=2e7, mu=0.7, grasp_controller="force-stop", contact_stop_force=0.01)


def rest_surface(layout, poses):
    poses = poses[layout.bodies_by_taxel]
    rotations = Rotation.from_quat(poses[:, 3:])
    return poses[:, :3] + rotations.apply(layout.positions), rotations.apply(layout.normals)


class IndenterScene:
    """Fixed Newton hand pose and a prescribed rigid probe, shared by the scan and viewer."""
    def __init__(self, config, probe):
        from common import DEMO_ASSETS
        from model import build

        self.model, _, _, bodies, *_ = build(config)
        self.state = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.layout = Layout.from_flex2(DEMO_ASSETS / "tactile", bodies)
        self.poses = self.state.body_q.numpy()
        self.rest, self.normals = rest_surface(self.layout, self.poses)
        self.half_height = 0.006
        device = self.model.device
        if probe == "box":
            import trimesh
            extents = (.008, .008, 2 * self.half_height)
            self.sensor = SurfaceTaxels(self.layout, device, mesh=trimesh.creation.box(extents=extents))
            self.geometry = dict(probe=probe, extents_m=extents)
        else:
            self.sensor = SurfaceTaxels(self.layout, device, sphere_radius=self.half_height)
            self.geometry = dict(probe=probe, sphere_radius_m=self.half_height)
        self.object_pose = wp.zeros(1, dtype=wp.transform, device=device)
        self.object_twist = wp.zeros(1, dtype=wp.spatial_vector, device=device)

    def sites(self, module_name, all_taxels):
        if module_name and module_name not in self.layout.modules:
            raise ValueError(f"Unknown module {module_name}. Choose from {', '.join(self.layout.modules)}")
        targets = []
        for i, name in enumerate(self.layout.modules):
            if module_name and name != module_name:
                continue
            indices = np.flatnonzero(self.layout.modules_by_taxel == i)
            central = indices[np.argmin(np.linalg.norm(self.rest[indices] - self.rest[indices].mean(0), axis=1))]
            targets.extend(indices if all_taxels else [central])
        return targets

    def axes(self, target):
        # The viewer and indenter move along the same local +U axis as the force readout.
        local_n = self.layout.normals[target]
        seed = np.eye(3)[int(abs(local_n[0]) > .9)]
        local_u = seed - local_n * np.dot(seed, local_n)
        body_rot = self.poses[self.layout.bodies_by_taxel[target], 3:]
        u = Rotation.from_quat(body_rot).apply(local_u / np.linalg.norm(local_u))
        n = self.normals[target]
        return np.column_stack((u, np.cross(n, u), n))

    def sample(self, center, quat, velocity):
        self.object_pose.assign(np.asarray([[*center, *quat]], dtype="f"))
        self.object_twist.assign(np.asarray([[*velocity, 0, 0, 0]], dtype="f"))
        self.sensor.read(self.state, self.model.body_com, self.object_pose, self.object_twist, 0)
        return self.sensor.snapshot()


def scan(scene, module_name, all_taxels):
    dt = 1.0 / 60
    # Each independent trial starts and finishes in free space at the selected site.
    travel = np.concatenate((np.linspace(.007, -.0015, 13), np.full(8, -.0015),
                             np.linspace(-.0015, .007, 13)))
    slide = np.concatenate((np.zeros(13), np.linspace(.00025, .002, 8), np.full(13, .002)))
    phases = ["press"] * 13 + ["slide"] * 8 + ["release"] * 13
    targets = scene.sites(module_name, all_taxels)
    records = []
    for target in targets:
        p = scene.rest[target]
        axes = scene.axes(target)
        tangent, n = axes[:, 0], axes[:, 2]
        quat = Rotation.from_matrix(axes).as_quat()
        scene.sensor.reset()
        previous = p + (scene.half_height + travel[0]) * n
        trial = []
        for clearance, shift, phase in zip(travel, slide, phases, strict=True):
            center = p + (scene.half_height + clearance) * n + shift * tangent
            sample = scene.sample(center, quat, (center - previous) / dt)
            trial.append(dict(t_s=(len(records) + len(trial)) * dt, object_center_m=center,
                              target=int(target), object_quat_xyzw=quat, phase=phase, **sample))
            previous = center
        if not (not trial[0]["contact"][target] and trial[12]["contact"][target]
                and np.isclose(trial[12]["depth_m"][target], .0015, atol=1e-6)
                and trial[16]["force_local_N"][target, 0] > 0
                and not trial[-1]["contact"][target] and trial[-1]["depth_m"][target] == 0):
            raise RuntimeError(f"Press/slide/release validation failed for taxel {target}")
        records.extend(trial)
    layout = scene.layout
    tested = list(dict.fromkeys(layout.modules[layout.modules_by_taxel[t]] for t in targets))
    return layout, scene.rest, records, scene.sensor, dict(**scene.geometry, fps=60, tested_sites=len(targets),
                                                          tested_modules=tested)


def grasp(args, frames, *, record_motion=False, finite_probes=False):
    from common import DEMO_ASSETS
    from demo import Simulation

    sim = Simulation(args)
    layout = Layout.from_flex2(DEMO_ASSETS / "tactile", sim.bodies)
    rest, _ = rest_surface(layout, sim.s.body_q.numpy())
    radius = float(sim.model.shape_scale.numpy()[sim.model.shape_label.index("sphere_contact"), 0])
    sensor = SurfaceTaxels(layout, sim.model.device, sphere_radius=radius)
    if finite_probes:
        from sphere_probes import SphereDepthProbes
        from tacta_geometry import skin
        probes = SphereDepthProbes(layout, sim.model.device, radius, skin, settings=sensor.settings)
    # Group forces are the upstream adapter's most recent physics substep.
    pad_indices = [sim.pad_bodies[sim.pad_labels.index(name)] for name in layout.modules]
    records = []
    for frame in range(frames):
        sim.step()
        sensor.read(sim.s, sim.model.body_com, sim.s.body_q, sim.s.body_qd, sim.object_id)
        t = (frame + 1) / args.fps
        telemetry = sim.sample(t)
        hydro = sim.hydro.wrenches.numpy()[pad_indices, :3]
        records.append(dict(t_s=t, phase=telemetry["phase"], object_center_m=telemetry["object_position"],
                            q_rad=telemetry["q"], hydro_module_world_N=hydro,
                            hydro_patches=telemetry["hydro"]["contact_count"], **sensor.snapshot()))
        if record_motion:
            records[-1].update(body_pose_xyzw=sim.s.body_q.numpy(), body_twist_com=sim.s.body_qd.numpy())
        if finite_probes:
            probes.read(sim.s.body_q, sim.object_id)
            records[-1].update(probe_depth_m=probes.depth.numpy()[0].copy(),
                               probe_contact=probes.active.numpy()[0].copy())
    info = dict(probe="sphere", sphere_radius_m=radius, object_center_m=records[0]["object_center_m"],
                fps=args.fps, substeps=args.substeps, solver=args.solver, drive=args.drive,
                grasp_controller=args.grasp_controller, reference=str(sim.reference.path),
                joint_names=sim.names, hydro_patch_capacity=sim.hydro.contacts.rigid_contact_max)
    if record_motion:
        info.update(object_id=int(sim.object_id), body_com_m=sim.model.body_com.numpy().tolist())
    if finite_probes:
        info["module_probe_radius_m"] = probes.radii.numpy().tolist()
    return layout, rest, records, sensor, info


def save(output, mode, layout, rest, records, sensor, info):
    from report import plot_recording
    output.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack([row[key] for row in records]) for key in records[0]}
    for key, values in arrays.items():
        if np.issubdtype(values.dtype, np.number) and not np.isfinite(values).all():
            raise RuntimeError(f"Non-finite {key} in {mode}")
    force = arrays["force_local_N"]
    if (np.any(force[..., 2] > 0) or np.any(np.linalg.norm(force[..., :2], axis=-1)
                                           > -sensor.settings.friction * force[..., 2] + 1.e-6)):
        raise RuntimeError("Invalid sign or friction bound in local taxel forces")
    contacted = arrays["contact"].any(axis=0)
    summary = dict(mode=mode, newton=newton.__version__, warp=wp.__version__, device=str(sensor.device),
                   frames=len(records), taxels=len(rest), readout=asdict(sensor.settings), **info,
                   active_taxels=int(contacted.sum()), peak_simultaneous=int(arrays["contact"].sum(1).max()),
                   peak_depth_mm=float(arrays["depth_m"].max() * 1000),
                   by_module={name: dict(taxels=int((layout.modules_by_taxel == i).sum()),
                       contacted=int(contacted[layout.modules_by_taxel == i].sum()))
                       for i, name in enumerate(layout.modules)})
    if "hydro_patches" in arrays:
        summary["peak_hydro_patches"] = int(arrays["hydro_patches"].max())
    if "probe_contact" in arrays:
        summary["probe_peak_simultaneous"] = int(arrays["probe_contact"].sum(1).max())
        summary["probe_peak_depth_mm"] = float(arrays["probe_depth_m"].max() * 1000)
    np.savez_compressed(output / f"{mode}.npz", **arrays, module_names=layout.modules, link_names=layout.links,
                        module_id=layout.modules_by_taxel, body_id=layout.bodies_by_taxel,
                        local_m=layout.positions, local_normal=layout.normals, rest_world_m=rest)
    plot_recording(output / f"{mode}.png", layout, rest, arrays, mode)
    (output / f"{mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scan", "grasp", "explore"))
    parser.add_argument("--hand-root", type=Path, default=DEFAULT_HAND)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default=None)
    parser.add_argument("--frames", type=int, help="grasp duration in frames at 30 Hz (default 105)")
    parser.add_argument("--record-motion", action="store_true", help="Store rigid body poses and COM twists for paired grasp sensor comparisons")
    parser.add_argument("--finite-probes", action="store_true", help="Also record finite-radius, skin-gated sphere probe depth and contact in grasp mode")
    parser.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="grasp sphere center in world meters (default upstream fixture)")
    parser.add_argument("--probe", choices=("sphere", "box"), help="scan/explore indenter (default sphere)")
    parser.add_argument("--all-taxels", action="store_true", help="scan every selected site individually")
    parser.add_argument("--module", help="scan/explore only this module (default all 15)")
    parser.add_argument("--out", type=Path, default=PROJECT / "outputs")
    args = parser.parse_args()
    grasp_mode = args.mode == "grasp"
    if args.center is not None and (not grasp_mode or not np.isfinite(args.center).all()):
        parser.error("--center requires grasp and three finite coordinates in meters")
    if args.all_taxels and args.mode != "scan":
        parser.error("--all-taxels requires scan")
    if args.finite_probes and not grasp_mode:
        parser.error("--finite-probes requires grasp")
    if (grasp_mode and (args.probe or args.module)) or (args.frames is not None and (not grasp_mode or args.frames < 1)):
        parser.error("Use --probe/--module with scan or explore, and --frames >= 1 with grasp")
    device = args.device or ("cuda:0" if grasp_mode else "cpu")
    if grasp_mode and device == "cpu":
        parser.error("The upstream grasp uses CUDA graph capture and requires cuda:0")
    root = args.hand_root.resolve()
    if not (root / "assets/flex2_right_no_mimic.urdf").is_file():
        parser.error(f"Prepare the Flex2 release assets first: python {root}/prepare_assets.py")
    sys.path[:0] = [str(root), str(root.parent)]
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache/matplotlib"))
    if args.mode == "explore":
        import matplotlib.pyplot as plt
        if plt.get_backend().lower() == "agg":
            parser.error("explore needs a graphical display; on the local desktop use DISPLAY=:0 MPLBACKEND=TkAgg")
    # The upstream demo configures a cache at import time. Select the project cache before Warp initializes.
    if grasp_mode:
        import demo  # noqa: F401
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", str(PROJECT / ".cache/warp"))
    with wp.ScopedDevice(device):
        config = hand_args(grasp_mode)
        if args.center is not None:
            config.object_center_m = tuple(args.center)
        if grasp_mode:
            result = grasp(config, args.frames or 105, record_motion=args.record_motion, finite_probes=args.finite_probes)
        else:
            scene = IndenterScene(config, args.probe or "sphere")
            if args.mode == "explore":
                from explore import interact
                interact(scene, args.module)
                return
            result = scan(scene, args.module, args.all_taxels)
        save(args.out, args.mode, *result)


if __name__ == "__main__":
    main()
