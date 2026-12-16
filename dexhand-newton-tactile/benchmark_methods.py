"""Benchmark one full Flex2 tactile observation from resident rigid-body states."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/comparison"
METHODS = ("newton", "tacmap", "tacsl", "newton_mesh")
FRAME = 24


def resident_mib():
    cmd = ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]
    for pid, memory in csv.reader(subprocess.check_output(cmd, text=True).splitlines()):
        if int(pid) == os.getpid():
            return int(memory)
    raise RuntimeError("NVIDIA driver did not report process memory")


def setup(method, batch, data, info, poses, twists, com):
    import torch
    import trimesh
    import warp as wp
    from compare_methods import (RecordedPad, SurfaceMap, TacmapSensor, VelocityView, build_warp_mesh,
                                 quat_apply, quat_apply_inverse, quat_mul, taxel_quaternions)
    from tactile import Layout, Readout, SurfaceTaxels

    device = str(poses.device)
    obj = info["object_id"]
    cfg = Readout(**info["readout"])
    points, normals = data["local_m"], data["local_normal"]
    parents, modules = data["body_id"], data["module_id"]
    radius = info["sphere_radius_m"]
    sphere = None
    if method in ("tacmap", "newton_mesh"):
        sphere = trimesh.creation.icosphere(subdivisions=6, radius=radius)

    if method in ("newton", "newton_mesh"):
        # All environments replay the same stationary sphere in the same coordinates.
        # Body indices address independent hand states in the flattened batch.
        num_bodies = poses.shape[1]
        indices = parents + np.arange(batch, dtype=np.int32)[:, None] * num_bodies
        layout = Layout(list(data["module_names"]), list(data["link_names"]), np.tile(points, (batch, 1)),
                        np.tile(normals, (batch, 1)), np.tile(modules, batch), indices.ravel())
        sensor = SurfaceTaxels(layout, device, sphere_radius=radius if sphere is None else None, mesh=sphere, settings=cfg)
        state = SimpleNamespace(body_q=wp.from_torch(poses.view(-1, 7), dtype=wp.transform),
                                body_qd=wp.from_torch(twists.view(-1, 6), dtype=wp.spatial_vector))
        body_com = wp.from_torch(com.view(-1, 3), dtype=wp.vec3)
        def update():
            sensor.read(state, body_com, state.body_q, state.body_qd, obj)
        def snapshot(indices):
            n = len(points)
            return (wp.to_torch(sensor.depth).reshape(batch,n)[indices].cpu().numpy(),
                    wp.to_torch(sensor.force).reshape(batch,n,3)[indices].cpu().numpy())
        return update, snapshot

    def tensor(array):
        return torch.as_tensor(array, device=device, dtype=torch.float32)

    obj_pose = poses[:, obj]
    centers, obj_q = obj_pose[:, :3], obj_pose[:, 3:]
    module_ids = [np.flatnonzero(modules == i) for i in range(len(data["module_names"]))]
    bodies = [int(np.unique(parents[ids]).item()) for ids in module_ids]
    if method == "tacmap":
        mesh = build_warp_mesh(sphere.vertices, sphere.faces, device=device)
        sensors = [TacmapSensor(SurfaceMap(points[ids][None], normals[ids][None]), [mesh], num_envs=batch,
                                device=device, max_depth_m=.015, output_uint8=False) for ids in module_ids]
        # Check the fixed inputs once with the upstream validation enabled.
        for body, sensor in zip(bodies, sensors):
            sensor.update(poses[:, body], obj_pose[:, None])
            sensor.validate_poses = False
        outputs = [None] * len(sensors)
        def update():
            targets = obj_pose.contiguous()[:, None]
            for i, (body, sensor) in enumerate(zip(bodies, sensors)):
                outputs[i] = sensor.update(poses[:, body], targets)
        def snapshot(indices):
            depth = np.zeros((len(indices),len(points)), np.float32)
            for ids, out in zip(module_ids, outputs):
                depth[:, ids] = out.depth_m[indices,0].cpu().numpy()
            return depth, None
        return update, snapshot

    pads, rotations = [], []
    for body, ids in zip(bodies, module_ids):
        pad = RecordedPad()
        pad.num_tactile_points = len(ids)
        pad.cfg = SimpleNamespace(normal_contact_stiffness=cfg.stiffness, tangential_stiffness=cfg.shear_damping,
                                  friction_coefficient=cfg.friction, visualize_sdf_closest_pts=False)
        pad._tactile_pos_expanded = tensor(points[ids])[None].expand(batch, -1, -1)
        pad._elastomer_com_b = com[:, body]
        pad._contact_object_com_b = com[:, obj]
        shape = (batch, len(ids))
        pad._data = SimpleNamespace(penetration_depth=torch.zeros(shape, device=device),
                                    tactile_normal_force=torch.zeros(shape, device=device),
                                    tactile_shear_force=torch.zeros((*shape,2), device=device))
        pads.append(pad)
        rotations.append(tensor(taxel_quaternions(normals[ids]))[None].expand(batch,-1,-1).contiguous())

    def update():
        object_velocity = VelocityView(twists[:, obj])
        for body, pad, local_q in zip(bodies, pads, rotations):
            pose = poses[:, body]
            q = pose[:, None, 3:]
            world = pose[:, None, :3] + quat_apply(q, pad._tactile_pos_expanded)
            local = quat_apply_inverse(obj_q[:, None], world - centers[:, None])
            dist = torch.linalg.norm(local, dim=-1)
            pad._data.tactile_points_quat_w = quat_mul(q.expand_as(local_q).contiguous(), local_q)
            pad._elastomer_body_view = VelocityView(twists[:, body])
            pad._contact_object_body_view = object_velocity
            pad.compute(local, dist-radius, local/dist[...,None], centers, obj_q, pose[:, 3:], slice(None))
    def snapshot(indices):
        depth = np.zeros((len(indices),len(points)), np.float32)
        force = np.zeros((len(indices),len(points),3), np.float32)
        for ids, pad in zip(module_ids, pads):
            d = pad._data
            depth[:, ids] = d.penetration_depth[indices].cpu().numpy()
            force[:, ids, :2] = d.tactile_shear_force[indices].cpu().numpy()
            force[:, ids, 2] = d.tactile_normal_force[indices].cpu().numpy()
        return depth, force
    return update, snapshot


def measure(method, batch):
    import importlib.metadata as md
    import torch
    import warp as wp
    import compare_methods  # Set the same source paths and Warp cache as the paired analysis.

    wp.init()
    device = "cuda:0"
    torch.cuda.set_device(device)
    with np.load(BASE / "fingers/grasp.npz") as archive:
        data = {k: archive[k] for k in ("local_m","local_normal","body_id","module_id","module_names","link_names",
                                        "body_pose_xyzw","body_twist_com")}
    info = json.loads((BASE / "fingers/grasp.json").read_text())
    obj = info["object_id"]
    np.testing.assert_allclose(np.ptp(data["body_pose_xyzw"][:,obj],axis=0),0)
    np.testing.assert_allclose(data["body_twist_com"][:,obj],0)

    # A stride coprime to 105 visits the entire grasp, in the same order for every method.
    frames = (FRAME + 37 * np.arange(batch)) % len(data["body_pose_xyzw"])
    indices = np.unique(np.linspace(0,batch-1,min(batch,12),dtype=int))
    torch.ones((2,3),device=device).repeat(2,1)
    torch.cuda.empty_cache()
    poses = torch.tensor(data["body_pose_xyzw"][frames],device=device)
    twists = torch.tensor(data["body_twist_com"][frames],device=device)
    com = torch.tensor(np.tile(np.asarray(info["body_com_m"],np.float32),(batch,1,1)),device=device)
    with torch.inference_mode(), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        wp.zeros(1,device=device)
        torch.cuda.synchronize()
        baseline = resident_mib()
        update, snapshot = setup(method,batch,data,info,poses,twists,com)
        for _ in range(4):
            update()
        torch.cuda.synchronize()

        def timed(reps):
            start = time.perf_counter_ns()
            for _ in range(reps):
                update()
            torch.cuda.synchronize()
            return (time.perf_counter_ns()-start)/1e6/reps
        ms = timed(2)
        reps = max(1,min(300,round(35/ms)))
        trials = [timed(reps) for _ in range(9)]
        sync_trials = [timed(1) for _ in range(15)]
        mem = resident_mib()
        depth, force = snapshot(indices.tolist())
    with np.load(BASE / "fingers/paired.npz") as paired:
        ref = "newton" if method == "newton_mesh" else method
        ref_depth = paired[ref+"_depth_m"][frames[indices]]
        depth_diff = float(np.max(np.abs(depth - ref_depth))*1000)
        force_diff = None
        if force is not None:
            ref_force = paired[ref+"_force_N"][frames[indices]]
            force_diff = float(np.max(np.abs(force - ref_force)))
        if method != "newton_mesh":
            np.testing.assert_allclose(depth,ref_depth,atol=1e-7,rtol=1e-5)
            if force is not None:
                np.testing.assert_allclose(force,ref_force,atol=3e-6,rtol=1e-4)
        else:
            # This control represents a triangulated approximation to the analytic sphere.
            assert depth_diff < .04 and np.isfinite(force).all()
    p10, median, p90 = np.percentile(trials,[10,50,90])
    sync_lo,sync_med,sync_hi = np.percentile(sync_trials,[10,50,90])
    return dict(method=method,batch=batch,taxels=len(data["local_m"]),start_frame=FRAME,stride=37,
                checked_envs=len(indices),median_ms=median,p10_ms=p10,p90_ms=p90,
                hands_per_s=1000*batch/median,baseline_mib=baseline,resident_mib=mem,increment_mib=mem-baseline,
                repeats_per_block=reps,trials_ms=trials,sync_trials_ms=sync_trials,sync_latency_ms=sync_med,
                sync_p10_ms=sync_lo,sync_p90_ms=sync_hi,depth_check_max_mm=depth_diff,force_check_max_N=force_diff,
                source_sha256=hashlib.sha256((BASE/"fingers/grasp.npz").read_bytes()).hexdigest(),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,warp=wp.__version__,
                newton=md.version("newton"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches",nargs="+",type=int,default=[1,16,64,256,1024,4096])
    parser.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    parser.add_argument("--out",type=Path,default=BASE/"benchmark")
    parser.add_argument("--worker",choices=METHODS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.batches) <= 0:
        parser.error("Batch size must be positive")
    if args.worker:
        result = measure(args.worker,args.batches[0])
        args.out.write_text(json.dumps(result,allow_nan=False))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        cell = Path(tmp)/"cell.json"
        for i,batch in enumerate(args.batches):
            order = list(args.methods)
            order = order[i%len(order):] + order[:i%len(order)]
            for method in order:
                subprocess.run([sys.executable,__file__,"--worker",method,"--batches",str(batch),"--out",str(cell)],
                               check=True)
                row = json.loads(cell.read_text())
                rows.append(row)
                print(f"{method} B={batch}: {row['median_ms']:.4f} ms, {row['increment_mib']} MiB",flush=True)
    (args.out/"measurements.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    columns = [key for key in rows[0] if key not in ("trials_ms","sync_trials_ms")]
    with (args.out/"performance.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
