"""Paired Newton, TacMap CPD and Isaac Lab TacSL readouts on recorded Flex2 rigid states."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh
import warp as wp

from export_replay import PROJECT

BASE = PROJECT / "outputs/comparison"
SHARPA = PROJECT.parents[1] / "sharpa-sim/sharpa_import_pipeline/scripts/tacmap"
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / ".cache"))
wp.config.kernel_cache_dir = str(PROJECT / ".cache/warp")
# Isaac Sim already bundles cv2, an import-time dependency of the upstream TacSL module.
sys.path.append(str(PROJECT.parents[1] / "IsaacSim/_build/target-deps/pip_compute_prebundle"))
sys.path.insert(0, str(SHARPA))
from sensor import SurfaceMap, TacmapSensor, build_warp_mesh
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor import VisuoTactileSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul


class VelocityView:
    """Supply the same recorded world-frame COM twists expected from the PhysX view."""
    def __init__(self, twists):
        self.twists = wp.from_torch(twists.contiguous())

    def get_velocities(self):
        return self.twists


class RecordedPad:
    _get_tactile_points_velocities = VisuoTactileSensor._get_tactile_points_velocities
    compute = VisuoTactileSensor._compute_tactile_forces_from_sdf


def taxel_quaternions(normals):
    seed = np.zeros_like(normals)
    seed[:, 0] = 1
    seed[np.abs(normals[:, 0]) > .9] = [0, 1, 0]
    u = seed - (seed * normals).sum(1, keepdims=True) * normals
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return Rotation.from_matrix(np.stack((u, np.cross(normals, u), normals), axis=-1)).as_quat()


def threshold(depth, cfg):
    state = np.zeros(depth.shape[1], bool)
    out = np.empty(depth.shape, bool)
    for i, row in enumerate(depth):
        state[row >= cfg["engage_m"]] = True
        state[row <= cfg["release_m"]] = False
        out[i] = state
    return out


def evaluate(data, info, device):
    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    t, n = data["depth_m"].shape
    cfg = info["readout"]
    obj = info["object_id"]
    poses, twists = tensor(data["body_pose_xyzw"]), tensor(data["body_twist_com"])
    obj_pose = poses[:, obj].contiguous()
    centers, object_q = obj_pose[:, :3], obj_pose[:, 3:]
    np.testing.assert_allclose(centers.cpu().numpy(), data["object_center_m"], atol=1e-7)
    r = info["sphere_radius_m"]
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=r)
    mesh = build_warp_mesh(sphere.vertices, sphere.faces, device=device)
    depth_map, depth_sl, analytic_map, facing_cos = (np.zeros((t, n), np.float32) for _ in range(4))
    force_sl = np.zeros((t, n, 3), np.float32)
    max_position_error = 0.
    for module in range(len(data["module_names"])):
        ids = np.flatnonzero(data["module_id"] == module)
        body, = np.unique(data["body_id"][ids])
        p, normals = data["local_m"][ids], data["local_normal"][ids]
        pose = poses[:, body].contiguous()
        q = pose[:, None, 3:]
        world = pose[:, None, :3] + quat_apply(q, tensor(p)[None])
        max_position_error = max(max_position_error, float(np.linalg.norm(
            world.cpu().numpy() - data["world_m"][:, ids], axis=-1).max()))
        offset = world - centers[:, None]
        local_offset = quat_apply_inverse(object_q[:, None], offset)
        dist = torch.linalg.norm(local_offset, dim=-1)
        sdf = dist-r
        np.testing.assert_allclose(sdf.cpu().numpy(), data["gap_m"][:, ids], atol=1e-7)
        # Keep the raw CPD output; the 1 x N representation preserves each taxel, with no image filtering.
        cpd = TacmapSensor(SurfaceMap(p[None], normals[None]), [mesh], num_envs=t, device=device,
                           output_uint8=False, max_depth_m=.015)
        measured = cpd.update(pose, obj_pose[:, None])
        depth_map[:, ids] = measured.depth_m[:, 0].cpu().numpy()
        # Closed-form exit distance for the same ray through the exact (untriangulated) sphere.
        ray = -quat_apply(q, tensor(normals)[None])
        b = torch.sum(offset * ray, dim=-1)
        facing_cos[:, ids] = (b / dist).cpu().numpy()
        root = -b + torch.sqrt(torch.clamp(b*b - (dist-r)*(dist+r), min=0))
        analytic_map[:, ids] = torch.where((sdf < 0) & (root < .015), root, 0.).cpu().numpy()

        pad = RecordedPad()
        pad.num_tactile_points = len(ids)
        pad.cfg = SimpleNamespace(normal_contact_stiffness=cfg["stiffness"], tangential_stiffness=cfg["shear_damping"],
                                  friction_coefficient=cfg["friction"], visualize_sdf_closest_pts=False)
        pad._tactile_pos_expanded = tensor(p)[None].expand(t, -1, -1)
        pad._elastomer_com_b = tensor(info["body_com_m"][body]).expand(t, -1)
        pad._contact_object_com_b = tensor(info["body_com_m"][obj]).expand(t, -1)
        pad._elastomer_body_view = VelocityView(twists[:, body])
        pad._contact_object_body_view = VelocityView(twists[:, obj])
        local_q = tensor(taxel_quaternions(normals))[None].expand(t, -1, -1)
        frames = quat_mul(q.expand_as(local_q).contiguous(), local_q.contiguous())
        pad._data = SimpleNamespace(penetration_depth=torch.zeros_like(sdf), tactile_normal_force=torch.zeros_like(sdf),
                                    tactile_shear_force=torch.zeros_like(world[..., :2]), tactile_points_quat_w=frames)
        pad.compute(local_offset, sdf, local_offset/dist[..., None], centers, object_q, pose[:, 3:], slice(None))
        depth_sl[:, ids] = pad._data.penetration_depth.cpu().numpy()
        force = torch.cat((pad._data.tactile_shear_force, pad._data.tactile_normal_force[..., None]), -1)
        force_sl[:, ids] = force.cpu().numpy()
        object_normals = offset / dist[..., None]
        force_world = quat_apply(frames, force)
        normal_load = torch.sum(force_world * object_normals, dim=-1)
        expected = cfg["stiffness"] * torch.clamp(-sdf, min=0.)
        torch.testing.assert_close(normal_load, expected, rtol=1e-5, atol=2e-7)
        shear = torch.linalg.norm(force_world - normal_load[..., None] * object_normals, dim=-1)
        assert (shear <= cfg["friction"] * expected + 2e-7).all()
    if max_position_error > 1e-7:
        raise ValueError(f"Taxel registration mismatch: {max_position_error} m")
    np.testing.assert_array_equal(threshold(data["depth_m"],cfg),data["contact"])
    return dict(newton_depth_m=data["depth_m"], tacmap_depth_m=depth_map, tacsl_depth_m=depth_sl,
                newton_force_N=data["force_local_N"], tacsl_force_N=force_sl,
                newton_contact=data["contact"], tacmap_contact=threshold(depth_map,cfg),
                tacsl_contact=threshold(depth_sl,cfg), analytic_ray_m=analytic_map, facing_cos=facing_cos), max_position_error


def summarize(fields):
    methods = ("newton","tacmap","tacsl")
    base = fields["newton_depth_m"]
    rows = []
    for key in methods:
        depth = fields[key+"_depth_m"]
        mask = fields[key+"_contact"]
        union = mask | fields["newton_contact"]
        support = (depth > 0) | (base > 0)
        row = dict(method=key, peak_mm=float(1000*depth.max()), distinct_taxels=int(mask.any(0).sum()),
                   peak_simultaneous=int(mask.sum(1).max()), active_taxel_frames=int(mask.sum()),
                   union_taxel_frames=int(union.sum()), contact_iou=float((mask & fields["newton_contact"]).sum()/union.sum()) if union.any() else None,
                   depth_mae_union_mm=float(np.abs(depth-base)[support].mean()*1000) if support.any() else None)
        if key != "tacmap":
            force=fields[key+"_force_N"]
            row.update(peak_compression_N=float((-force[...,2]).max()), peak_shear_N=float(np.linalg.norm(force[...,:2],axis=-1).max()))
        rows.append(row)
    support=(base>0)|(fields["tacsl_depth_m"]>0)
    delta=fields["tacsl_force_N"]-fields["newton_force_N"]
    facing=fields["facing_cos"]>0
    masked_sl=np.where(facing, fields["tacsl_depth_m"], 0)
    peak_index=np.unravel_index(np.argmax(fields["tacmap_depth_m"]),base.shape)
    return rows, dict(force_vector_rmse_N=float(np.sqrt(np.mean(np.sum(delta[support]**2,axis=-1)))),
                      force_union_taxel_frames=int(support.sum()),
                      front_only_tacsl_vs_newton_max_abs_mm=float(np.max(np.abs(masked_sl-base))*1000),
                      tacsl_backfacing_penetrating_samples=int((~facing & (fields["tacsl_depth_m"]>0)).sum()),
                      tacmap_peak_frame=int(peak_index[0]), tacmap_peak_taxel=int(peak_index[1]),
                      tacmap_peak_facing_cos=float(fields["facing_cos"][peak_index]),
                      tacmap_peak_sdf_depth_mm=float(fields["tacsl_depth_m"][peak_index]*1000),
                      cpd_vs_exact_ray_max_abs_mm=float(np.max(np.abs(fields["tacmap_depth_m"]-fields["analytic_ray_m"]))*1000))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda:0"],default="cuda:0")
    args=parser.parse_args()
    all_rows, module_rows, stats = [], [], {}
    reference=None
    for scene, original in (("fingers","grasp.npz"),("palm","palm/grasp.npz")):
        path=BASE/scene/"grasp.npz"
        info=json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as data, np.load(PROJECT/"outputs"/original) as old:
            layout={k:data[k].copy() for k in ("module_names","module_id","body_id","local_m","local_normal","link_names")}
            for k in layout:
                np.testing.assert_array_equal(layout[k],old[k])
                if reference is not None: np.testing.assert_array_equal(layout[k],reference[k])
            reference=layout
            np.testing.assert_array_equal(data["t_s"],old["t_s"])
            np.testing.assert_allclose(data["object_center_m"],old["object_center_m"],atol=1e-7)
            fields, reg=evaluate(data,info,args.device)
            assert all(np.isfinite(v).all() for v in fields.values())
            rows, extra=summarize(fields)
            for idx,name in enumerate(data["module_names"]):
                ids=data["module_id"]==idx
                for key in ("newton","tacmap","tacsl"):
                    d=fields[key+"_depth_m"][:,ids]
                    c=fields[key+"_contact"][:,ids]
                    module_rows.append(dict(scene=scene,module=str(name),method=key,taxels=int(ids.sum()),
                                            peak_mm=float(1000*d.max()),distinct_taxels=int(c.any(0).sum()),
                                            active_taxel_frames=int(c.sum())))
            peak_taxel=extra["tacmap_peak_taxel"]
            extra["tacmap_peak_module"]=str(data["module_names"][data["module_id"][peak_taxel]])
            stats[scene]=dict(rows=rows,**extra,geometry_registration_max_m=reg,frames=len(data["t_s"]),
                              source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              peak_angle_change_vs_original_rad=float(np.abs(old["q_rad"]-data["q_rad"]).max()),
                              peak_depth_change_vs_original_mm=float(np.abs(old["depth_m"]-data["depth_m"]).max()*1000),
                              config=info["readout"], radius_m=info["sphere_radius_m"],center_m=info["object_center_m"])
            np.savez_compressed(path.parent/"paired.npz",**fields,t_s=data["t_s"],rest_world_m=data["rest_world_m"],**layout)
            all_rows.extend(dict(scene=scene,**row) for row in rows)
    (BASE/"metrics.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    for name, table in (("metrics.csv",all_rows), ("modules.csv",module_rows)):
        with (BASE/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    from comparison_panel import plot_traces
    plot_traces(BASE)
    print((BASE/"metrics.csv").read_text())


if __name__=="__main__":
    main()
