"""Replay recorded Flex2 contact skins in native Genesis 1.4.1 without advancing dynamics."""
import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import genesis as gs
import numpy as np
import torch
import trimesh
import warp as wp
import yaml
from scipy.spatial.transform import Rotation

from sphere_probes import module_probe_radius
from tactile import Layout, Readout, SurfaceTaxels

BASE = Path(__file__).resolve().parent / "outputs/comparison"
HAND = BASE.parents[2] / "flex2_tendon_newton"
sys.path.insert(0, str(HAND))
from tacta_geometry import skin


def vec_rotate(quats, vectors, inverse=False):
    rotation = Rotation.from_quat(quats.reshape(-1,4))
    return rotation.apply(vectors.reshape(-1,3), inverse=inverse).reshape(vectors.shape)


def unpack(scene):
    with np.load(BASE/scene/"grasp.npz") as data:
        record = dict(data)
    info = json.loads((BASE/scene/"grasp.json").read_text())
    return record, info


def bench(update):
    for _ in range(6):
        update()
    torch.cuda.synchronize()
    def duration(reps):
        start = perf_counter()
        for _ in range(reps):
            update()
        torch.cuda.synchronize()
        return 1000*(perf_counter()-start)/reps
    reps = max(1,min(300,round(30/duration(3))))
    blocked = [duration(reps) for _ in range(9)]
    single = [duration(1) for _ in range(25)]
    return dict(reps=reps,block_ms=blocked,single_ms=single,
                amortized_ms=float(np.median(blocked)),sync_ms=float(np.median(single)))


def make_scene(data, batch, directory, force_params, *, contact_settings=None, sphere_radius=.04, max_contacts=None):
    scene = gs.Scene(sim_options=gs.options.SimOptions(gravity=(0.,0.,0.)),
                     rigid_options=gs.options.RigidOptions(max_collision_pairs=64, max_contacts=max_contacts),
                     show_viewer=False)
    sensors, radii = [], []
    for i, name in enumerate(data["module_names"]):
        mask = data["module_id"]==i
        points, normals = data["local_m"][mask], data["local_normal"][mask]
        vertices, faces = skin(points.astype(float),normals.astype(float))
        path = directory / (str(name)+".obj")
        trimesh.Trimesh(vertices,faces,process=False).export(path)
        pad = scene.add_entity(gs.morphs.Mesh(file=str(path),align=False,convexify=False,decimate=False,
                                              fixed=False,visualization=False,contype=1,conaffinity=2))
        # Tactile Genesis uses half the median nearest-neighbour spacing on each link.
        radius = module_probe_radius(points)
        radii.append(radius)
        kwargs = dict(entity_idx=pad.idx,link_idx_local=0,probe_local_pos=points.tolist(),
                      probe_radius=radius,contact_depth_query="sdf")
        depth = scene.add_sensor(gs.sensors.ContactDepthProbe(**kwargs))
        if contact_settings is None:
            other = scene.add_sensor(gs.sensors.KinematicTaxel(**kwargs, **force_params))
        else:
            other = scene.add_sensor(gs.sensors.ContactProbe(**kwargs, contact_threshold=contact_settings.engage_m,
                                                             release_threshold=contact_settings.release_m))
        sensors.append((mask,depth,other))
    scene.add_entity(gs.morphs.Sphere(radius=sphere_radius,fixed=False,visualization=False,contype=2,conaffinity=1))
    scene.build(n_envs=batch)
    return scene,sensors,radii


def load_poses(scene,data,info,frames, *, verbose=True):
    from genesis.utils.misc import qd_to_torch
    solver = scene.sim.rigid_solver
    body_ids = [np.unique(data["body_id"][data["module_id"]==m]).item() for m in range(len(data["module_names"]))]
    body_ids.append(info["object_id"])
    poses = data["body_pose_xyzw"][frames][:,body_ids]
    twists = data["body_twist_com"][frames][:,body_ids]
    com = np.broadcast_to(np.array(info["body_com_m"])[body_ids],twists[...,:3].shape)
    origin_vel = twists[...,:3]-np.cross(twists[...,3:],vec_rotate(poses[...,3:],com))
    speeds = np.concatenate((origin_vel,vec_rotate(poses[...,3:],twists[...,3:],inverse=True)),axis=-1)
    qpos = poses[...,[0,1,2,6,3,4,5]]
    solver.set_qpos(qpos.reshape(len(frames),-1))
    solver.set_dofs_velocity(speeds.reshape(len(frames),-1))
    actual_pos = solver.get_links_pos().cpu().numpy()
    actual_vel = solver.get_links_vel().cpu().numpy()
    np.testing.assert_allclose(actual_pos,poses[...,:3],atol=2e-6)
    np.testing.assert_allclose(actual_vel,origin_vel,atol=2e-5)
    actual_quat = qd_to_torch(solver.dyn_state.links.quat,transpose=True).cpu().numpy()
    actual_ang = qd_to_torch(solver.dyn_state.links.cd_ang,transpose=True).cpu().numpy()
    np.testing.assert_allclose(np.abs(np.sum(actual_quat*qpos[...,3:],axis=-1)),1.,atol=2e-6)
    np.testing.assert_allclose(actual_ang,twists[...,3:],atol=2e-5)
    solver._kernel_detect_collision()
    scene.sim._sensor_manager.step()
    torch.cuda.synchronize()
    if verbose:
        print("Native collision counts per environment (min/max)",qd_to_torch(solver.collider.collider_state.n_contacts).aminmax(),flush=True)


def actual_newton(data,info,frames):
    from types import SimpleNamespace
    batch,n = len(frames),len(data["body_id"])
    q = data["body_pose_xyzw"][frames]
    qd = data["body_twist_com"][frames]
    obj = info["object_id"]
    np.testing.assert_allclose(np.ptp(q[:,obj],axis=0),0)
    np.testing.assert_allclose(qd[:,obj],0)
    device = "cuda:0"
    indices = data["body_id"] + np.arange(batch,dtype=np.int32)[:,None]*q.shape[1]
    layout = Layout(list(data["module_names"]),list(data["link_names"]),np.tile(data["local_m"],(batch,1)),
                    np.tile(data["local_normal"],(batch,1)),np.tile(data["module_id"],batch),indices.ravel())
    sensor = SurfaceTaxels(layout,device,sphere_radius=info["sphere_radius_m"],settings=Readout(**info["readout"]))
    state = SimpleNamespace(body_q=wp.array(q.reshape(-1,7),dtype=wp.transform,device=device),
                            body_qd=wp.array(qd.reshape(-1,6),dtype=wp.spatial_vector,device=device))
    body_com = wp.array(np.tile(info["body_com_m"],(batch,1)),dtype=wp.vec3,device=device)
    def update():
        sensor.read(state,body_com,state.body_q,state.body_qd,obj)
    update()
    np.testing.assert_allclose(sensor.depth.numpy().reshape(batch,n),data["depth_m"][frames],atol=1e-8)
    return update


def read_fields(sensors,data,frames):
    depth = np.zeros((len(frames),len(data["body_id"])),np.float32)
    force = np.zeros((*depth.shape,3),np.float32)
    for mask,probe,kinematic in sensors:
        depth[:,mask] = probe.read().cpu().numpy().reshape(len(frames),-1)
        link_force = kinematic.read().force.cpu().numpy().reshape(len(frames),-1,3)
        n = data["local_normal"][mask]
        seed = np.zeros_like(n)
        seed[:,0] = 1
        seed[np.abs(n[:,0])>.9] = [0,1,0]
        tang = seed-n*np.sum(n*seed,axis=1,keepdims=True)
        tang /= np.linalg.norm(tang,axis=1,keepdims=True)
        basis = np.stack((tang,np.cross(n,tang),n),axis=-1)
        force[:,mask] = np.einsum("bni,nij->bnj",link_force,basis)
    return depth,force


def measure(batch,out,reference):
    data,info = unpack("fingers")
    engine_file = Path(gs.__file__).resolve()
    sensor_file = engine_file.parent/"engine/sensors/kinematic_tactile.py"
    force_params = dict(normal_stiffness=500., normal_damping=1., normal_exponent=1.2,
                        shear_scalar=2., twist_scalar=2.)
    provenance = dict(genesis_source=str(engine_file), sensor_sha256=hashlib.sha256(sensor_file.read_bytes()).hexdigest(),
                      torch=str(torch.__version__), warp=wp.__version__, newton_version=metadata.version("newton"))
    if reference is not None:
        reference = reference.resolve()
        expected = reference/"Genesis/genesis/__init__.py"
        if expected != engine_file:
            raise RuntimeError(f"Loaded {engine_file}; expected {expected}")
        preset_file = reference/"tactile_genesis/conf/sensor/tactile_params.yaml"
        preset = yaml.safe_load(preset_file.read_text())
        force_params = {key:preset["force"]["params"][key] for key in force_params}
        provenance.update(preset=str(preset_file), preset_sha256=hashlib.sha256(preset_file.read_bytes()).hexdigest())
    provenance["force_params"] = force_params
    provenance["inputs_sha256"] = {s:hashlib.sha256((BASE/s/"grasp.npz").read_bytes()).hexdigest()
                                   for s in ("fingers","palm")}
    gs.init(backend=gs.cuda,logging_level="warning")
    wp.config.kernel_cache_dir = str(BASE.parents[1]/".cache/warp")
    with tempfile.TemporaryDirectory() as tmp:
        scene,sensors,radii = make_scene(data,batch,Path(tmp),force_params)
        frames = (24+37*np.arange(batch))%len(data["t_s"])
        load_poses(scene,data,info,frames)
        depth,_ = read_fields(sensors,data,frames)
        if not np.any(depth>0):
            print("Collision pairs",scene.sim.rigid_solver.detect_collision())
            print("Geometry poses",scene.sim.rigid_solver.get_geoms_pos()[0])
            print("Link poses",scene.sim.rigid_solver.get_links_pos()[0])
            raise RuntimeError("No contacts in timing configuration")
        times = dict(batch=batch,gpu=torch.cuda.get_device_name(),genesis_version=gs.__version__,**provenance,
                     module_radius_mm=(1000*np.array(radii)).tolist(),
                     genesis=bench(scene.sim._sensor_manager.step), newton=bench(actual_newton(data,info,frames)))
        (out/f"timing-{batch}.json").write_text(json.dumps(times,indent=2)+"\n")
        if batch>=len(data["t_s"]):
            for tag in ("fingers","palm"):
                data,info = unpack(tag)
                t = len(data["t_s"])
                frames = np.arange(batch)%t
                load_poses(scene,data,info,frames)
                depth,force = read_fields(sensors,data,frames)
                assert np.isfinite(depth).all() and np.isfinite(force).all()
                assert depth.max()>0 and np.abs(force).max()>0
                np.savez_compressed(out/f"{tag}.npz",genesis_depth_m=depth[:t],genesis_force_local_N=force[:t],
                                    t_s=data["t_s"],module_radius_m=radii)
    print(json.dumps(times),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=int,default=256)
    parser.add_argument("--out",type=Path,default=BASE/"genesis")
    parser.add_argument("--reference",type=Path,help="Paper snapshot root. Verify the imported engine and read its force preset.")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    measure(args.batch,args.out,args.reference)
