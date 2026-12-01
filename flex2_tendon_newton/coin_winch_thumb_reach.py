"""Measure thumb reach with the coin and all other joints held at recorded Newton poses."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from coin_winch_ppo import write


def compare(xml,recording,snapshots,seed):
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    with np.load(recording/'rollout.npz') as z:
        bodies = [label.rsplit('/',1)[-1] for label in z['body_labels'].tolist()]
    thumb = [model.joint('TH'+n) for n in '4321']
    joint_ids = np.array([j.qposadr.item() for j in thumb])
    limits = np.array([j.range for j in thumb])
    geoms = [model.body('TH'+n+'_Link').geomadr.item() for n in '321']
    coin = model.geom('coin').id
    disk_start = model.joint('coin').qposadr.item()
    samples = qmc.scale(qmc.Sobol(4,scramble=True,seed=seed).random_base2(10),*limits.T)
    rows = []
    for path in snapshots:
        with np.load(path) as state:
            names = state['joint_names'].tolist()
            world = state['body_q'].reshape(-1,7)
            for i,name in enumerate(names):
                data.qpos[model.joint(name).qposadr] = state['joint_q'][i]
            disk = world[bodies.index('training_coin')]
            data.qpos[disk_start:disk_start+7] = np.r_[disk[:3],np.roll(disk[3:],1)]
            frame = int(state['frame'])
        def distances(angles):
            data.qpos[joint_ids] = angles
            mj.mj_kinematics(model,data)
            return 1000*np.array([mj.mj_geomDistance(model,data,g,coin,.5,None) for g in geoms])
        original = data.qpos[joint_ids].copy()
        initial = distances(original)
        palm_id = model.body('WR2_Link').id
        error = np.linalg.norm(data.xpos[palm_id]-world[bodies.index('WR2_Link'),:3])
        if error > 1.e-5:
            raise ValueError(f'MJCF and Newton palm origins differ by {error:g} metres')
        grid = np.vstack((original,samples))
        gaps = np.stack([distances(a) for a in grid])
        result = []
        for k,g in enumerate(geoms):
            # The per-phalange objectives are smoother than a minimum across phalanges.
            best = int(np.argmin(gaps[:,k]))
            angles = grid[best].copy()
            gap = gaps[best,k]
            for i in np.argsort(gaps[:,k])[:5]:
                fit = minimize(lambda x:distances(x)[k],grid[i],bounds=limits,method='Powell',
                               options=dict(xtol=.0002,ftol=.00005,maxiter=35))
                if fit.fun < gap:
                    angles,gap = fit.x.copy(),float(fit.fun)
            result.append(dict(link=model.body(model.geom_bodyid[g]).name,
                               best_gap_mm=float(gap),angles_deg=np.rad2deg(angles).tolist()))
        rows.append(dict(source=str(path),frame=frame,measured_angles_deg=np.rad2deg(original).tolist(),
                         measured_gap_mm=initial.tolist(),search=result,palm_fk_error_mm=1000*error))
    return dict(seed=seed,backend='static MJCF convex geometry only',samples_per_pose=len(samples),
                other_joints_and_free_coin='fixed at Newton snapshot',thumb_self_collision_checked=False,
                joints=['TH4','TH3','TH2','TH1'],results=rows)


def newton_geometry_model(xml,size):
    """Build the training hand's Newton collision geometry for scratch FK queries."""
    import tempfile
    import xml.etree.ElementTree as ET
    import newton

    with np.load(xml.with_name('executed.npz')) as archive:
        hull=int(archive['hull_vertices'])
    hand=newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(hand)
    tree=ET.parse(xml)
    tree.getroot().remove(tree.getroot().find('actuator'))
    with tempfile.TemporaryDirectory() as folder:
        copy=Path(folder)/'hand.xml'
        tree.write(copy,encoding='unicode')
        hand.add_mjcf(str(copy),enable_self_collisions=True,mesh_maxhullvert=hull)
    batch=newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(batch)
    batch.replicate(hand,copy_count=size,separate_worlds=True)
    return batch.finalize(device='cuda:0')


def recorded_poses(directory,frames,model,size,body_names,joint_names):
    """Reconstruct recorded FK coordinates without stepping or restoring a simulator."""
    import json
    info=json.loads((directory/'evaluation.json').read_text())
    if info['backend']!='mujoco-warp':
        raise ValueError('Use joint and body coordinates from the matched Newton Warp recorder')
    with np.load(directory/'rollout.npz') as tape:
        body_labels=[name.rsplit('/',1)[-1] for name in tape['body_labels'].tolist()]
        body_order=[body_labels.index(n) for n in body_names]
        coordinates=model.joint_q_start.numpy()
        hand=coordinates[[joint_names.index(n) for n in tape['hand_joints'].tolist()]]
        coin=int(coordinates[joint_names.index('coin')])
        base=model.joint_q.numpy().reshape(size,-1)[0]
        for frame in frames:
            if not 1<=frame<=len(tape['q_rad']):raise ValueError('Frame outside recorded rollout')
            posture=base.copy()
            world=tape['body_q'][frame-1,body_order]
            posture[hand]=tape['q_rad'][frame-1]
            posture[coin:coin+7]=world[body_names.index('training_coin')]
            yield str(directory/'rollout.npz'),frame,posture,world


def compare_newton(xml,snapshots,seed,*,trajectory=None,frames=()):
    """Query the training hand's actual thumb colliders over a bounded joint-space search."""
    import hashlib
    import newton
    from coin_winch_gap_sensor import DorsalGapSensor

    digest=hashlib.sha256(xml.read_bytes()).hexdigest()
    size=16
    model=newton_geometry_model(xml,size)
    state=model.state()
    gaps=DorsalGapSensor(model,size,digits=('TH',))
    joints=['TH'+n for n in '4321']
    links=[n+'_Link' for n in joints[1:]]
    labels=[s.rsplit('/',1)[-1] for s in model.joint_label[:model.joint_count//size]]
    indices=[labels.index(n) for n in joints]
    coords=model.joint_q_start.numpy()[indices]
    dofs=model.joint_qd_start.numpy()[indices]
    low,high=model.joint_limit_lower.numpy()[dofs],model.joint_limit_upper.numpy()[dofs]
    names=[s.rsplit('/',1)[-1] for s in model.body_label[:model.body_count//size]]
    checked=[names.index(n) for n in ['WR2_Link',*links,'training_coin']]
    samples=qmc.scale(qmc.Sobol(4,scramble=True,seed=seed).random_base2(12),low,high)
    rows=[]
    def captures():
        for path in snapshots:
            with np.load(path) as snap:
                if snap['model_hash'].item()!=digest:raise ValueError('The captured hand differs from the queried MJCF')
                yield str(path),int(snap['frame']),snap['joint_q'].reshape(-1),snap['body_q'].reshape(-1,7)
    poses=recorded_poses(trajectory,frames,model,size,names,labels) if trajectory is not None else captures()
    for path,frame,posture,world in poses:
        original=posture[coords]
        # Include the measured configuration and the joint limits in the search.
        corners=np.array(np.meshgrid(*zip(low,high))).reshape(4,-1).T
        grid=np.vstack((original,corners,samples))
        distances=[]
        for start in range(0,len(grid),size):
            angles=grid[start:start+size]
            q=np.tile(posture,(size,1))
            q[:len(angles),coords]=angles
            state.joint_q.assign(q.ravel())
            newton.eval_fk(model,state.joint_q,state.joint_qd,state)
            if start==0:
                positions=state.body_q.numpy().reshape(size,-1,7)[0,checked,:3]
                errors=1000*np.linalg.norm(positions-world[checked,:3],axis=1)
                if errors.max()>.05:raise ValueError(f'Recorded and queried Newton poses differ by {errors.max():.4f} mm')
            distances.extend(1000*gaps.links(state.body_q,state.body_qd)[:len(angles),0,:,0])
        distances=np.array(distances)
        relative_motion=np.linalg.norm((grid-original)/(high-low),axis=1)
        results=[]
        for k,link in enumerate(links):
            i=np.lexsort((relative_motion,distances[:,k]))[0]
            results.append(dict(link=link,best_gap_mm=float(distances[i,k]),angles_deg=np.rad2deg(grid[i]).tolist()))
        rows.append(dict(source=str(path),frame=frame,measured_angles_deg=np.rad2deg(original).tolist(),
                         measured_gap_mm=distances[0].tolist(),search=results,palm_fk_error_mm=float(errors[0]),
                         max_checked_body_fk_error_mm=float(errors.max())))
    return dict(seed=seed,backend='Newton CUDA forward kinematics and convex mesh to cylinder distance',
                samples_per_pose=len(grid),other_joints_and_free_coin='fixed at Newton snapshot',
                distance_convention='separated distance in mm, zero for touching or intersecting',
                thumb_self_collision_checked=False,joints=joints,results=rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('xml','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--recording',type=Path,help='Recorded body layout for the legacy MJCF geometry query')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--snapshots',nargs='+',type=Path)
    group.add_argument('--trajectory',type=Path,help='Measure exact frames of a recorded Newton hand and free coin')
    parser.add_argument('--frames',nargs='+',type=int)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--newton',action='store_true',help='Use Newton FK and the same Warp thumb distance query as live PPO')
    a=parser.parse_args()
    if not a.newton and a.recording is None:parser.error('The MJCF geometry query requires --recording')
    if bool(a.trajectory)!=bool(a.frames) or (a.trajectory and not a.newton):
        parser.error('Use trajectory and frames together with Newton FK')
    result=compare_newton(a.xml,a.snapshots,a.seed,trajectory=a.trajectory,frames=a.frames) if a.newton else compare(a.xml,a.recording,a.snapshots,a.seed)
    write(a.output,result)
