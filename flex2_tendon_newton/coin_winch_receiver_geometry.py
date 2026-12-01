"""Use the measured coin pose to guide the receiving digit through its physical winches."""
import json

import numpy as np
import newton
from scipy.spatial.transform import Rotation


class ReceiverGeometry:
    def __init__(self,task,recording):
        env=task.env
        self.links={}
        with np.load(recording/'rollout.npz') as tape:
            labels=tape['body_labels'].tolist()
            def link(name):
                return next(i for i,s in enumerate(labels) if s.rsplit('/',1)[-1]==name or s.endswith('_'+name))
            poses=tape['body_q']
            palm,coin=link('WR2_Link'),link('training_coin')
            events=json.loads((recording/'audit.json').read_text())['events']
            for phase,digit,event in [(1,'RF','out_MF_RF'),(2,'LF','out_RF_LF')]:
                # Use physically recorded held catches in the training demonstration.
                # Index the desired fingertip-to-coin vector by the rotation of the disk.
                frames=np.unique(np.concatenate([np.arange(e['pivot_crossing_frame']-1,e['frame'])
                    for e in events if e['event']==event]))
                wrist=Rotation.from_quat(poses[frames,palm,3:]).inv()
                axis=wrist.apply(Rotation.from_quat(poses[frames,coin,3:]).apply([0.,0.,1.]))
                pts=poses[frames,link(digit+'1_tip'),:3]
                offset=wrist.apply(pts-poses[frames,coin,:3])
                # Orient normals consistently across loops landing on either face.
                slots = []
                for e in events:
                    if e['event']!=event:continue
                    f=e['frame']-1
                    k=np.searchsorted(frames,f)
                    sign=1 if axis[k,1]*(1 if phase==1 else -1)>=0 else -1
                    take=(frames>=e['pivot_crossing_frame']-1)&(frames<=f)
                    slots.append((axis[take]*sign,offset[take]))
                axes=np.concatenate([a for a,_ in slots])
                offsets=np.concatenate([b for _,b in slots])
                approach_axes, approach_offsets = [], []
                for previous, landing in zip(events, events[1:]):
                    if landing['event'] != event:
                        continue
                    first = previous['frame'] - 1
                    crossing = landing['pivot_crossing_frame'] - 1
                    if crossing <= first:
                        continue
                    before = poses[first:crossing]
                    palm_inverse = Rotation.from_quat(before[:,palm,3:]).inv()
                    approach_normal = palm_inverse.apply(Rotation.from_quat(before[:,coin,3:]).apply([0.,0.,1.]))
                    final_normal = axis[np.searchsorted(frames,landing['frame']-1)]
                    sign = 1 if final_normal[1]*(1 if phase==1 else -1)>=0 else -1
                    approach_axes.append(sign*approach_normal)
                    approach_offsets.append(palm_inverse.apply(before[:,link(digit+'1_tip'),:3]-before[:,coin,:3]))
                if not approach_axes:
                    raise ValueError(f'No pre-crossing trajectory for {event}')
                names=[digit+j for j in ('4','3','2','1')]
                joints=np.array([env.joints[s] for s in names])
                dofs=env.model.joint_qd_start.numpy()[joints]
                # For a hinge the joint-frame axis is invariant to rotation about itself.
                xc=env.model.joint_X_c.numpy()[joints]
                local_axis=Rotation.from_quat(xc[:,3:]).apply(env.model.joint_axis.numpy()[dofs])
                self.links[phase]=dict(axes=axes,offsets=offsets,approach_axes=np.concatenate(approach_axes),
                    approach_offsets=np.concatenate(approach_offsets),local_axis=local_axis,origin=xc[:,:3],
                    child=env.model.joint_child.numpy()[joints],hand=[task.names.index(s) for s in names],
                    tip=env.ids[digit+'1_tip'])

    @staticmethod
    def jacobian(q,d):
        child=q[d['child']]
        basis=Rotation.from_quat(child[:,3:])
        axis=basis.apply(d['local_axis'])
        origin=child[:,:3]+basis.apply(d['origin'])
        jac=np.cross(axis,q[d['tip'],:3]-origin).T
        return np.column_stack((jac[:,0],jac[:,1],jac[:,2]+jac[:,3]))

    def validate(self,t):
        e=t.env
        scratch=e.model.state()
        q=e.state.joint_q.numpy().reshape(e.n,-1)
        h=.002
        errors={}
        for phase,d in self.links.items():
            analytic=self.jacobian(e.q[0],d)
            for j,axes in enumerate(([0],[1],[2,3])):
                points=[]
                for sign in (-1,1):
                    shifted=q.copy()
                    shifted[:,e.qi[np.asarray(d['hand'])[axes]]] += sign*h
                    scratch.joint_q.assign(shifted.ravel())
                    newton.eval_fk(e.model,scratch.joint_q,e.state.joint_qd,scratch)
                    points.append(scratch.body_q.numpy()[d['tip'],:3])
                measured=(points[1]-points[0])/(2*h)
                errors[f'{phase}_{j}']=float(np.linalg.norm(measured-analytic[:,j])*1000)
        if max(errors.values())>.15:
            raise ValueError(f'Finger Jacobian disagrees with forward kinematics (mm/rad): {errors}')
        return errors

    def correction(self,t,p,world,phase):
        e=t.env; q=e.q[world]; d=self.links[int(phase)]
        palm=Rotation.from_quat(q[e.palm,3:])
        normal=palm.inv().apply(Rotation.from_quat(q[e.coin,3:]).apply([0.,0.,1.]))*p.parity[world]
        # Interpolate three nearby physically observed entry poses to avoid discrete jumps.
        axes, offsets = ((d['axes'], d['offsets']) if p.cross[world]
                         else (d['approach_axes'], d['approach_offsets']))
        error=np.linalg.norm(axes-normal,axis=1)
        closest=np.argsort(error,kind='stable')[:3]
        weight=1./(.03+error[closest])**2
        relative=np.average(offsets[closest],axis=0,weights=weight)
        tip=q[d['tip'],:3]
        target=q[e.coin,:3]+palm.apply(relative)
        # The two distal axes share a flexion pair. Solve in three controllable directions.
        pair=self.jacobian(q,d)
        delta=pair.T@np.linalg.solve(pair@pair.T+np.eye(3)*(.009**2),target-tip)
        return d['hand'],delta[[0,1,2,2]].clip(-.30,.30),float(np.linalg.norm(target-tip)*1000)
