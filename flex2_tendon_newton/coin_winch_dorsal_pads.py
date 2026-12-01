"""Align the middle and ring phalanges around a moving coin using only their six winch pairs."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_gpu_path_ppo import LoadedSurfaces


# Middle and ring gains, lookahead in reference frames, maximum spool residual in mm, joint-speed damping time.
PAD_PROFILES=np.array([[0,0,0,6,0],[1,0,0,6,0],[0,1,0,6,0],[1,1,0,6,0],
                       [2,1,0,10,0],[1,2,0,10,0],[2,2,0,10,.015],[3,3,0,14,.03],
                       [1,1,2,6,0],[2,2,2,10,.02],[1,2,4,10,.025],[3,1.5,4,12,.04]])


def two_point_jacobian(points,origins,axes):
    mats=[]
    for i,point in enumerate(points):
        columns=np.cross(axes,point-origins).T
        if i==0:  # Origin of link 2 is moved by 4 and 3, and is on the axis of joint 2.
            columns[:,2:]=0
        mats.append(np.column_stack((columns[:,:2],columns[:,2]+columns[:,3])))
    return np.vstack(mats)


class PadCapture:
    def __init__(self,t,folder,profiles):
        self.profiles=np.broadcast_to(profiles,(t.env.n,5)).copy()
        self.digits=('MF','RF')
        self.geometry=LoadedSurfaces(t,self.digits)
        pairs={a:k for k,(a,_) in enumerate(t.env.drive.pairs)}
        self.pairs={d:[pairs[d+s] for s in ('4','3','2')] for d in self.digits}
        events=json.loads((folder/'audit.json').read_text())['events']
        initial=next(e['frame']-1 for e in events if e['event']=='initial_FF_MF')
        end=next(e['frame']-1 for e in events if e['event']=='out_MF_RF')
        rows=json.loads((folder/'frames.json').read_text())
        axes=np.array([r['axis_palm'] for r in rows])
        onset=initial+np.flatnonzero(axes[initial:end+1]@axes[initial]<np.cos(np.deg2rad(30)))[0]
        self.first,self.last=max(initial,onset-4),end
        self.normals=axes*np.sign(-axes[initial,1])
        self.travel=np.array([rows[initial]['center_palm_mm'][1]-r['center_palm_mm'][1] for r in rows])
        with np.load(folder/'rollout.npz') as z:
            ids={s.rsplit('/',1)[-1]:i for i,s in enumerate(z['body_labels'])}
            pose=z['body_q']
            inv=Rotation.from_quat(pose[:,ids['WR2_Link'],3:]).inv()
            center=pose[:,ids['training_coin'],:3]
            self.reference={d:np.stack([inv.apply(pose[:,ids[d+suffix],:3]-center) for suffix in ('2_Link','1_tip')],axis=1)
                            for d in self.digits}
        self.previous_count=np.full(t.env.n,-1)
        self.clock=np.zeros(t.env.n,int)
        self.offset=np.zeros((t.env.n,19))

    def apply(self,t,p,base,alive):
        out=base.copy()
        if not t.frame:return out
        e=t.env
        for w in np.flatnonzero(alive & (p.stage==1)):
            middle,ring,lead,limit,brake=self.profiles[w]
            if middle==0 and ring==0:continue
            if self.previous_count[w]!=p.count[w]:
                self.clock[w]=self.first
                self.offset[w]=0.
            self.previous_count[w]=p.count[w]
            candidates=np.arange(self.clock[w],min(self.clock[w]+6,self.last)+1)
            normal=e.s[w,0,3:6]*p.parity[w]
            travel=p.origin[w,1]-e.s[w,0,1]
            loss=1.-(self.normals[candidates]@normal)+.35*np.minimum(2.,abs(self.travel[candidates]-travel)/18.)
            current=candidates[np.argmin(loss)]
            self.clock[w]=current
            sample=min(self.last,current+int(lead))
            poses=e.q[w]
            palm=Rotation.from_quat(poses[e.palm,3:])
            center=poses[e.coin,:3]
            demand=np.zeros(19)
            for d,gain in zip(self.digits,(middle,ring),strict=True):
                child,xc,local_axis,tip,joints=self.geometry.digits[d]
                bodies=poses[child]
                rot=Rotation.from_quat(bodies[:,3:])
                nodes=poses[[e.ids[d+'2_Link'],tip],:3]
                J=two_point_jacobian(nodes,bodies[:,:3]+rot.apply(xc),rot.apply(local_axis))
                shifts=center+palm.apply(self.reference[d][sample])-nodes
                delta=np.linalg.solve(J.T@J+np.eye(3)*.007**2,J.T@shifts.clip(-.02,.02).ravel())
                velocity=t.velocity[w,joints]
                delta-=brake*np.r_[velocity[:2],velocity[2:].mean()]
                index=self.pairs[d]
                demand[index]=t.radius[index]*gain*delta.clip(-.6,.6)*[1.,1.,2.]
            target=demand.clip(-limit*.001,limit*.001)
            self.offset[w]+=(target-self.offset[w]).clip(-.003,.003)
            out[w]+=np.stack((self.offset[w],-self.offset[w]),axis=1).ravel()
        return out.clip(-e.drive.params.max_travel,e.drive.params.max_travel)
