"""Contact-oriented winch references for the free disk's two opposing jaws."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from coin_pinch_bridge import measurements
from coin_winch_geometric_stroke import routing_equilibrium
from coin_winch_gpu_path_ppo import LoadedSurfaces


# Fraction of the original wrist reference replaced by a balanced wrist, and differential
# abduction reel travel in mm toward the opposing face. Negative values open the jaws.
LAUNCH_PROFILES=[(w,g) for w in (0.,.5,1.) for g in (0.,-3.,3.,8.)]


class OpeningGrip:
    def __init__(self,task,profiles):
        index=np.broadcast_to(np.asarray(profiles,dtype=int),(task.env.n,))
        if np.any((index<0)|(index>=len(LAUNCH_PROFILES))):raise ValueError('Unknown launch profile')
        self.settings=np.array(LAUNCH_PROFILES)[index]
        self.geometry=LoadedSurfaces(task,('FF','MF'))
        self.wrist=np.array([s.startswith('WR') for s in task.env.drive.labels])
        self.jaw_pairs={d:task.env.drive.pairs.index((d+'4',None)) for d in ('FF','MF')}

    def reset(self,t):
        self.neutral=routing_equilibrium(t,t.live_q,.3)
        self.bite=np.zeros((t.env.n,19))
        for w,pose in enumerate(t.env.q):
            coin=pose[t.env.coin]
            normal=Rotation.from_quat(coin[3:]).apply([0.,0.,1.])
            for digit,(children,xc,local_axis,tip,_) in self.geometry.digits.items():
                bodies=pose[children]
                rot=Rotation.from_quat(bodies[:,3:])
                origins=bodies[:,:3]+rot.apply(xc)
                point,J=self.geometry.point_jacobian(bodies,pose[tip,:3],origins,rot.apply(local_axis),coin[:3])
                inward=np.sign((coin[:3]-point)@normal)*normal
                self.bite[w,self.jaw_pairs[digit]]=np.sign(inward@J[:,0])*self.settings[w,1]*.001

    def apply(self,t,p,age,commands):
        out=commands.copy()
        # Release the starting bias at the first witnessed pinch; fade over two decisions.
        fade=np.where(p.stage==0,1.,np.where((p.count==1)&(p.stage==1),np.maximum(0.,1.-age*.5),0.))
        out[:,self.wrist]+=(fade*self.settings[:,0])[:,None]*(self.neutral[:,self.wrist]-out[:,self.wrist])
        off=self.bite*fade[:,None]
        out[:,::2]+=off
        out[:,1::2]-=off
        return out.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)


class SeatedGrip:
    """Feed forward the measured MF/RF hold only near the receiver, with a continuous pose gate."""
    def __init__(self,t,folder,activation_deg=45.):
        self.set_activation_angle(activation_deg)
        events=json.loads((folder/'audit.json').read_text())['events']
        at=next(row['frame']-1 for row in events if row['event']=='out_MF_RF')
        row=json.loads((folder/'frames.json').read_text())[at]
        self.center=np.array(row['center_palm_mm'])
        self.axis=np.array(row['axis_palm'])
        with np.load(folder/'rollout.npz') as z:
            self.target=z['motor_m'][at].copy()
            neutral=routing_equilibrium(t,z['q_rad'][at:at+1],.3)[0]
        wrist=np.array([s.startswith('WR') for s in t.env.drive.labels])
        self.target[wrist]+=.5*(neutral[wrist]-self.target[wrist])

    def set_activation_angle(self,degrees):
        degrees=np.asarray(degrees,dtype=float)
        if np.any(~np.isfinite(degrees)|(degrees<=0)|(degrees>=180)):
            raise ValueError('Receiving angle must be between zero and 180 degrees')
        self.min_alignment=np.cos(np.deg2rad(degrees))

    def apply(self,t,p,commands):
        center,axis=measurements(t.env)
        distance=np.linalg.norm(center*1000.-self.center,axis=1)
        aligned=(axis@self.axis-self.min_alignment)/(1.-self.min_alignment)
        weight=np.clip((25.-distance)/12.,0.,1.)*np.clip(aligned,0.,1.)*(p.stage==1)*p.cross
        return commands+weight[:,None]*(self.target-commands)
