"""Replay wrist angle/velocity feedback through antagonistic winches with bounded travel."""
import json

import numpy as np

# Position gain, velocity-error gain (s), differential travel limit (mm).
PROFILES=((0.,0.,0.),(.4,0.,8.),(.8,0.,12.),(1.5,0.,18.),(.4,.018,10.),
          (.8,.035,15.),(1.5,.045,20.),(2.5,.070,25.),(0.,.040,12.),(.7,.09,22.))


class WristTracking:
    def __init__(self,t,folder,profiles):
        profile=np.broadcast_to(np.asarray(profiles,int),(t.env.n,))
        if np.any((profile<0)|(profile>=len(PROFILES))):raise ValueError('Unknown wrist feedback profile')
        self.gains=np.asarray(PROFILES)[profile]
        wrists=('WR1','WR2')
        self.hinges=np.array([t.names.index(k) for k in wrists])
        self.pairs=np.array([t.env.drive.pairs.index((k,None)) for k in wrists])
        self.radius=t.radius[self.pairs]
        with np.load(folder/'rollout.npz') as z:
            if list(z['hand_joints'])!=t.names:raise ValueError('Wrist reference uses a different joint order')
            self.pos=np.concatenate((t.env.nominal_coords[0,t.env.qi][None],z['q_rad']))[:,self.hinges]
            self.vel=np.concatenate((np.zeros((1,len(t.names))),z['qd_rad_s']))[:,self.hinges]
        events=json.loads((folder/'audit.json').read_text())['events']
        self.starts=np.array([0,events[0]['frame'],events[1]['frame']])
        self.travel=np.zeros((t.env.n,2))

    def reference(self,frame):
        f=np.broadcast_to(np.asarray(frame,dtype=float),(len(self.gains),)).clip(0,len(self.pos)-1)
        left=f.astype(int)
        right=np.minimum(left+1,len(self.pos)-1)
        mix=(f-left)[:,None]
        return self.pos[left]*(1.-mix)+self.pos[right]*mix,self.vel[left]*(1.-mix)+self.vel[right]*mix

    def apply(self,t,commands,frame,active=1.):
        position,velocity=self.reference(frame)
        error=position-t.live_q[:,self.hinges]
        speed_error=velocity-t.velocity[:,self.hinges]
        demand=self.radius*(self.gains[:,0:1]*error+self.gains[:,1:2]*speed_error)
        bound=self.gains[:,2:3]*.001
        self.travel=np.clip(demand,-bound,bound)*np.broadcast_to(active,(t.env.n,))[:,None]
        out=commands.copy()
        out[:,2*self.pairs]+=self.travel
        out[:,2*self.pairs+1]-=self.travel
        return out.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)

    def phase(self,t,commands,stage,age):
        frame=self.starts[np.minimum(stage,2)]+age
        return self.apply(t,commands,frame,stage<3)
