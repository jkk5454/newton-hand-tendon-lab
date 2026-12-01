"""Start auxiliary XPBD catches from measured positions, speeds, and Bowden state."""
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_receiver_hold import ReceiverPractice


class MovingReceiver(ReceiverPractice):
    def __init__(self,task,folder,velocity_file,frames,*,matched_pairs=False):
        super().__init__(task,folder)
        self.frames=np.asarray(frames,dtype=int)
        self.paired=matched_pairs
        self.capture=velocity_file
        self.source_sha256=hashlib.sha256((folder/'rollout.npz').read_bytes()).hexdigest()
        with np.load(velocity_file,allow_pickle=False) as z:
            if str(z['source_sha256'])!=self.source_sha256:
                raise ValueError('Motion recording belongs to a different hand trajectory')
            self.free=z['coin_dof_velocity']
            self.hand=z['hand_qd']
            self.world=z['coin_world_twist']
            self.memory=z['history']
        if (self.frames.ndim!=1 or not len(self.frames) or self.frames.min()<self.launch or
            self.frames.max()>min(len(self.free),self.postures.ends[-1]+1)):
            raise ValueError('Choose measured frames between the initial clamp and first catch')
        rows=json.loads((folder/'frames.json').read_text())
        sign=1 if self.axis[1]<0 else -1
        crossed=[-sign*r['axis_palm'][2]>=.65 and r['loads'][1]>.012 for r in rows]
        self.crossed=np.logical_or.accumulate(crossed[self.launch:])
        # Preserve actual routing, friction and hysteresis from the reference's last substep.
        self.postures.history=self.memory

    def opening(self,e,laps):
        pose=self.postures.opening(e,laps)
        at=self.chosen-1
        v=np.zeros((e.n,e.model.joint_dof_count//e.n),dtype=np.float32)
        v[:,e.vi]=self.hand[at]*self.motion[:,None]
        v[:,e.coin_dof:e.coin_dof+6]=self.free[at]*self.motion[:,None]
        return (*pose,v)

    def sample_frames(self,count,seed):
        rng=np.random.default_rng(seed)
        if getattr(self,'balanced',False):
            if count%len(self.frames):raise ValueError('Use a multiple of the source frame count for balanced batches')
            return rng.permutation(np.tile(self.frames,count//len(self.frames)))
        return rng.choice(self.frames,size=count)

    def reset(self,task,seed):
        e=task.env
        if hasattr(self,'angle_groups'):
            group=e.n//self.angle_groups
            if group%len(self.frames):raise ValueError('Use equal source-frame replicates per angle')
            self.chosen=np.tile(self.frames,e.n//len(self.frames))
            self.motion=np.ones(e.n,bool)
            jitter=np.random.default_rng(seed).uniform(-1.,1.,(group,3))*[.1,.1,.025]
            offsets=np.tile(jitter,(self.angle_groups,1))
        elif self.paired:
            if e.n%(2*len(self.frames)):raise ValueError('Use equal paired starts for every source frame')
            half=e.n//2
            self.chosen=np.tile(np.tile(self.frames,half//len(self.frames)),2)
            self.motion=np.repeat([False,True],half)
            rng=np.random.default_rng(seed)
            offsets=np.tile(rng.uniform(-1.,1.,(half,3))*[.1,.1,.025],(2,1))
        else:
            self.chosen=self.sample_frames(e.n,seed)
            self.motion=np.ones(e.n,bool)
            offsets=None
        self.postures.ends=self.chosen-1
        task.opening_postures=self
        task.opening_laps=np.arange(1,e.n+1)
        try:
            task.reset(seed,.1 if offsets is None else 0.,center_mm=offsets)
        finally:
            del task.opening_postures,task.opening_laps
        at=self.chosen-1
        actual=e.state.body_qd.numpy().reshape(e.n,e.nb,6)[:,e.coin]
        wanted=self.world[at]*self.motion[:,None]
        self.twist_error=np.max(abs(actual-wanted),axis=0)
        if np.any(self.twist_error>1e-4):
            raise ValueError(f'Native free-coin twist disagrees with reference at reset: {self.twist_error}')
        hand_error=np.max(abs(task.velocity-self.hand[at]*self.motion[:,None]))
        if hand_error>1e-5:raise ValueError('Native generalized finger speed disagrees with the reference')
        mapping=dict(self.postures.bodies)
        ref=self.postures.expected_hand[at]
        palm=Rotation.from_quat(ref[:,mapping[e.palm],3:])
        delta=palm.apply(task.reset_offsets)*.001
        expected_disk=self.postures.disk[at,:3]+delta
        if np.linalg.norm(e.q[:,e.coin,:3]-expected_disk,axis=1).max()>1e-6:
            raise ValueError('Moving curriculum changed the recorded coin position beyond its specified jitter')
        return self.chosen.copy()

    def stage(self,task,progress,source_frames):
        age=super().stage(task,progress,source_frames)
        index=source_frames-self.launch-1
        progress.cross[:]=(index>=0)&self.crossed[np.maximum(0,index)]
        return age
