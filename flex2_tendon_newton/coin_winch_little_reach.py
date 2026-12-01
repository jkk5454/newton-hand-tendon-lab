"""Sense the little phalanges and reward active approach during a shallow dorsal transfer."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_gap_sensor import DorsalGapSensor


@dataclass
class ReachSample:
    gaps_mm: np.ndarray
    closing_m_s: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    phalanges: np.ndarray
    palm: np.ndarray

    @property
    def observation(self):
        return np.column_stack((self.gaps_mm/20., self.closing_m_s/.25))


class LittleReachSensor:
    width = 6

    def __init__(self, model, worlds, ids):
        self.probe = DorsalGapSensor(model, worlds, digits=('LF',))
        self.links = [ids[n] for n in ('LF3_Link','LF2_Link','LF1_Link')]
        self.palm = ids['WR2_Link']
        self.key = None

    def measure(self, poses, state):
        raw = self.probe.links(state.body_q,state.body_qd)[:,0]
        witness = self.probe.witness.numpy()
        return ReachSample(1000.*raw[:,:,0],raw[:,:,1],witness[:,:,0],witness[:,:,1],
                           poses[:,self.links].copy(),poses[:,self.palm].copy())

    def read(self, task):
        key = (task.initialization_calls,task.frame)
        if key != self.key:
            self.sample = self.measure(task.env.q,task.env.state)
            w = np.arange(task.env.n)
            link = self.sample.gaps_mm.argmin(axis=1)
            pose = self.sample.phalanges[w,link]
            point = Rotation.from_quat(pose[:,3:]).inv().apply(self.sample.points[w,link]-pose[:,:3])
            normal = Rotation.from_quat(self.sample.palm[:,3:]).inv().apply(self.sample.normals[w,link])
            audit = task.env.audit
            audit.little_link.assign(np.array(self.links,dtype=np.int32)[link])
            audit.little_point.assign(point.astype(np.float32))
            audit.little_normal.assign(normal.astype(np.float32))
            self.key = key
        return self.sample


def active_approach(before, after):
    """Signed travel of the *same finger surface point* in the palm, along its old coinward normal."""
    w = np.arange(len(before.palm))
    link = before.gaps_mm.argmin(axis=1)
    a,b = before.phalanges[w,link],after.phalanges[w,link]
    p,q = before.palm,after.palm
    old = before.points[w,link]
    pr,qr = Rotation.from_quat(p[:,3:]).inv(),Rotation.from_quat(q[:,3:]).inv()
    local = Rotation.from_quat(a[:,3:]).inv().apply(old-a[:,:3])
    new = Rotation.from_quat(b[:,3:]).apply(local)+b[:,:3]
    travel = qr.apply(new-q[:,:3])-pr.apply(old-p[:,:3])
    mm = 1000.*np.sum(travel*pr.apply(before.normals[w,link]),axis=1)
    return mm,before.gaps_mm[w,link],after.gaps_mm[w,link]


class ReachReward:
    def __init__(self, n):
        self.last_count = np.full(n,-1)
        self.motion = np.zeros(n)
        self.high = np.zeros(n)
        self.low = np.zeros(n)
        self.gain = np.zeros((n,2))
        self.retreat_cost = np.zeros((n,2))
        self.eligible = np.zeros((n,2),int)
        self.max_step_endpoint_error_mm = 0.
        self.supported_travel_mm = np.zeros(n)

    def step(self, count, stage, valid, came_from_dorsal, depth_mm, loaded, touched, before, after,
             supported_motion=None):
        entering = count != self.last_count
        self.motion[entering] = self.high[entering] = self.low[entering] = 0.
        self.last_count = count.copy()
        # Shallow supported entries have little time to spare. Deep catches can use a later pickup.
        common = valid & came_from_dorsal & (depth_mm<=0.) & (depth_mm>=-12.)
        pair = (loaded & 6)==6
        pivot = ((loaded & 4)!=0) & ((touched & 2)==0)
        prepare = (stage==1) & pair.any(axis=1) & ~((touched & 8)!=0).any(axis=1)
        receive = (stage==2) & pivot.any(axis=1)
        active = common & (prepare | receive)
        delta = np.zeros(len(stage))
        cost = np.zeros(len(stage))
        self.supported_travel_mm.fill(0.)
        if active.any():
            mm,old,new = active_approach(before,after)
            if supported_motion is not None:
                error = np.abs(supported_motion.sum(axis=1)-mm)[active].max()
                self.max_step_endpoint_error_mm = max(self.max_step_endpoint_error_mm,float(error))
                substeps = np.where(prepare[:,None],pair,pivot)
                mm = np.sum(supported_motion*substeps,axis=1)
            self.supported_travel_mm[active] = mm[active]
            # Leave a 4 mm preparation gap until middle/ring receipt is accepted.
            target = np.where(prepare,4.,0.)
            gap_change = np.maximum(old-target,0.)-np.maximum(new-target,0.)
            toward = np.minimum(np.maximum(mm,0.),np.maximum(gap_change,0.))
            away = np.where(new>target,np.minimum(mm,0.),0.)
            self.motion[active] += (toward+away)[active]
            reached = np.clip(self.motion/8.,-1.,1.)
            delta[active] = 2.*np.maximum(reached-self.high,0.)[active]
            cost[active] = 1.5*np.maximum(self.low-reached,0.)[active]
            self.high[active] = np.maximum(self.high,reached)[active]
            self.low[active] = np.minimum(self.low,reached)[active]
        for i,phase in enumerate((prepare,receive)):
            self.eligible[:,i] += common & phase
            self.gain[:,i] += np.where(phase,delta,0.)
            self.retreat_cost[:,i] += np.where(phase,cost,0.)
        return delta-cost
