"""Generate winch references from routed cable lengths and balanced distal pretension."""
import json
from pathlib import Path

import numpy as np

from transmission import span


# Finger blend, wrist blend, distal flexor preload N, playback rate, approach limit mm/frame.
LENGTH_PROFILES=np.array([[0,0,.5,1,8],[.4,0,.5,1,6],[.75,0,.5,1,8],[1,0,.5,1,10],
                          [.75,.75,.5,1,8],[1,1,.5,1,8],[1,1,.15,.7,5],
                          [1,1,1.,1,8],[1,1,2.,1,8],[1,.5,1.,1.8,10],
                          [.7,.7,1.,1.8,8],[.9,.9,.25,2.5,10]])


def routing_equilibrium(task, angles, preload):
    """Motor travel in metres. The coupled pair balances the mean of its two flexion moments."""
    d=task.env.drive
    p=d.params
    result=np.empty((len(angles),38))
    for pair,(a,b) in enumerate(task.pairs):
        radius=d.radii[pair]
        qa=angles[:,a]
        bend=abs(qa)
        extension=qa*radius
        flexion=-extension
        lever=np.full(len(qa),radius)
        if b>=0:
            qb=angles[:,b]
            u,v,w=d.geometry[pair]
            first=np.array([tuple(span(float(q),float(u),float(v),float(radius))) for q in qa])
            second=np.array([tuple(span(float(q),float(v),float(w),float(radius))) for q in qb])
            flexion=first[:,0]+second[:,0]
            lever=.5*(first[:,1]+second[:,1])
            extension=radius*(qa+qb)
            bend+=abs(qb)
        efficiency=np.exp(-p.mu*(p.wrap+p.wrap_gain*bend))
        flex=np.full(len(angles),preload)
        ext=flex*np.maximum(lever,0.)/radius
        result[:,2*pair]=(flex/efficiency-p.preload)/p.stiffness+p.slack-flexion
        result[:,2*pair+1]=(ext/efficiency-p.preload)/p.stiffness+p.slack-extension
    return result.clip(-p.max_travel,p.max_travel)


class GeometricStroke:
    def __init__(self,task,folder,profiles):
        self.profiles=np.broadcast_to(profiles,(task.env.n,5)).copy()
        events=json.loads((folder/'audit.json').read_text())['events']
        self.start=next(v['frame'] for v in events if v['event']=='initial_FF_MF')
        self.end=next(v['frame']-1 for v in events if v['event']=='out_MF_RF')
        with np.load(Path(folder)/'rollout.npz') as z:
            poses=z['q_rad'][:self.end+1]
        self.refs={f:routing_equilibrium(task,poses,f) for f in np.unique(self.profiles[:,2])}
        self.wrist=np.array([s.startswith('WR') for s in task.env.drive.labels])
        self.previous_count=np.full(task.env.n,-1)
        self.clock=np.zeros(task.env.n,int)
        rows=json.loads((folder/'frames.json').read_text())
        axes=np.array([r['axis_palm'] for r in rows[:self.end+1]])
        self.angles=np.rad2deg(np.arccos((axes@axes[self.start-1]).clip(-1.,1.)))

    def apply(self,t,p,base,alive):
        out=base.copy()
        if not t.frame:return out
        for w in np.flatnonzero(alive & (p.stage==1)):
            finger,wrist,preload,rate,slew=self.profiles[w]
            if finger==0 and wrist==0:continue
            if self.previous_count[w]!=p.count[w]:
                self.clock[w]=self.start
            self.previous_count[w]=p.count[w]
            age=t.frame-p.last[w]
            angle=np.rad2deg(np.arccos(np.clip(p.face[w]@t.env.s[w,0,3:6],-1.,1.)))
            clock=self.start+int(age*rate)
            if angle>35.:
                candidates=np.flatnonzero(self.angles[self.start:]>=min(angle,150.))
                if len(candidates):clock=max(clock,self.start+int(candidates[0]))
            self.clock[w]=min(self.end,max(self.clock[w],clock))
            ref=self.refs[preload][self.clock[w]]
            fade=min(1.,(age+1)/3.)
            bounded=t.prev[w]+(ref-t.prev[w]).clip(-slew*.001,slew*.001)
            out[w]+=fade*np.where(self.wrist,wrist,finger)*(bounded-out[w])
        return out.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)
