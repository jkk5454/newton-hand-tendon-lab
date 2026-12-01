"""Learn how quickly to play measured Newton winch strokes from the live coin and contact state."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_first_handoff_ppo import load_torch, save_checkpoint
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_gpu_ppo import Coordination, load_base, make_actor
from coin_winch_gpu_successor_ppo import ContactLimitedSuccessor, Successor, boundary, ranker
from coin_winch_handoff_options import episode
from coin_winch_matched_gpu import MatchedTask
from coin_winch_ppo import write
from coin_winch_reel_residual import FirstTape,HandoffLaunch,ReelCorrection
from coin_winch_palmar_receipt import PalmarReceipt
from coin_winch_pinch_seat import PinchSeatPolicy
from coin_winch_opening_bank import OpeningBank
from coin_winch_certified_flips import CertifiedFlips,HANDOFFS,measured_guide
from coin_winch_loaded_handoff import LoadedHandoff
from coin_winch_return_grip import RegripPolicy, reference_returns
from coin_winch_gap_sensor import ProximalCatch
from coin_winch_task import ROOT


# Fraction of measured spool commands, phase synchronization, joint-error compensation.
PROFILES = np.array([(0,0,0),(.45,0,0),(.85,0,0),(1,0,0),(.75,.65,0),
                     (1,.85,0),(.8,.65,1.5),(1,1.,2.5)],dtype=float)
ENTRY_FRAMES=(0,3,5,8,12,16,22,30)

# Playback blend, phase synchronization, joint correction, supported lift, opposing closure.
SUPPORT_PROFILES=np.array([(0,0,0,0,0),(.45,0,0,0,0),(0,0,0,.6,0),
                           (0,0,0,1.2,.6),(0,0,0,2.,1.1),(.45,0,0,.7,.5),
                           (.45,.5,0,1.2,.8),(.45,.5,0,2.,1.1)])


class LoadedSurfaces:
    """Move the portions of the two receiving phalanges next to the disk via their tendon pairs."""
    def __init__(self,t,digits=('MF','RF','LF')):
        e=t.env
        self.digits={}
        for digit in digits:
            names=[name for name in t.names if name.startswith(digit)]
            joints=np.array([e.joints[n] for n in names])
            children=e.model.joint_child.numpy()[joints]
            xc=e.model.joint_X_c.numpy()[joints]
            dofs=e.model.joint_qd_start.numpy()[joints]
            axis=Rotation.from_quat(xc[:,3:]).apply(e.model.joint_axis.numpy()[dofs])
            self.digits[digit]=(children,xc[:,:3],axis,e.ids[digit+'1_tip'],[t.names.index(n) for n in names])

    @staticmethod
    def point_jacobian(body,tip,origins,axes,center):
        nodes=np.vstack((body[-3:,:3],tip))
        segment=np.diff(nodes,axis=0)
        fraction=np.clip(np.sum((center-nodes[:-1])*segment,axis=1)/(np.sum(segment**2,axis=1)+1e-12),0,1)
        points=nodes[:-1]+fraction[:,None]*segment
        nearest=np.argmin(np.linalg.norm(points-center,axis=1))
        point=points[nearest]
        jac=np.cross(axes,point-origins).T
        # Segment 0 is on link 3, before joints 2 and 1.
        jac[:,nearest+len(body)-2:]=0
        return point,np.column_stack((jac[:,:-2],jac[:,-2:].sum(axis=1)))

    def strokes(self,t,p,w,target,velocity,up_gain,close_gain):
        e=t.env
        phase=int(p.stage[w])
        if not p.cross[w] or up_gain==0:return 0.
        digits=('MF','RF') if phase==1 else ('RF','LF')
        group=(1,2) if phase==1 else (2,3)
        pose=e.q[w]
        palm=Rotation.from_quat(pose[e.palm,3:])
        center=pose[e.coin,:3]
        measured=e.s[w,0,:6]
        normal=palm.apply(measured[3:])
        # Target translations are in the hand frame, after measuring gravity and wrist motion.
        shift=np.clip((target-measured[:3])*[.22,.18,.65]-velocity*[.12,.12,.42],-4.,4.)
        world_shift=palm.apply(shift)*.001
        error=np.zeros(len(t.names))
        for digit,g in zip(digits,group,strict=True):
            children,xc,axis,tip,hand=self.digits[digit]
            body=pose[children]
            rot=Rotation.from_quat(body[:,3:])
            point,J=self.point_jacobian(body,pose[tip,:3],body[:,:3]+rot.apply(xc),rot.apply(axis),center)
            side=1 if np.dot(point-center,normal)>=0 else -1
            load=e.load[w,g]
            clearance=np.clip((.16-load)*.004,-.001,.0012)
            close=-side*normal*clearance*close_gain*abs(measured[4])**2
            # A lightly loaded receiver approaches the disk while the pivot carries its weight.
            weight=np.clip(load/.06,.20,1.)
            shift_world=weight*up_gain*world_shift+close
            dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*.006**2,shift_world)
            error[hand]=np.clip(np.r_[dq,dq[-1]],-.36,.36)
        a,b=t.pairs.T
        travel=t.radius*(error[a]+np.where(b>=0,error[b],0))
        travel=np.clip(travel,-.004,.004)
        return np.column_stack((travel,-travel)).ravel()

def first_path(folder):
    events=json.loads((folder/'audit.json').read_text())['events']
    initial=next(e['frame'] for e in events if e['event']=='initial_FF_MF')
    caught=next(e['frame'] for e in events if e['event']=='out_MF_RF')
    rows=json.loads((folder/'frames.json').read_text())[initial-1:caught]
    with np.load(folder/'rollout.npz') as z:
        poses=np.array([r['center_palm_mm']+r['axis_palm'] for r in rows])
        return dict(pose=poses,joints=z['q_rad'][initial-1:caught],strokes=z['motor_m'][initial-1:caught])


def second_path(file,source,task):
    _,snap,prog=boundary(source)
    with np.load(file) as z:
        if int(prog['count'][0])!=2 or int(z['accepted_events'])!=3 or int(z['first_frame'])!=int(snap['frame'])+1:
            raise ValueError('Second-beat reference needs its actual preceding middle/ring grip')
        if snap['model_hash'].item()!=hashlib.sha256(task.env.source.read_bytes()).hexdigest():
            raise ValueError('Incompatible Newton model')
        return {k:np.vstack((initial,z[k])) for k,initial in (
            ('pose',snap['s'][0,:6]),('joints',snap['joint_q'][task.env.qi]),
            ('strokes',snap['previous']))}


def closest_entry(paths,pose,joints,strokes):
    scores=[]
    for path in paths:
        start=path['pose'][0]
        distance=np.linalg.norm(pose[:3]-start[:3])/3.
        angle=np.arccos(np.clip(abs(pose[3:]@start[3:]),0,1))/.12
        joint_error=np.mean(((joints-path['joints'][0])/.12)**2)
        spool_error=np.mean(((strokes-path['strokes'][0])/.003)**2)
        scores.append(distance**2+angle**2+joint_error+spool_error)
    return int(np.argmin(scores))


def phase_sample(path,age,measured,sign):
    """Estimate phase near the previous sample, including each disk face's parity."""
    end=len(path)-1
    near=np.unique(np.clip(np.arange(int(age)-3,int(age)+6),0,end))
    errors=path[near]-np.r_[measured[:3],sign*measured[3:]]
    loss=np.sum((errors[:,:3]/5.)**2,axis=1)+np.sum((errors[:,3:]/.23)**2,axis=1)
    return int(near[np.argmin(loss+.15*(near-age)**2)])


def interpolate(values,index):
    i=int(index)
    return values[i]+(index-i)*(values[min(i+1,len(values)-1)]-values[i])


def paired_ramp_cases(durations,worlds,seed,jitter):
    choices=np.asarray(durations,dtype=int)
    if len(np.unique(choices))!=len(choices) or not len(choices) or worlds%len(choices):
        raise ValueError('Use distinct ramp lengths and equal numbers of worlds for each length')
    n=worlds//len(choices)
    centers=np.random.default_rng(seed).uniform(-1.,1.,(n,3))*[jitter,jitter,.25*jitter]
    return np.concatenate([np.roll(choices,i) for i in range(n)]),np.repeat(centers,len(choices),axis=0)


def paired_pinch_offsets(radii,worlds,seed,origin):
    radii=np.asarray(radii,dtype=float)
    if (not len(radii) or not np.isfinite(radii).all() or (radii<0).any()
            or len(np.unique(radii))!=len(radii) or worlds%len(radii)):
        raise ValueError('Use distinct nonnegative offset widths and a complete set per sampled direction')
    directions=np.random.default_rng(seed).uniform(-1.,1.,(worlds//len(radii),3))*[1.,1.,.25]
    widths=np.concatenate([np.roll(radii,i) for i in range(len(directions))])
    return widths,origin+np.repeat(directions,len(radii),axis=0)*widths[:,None]


def relative_handoff(command,incoming,reference_delta,elapsed,duration):
    """Follow measured changes in stroke from this world's grip; return continuously to feedback."""
    if duration<=0 or elapsed>=duration:return command
    progress=elapsed/duration
    fade=progress*progress*(3-2*progress)
    return (1-fade)*(incoming+reference_delta)+fade*command


def flight_cost(reference,elapsed,pose,initial,sign):
    """Penalize too little or too much motion relative to a measured, physically completed beat."""
    target=reference[min(elapsed,len(reference)-1)]
    motion=pose[:3]-initial[:3]
    wanted=target[:3]-reference[0,:3]
    chord=np.linalg.norm(sign*pose[3:]-target[3:])
    errors=np.array([(motion[1]-wanted[1])/8.,(motion[2]-wanted[2])/8.,chord/.60])
    return float(np.minimum(abs(errors),4.).mean())


class RingReelLimit:
    """Ease the ring distal flexor/extensor exchange just before a loaded donor releases."""
    def __init__(self,limits_mm,require_wrist_release=False):
        self.limits=.001*np.asarray(limits_mm)
        self.require_wrist_release=require_wrist_release

    def reset(self,t):
        self.channels=[t.env.drive.labels.index('RF2_RF1_'+name) for name in ('flex','extend')]
        if self.require_wrist_release:
            self.wrist=[t.env.drive.labels.index('WR1_single_'+name) for name in ('flex','extend')]
        self.start=np.full(t.env.n,-1)
        self.count=np.full(t.env.n,-1)
        self.trigger_frames=[[] for _ in self.start]
        self.modified=np.zeros(t.env.n,int)

    def apply(self,t,p,commands,live):
        phase=live & (p.stage==1)
        new=phase & (p.count!=self.count)
        self.start[new]=-1
        self.count[new]=p.count[new]
        pair=commands[:,self.channels]
        previous=t.prev[:,self.channels]
        delta=pair-previous
        loaded=np.minimum(t.env.load[:,0],t.env.load[:,1])>.10
        trigger=phase & (self.start<0) & loaded & (t.frame-p.last>=8) & (delta[:,0]>.006) & (delta[:,1]<-.006)
        if self.require_wrist_release:
            wrist=commands[:,self.wrist]-t.prev[:,self.wrist]
            trigger&=(wrist[:,0]<-.008) & (wrist[:,1]>.008)
        self.start[trigger]=t.frame
        for w in np.flatnonzero(trigger):self.trigger_frames[w].append(int(t.frame))
        age=t.frame-self.start
        active=phase & (self.start>=0) & (age<12) & (self.limits>0)
        if not active.any():return commands
        limit=(self.limits*(1+np.maximum(age-4,0)**2))[active,None]
        bounded=np.clip(delta[active],-limit,limit)
        self.modified[active]+=np.any(abs(bounded-delta[active])>1.e-7,axis=1)
        result=commands.copy()
        result[np.ix_(active,self.channels)]=previous[active]+bounded
        return result


def network(torch,width,options=len(PROFILES),*,presentation_actions=False):
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers=torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.Tanh(),
                                            torch.nn.Linear(64,32),torch.nn.Tanh())
            self.actor=torch.nn.Linear(32,options)
            self.value=torch.nn.Linear(32,1)
            torch.nn.init.zeros_(self.actor.weight)
            torch.nn.init.zeros_(self.actor.bias)
        def forward(self,x):
            h=self.layers(x)
            logits=self.actor(h)
            if presentation_actions:
                # The receipt observation's penultimate value indicates a verified RF/LF grip.
                extras=logits[...,8:].masked_fill(x[...,-2:-1]<.5,float('-inf'))
                logits=torch.cat((logits[...,:8],extras),dim=-1)
            return torch.distributions.Categorical(logits=logits),self.value(h).squeeze(-1)
    return Actor()


class PathControl(Selector):
    def __init__(self,torch,actor,training,base,paths,fixed_profiles=False,surfaces=None,relative_second=False,
                 extra_second=None,ring_limit=None,track_flight=False,source_opening=False):
        super().__init__(torch,actor,training,gamma=.998,gae_lambda=.997)
        self.fallback,self.paths,self.fixed_profiles=base,paths,fixed_profiles
        self.surfaces=surfaces
        self.relative_second=relative_second
        self.second_paths=[paths[2]] if extra_second is None else [paths[2],extra_second]
        self.ring_limit=ring_limit
        self.track_flight=track_flight
        self.source_opening=source_opening
        self.first_policy=None
        self.reels=None
        self.launch=None
        self.first_tape=None
        self.loaded_handoff=None
        self.receipt=None
        self.proximal=None
        self.pinch_seat=None
        self.opening_bank=None
        self.regrip=None
        self.receipt_example=None
        self.dorsal_teacher=None
        self.tension_tracking=None
        self.return_specialist=None
        self.donor_timing=None
        self.wrist_support=None
        self.approach_outcome=None
        self.opening_wrist_gain=1.
        self.opening_motor_prefix=None

    def reset(self,t):
        self.fallback.reset(t)
        if self.approach_outcome:self.approach_outcome.reset(t)
        if self.donor_timing:self.donor_timing.reset(t)
        if self.wrist_support:self.wrist_support.reset(t)
        if self.reels:self.reels.reset(t)
        if self.launch:self.launch.reset(t)
        if self.first_tape:self.first_tape.reset(t)
        if self.loaded_handoff:self.loaded_handoff.reset(t)
        if self.receipt:self.receipt.reset(t)
        if self.proximal:self.proximal.reset(t)
        if self.pinch_seat:self.pinch_seat.reset(t)
        if self.opening_bank:self.opening_bank.reset(t)
        if self.regrip:self.regrip.reset(t)
        if self.dorsal_teacher:self.dorsal_teacher.reset(t)
        if self.tension_tracking:self.tension_tracking.reset(t)
        if self.return_specialist:self.return_specialist.reset(t)
        n=t.env.n
        self.records.clear()
        self.decisions=self.changed=0
        self.count=np.full(n,-1)
        self.age=np.zeros(n)
        self.sign=np.ones(n)
        self.profile=np.zeros(n,int)
        self.profiles=SUPPORT_PROFILES if self.surfaces else PROFILES
        self.gains=np.zeros((n,self.profiles.shape[1]))
        self.last_center=np.full((n,3),np.nan)
        self.next=np.zeros(n,int)
        self.max_hold=np.zeros((n,2),int)
        self.first_error=np.full(n,np.nan)
        self.grip_quality=np.zeros(n)
        if self.ring_limit:self.ring_limit.reset(t)
        self.entry_choice=np.zeros(n,int)
        self.entry_history=[[] for _ in range(n)]
        self.second_face=np.zeros((n,3))
        self.second_y=np.zeros(n)
        self.second_start=np.zeros(n,int)
        self.second_pose=np.zeros((n,6))
        self.second_quality=np.zeros(n)
        if self.relative_second:
            self.entry_strokes=np.zeros_like(t.prev)
            self.entry_start=np.zeros(n,int)
            self.entry_duration=np.zeros(n,int)

    def reference(self,stage,w):
        return self.second_paths[self.entry_choice[w]] if stage==2 else self.paths[stage]

    def active_paths(self,p,live):
        active=live & np.isin(p.stage,[1,2])
        if self.source_opening:
            active &= p.count>=2
        return active

    def adapt(self,t,p,selected,offset,live):
        if self.opening_bank:
            self.opening_bank.adapt(t,p)
            live=live & ~self.opening_bank.active(p,live)
        self.fallback.adapt(t,p,selected,offset,live)
        if self.reels:self.reels.adapt(t,p,live)
        if self.launch:self.launch.adapt(t,p,live)
        if self.first_tape:self.first_tape.adapt(t,p,live)
        if self.loaded_handoff:self.loaded_handoff.adapt(t,p,live)
        if self.receipt:self.receipt.adapt(t,p,live)
        active=self.active_paths(p,live)
        if not active.any():return
        entering=active & (p.count!=self.count)
        self.age[entering]=0
        self.next[entering]=t.frame
        self.gains[entering]=0
        for w in np.flatnonzero(entering):
            if p.stage[w]==2:
                self.second_start[w]=t.frame
                self.second_pose[w]=t.env.s[w,0,:6]
                self.second_face[w]=t.env.s[w,0,3:6]
                self.second_y[w]=t.env.s[w,0,1]
                self.second_quality[w]=0.
                if self.launch:self.entry_choice[w]=self.launch.choice[w]
                elif len(self.second_paths)>1:
                    self.entry_choice[w]=closest_entry(self.second_paths,t.env.s[w,0,:6],t.live_q[w],t.prev[w])
                self.entry_history[w].append((int(t.frame),int(self.entry_choice[w])))
            ref=self.reference(p.stage[w],w)['pose'][0,3:]
            self.sign[w]=1 if t.env.s[w,0,3:6]@ref>=0 else -1
        self.count[active]=p.count[active]
        choose=np.flatnonzero(active & (t.frame>=self.next))
        if not len(choose):return
        observations=sensors(t,p,True)
        features=[]
        for w in choose:
            path=self.reference(p.stage[w],w)['pose']
            target=interpolate(path,self.age[w])
            diff=target-np.r_[t.env.s[w,0,:3],self.sign[w]*t.env.s[w,0,3:6]]
            features.append(np.r_[observations[w],diff[:3]/6.,diff[3:],self.age[w]/(len(path)-1),
                                  p.stage[w]==1,p.cross[w],p.hold[w]/7.])
        x=self.torch.from_numpy(np.asarray(features,np.float32).clip(-10,10))
        with self.torch.no_grad():
            dist,val=self.net(x)
            a=dist.sample() if self.training else dist.mode
            logp=dist.log_prob(a)
            first=(p.stage[choose]==1)
            if self.first_policy is not None and first.any():
                a[first]=self.first_policy(x[first])[0].mode
        for j,w in enumerate(choose):
            option=w%len(PROFILES) if self.fixed_profiles else a[j].item()
            if self.relative_second and entering[w] and p.stage[w]==2:
                self.entry_start[w]=t.frame
                self.entry_strokes[w]=t.prev[w]
                self.entry_duration[w]=ENTRY_FRAMES[option]
            self.changed+=int(self.profile[w]!=option)
            self.profile[w]=option
            if self.training and not (self.first_policy is not None and first[j]):
                self.records.setdefault(w,[]).append([x[j],option,logp[j].item(),val[j].item(),0.,0,self.torch.empty(0)])
        self.next[choose]=t.frame+6
        self.decisions+=len(choose)

    def correct(self,t,p,action,live):
        return self.fallback.correct(t,p,action,live)

    def filter_spools(self,t,p,commands,live):
        if t.env.has_spool_ramp:
            # The opening and subsequent handoffs can use different motor rise times.
            t.env.ramp_duration.assign(np.where(p.count>0,t.env.spool_ramp,t.env.opening_spool_ramp).astype(np.int32))
        result=(self.fallback.filter_spools(t,p,commands,live) if hasattr(self.fallback,'filter_spools') else commands).copy()
        for w in np.flatnonzero(self.active_paths(p,live)):
            ref=self.reference(p.stage[w],w)
            self.gains[w]+=.5*(self.profiles[self.profile[w]]-self.gains[w])
            blend,lock,feedback=self.gains[w,:3]
            measured=t.env.s[w,0,:6]
            age=self.age[w]
            nearest=phase_sample(ref['pose'],age,measured,self.sign[w])
            age=min(len(ref['pose'])-1,age+np.clip(1+lock*(nearest-age),.3,1.8))
            self.age[w]=age
            angles=interpolate(ref['joints'],age)-t.live_q[w]
            a,b=t.pairs.T
            error=angles[a]+np.where(b>=0,angles[b],0)
            differential=np.clip(feedback*t.radius*error,-.003,.003)
            residual=np.column_stack((differential,-differential)).ravel()
            recorded=interpolate(ref['strokes'],age)+residual
            result[w]=(1-blend)*result[w]+blend*recorded
            if self.surfaces:
                target=interpolate(ref['pose'],age)[:3].copy()
                if p.stage[w]==1:
                    ramp=np.clip((age/(len(ref['pose'])-1)-.5)*2,0,1)
                    target+=ramp*(self.paths[2]['pose'][0,:3]-ref['pose'][-1,:3])
                velocity=measured[:3]-self.last_center[w] if np.isfinite(self.last_center[w,0]) else np.zeros(3)
                result[w]+=self.surfaces.strokes(t,p,w,target,velocity,*self.gains[w,3:])
                self.last_center[w]=measured[:3]
            if self.relative_second and p.stage[w]==2:
                # Keep the first measured increment even if the incoming winches differ by centimetres.
                delta=interpolate(ref['strokes'],age)-ref['strokes'][0]
                result[w]=relative_handoff(result[w],self.entry_strokes[w],delta,
                                           t.frame-self.entry_start[w],self.entry_duration[w])
        result=result.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)
        if self.opening_wrist_gain!=1.:
            wrist=np.array([name.startswith('WR') for name in t.env.drive.labels])
            age=np.where(p.count==0,0.,np.where(p.count==1,(t.frame-p.last)/6.,1.)).clip(0,1)
            result[:,wrist]*=(self.opening_wrist_gain+(1-self.opening_wrist_gain)*age)[:,None]
        guided=live if self.opening_bank is None else live & ~self.opening_bank.active(p,live)
        if self.first_tape and not isinstance(self.first_tape,CertifiedFlips):
            result=self.first_tape.apply(t,p,result,guided)
        if self.launch:result=self.launch.apply(t,p,result,live)
        if self.receipt:result=self.receipt.apply(t,p,result,live)
        if self.ring_limit:result=self.ring_limit.apply(t,p,result,live)
        if self.reels and self.reels.first_flight is None:result=self.reels.apply(t,p,result,live)
        if self.pinch_seat:result=self.pinch_seat.apply(t,p,result,guided)
        if self.proximal:result=self.proximal.apply(t,p,result,live)
        if self.regrip:result=self.regrip.apply(t,p,result,live)
        if self.receipt_example:result=self.receipt_example.opening(result,t,p,live)
        if self.dorsal_teacher:result=self.dorsal_teacher.apply(t,p,result,live)
        if self.opening_bank:result=self.opening_bank.apply(t,p,result,live)
        if self.tension_tracking:result=self.tension_tracking.apply(t,p,result,live)
        if self.return_specialist:result=self.return_specialist.apply(t,p,result,live)
        if self.wrist_support:result=self.wrist_support.apply(t,p,result,live)
        if self.launch:result=self.launch.limit_selected(t,p,result,live)
        if isinstance(self.first_tape,CertifiedFlips):result=self.first_tape.apply(t,p,result,live)
        if self.reels and self.reels.first_flight is not None:result=self.reels.apply(t,p,result,live)
        if self.loaded_handoff:result=self.loaded_handoff.apply(t,p,result,live)
        if getattr(t,'opening_postures',None) is not None:
            holding=live & (t.opening_laps>0) & (p.count==0)
            result[holding]=t.prev[holding]
        if self.opening_motor_prefix is not None and t.frame<len(self.opening_motor_prefix):
            result[live]=self.opening_motor_prefix[t.frame]
        return result

    def after_step(self,t,p,before,live):
        if self.wrist_support:self.wrist_support.after_step(t,p,before,live)
        if self.return_specialist:self.return_specialist.measure_seat(t,p,before,live)
        if self.regrip:self.regrip.after_step(t,p,before,live)
        if self.receipt:self.receipt.after_step(t,p,before,live)
        if self.reels:self.reels.after_step(t,p,before,live)
        self.shaping=np.zeros(t.env.n)
        for w in np.flatnonzero(live & p.valid):
            stage=(int(before[w])-1)%7+1 if before[w] else 0
            if stage not in self.paths:continue
            landed=p.count[w]>before[w]
            self.max_hold[w,stage-1]=max(self.max_hold[w,stage-1],7 if landed else p.hold[w])
            if stage==1 and landed:
                err=min(np.linalg.norm(t.env.s[w,0,:3]-target['pose'][0,:3]) for target in self.second_paths)
                self.first_error[w]=err
                self.shaping[w]=4*np.exp(-err/4.)
            if stage==1 and (p.cross[w] or landed):
                distance=min(np.linalg.norm(t.env.s[w,0,:3]-target['pose'][0,:3]) for target in self.second_paths)
                grip=min(t.env.load[w,1:3])
                quality=np.exp(-distance/8.)*np.clip(grip/.08,0.,1.)
                self.shaping[w]+=4*(quality-self.grip_quality[w])
                self.grip_quality[w]=quality
            elif stage!=1:self.grip_quality[w]=0.
            if stage==2 and self.track_flight:
                elapsed=t.frame-self.second_start[w]
                if self.launch:elapsed=max(0,elapsed-self.launch.delay[w])
                reference=self.reference(stage,w)['pose']
                if elapsed<len(reference)+7:
                    self.shaping[w]-=.3*flight_cost(reference,elapsed,t.env.s[w,0,:6],self.second_pose[w],self.sign[w])
            if stage==2 and self.first_policy is not None and (p.cross[w] or landed):
                positive,negative=t.env.positive[w],t.env.negative[w]
                left,right=(positive,negative) if p.parity[w]<0 else (negative,positive)
                opposed=np.clip(min(left[2],right[3])/.06,0,1)
                travel=np.clip((self.second_y[w]-t.env.s[w,0,1])/10.,0,1)
                turn=np.clip(-self.second_face[w]@t.env.s[w,0,3:6],0,1)
                quality=opposed*travel*turn
                self.shaping[w]+=3*(quality-self.second_quality[w])
                self.second_quality[w]=quality
        if self.approach_outcome:self.shaping+=self.approach_outcome.measure(t,p,before,live)

    def reward(self,r,live):
        if self.loaded_handoff:self.loaded_handoff.reward(r+self.shaping+self.receipt.shaping,live)
        if self.wrist_support:self.wrist_support.reward(r+self.shaping+self.wrist_support.shaping,live)
        if self.donor_timing:self.donor_timing.reward(r+self.shaping,live)
        if self.return_specialist:
            self.return_specialist.reward(r+self.shaping+self.return_specialist.seat_reward,live)
        if self.tension_tracking:
            lift=self.regrip.shaping if self.regrip else 0.
            self.tension_tracking.reward(r+self.shaping+lift,live)
        if self.dorsal_teacher and self.dorsal_teacher.learner:
            self.dorsal_teacher.learner.reward(r+self.shaping,live)
        if self.regrip:self.regrip.reward(r+self.regrip.shaping,live)
        if self.opening_bank:self.opening_bank.reward(r+self.shaping,live)
        if self.pinch_seat:self.pinch_seat.reward(r+self.shaping,live)
        if self.receipt:self.receipt.reward(r+self.shaping+self.receipt.shaping,live)
        if self.reels:self.reels.credit(r+self.shaping,live)
        if self.launch:
            return_reward=self.receipt.shaping if self.receipt and self.receipt.donor is not None else 0.
            self.launch.reward(r+self.shaping+return_reward,live)
        if self.first_tape:self.first_tape.reward(r+self.shaping,live)
        super().reward(r+self.shaping,live)
        if self.fallback.training:
            reward=r+self.receipt.shaping if self.receipt and self.receipt.supported else r
            self.fallback.reward(reward,live)
        if self.fallback.opening.training:self.fallback.opening.reward(r+self.shaping,live)


def run(args):
    torch=load_torch(ROOT.parents[1]/'newton_f/.venv/lib/python3.12/site-packages')
    book,base=load_base(torch,args.base)
    opener=torch.load(args.opening,map_location='cpu',weights_only=True)
    actor=make_actor(torch,book['entry'].shape[1]+11,opener['bias'])
    actor.load_state_dict(opener['actor'])
    train=args.mode=='train'
    joint_training=train and args.learn_all_stages and (args.donor_release_reference is not None or args.wrist_support_guide is not None
                                                        or not (args.specialize_second or args.reel_residual))
    opening=Coordination(torch,actor,joint_training,opener['elites'],book)
    later=torch.load(args.successor,map_location='cpu',weights_only=True)
    rank=ranker(torch)
    rank.load_state_dict(later['policy'])
    fallback=(Successor(torch,rank,joint_training,opening,book) if args.learn_all_stages
              else ContactLimitedSuccessor(torch,rank,False,opening,book,pinch_program=2,rate_mm=.5))
    ramps,centers=args.spool_ramp_substeps,None
    if args.paired_spool_ramps:
        ramps,centers=paired_ramp_cases(args.paired_spool_ramps,args.worlds,args.seed,args.jitter_mm)
    if args.proximal_gains:
        gains=np.full(args.worlds,args.proximal_gains[0],int)
        if len(args.proximal_gains)>1:
            gains,centers=paired_ramp_cases(args.proximal_gains,args.worlds,args.seed,args.jitter_mm)
    ring_limit=None
    if args.ring_reel_limit_mm:
        limits=np.full(args.worlds,args.ring_reel_limit_mm[0],int)
        if len(args.ring_reel_limit_mm)>1:
            limits,centers=paired_ramp_cases(args.ring_reel_limit_mm,args.worlds,args.seed,args.jitter_mm)
        ring_limit=RingReelLimit(limits,args.ring_at_wrist_release)
    t=MatchedTask(args.recording,args.worlds,backend=args.backend,compact=args.compact,spool_ramp_substeps=ramps,substeps=args.substeps,
                  opening_spool_ramp_substeps=args.opening_spool_ramp_substeps,ccd_tolerance=args.ccd_tolerance,
                  contact_yield_N=args.contact_yield_n,vbd_convex_contacts=args.vbd_convex_contacts,
                  ordered_contact_rows=args.ordered_contact_rows,ordered_limit_rows=args.ordered_limit_rows,
                  xpbd_iterations=args.xpbd_iterations,xpbd_contact_weighting=not args.xpbd_unweighted_contacts)
    if args.fresh_grip_laps:
        from coin_winch_recovery_seeds import RecoveryPostures
        t.opening_postures=RecoveryPostures(t,args.recording)
        t.opening_laps=np.resize(args.fresh_grip_laps,args.worlds)
        if max(args.fresh_grip_laps)>len(t.opening_postures.ends):
            raise ValueError('Opening posture is missing from the recorded reference')
    paths={1:first_path(args.first_path),2:second_path(args.second_path,args.boundary,t)}
    trace_protocol=json.loads((args.second_path.parent.parent/'protocol.json').read_text())
    with np.load(args.second_path) as trace:
        source=trace['source_file'].item() if 'source_file' in trace else trace_protocol['boundary_file']
    if Path(source).resolve()!=args.boundary.resolve():
        raise ValueError('The measured incoming state must match the captured path')
    extra,extra_hashes=None,None
    if args.extra_second_path:
        with np.load(args.extra_second_path) as z:
            extra_source=Path(z['source_file'].item())
        if extra_source.resolve()==args.boundary.resolve():
            raise ValueError('The additional reference must come from a different middle/ring grip')
        extra=second_path(args.extra_second_path,extra_source,t)
        extra_hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in [extra_source,args.extra_second_path]]
    hashes={k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in {
        'base':args.base,'opening':args.opening,'successor':args.successor,'first':args.first_path/'rollout.npz',
        'second':args.second_path,'boundary':args.boundary,'model':t.env.source}.items()}
    if opener['mjcf_sha256']!=hashes['model'] or later['model_hash']!=hashes['model'] or later['base_hash']!=hashes['base']:
        raise ValueError('Incompatible model or action library')
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('updates','output')}
    if args.landing_banks:cfg['landing_banks']=[str(p) for p in args.landing_banks]
    if args.conditional_grips:cfg['conditional_grips']=[str(p) for p in args.conditional_grips]
    if args.release_examples:cfg['release_examples']=[str(p) for p in args.release_examples]
    args.output.mkdir(exist_ok=True,parents=True)
    protocol=args.output/'protocol.json'
    if protocol.exists():
        prior=json.loads(protocol.read_text())
        prior.setdefault('backend','mujoco-warp')
        prior.setdefault('xpbd_iterations',2)
        prior.setdefault('xpbd_unweighted_contacts',False)
        prior.setdefault('opening_winch_recording',None)
        prior.setdefault('opening_winch_frames',0)
        prior.setdefault('vbd_convex_contacts',False)
        prior.setdefault('ordered_contact_rows',False)
        prior.setdefault('ordered_limit_rows',False)
        prior.setdefault('approach_outcomes',None)
        prior.setdefault('substeps',32)
        prior.setdefault('ccd_tolerance',None)
        prior.setdefault('contact_yield_n',0.)
        prior.setdefault('fresh_grip_laps',None)
        prior.setdefault('cyclic_launch',False)
        prior.setdefault('reel_residual',False)
        prior.setdefault('handoff_launch',False)
        prior.setdefault('learn_launch_rate',False)
        prior.setdefault('connected_guide',None)
        prior.setdefault('thumb_pickup',None)
        prior.setdefault('ready_donor',None)
        prior.setdefault('supported_thumb',False)
        prior.setdefault('donor_presentation',None)
        prior.setdefault('certified_flips',None)
        prior.setdefault('guide_through','out_RF_LF')
        prior.setdefault('loaded_handoff',None)
        prior.setdefault('correct_first_flight',False)
        prior.setdefault('paired_origin_radii_mm',None)
        prior.setdefault('seat_pinch',False)
        prior.setdefault('opening_bank',None)
        prior.setdefault('return_grip',False)
        prior.setdefault('release_examples',None)
        prior.setdefault('receipt_example',None)
        prior.setdefault('two_flip_recording',None)
        prior.setdefault('dorsal_teacher',0)
        prior.setdefault('teacher_through_beat',2)
        prior.setdefault('forecast_repeats',1)
        prior.setdefault('forecast_ppo',False)
        prior.setdefault('receiver_timing',False)
        prior.setdefault('donor_release_reference',None)
        prior.setdefault('wrist_support_guide',None)
        prior.setdefault('tension_tracking',False)
        prior.setdefault('return_specialist',None)
        prior.setdefault('prime_thumb_from',None)
        prior.setdefault('from_connected_origin',False)
        prior.setdefault('practice_frames',0)
        prior.setdefault('practice_launch_offsets',False)
        prior.setdefault('capture_opening_spools',False)
        prior.setdefault('capture_intact_spools',False)
        prior.setdefault('capture_practice_spools',False)
        prior.setdefault('sense_dorsal_gaps',False)
        prior.setdefault('source_opening',False)
        prior.setdefault('gravity',9.81)
        prior.setdefault('gravity_curriculum',False)
        prior.setdefault('support_surfaces',False)
        prior.setdefault('learn_all_stages',False)
        prior.setdefault('landing_banks',None)
        prior.setdefault('validate_every',0)
        prior.setdefault('validation_seed',81452736)
        prior.setdefault('initial_path',None)
        prior.setdefault('spool_ramp_substeps',0)
        prior.setdefault('opening_spool_ramp_substeps',0)
        prior.setdefault('opening_wrist_gain',1.)
        prior.setdefault('paired_spool_ramps',None)
        prior.setdefault('relative_second',False)
        prior.setdefault('extra_second_path',None)
        prior.setdefault('ring_reel_limit_mm',None)
        prior.setdefault('proximal_gains',None)
        prior.setdefault('ring_at_wrist_release',False)
        prior.setdefault('specialize_second',False)
        prior.setdefault('conditional_grips',None)
        prior.setdefault('track_second_flight',False)
        if prior!=cfg:raise ValueError('Changed experiment protocol')
    write(protocol,cfg)
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    net=network(torch,book['entry'].shape[1]+10)
    if args.initial_path:
        initial=torch.load(args.initial_path,map_location='cpu',weights_only=True)
        if initial['hashes']!=hashes or initial.get('support_surfaces',False)!=args.support_surfaces:
            raise ValueError('Initial physical-path policy used different references')
        net.load_state_dict(initial['policy'])
    control=PathControl(torch,net,train and not (args.reel_residual or args.handoff_launch),fallback,paths,args.mode=='screen',LoadedSurfaces(t) if args.support_surfaces else None,
                        relative_second=args.relative_second,extra_second=extra,ring_limit=ring_limit,
                        track_flight=args.track_second_flight,source_opening=args.source_opening)
    if args.proximal_gains:control.proximal=ProximalCatch(t,gains)
    control.opening_wrist_gain=args.opening_wrist_gain
    prefix_hash=None
    if args.opening_winch_recording:
        folder=args.opening_winch_recording
        meta=json.loads((folder/'evaluation.json').read_text())
        if meta.get('solver_resets_per_world')!=1 or meta.get('start_count')!=0:
            raise ValueError('Initial winch targets must come from the original uninterrupted pinch')
        with np.load(folder/'rollout.npz') as z:
            prefix=z['motor_m'][:args.opening_winch_frames].copy()
            if (z['cable_labels'].tolist()!=t.env.drive.labels or prefix.shape!=(args.opening_winch_frames,38)
                    or not np.isfinite(prefix).all() or np.abs(prefix).max()>t.env.drive.params.max_travel+1e-7):
                raise ValueError('Opening winch travel or cable order differs')
        control.opening_motor_prefix=prefix
        prefix_hash=hashlib.sha256(prefix.tobytes()).hexdigest()
    if args.approach_outcomes:
        from coin_winch_first_approach import ApproachOutcome
        approach_hash=hashlib.sha256(args.approach_outcomes.read_bytes()).hexdigest()
        control.approach_outcome=ApproachOutcome(json.loads(args.approach_outcomes.read_text()))
    if args.donor_release_reference:
        from coin_winch_donor_release import DonorTiming,release_lags
        source=args.donor_release_reference
        events=json.loads((source/'audit.json').read_text())['events'][:3]
        info=json.loads((source/'evaluation.json').read_text())
        if ([e['event'] for e in events]!=['initial_FF_MF','out_MF_RF','out_RF_LF']
                or info['backend']!=t.backend or info['substeps']!=t.env.substeps
                or not info['starts_from_original_pinch'] or info['solver_resets_per_world']!=1):
            raise ValueError('The release timing reference must be an audited two-beat execution with matching physics')
        frames=[e['frame'] for e in events]
        lags=release_lags(json.loads((source/'frames.json').read_text()),frames[:2],frames[1:])
        donor_net=network(torch,DonorTiming.width,len(DonorTiming.intervals))
        with torch.no_grad():donor_net.actor.bias[0]+=.5
        donor_opt=torch.optim.Adam(donor_net.parameters(),lr=.001)
        control.donor_timing=DonorTiming(torch,donor_net,train,t,lags)
        t.record_timed_strokes=True
    if args.wrist_support_guide:
        from coin_winch_wrist_support import WristSupportPolicy
        wrist_net=network(torch,book['entry'].shape[1]+WristSupportPolicy.extra_features,len(WristSupportPolicy.gains))
        with torch.no_grad():wrist_net.actor.bias[0]+=.5
        wrist_opt=torch.optim.Adam(wrist_net.parameters(),lr=.0008)
        control.wrist_support=WristSupportPolicy(torch,wrist_net,train,t,args.wrist_support_guide)
    opt=torch.optim.Adam(net.parameters(),lr=.0008)
    rank_opt=torch.optim.Adam(rank.parameters(),lr=.0005) if args.learn_all_stages else None
    opening_opt=torch.optim.Adam(actor.parameters(),lr=.00015) if args.learn_all_stages else None
    if args.reel_residual:
        reel_sources=[boundary(args.boundary)[1]]
        if extra is not None:reel_sources.append(boundary(extra_source)[1])
        flight=None
        if args.correct_first_flight:
            events=json.loads((args.certified_flips/'audit.json').read_text())['events']
            interval=slice(events[0]['frame']-1,events[1]['frame'])
            with np.load(args.certified_flips/'rollout.npz') as tape:
                names=[s.rsplit('/',1)[-1] for s in tape['body_labels'].tolist()]
                pose=tape['body_q'][interval]
            palm=pose[:,names.index('WR2_Link')]
            disk=pose[:,names.index('training_coin')]
            to_palm=Rotation.from_quat(palm[:,3:]).inv()
            flight=np.column_stack((1000*to_palm.apply(disk[:,:3]-palm[:,:3]),
                                     (to_palm*Rotation.from_quat(disk[:,3:])).apply([0.,0.,1.])))
        control.reels=ReelCorrection(torch,t,book['entry'].shape[1],reel_sources,train,sense_gaps=args.sense_dorsal_gaps,
                                     second_only=args.handoff_launch and flight is None,first_flight=flight)
        reel_opt=torch.optim.Adam(control.reels.net.parameters(),lr=.00045)
    if args.handoff_launch:
        launch_sources=[boundary(f)[1] for f in (args.boundary,extra_source)]
        launch_net=network(torch,HandoffLaunch.width,16 if args.learn_launch_rate else 8)
        control.launch=HandoffLaunch(torch,launch_net,t,launch_sources,control.second_paths,train)
        launch_opt=torch.optim.Adam(launch_net.parameters(),lr=.001)
    release_hashes=None
    if args.connected_guide:
        guide=args.connected_guide
        outcome=json.loads((guide/'evaluation.json').read_text())
        audit=json.loads((guide/'audit.json').read_text())
        events=audit['events']
        if (outcome.get('solver_resets_per_world')!=1 or outcome['backend']!=t.backend or outcome['substeps']!=t.env.substeps
                or outcome['max_direct_servo_force'] or outcome['max_applied_coin_force']
                or [x['event'] for x in events[:3]]!=['initial_FF_MF','out_MF_RF','out_RF_LF']):
            raise ValueError('Provide an audited unbroken two-beat physical training trajectory')
        source_paths=json.loads((guide/'protocol.json').read_text())['paths']
        if [Path(s).resolve() for s in source_paths]!=[args.second_path.resolve(),args.extra_second_path.resolve()]:
            raise ValueError('Use the two receiving references that generated this physical demonstration')
        first_end=int(events[1]['frame'])
        w=outcome['recorded_world']
        demo=outcome['results'][w]
        connected_offset=outcome['initial_offsets_mm'][w]
        with np.load(guide/'rollout.npz') as z:
            if z['cable_labels'].tolist()!=t.env.drive.labels:raise ValueError('Connected guide cable order differs')
            opening_strokes=z['motor_m'][:first_end].copy()
            measured_joints=z['q_rad'][:first_end].copy()
            measured_load=z['contact_N'][first_end-1,:4].copy()
        guide_hash=hashlib.sha256((guide/'rollout.npz').read_bytes()).hexdigest()
        first_net=network(torch,book['entry'].shape[1],4)
        with torch.no_grad():first_net.actor.bias[1]=2.
        first_opt=torch.optim.Adam(first_net.parameters(),lr=.0005)
        release_examples=()
        if args.release_examples:
            from coin_winch_dorsal_lookahead import qualified_opening
            release_examples=[qualified_opening(folder,t.env.drive.labels,t.names) for folder in args.release_examples]
            release_hashes=[hashlib.sha256(strokes.tobytes()+joints.tobytes()).hexdigest()
                            for strokes,joints in release_examples]
            if len(set(release_hashes))!=2:raise ValueError('Use two distinct measured releases')
        control.first_tape=FirstTape(torch,first_net,opening_strokes,measured_joints,train,release_examples)
        if args.certified_flips:
            certified=measured_guide(args.certified_flips,t,args.guide_through)
            control.first_tape=CertifiedFlips(torch,first_net,train,certified)
        fallback.training=train
        fallback.training_stages=(3,4,5,6,7)
    if args.loaded_handoff:
        loaded_hash=hashlib.sha256(args.loaded_handoff.read_bytes()).hexdigest()
        loaded_net=network(torch,book['entry'].shape[1]+3,len(LoadedHandoff.actions))
        with torch.no_grad():loaded_net.actor.bias[5]=1.2
        loaded_opt=torch.optim.Adam(loaded_net.parameters(),lr=.0007)
        control.loaded_handoff=LoadedHandoff(torch,loaded_net,train,t,args.loaded_handoff)
    if args.thumb_pickup:
        _,pickup,stage=boundary(args.thumb_pickup)
        if int(stage['count'][0])!=4 or pickup['model_hash'].item()!=hashes['model'] or pickup['backend'].item()!=t.backend:
            raise ValueError('The thumb policy requires a real shared-load pickup from this Newton hand and backend')
        pickup_hash=hashlib.sha256(args.thumb_pickup.read_bytes()).hexdigest()
        donor,donor_hash=None,None
        if args.ready_donor:
            _,donor,state=boundary(args.ready_donor)
            if int(state['count'][0])!=3 or donor['model_hash'].item()!=hashes['model'] or donor['backend'].item()!=t.backend:
                raise ValueError('The donor reference must be a real ring/little grip on this hand and backend')
            donor_hash=hashlib.sha256(args.ready_donor.read_bytes()).hexdigest()
        presentation_hash=hashlib.sha256(args.donor_presentation.read_bytes()).hexdigest() if args.donor_presentation else None
        receipt_net=network(torch,book['entry'].shape[1]+PalmarReceipt.extra_observations,
                            16 if args.donor_presentation else PalmarReceipt.options,presentation_actions=bool(args.donor_presentation))
        receipt_opt=torch.optim.Adam(receipt_net.parameters(),lr=.0007)
        control.receipt=PalmarReceipt(torch,receipt_net,train,t,pickup,donor,args.supported_thumb,args.donor_presentation)
    if args.seat_pinch:
        seat_net=network(torch,book['entry'].shape[1]+PinchSeatPolicy.extra_observations,len(PinchSeatPolicy.gains))
        with torch.no_grad():seat_net.actor.bias[0]+=1.
        seat_opt=torch.optim.Adam(seat_net.parameters(),lr=.0006)
        control.pinch_seat=PinchSeatPolicy(torch,seat_net,train,t,args.connected_guide)
    if args.dorsal_teacher:
        from coin_winch_dorsal_lookahead import DorsalLookahead,forecast_actor
        forecast_agent=None
        if args.forecast_ppo:
            forecast_net=forecast_actor(torch)
            forecast_opt=torch.optim.Adam(forecast_net.parameters(),lr=.0007)
            forecast_agent=Selector(torch,forecast_net,train,gamma=.998,gae_lambda=.997)
        control.dorsal_teacher=DorsalLookahead(t,args.recording,args.connected_guide,args.dorsal_teacher,args.seed,
                                               args.teacher_through_beat,args.forecast_repeats,forecast_agent,
                                               receiver_timing=args.receiver_timing)
    if args.receipt_example:
        from coin_winch_receipt_example import ReceiptExample
        example_protocol=json.loads((args.receipt_example/'protocol.json').read_text())
        for key in ('second_path','extra_second_path','ready_donor','thumb_pickup'):
            if Path(example_protocol[key]).resolve()!=getattr(args,key).resolve():
                raise ValueError('The measured pickup used a different handoff reference')
        control.receipt_example=ReceiptExample(args.receipt_example,t,args.two_flip_recording)
        control.launch.example=control.receipt.example=control.receipt_example
    if args.return_grip:
        return_tapes=reference_returns(args.recording,t.env.drive.labels)
        approach_tapes=reference_returns(args.recording,t.env.drive.labels,approach=True)
        digest=hashlib.sha256()
        for stroke_sequence in [*return_tapes,*approach_tapes]:
            digest.update(np.asarray(stroke_sequence.shape,dtype=np.int64).tobytes())
            digest.update(stroke_sequence.tobytes())
        return_hash=digest.hexdigest()
        return_net=network(torch,book['entry'].shape[1]+RegripPolicy.extra_features,RegripPolicy.options)
        return_opt=torch.optim.Adam(return_net.parameters(),lr=.0007)
        control.regrip=RegripPolicy(torch,return_net,train,t,return_tapes,approach_tapes)
    if args.opening_bank:
        bank_hash=hashlib.sha256(args.opening_bank.read_bytes()).hexdigest()
        bank_net=network(torch,book['entry'].shape[1]+OpeningBank.extra_observations,OpeningBank.options)
        bank_opt=torch.optim.Adam(bank_net.parameters(),lr=.0007)
        control.opening_bank=OpeningBank(torch,bank_net,train,t,args.opening_bank)
    history=[]
    if args.tension_tracking or args.return_specialist or args.cyclic_launch:
        from coin_winch_tension_tracking import TensionReferences,TensionTracking
        folders=(args.connected_guide,args.recording)
        tension_refs=TensionReferences(t,folders)
        digest=hashlib.sha256()
        for folder in folders:
            for name in ('rollout.npz','audit.json','frames.json'):
                digest.update((folder/name).read_bytes())
        tension_hash=digest.hexdigest()
        if args.cyclic_launch:
            control.first_tape.cyclic_paths=tension_refs.paths[1]
    if args.tension_tracking:
        tension_net=network(torch,book['entry'].shape[1]+TensionTracking.extra_features,TensionTracking.options)
        tension_opt=torch.optim.Adam(tension_net.parameters(),lr=.0005)
        control.tension_tracking=TensionTracking(torch,tension_net,train,t,tension_refs)
    if args.return_specialist:
        init=torch.load(args.return_specialist,map_location='cpu',weights_only=False)
        width=book['entry'].shape[1]+TensionTracking.extra_features
        if (init['kind']!='local_palm_tension_ppo' or init['reference_hash']!=tension_hash
                or init['width']!=width or init['backend']!=t.backend or init['gravity_m_s2']!=9.81):
            raise ValueError('Return specialist and whole hand need the same observations, gravity and force references')
        specialist_hash=hashlib.sha256(args.return_specialist.read_bytes()).hexdigest()
        actions=init.get('action_count',TensionTracking.options)
        if actions not in (TensionTracking.options,7):raise ValueError('Unknown palm recovery action layout')
        specialist_net=network(torch,width,actions)
        specialist_net.load_state_dict(init['policy'])
        specialist_opt=torch.optim.Adam(specialist_net.parameters(),lr=.0004)
        control.return_specialist=TensionTracking(torch,specialist_net,train,t,tension_refs,return_only=True,
                                                 local_recovery=init.get('local_recovery'))
    saved=sorted(args.output.glob('path_*.pt')) if train else []
    ck=saved[-1] if saved else args.weights
    if ck:
        weights=torch.load(ck,map_location='cpu',weights_only=True)
        if 'loaded_handoff_policy' in weights:
            if control.loaded_handoff is None or weights.get('loaded_handoff_hash')!=loaded_hash:
                raise ValueError('Restore the loaded handoff policy with its original presentation geometry')
            loaded_net.load_state_dict(weights['loaded_handoff_policy'])
            if saved:loaded_opt.load_state_dict(weights['loaded_handoff_optimizer'])
        elif control.loaded_handoff and (saved or not train):
            raise ValueError('A frozen or resumed handoff needs its trained action head')
        if 'wrist_support_policy' in weights:
            if control.wrist_support is None or not np.allclose(weights['wrist_target_mm'],control.wrist_support.control.target):
                raise ValueError('Restore the original wrist policy and its measured return target')
            wrist_net.load_state_dict(weights['wrist_support_policy'])
            if saved:wrist_opt.load_state_dict(weights['wrist_support_optimizer'])
        elif control.wrist_support and (saved or not train):
            raise ValueError('Frozen or resumed wrist support needs a trained policy')
        if 'donor_delay_policy' in weights:
            if control.donor_timing is None or weights['release_lags']!=lags.tolist():
                raise ValueError('Restore both the learned donor timing and its measured release clock')
            donor_net.load_state_dict(weights['donor_delay_policy'])
            if saved:donor_opt.load_state_dict(weights['donor_delay_optimizer'])
        elif control.donor_timing and (saved or not train):
            raise ValueError('Frozen or resumed release timing needs a trained policy')
        if 'cyclic_reference_hash' in weights and (not args.cyclic_launch or weights['cyclic_reference_hash']!=tension_hash):
            raise ValueError('Restore the cyclic first-flip controller with its original measured paths')
        if 'tension_policy' in weights:
            if not args.tension_tracking or weights.get('tension_reference_hash')!=tension_hash:
                raise ValueError('Restore the trained tension policy with its recorded force profiles')
            tension_net.load_state_dict(weights['tension_policy'])
            if saved:tension_opt.load_state_dict(weights['tension_optimizer'])
        elif args.tension_tracking and (saved or not train):
            raise ValueError('The frozen or resumed controller needs a trained tension policy')
        if 'return_specialist_policy' in weights:
            if not args.return_specialist or weights['return_specialist_source']!=specialist_hash:
                raise ValueError('Reproduce the palm recovery initialization used by the whole-cycle learner')
            specialist_net.load_state_dict(weights['return_specialist_policy'])
            if saved:specialist_opt.load_state_dict(weights['return_specialist_optimizer'])
        elif saved and args.return_specialist:
            raise ValueError('The resumed whole-cycle model needs its trained palm recovery head')
        if 'forecast_policy' in weights:
            if (saved or not train) and args.receiver_timing!=weights.get('receiver_timing',False):
                raise ValueError('Restore the same receiver timing options as the trained forecast policy')
            if not args.forecast_ppo or weights['forecast_layout']!=[args.dorsal_teacher,args.forecast_repeats,args.teacher_through_beat]:
                raise ValueError('Reproduce the forecast ensemble and its decision horizon')
            forecast_net.load_state_dict(weights['forecast_policy'])
            if saved:forecast_opt.load_state_dict(weights['forecast_optimizer'])
        elif args.forecast_ppo and (saved or not train):
            raise ValueError('The frozen or resumed checkpoint needs the trained forecast ranking policy')
        if (saved or not train or weights.get('release_hashes')) and weights.get('release_hashes')!=release_hashes:
            raise ValueError('The saved policy uses different measured first-flip actions')
        if 'return_grip_policy' in weights:
            if not args.return_grip or weights.get('return_reference_hash')!=return_hash:
                raise ValueError('The return-grip checkpoint requires its measured reference strokes')
            return_net.load_state_dict(weights['return_grip_policy'])
            if saved:return_opt.load_state_dict(weights['return_grip_optimizer'])
        elif args.return_grip and (saved or not train):
            raise ValueError('The frozen checkpoint has no return-grip policy')
        if 'opening_bank_policy' in weights:
            if not args.opening_bank or bank_hash!=weights.get('opening_bank_hash'):
                raise ValueError('Checkpoint requires the same physical opening library')
            bank_net.load_state_dict(weights['opening_bank_policy'])
            if saved:bank_opt.load_state_dict(weights['opening_bank_optimizer'])
        elif args.opening_bank and (saved or not train):
            raise ValueError('The checkpoint has no trained opening library policy')
        if ('pinch_seat_policy' in weights and not args.seat_pinch) or (
                args.seat_pinch and (saved or not train) and 'pinch_seat_policy' not in weights):
            raise ValueError('Use the same prelaunch pinch policy as the saved checkpoint')
        if args.seat_pinch and 'pinch_seat_policy' in weights:
            seat_net.load_state_dict(weights['pinch_seat_policy'])
            if saved:seat_opt.load_state_dict(weights['pinch_seat_optimizer'])
        if ('receipt_policy' in weights and not args.thumb_pickup) or (args.thumb_pickup and (saved or not train) and 'receipt_policy' not in weights):
            raise ValueError('Use the same thumb winch interface as the frozen or resumed policy')
        if 'receipt_policy' in weights:
            if weights['pickup_hash']!=pickup_hash:raise ValueError('Measured thumb pickup changed')
            if (saved or not train or weights.get('donor_hash') is not None) and weights.get('donor_hash')!=donor_hash:
                raise ValueError('The frozen or resumed late second-beat winch reference differs')
            prior_supported=weights.get('supported_thumb',False)
            if prior_supported!=args.supported_thumb and (saved or not train or prior_supported):
                raise ValueError('Use the same supported thumb options as the frozen or resumed policy')
            receipt_state=weights['receipt_policy'].copy()
            if weights.get('presentation_hash')!=presentation_hash:
                if saved or not train or weights.get('presentation_hash') is not None or not args.donor_presentation:
                    raise ValueError('Use the recorded donor presentation path of the saved receipt policy')
                # Give the new group the aggregate initial mass of the old sustained-hold action.
                receipt_state['actor.weight']=torch.cat((receipt_state['actor.weight'],
                        receipt_state['actor.weight'][6:7].expand(8,-1)))
                receipt_state['actor.bias']=torch.cat((receipt_state['actor.bias'],
                        receipt_state['actor.bias'][6:7].expand(8)-np.log(8.)))
            receipt_net.load_state_dict(receipt_state)
            if args.supported_thumb and not prior_supported:
                # The last two actions now retain the donor grip. Start their logits
                # at the pre-existing short hold until actual PPO data assigns values.
                with torch.no_grad():
                    receipt_net.actor.weight[6:8].copy_(receipt_net.actor.weight[2:3].expand(2,-1))
                    receipt_net.actor.bias[6:8].copy_(receipt_net.actor.bias[2].expand(2))
            if saved:receipt_opt.load_state_dict(weights['receipt_optimizer'])
        if ('connected_policy' in weights and not args.connected_guide) or ((saved or not train) and args.connected_guide and 'connected_policy' not in weights):
            raise ValueError('Use the same measured first-beat action layout as the saved policy')
        if 'connected_policy' in weights:
            if weights['connected_hash']!=guide_hash:raise ValueError('The full dorsal demonstration changed')
            prior_guide=weights.get('certified_flips_hash')
            current_guide=certified['digest'] if args.certified_flips else None
            if prior_guide==current_guide:
                first_net.load_state_dict(weights['connected_policy'])
                if saved:first_opt.load_state_dict(weights['connected_optimizer'])
            elif saved or not train or prior_guide is not None:
                raise ValueError('Use the same two-beat winch program and PPO action layout as the checkpoint')
        if ('launch_policy' in weights and not args.handoff_launch) or ((saved or not train) and args.handoff_launch and 'launch_policy' not in weights):
            raise ValueError('Use the handoff action layout of the saved policy')
        if 'launch_policy' in weights:
            launch_state=weights['launch_policy'].copy()
            if weights.get('learn_launch_rate',False)!=args.learn_launch_rate:
                if saved or not train or not args.learn_launch_rate:
                    raise ValueError('Use the checkpoint launch rate action layout for evaluation or resume')
                # Split each old categorical action between its uncapped and rate-limited versions.
                for key in ('actor.weight','actor.bias'):
                    launch_state[key]=torch.cat((launch_state[key],launch_state[key]),dim=0)
            launch_net.load_state_dict(launch_state)
            if saved:launch_opt.load_state_dict(weights['launch_optimizer'])
        if args.connected_guide and 'connected_policy' not in weights:
            labels=control.launch.learn_demonstration(np.asarray(demo['incoming_features']),measured_load,
                demo['choice'],demo['wrist_gain'],np.stack([s['load'][:4] for s in launch_sources]))
            write(args.output/'demonstration_fit.json',dict(guide=str(guide),sha256=guide_hash,**labels))
            initialized=dict(weights,connected_policy=first_net.state_dict(),connected_hash=guide_hash,
                             connected_optimizer=first_opt.state_dict(),launch_policy=launch_net.state_dict(),learn_launch_rate=args.learn_launch_rate,
                             launch_optimizer=launch_opt.state_dict(),history=[],training_backend=t.backend)
            save_checkpoint(torch,initialized,args.output/'guide_initialized.pt')
        if ('reel_policy' in weights and not args.reel_residual) or ((saved or not train) and args.reel_residual and 'reel_policy' not in weights):
            raise ValueError('Use the physical reel action layout of the checkpoint being resumed or evaluated')
        if 'reel_policy' in weights:
            if weights.get('first_flight_hash')!=(hashlib.sha256(flight.tobytes()).hexdigest() if args.correct_first_flight else None):
                raise ValueError('Use the same first-flip reference and continuous reel interface as the checkpoint')
            reel_state=weights['reel_policy'].copy()
            if weights.get('sense_dorsal_gaps',False)!=args.sense_dorsal_gaps:
                if saved or not train or not args.sense_dorsal_gaps:
                    raise ValueError('Use the same dorsal distance observations as the frozen or resumed policy')
                # Preserve the prior policy for every state when adding the eight observations.
                reel_state['body.0.weight']=torch.nn.functional.pad(reel_state['body.0.weight'],(0,8))
            control.reels.net.load_state_dict(reel_state)
            if saved:reel_opt.load_state_dict(weights['reel_optimizer'])
        if saved and weights.get('approach_outcomes_sha256')!=(approach_hash if args.approach_outcomes else None):
            raise ValueError('Resume with the same measured first-receipt outcome model')
        if saved and weights.get('ordered_limit_rows',False)!=args.ordered_limit_rows:
            raise ValueError('Resume with the same joint limit row allocation as the saved run')
        if saved and weights.get('ordered_contact_rows',False)!=args.ordered_contact_rows:
            raise ValueError('Resume with the same contact row allocation as the saved run')
        if saved and weights.get('training_backend','mujoco-warp')!=t.backend:
            raise ValueError('Resume with the physics backend that collected the training rollouts')
        if (saved or not train or weights.get('opening_winch_hash')) and weights.get('opening_winch_hash')!=prefix_hash:
            raise ValueError('Use the same opening winch sequence as the trained policy')
        if (saved or not train) and weights.get('training_backend')=='xpbd' and (
                weights.get('xpbd_iterations',2)!=args.xpbd_iterations or
                weights.get('xpbd_unweighted_contacts',False)!=args.xpbd_unweighted_contacts):
            raise ValueError('Use the trained XPBD iteration count and contact weighting')
        if (weights['hashes']!=hashes or weights.get('support_surfaces',False)!=args.support_surfaces
                or ('successor_policy' in weights)!=args.learn_all_stages):
            raise ValueError('Checkpoint references or motor action meanings changed')
        if (saved or not train) and weights.get('relative_second',False)!=args.relative_second:
            raise ValueError('Choose the same second-beat action definition as the saved policy')
        if (saved or weights.get('extra_second_hashes') is not None) and weights.get('extra_second_hashes')!=extra_hashes:
            raise ValueError('The saved entry references do not match this rollout')
        if (saved or not train) and ('first_policy' in weights)!=args.specialize_second:
            raise ValueError('The checkpoint has a different first-beat policy layout')
        net.load_state_dict(weights['policy'])
        if args.learn_all_stages:
            rank.load_state_dict(weights['successor_policy'])
            actor.load_state_dict(opener['actor'] if args.source_opening else weights['opening_policy'])
        if saved:
            history=weights['history']
            opt.load_state_dict(weights['optimizer'])
            if args.learn_all_stages:
                rank_opt.load_state_dict(weights['successor_optimizer'])
                opening_opt.load_state_dict(weights['opening_optimizer'])
            rng.bit_generator.state=json.loads(weights['rng'])
            torch.set_rng_state(weights['torch_rng'])
    elif args.mode=='evaluate':raise ValueError('Frozen evaluation requires --weights')
    if args.prime_thumb_from and not saved:
        trial=json.loads((args.prime_thumb_from/'experiment.json').read_text())
        protocol=json.loads((args.prime_thumb_from/'protocol.json').read_text())
        if (not protocol.get('held_intercept') or protocol.get('from_original') or trial['max_direct_servo_force']
                or trial['max_applied_coin_force'] or protocol['backend']!=t.backend):
            raise ValueError('Prime from real supported thumb trials with physical winches only')
        choices=[]
        for option,setting in ((6,[1.5,10.]),(7,[6.,22.])):
            group=[r for r in trial['results'] if r['case']==setting]
            hits=[r['terminal']['frame']-trial['initial_frame'] for r in group
                  if r['events']>=4 and r['shared_substeps']>=(t.env.substeps+7)//8 and r['peak_thumb_N']>=.012]
            if hits:choices.append((len(hits)/len(group),-np.median(hits),option))
        if not choices:raise ValueError('No measured supported pickup with the deployed options')
        incoming=boundary(Path(protocol['start']))
        if int(incoming[2]['count'][0])!=3 or incoming[1]['model_hash'].item()!=hashes['model']:
            raise ValueError('Incoming demonstration must be an actual ring/little grip of this model')
        initialization=control.receipt.prime(t,incoming,boundary(args.boundary),max(choices)[2])
        write(args.output/'thumb_initialization.json',dict(source=protocol['start'],**initialization))
        primed=dict(weights,receipt_policy=receipt_net.state_dict(),receipt_optimizer=receipt_opt.state_dict(),
                    pickup_hash=pickup_hash,donor_hash=donor_hash,supported_thumb=True,history=[])
        save_checkpoint(torch,primed,args.output/'thumb_initialized.pt')
    if args.specialize_second:
        control.first_policy=copy.deepcopy(net)
        if ck and 'first_policy' in weights:control.first_policy.load_state_dict(weights['first_policy'])
        control.first_policy.requires_grad_(False)
    if args.record:t.record_all_worlds()
    if train:t.landing_directory=args.output/'training_boundaries'
    if args.dorsal_teacher and not train:t.landing_directory=args.output/'executed_boundaries'
    t.capture_opening_spools=args.capture_opening_spools
    t.capture_intact_spools=args.capture_intact_spools
    start=boundary(args.boundary)
    schedule=(2,2,0) if args.specialize_second else (0,2,6,0,2,0,4,0,2,5,0,3,0,7)
    if args.reel_residual:schedule=(0,2,0)
    if args.handoff_launch:schedule=(2,0,2,0)
    if args.connected_guide:schedule=(0,0,3,2,1,0,4,2,5,0,6,0,7,0)
    if args.thumb_pickup:schedule=(3,0,2,3,0,4,2,0,5,0,6,3,7,0)
    if args.ready_donor:schedule=(2,3,0,2,0,3,4,0,5,2,0,6,7,0)
    if args.supported_thumb:schedule=(3,0,2,4,3,0,5,2,0,6,7,0)
    if args.seat_pinch:schedule=(0,2,0,3,0,4,0,5,0,6,7,0)
    if args.reel_residual and args.handoff_launch:schedule=(2,0,2,3,0,4,2,0,5,0,6,7,0)
    if args.opening_bank:schedule=(0,0,2,0,3,0,4,0,5,0,6,7,0)
    if args.return_grip:schedule=(7,6,0,2,7,6,0,3,4,0,5,6,7,0)
    if args.release_examples:schedule=(0,0,2,0,7,6,0,3,0,4,0,5,2,0)
    if args.forecast_ppo:schedule=(0,2,0,0,2,6,0,3,0,7,2,0)
    if args.tension_tracking:schedule=(0,7,0,2,0,7,3,0,4,0,5,6)
    if args.return_specialist:schedule=(0,7,0,2,6,0,7,0,3,4,0,5)
    if args.wrist_support_guide:schedule=(7,0,6,0,2,7,3,0,4,5,0,7)
    if args.learn_launch_rate:schedule=(2,0,3,0,2,4,0,5,2,0,6,7,0)
    if args.donor_presentation:schedule=(3,0,2,0,3,4,0,5,3,0,6,7,0)
    if args.certified_flips:schedule=(0,3,0,4,0,2,5,0,6,7,0,0)
    valid_gravity={}
    source_frame={}
    while len(history)<(args.updates if train else 1):
        batch=len(history)+1
        seed=int(rng.integers(2**30)) if train else args.seed
        conditional=(train and not args.fresh_grip_laps and t.backend=='mujoco-warp' and batch%3==2 and int(start[1].get('substeps',32))==args.substeps
                     and np.isclose(float(start[1].get('ccd_tolerance',1.e-6)),t.ccd_tolerance,atol=0.)
                     and np.isclose(float(start[1].get('contact_yield_N',0.)),args.contact_yield_n))
        origin=args.boundary if conditional else None
        origins=None
        if args.conditional_grips:
            origins=list(np.tile(args.conditional_grips,args.worlds//len(args.conditional_grips)))
            conditional=True
        if train and args.landing_banks and not args.fresh_grip_laps:
            wanted=schedule[(batch-1)%len(schedule)]
            banks=[*args.landing_banks,args.output/'training_boundaries']
            pattern=f'dwell_{wanted:02d}_*.npz' if wanted==1 else f'events_{wanted:02d}_*.npz'
            sources=sorted({file for bank in banks for file in bank.glob(pattern)})
            if args.wrist_support_guide and wanted==7:
                sources+=sorted({file for bank in banks for file in bank.glob('return_progress_07_*.npz')})
            for file in sources:
                if file not in valid_gravity:
                    with np.load(file) as saved_state:
                        valid_gravity[file]=(np.isclose(float(saved_state.get('gravity_m_s2',9.81)),9.81)
                                             and int(saved_state.get('substeps',32))==args.substeps
                                             and np.isclose(float(saved_state.get('ccd_tolerance',1.e-6)),t.ccd_tolerance,atol=0.)
                                             and np.isclose(float(saved_state.get('contact_yield_N',0.)),args.contact_yield_n))
                        source_frame[file]=int(saved_state['frame'])
            sources=[f for f in sources if valid_gravity[f]]
            origin=sources[int(rng.integers(len(sources)))] if sources and wanted else None
            conditional=origin is not None
            if args.specialize_second and conditional:
                peers=[s for s in sources if source_frame[s]==source_frame[origin]]
                origins=list(np.resize(rng.permutation(peers),args.worlds))
        gravity=args.gravity
        if args.gravity_curriculum and not conditional:
            fresh=sum(row['start_events']==0 for row in history)
            gravity=(.5, .5, 2., 3.5, 5., 7., 9.81)[min(fresh,6)]
        if conditional:gravity=9.81
        t.env.set_gravity_m_s2(gravity)
        initial=None
        if origins:
            unique={file:boundary(file,allow_dwell=bool(args.connected_guide)) for file in set(origins)}
            initial=[unique[file] for file in origins]
        elif conditional:
            initial=start if origin==args.boundary else boundary(origin,allow_dwell=bool(args.connected_guide))
        trial_centers=centers
        if args.receipt_example:
            noise=np.random.default_rng(seed).uniform(-1,1,(args.worlds,3))*[args.jitter_mm,args.jitter_mm,.25*args.jitter_mm]
            trial_centers=control.receipt_example.origin+noise
        if args.from_connected_origin:
            noise=np.random.default_rng(seed).uniform(-1,1,(args.worlds,3))*[args.jitter_mm,args.jitter_mm,.25*args.jitter_mm]
            trial_centers=(certified['origin'] if args.certified_flips else connected_offset)+noise
            if args.paired_origin_radii_mm:
                widths,trial_centers=paired_pinch_offsets(args.paired_origin_radii_mm,args.worlds,seed,certified['origin'])
        if args.certified_flips and train and not conditional:
            # Keep half the starts from the full distribution. Sample the other half
            # locally around the demonstrated catch, including one exact source start.
            trial_centers=np.random.default_rng(seed).uniform(-1,1,(args.worlds,3))*[1.,1.,.25]*args.jitter_mm
            local=1+np.arange(args.worlds//2)
            local=local[local<args.worlds]
            trial_centers[local]=certified['origin']+trial_centers[local]*.15
            trial_centers[0]=certified['origin']
        if args.practice_launch_offsets and not conditional and batch%4==2:
            origins_mm=np.stack([s['reset_offset_mm'] for s in launch_sources])
            if args.connected_guide:origins_mm=np.vstack((origins_mm,connected_offset))
            trial_centers=origins_mm[np.arange(args.worlds)%len(origins_mm)]
            trial_centers=trial_centers+rng.uniform(-.02,.02,(args.worlds,3))*[1.,1.,.25]
        horizon=min(args.horizon,args.practice_frames) if train and conditional and args.practice_frames else args.horizon
        t.practice_sources=(origins or [origin]*args.worlds) if args.capture_practice_spools and conditional else None
        _,r=episode(torch,base,book,t,seed,args.jitter_mm if trial_centers is None else 0.,horizon,args.loops,
                    train or bool(args.conditional_grips),
                    center_mm=trial_centers,
                    boundary=initial,rolling=control,
                    record=args.output if args.record else None)
        if not train:
            r['ccd_tolerance']=t.ccd_tolerance
            if control.approach_outcome:
                r.update(approach_scores=control.approach_outcome.log,approach_outcomes_sha256=approach_hash)
            if args.vbd_convex_contacts:r['convex_contact_meshes']=t.env.convex_contact_meshes
            r['contact_yield_N']=args.contact_yield_n
            if args.fresh_grip_laps:r['starting_grip_reference_laps']=t.opening_laps.tolist()
            if args.receipt_example:
                r.update(receipt_demonstration=control.receipt_example.provenance,initial_offsets_mm=t.reset_offsets.tolist(),
                         controller_source='training demonstration through thumb pickup; frozen PPO continues')
            if control.regrip:r.update(return_grip_choices=control.regrip.log,**control.regrip.diagnostics())
            if control.opening_bank:r['opening_bank_choices']=control.opening_bank.log
            if control.receipt:r['thumb_receipt_choices']=control.receipt.log
            if control.reels:
                r.update(reel_peak_mm=control.reels.peak_mm,reel_changed_frames=control.reels.changes[1:].tolist(),
                         reel_decisions=control.reels.decisions)
            if control.tension_tracking:r.update(tension_tracking_choices=control.tension_tracking.log)
            if control.wrist_support:
                r.update(wrist_support_choices=control.wrist_support.log,wrist_peak_mm=(1000.*control.wrist_support.control.peak).tolist())
            if control.return_specialist:r.update(return_specialist_choices=control.return_specialist.log,
                       return_specialist_source=specialist_hash,max_deep_seat_frames=control.return_specialist.best_seat.tolist())
            if args.conditional_grips:
                kind='frozen_second_beat_ppo' if r['start_count']==2 else 'frozen_handoff_ppo'
                r.update(conditional=True,controller=kind,backend=t.backend,
                         source_by_world=[str(file) for file in origins],checkpoint=str(ck),gravity_m_s2=gravity,
                         max_hold=control.max_hold.tolist(),second_entry_choices=control.entry_history)
                write(args.output/'conditional_eval.json',r)
                break
            r.update(controller='measured_path_ppo' if args.mode=='evaluate' else 'measured_path_screen',
                     gravity_m_s2=gravity,
                     max_hold=control.max_hold.tolist(),ending_profiles=control.profile.tolist(),
                     first_landing_error_mm=[float(v) if np.isfinite(v) else None for v in control.first_error])
            if centers is not None:
                r.update(jitter_mm=args.jitter_mm,spool_ramp_substeps=np.broadcast_to(ramps,(args.worlds,)).tolist(),
                         paired_initial_offsets_mm=t.reset_offsets.tolist())
            else:
                r['spool_ramp_substeps']=args.spool_ramp_substeps
            r['second_entry_choices']=control.entry_history
            if control.donor_timing:r['donor_release_choices']=control.donor_timing.log
            r['initial_offsets_mm']=t.reset_offsets.tolist()
            if prefix_hash:r.update(opening_winch_hash=prefix_hash,opening_winch_frames=len(control.opening_motor_prefix))
            if args.from_connected_origin:r.update(from_connected_origin=True,jitter_mm=args.jitter_mm)
            if args.paired_origin_radii_mm:r.update(paired_origin_width_mm=widths.tolist(),origin_mm=certified['origin'].tolist())
            if control.launch:r['launch_choices']=control.launch.log
            if control.first_tape:r['first_tape_choices']=control.first_tape.log
            if control.loaded_handoff:r['loaded_handoff_choices']=control.loaded_handoff.log
            if args.cyclic_launch:
                r.update(cyclic_launches=control.first_tape.cyclic_log,
                         cyclic_policy_trained='cyclic_reference_hash' in weights)
            if control.pinch_seat:r.update(seat_choices=control.pinch_seat.log,seat_peak_mm=control.pinch_seat.seat.peak_mm.tolist())
            r.update(opening_wrist_gain=args.opening_wrist_gain,opening_spool_ramp_substeps=args.opening_spool_ramp_substeps)
            if control.reels:r.update(reel_early_decisions=control.reels.early_decisions,reel_peak_mm=control.reels.peak_mm)
            if ck:r['checkpoint_ordered_contact_rows']=weights.get('ordered_contact_rows',False)
            if ck:r['checkpoint_ordered_limit_rows']=weights.get('ordered_limit_rows',False)
            if ck:r['checkpoint_training_backend']=weights.get('training_backend','mujoco-warp')
            r['source_opening_until_first_catch']=args.source_opening
            if control.proximal:
                r.update(proximal_gains=gains.tolist(),proximal_trigger_frame=control.proximal.first_frame.tolist(),
                         proximal_peak_mm=control.proximal.peak_mm.tolist(),proximal_changed_frames=control.proximal.changes.tolist())
            if ring_limit:
                r.update(ring_reel_limit_mm=limits.tolist(),ring_trigger_frames=ring_limit.trigger_frames,
                         ring_limited_frames=ring_limit.modified.tolist())
            r['extra_second_path']=str(args.extra_second_path) if extra is not None else None
            if control.dorsal_teacher:
                control.dorsal_teacher.save(args.output)
                kind='ensemble_dorsal_ppo' if args.forecast_ppo else 'dorsal_tendon_lookahead_then_frozen_ppo'
                r.update(controller=kind,forecast_votes=control.dorsal_teacher.votes,
                         forecast_repeats=args.forecast_repeats,
                         proposal_worlds=args.dorsal_teacher,teacher_decisions=len(control.dorsal_teacher.examples),
                         teacher_through_beat=args.teacher_through_beat)
            r['frozen_reference_transfer']=bool(extra is not None and ck and weights.get('extra_second_hashes')!=extra_hashes)
            write(args.output/'evaluation.json',r)
            break
        counts=np.array(r['world_event_counts'])
        history.append(dict(batch=batch,seed=seed,start_events=r['start_count'],source=str(origin) if origin else None,
                            worlds=args.worlds,gravity_m_s2=gravity,frames=r['frames'],decisions=control.update(opt,rng),
                            successor_decisions=fallback.update(rank_opt,rng) if args.learn_all_stages else 0,
                            opening_decisions=opening.update(opening_opt,rng) if args.learn_all_stages else 0,
                            first=int(sum(counts>=2)),second=int(sum(counts>=3)),returned=int(sum(counts>=8)),
                            fresh_events=int((counts-r['start_count']).sum()),max_hold=control.max_hold.max(0).tolist()))
        history[-1].update(events_by_world=counts.tolist(),started_from_original_pinch=not conditional)
        if args.fresh_grip_laps:
            history[-1].update(starting_grip_reference_laps=t.opening_laps.tolist(),
                               started_from_original_pinch=bool((t.opening_laps==0).all()))
        if conditional:
            history[-1]['source_by_world']=[str(file) for file in (origins or [origin]*args.worlds)]
        else:
            history[-1].update(original_offsets_mm=t.reset_offsets.tolist(),
                               uninterrupted_loops_by_world=np.maximum(0,(counts-1)//7).tolist())
        if control.launch:
            history[-1].update(launch_decisions=control.launch.update(launch_opt,rng),launch_choices=control.launch.log,
                               practice_offsets=trial_centers is not None and not conditional)
        if control.first_tape:history[-1].update(first_tape_decisions=control.first_tape.update(first_opt,rng),
                                               first_tape_choices=control.first_tape.log)
        if control.loaded_handoff:history[-1].update(loaded_handoff_decisions=control.loaded_handoff.update(loaded_opt,rng),
                                                     loaded_handoff_choices=control.loaded_handoff.log)
        if args.cyclic_launch:history[-1]['cyclic_launches']=control.first_tape.cyclic_log
        if control.regrip:
            history[-1].update(return_grip_decisions=control.regrip.update(return_opt,rng),
                               return_grip_choices=control.regrip.log,**control.regrip.diagnostics())
        if control.tension_tracking:
            history[-1].update(tension_decisions=control.tension_tracking.update(tension_opt,rng),
                               tension_choices=control.tension_tracking.log)
        if control.return_specialist:
            history[-1].update(specialist_decisions=control.return_specialist.update(specialist_opt,rng),
                               max_deep_seat_frames=control.return_specialist.best_seat.tolist())
        if args.forecast_ppo:
            history[-1].update(forecast_decisions=forecast_agent.update(forecast_opt,rng),
                               forecast_votes=control.dorsal_teacher.votes)
        if control.opening_bank:
            history[-1].update(opening_bank_decisions=control.opening_bank.update(bank_opt,rng),
                               opening_bank_choices=control.opening_bank.log)
        if control.pinch_seat:
            history[-1].update(seat_decisions=control.pinch_seat.update(seat_opt,rng),seat_choices=control.pinch_seat.log,
                               seat_peak_mm=control.pinch_seat.seat.peak_mm.tolist())
        if control.reels:
            history[-1].update(reel_decisions=control.reels.update(reel_opt,rng),reel_peak_mm=control.reels.peak_mm,
                               reel_changed_frames=control.reels.changes[1:].tolist(),reel_early_decisions=control.reels.early_decisions)
        if control.receipt:
            start_count=r['start_count']
            # Count transitions actually crossed in this batch, including later laps.
            def new_events(event):
                by_world=np.maximum(0,(counts-event)//7+1)
                already=max(0,(start_count-event)//7+1)
                return int((by_world-already).sum())
            history[-1].update(thumb_decisions=control.receipt.update(receipt_opt,rng),thumb_choices=control.receipt.log,
                               thumb_pickups=int(sum(counts>=4)),little_releases=int(sum(counts>=5)),
                               palmar_carries=int(sum(counts>=6)),index_receipts=int(sum(counts>=7)),
                               new_thumb_pickups=new_events(4),new_little_releases=new_events(5),
                               new_palmar_carries=new_events(6),new_index_receipts=new_events(7))
        if control.donor_timing:
            history[-1].update(release_decisions=control.donor_timing.update(donor_opt,rng),donor_release_choices=control.donor_timing.log)
        if control.wrist_support:
            history[-1].update(wrist_decisions=control.wrist_support.update(wrist_opt,rng),wrist_support_choices=control.wrist_support.log,
                               corrected_wrist_frames=control.wrist_support.control.used.tolist(),
                               peak_wrist_mm=(1000.*control.wrist_support.control.peak).tolist())
        checkpoint=dict(hashes=hashes,training_backend=t.backend,ordered_contact_rows=args.ordered_contact_rows,ordered_limit_rows=args.ordered_limit_rows,ccd_tolerance=t.ccd_tolerance,support_surfaces=args.support_surfaces,relative_second=args.relative_second,policy=net.state_dict(),
                        extra_second_hashes=extra_hashes,
                        optimizer=opt.state_dict(),history=history,rng=json.dumps(rng.bit_generator.state),
                        torch_rng=torch.get_rng_state())
        if args.learn_all_stages:
            checkpoint.update(successor_policy=rank.state_dict(),successor_optimizer=rank_opt.state_dict(),
                              opening_policy=actor.state_dict(),opening_optimizer=opening_opt.state_dict())
        if control.approach_outcome:
            history[-1]['approach_scores']=control.approach_outcome.log
            checkpoint['approach_outcomes_sha256']=approach_hash
        if args.specialize_second:checkpoint['first_policy']=control.first_policy.state_dict()
        if control.wrist_support:
            checkpoint.update(wrist_support_policy=wrist_net.state_dict(),wrist_support_optimizer=wrist_opt.state_dict(),
                              wrist_target_mm=control.wrist_support.control.target.tolist())
        if control.donor_timing:
            checkpoint.update(donor_delay_policy=donor_net.state_dict(),donor_delay_optimizer=donor_opt.state_dict(),release_lags=lags.tolist())
        if control.reels:
            checkpoint.update(reel_policy=control.reels.net.state_dict(),reel_optimizer=reel_opt.state_dict(),
                              sense_dorsal_gaps=args.sense_dorsal_gaps)
            if args.correct_first_flight:checkpoint['first_flight_hash']=hashlib.sha256(flight.tobytes()).hexdigest()
        if control.launch:checkpoint.update(launch_policy=launch_net.state_dict(),launch_optimizer=launch_opt.state_dict(),
                                            learn_launch_rate=args.learn_launch_rate)
        if args.forecast_ppo:
            checkpoint.update(forecast_policy=forecast_net.state_dict(),forecast_optimizer=forecast_opt.state_dict(),
                              forecast_layout=[args.dorsal_teacher,args.forecast_repeats,args.teacher_through_beat],
                              receiver_timing=args.receiver_timing)
        if control.tension_tracking:
            checkpoint.update(tension_policy=tension_net.state_dict(),tension_optimizer=tension_opt.state_dict(),
                              tension_reference_hash=tension_hash)
        if control.return_specialist:
            checkpoint.update(return_specialist_policy=specialist_net.state_dict(),
                              return_specialist_optimizer=specialist_opt.state_dict(),return_specialist_source=specialist_hash)
        if prefix_hash:checkpoint['opening_winch_hash']=prefix_hash
        if t.backend=='xpbd':
            checkpoint.update(xpbd_iterations=args.xpbd_iterations,xpbd_unweighted_contacts=args.xpbd_unweighted_contacts)
        if control.regrip:
            checkpoint.update(return_grip_policy=return_net.state_dict(),return_grip_optimizer=return_opt.state_dict(),
                              return_reference_hash=return_hash)
        if control.opening_bank:
            checkpoint.update(opening_bank_policy=bank_net.state_dict(),opening_bank_optimizer=bank_opt.state_dict(),
                              opening_bank_hash=bank_hash)
        if control.pinch_seat:checkpoint.update(pinch_seat_policy=seat_net.state_dict(),pinch_seat_optimizer=seat_opt.state_dict())
        if control.receipt:checkpoint.update(receipt_policy=receipt_net.state_dict(),receipt_optimizer=receipt_opt.state_dict(),presentation_hash=presentation_hash,
                                             pickup_hash=pickup_hash,donor_hash=donor_hash,supported_thumb=args.supported_thumb)
        if control.first_tape:checkpoint.update(connected_policy=first_net.state_dict(),connected_optimizer=first_opt.state_dict(),
                                              connected_hash=guide_hash,release_hashes=release_hashes)
        if args.certified_flips:checkpoint['certified_flips_hash']=certified['digest']
        if control.loaded_handoff:checkpoint.update(loaded_handoff_policy=loaded_net.state_dict(),
                            loaded_handoff_optimizer=loaded_opt.state_dict(),loaded_handoff_hash=loaded_hash)
        if args.cyclic_launch:checkpoint['cyclic_reference_hash']=tension_hash
        save_checkpoint(torch,checkpoint,args.output/f'path_{batch:04d}.pt')
        write(args.output/'training.json',history)
        print(history[-1],flush=True)
        if args.validate_every and batch%args.validate_every==0:
            validate=args.output/f'validation_{batch:04d}'
            t.env.set_gravity_m_s2(9.81)
            t.landing_directory=None
            t.record_all_worlds()
            frozen_open=Coordination(torch,actor,False,opener['elites'],book)
            frozen_base=(Successor(torch,rank,False,frozen_open,book) if args.learn_all_stages else
                         ContactLimitedSuccessor(torch,rank,False,frozen_open,book,pinch_program=2,rate_mm=.5))
            frozen=PathControl(torch,net,False,frozen_base,paths,surfaces=control.surfaces,
                               relative_second=args.relative_second,extra_second=extra,ring_limit=ring_limit,
                               track_flight=args.track_second_flight,source_opening=control.source_opening)
            frozen.first_policy=control.first_policy
            if control.wrist_support:frozen.wrist_support=WristSupportPolicy(torch,wrist_net,False,t,args.wrist_support_guide)
            if control.donor_timing:frozen.donor_timing=DonorTiming(torch,donor_net,False,t,lags)
            frozen.opening_wrist_gain=control.opening_wrist_gain
            frozen.opening_motor_prefix=control.opening_motor_prefix
            frozen.proximal=control.proximal
            if args.forecast_ppo:
                frozen.dorsal_teacher=copy.copy(control.dorsal_teacher)
                frozen.dorsal_teacher.learner=Selector(torch,forecast_net,False)
            if control.regrip:frozen.regrip=RegripPolicy(torch,return_net,False,t,return_tapes,approach_tapes)
            if control.tension_tracking:frozen.tension_tracking=TensionTracking(torch,tension_net,False,t,tension_refs)
            if control.return_specialist:
                frozen.return_specialist=TensionTracking(torch,specialist_net,False,t,tension_refs,return_only=True,
                                                         local_recovery=control.return_specialist.local_recovery)
            if control.opening_bank:frozen.opening_bank=OpeningBank(torch,bank_net,False,t,args.opening_bank)
            if control.pinch_seat:frozen.pinch_seat=PinchSeatPolicy(torch,seat_net,False,t,args.connected_guide)
            if control.launch:frozen.launch=HandoffLaunch(torch,launch_net,t,launch_sources,control.second_paths,False)
            if args.certified_flips:
                frozen.first_tape=CertifiedFlips(torch,first_net,False,certified)
            elif control.first_tape:
                frozen.first_tape=FirstTape(torch,first_net,control.first_tape.tape,control.first_tape.joints,
                                            False,control.first_tape.release_examples)
            if control.approach_outcome:frozen.approach_outcome=copy.copy(control.approach_outcome)
            if args.cyclic_launch:frozen.first_tape.cyclic_paths=control.first_tape.cyclic_paths
            if control.loaded_handoff:frozen.loaded_handoff=LoadedHandoff(torch,loaded_net,False,t,args.loaded_handoff)
            if control.receipt:frozen.receipt=PalmarReceipt(torch,receipt_net,False,t,pickup,donor,args.supported_thumb,args.donor_presentation)
            if control.reels:frozen.reels=ReelCorrection(torch,t,book['entry'].shape[1],reel_sources,False,control.reels.net,
                                                        sense_gaps=args.sense_dorsal_gaps,second_only=control.reels.second_only,
                                                        first_flight=control.reels.first_flight)
            try:
                _,result=episode(torch,base,book,t,args.validation_seed,args.jitter_mm,args.horizon,args.loops,
                                 False,rolling=frozen,record=validate)
                result.update(checkpoint=batch,kind='fixed_validation_from_original_pinch',gravity_m_s2=9.81,
                              initial_offsets_mm=t.reset_offsets.tolist(),opening_wrist_gain=args.opening_wrist_gain,
                              opening_spool_ramp_substeps=args.opening_spool_ramp_substeps)
                if prefix_hash:
                    result.update(opening_winch_hash=prefix_hash,opening_winch_frames=len(frozen.opening_motor_prefix))
                if t.backend=='xpbd':
                    result.update(physics=t.env.physics_info,backend=t.backend,substeps=t.env.substeps,
                                  spool_ramp_substeps=args.spool_ramp_substeps)
                result['second_entry_choices']=frozen.entry_history
                if frozen.approach_outcome:
                    result.update(approach_scores=frozen.approach_outcome.log,approach_outcomes_sha256=approach_hash)
                if frozen.wrist_support:result['wrist_support_choices']=frozen.wrist_support.log
                if frozen.donor_timing:result['donor_release_choices']=frozen.donor_timing.log
                result['ccd_tolerance']=t.ccd_tolerance
                result['contact_yield_N']=args.contact_yield_n
                if args.fresh_grip_laps:
                    result.update(kind='fixed_validation_from_measured_opening_postures',
                                  starting_grip_reference_laps=t.opening_laps.tolist())
                if frozen.tension_tracking:result['tension_tracking_choices']=frozen.tension_tracking.log
                if frozen.return_specialist:
                    result.update(return_specialist_choices=frozen.return_specialist.log,
                                  max_deep_seat_frames=frozen.return_specialist.best_seat.tolist())
                if args.forecast_ppo:
                    result.update(controller='ensemble_dorsal_ppo',forecast_votes=frozen.dorsal_teacher.votes,
                                  proposal_worlds=args.dorsal_teacher,forecast_repeats=args.forecast_repeats)
                if frozen.regrip:result.update(return_grip_choices=frozen.regrip.log,**frozen.regrip.diagnostics())
                if frozen.opening_bank:result['opening_bank_choices']=frozen.opening_bank.log
                if frozen.launch:result['launch_choices']=frozen.launch.log
                if frozen.first_tape:result['first_tape_choices']=frozen.first_tape.log
                if frozen.loaded_handoff:result['loaded_handoff_choices']=frozen.loaded_handoff.log
                if args.cyclic_launch:result['cyclic_launches']=frozen.first_tape.cyclic_log
                if frozen.pinch_seat:result.update(seat_choices=frozen.pinch_seat.log,seat_peak_mm=frozen.pinch_seat.seat.peak_mm.tolist())
                if frozen.receipt:result['thumb_receipt_choices']=frozen.receipt.log
                if frozen.reels:result.update(reel_peak_mm=frozen.reels.peak_mm,reel_changed_frames=frozen.reels.changes[1:].tolist(),
                                             reel_early_decisions=frozen.reels.early_decisions)
                write(validate/'evaluation.json',result)
            finally:
                del t.all_frames
                t.landing_directory=args.output/'training_boundaries'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('screen','train','evaluate'))
    for key in ('base','opening','successor','recording','first-path','second-path','boundary','output'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--reel-residual',action='store_true',help='Freeze the guide PPO and train continuous dorsal finger and wrist spool adjustments')
    parser.add_argument('--handoff-launch',action='store_true',help='Select a second-beat tendon waveform, wrist offset and release delay from measured arrival motion')
    parser.add_argument('--learn-launch-rate',action='store_true',help='Also let PPO select a 4 mm per control frame limit on all 38 second-beat winches')
    parser.add_argument('--connected-guide',type=Path,help='Initialize outward PPO from a measured unbroken two-beat demonstration')
    parser.add_argument('--certified-flips',type=Path,help='Learn spool options for both outward beats at live handoffs using a second audited training episode')
    parser.add_argument('--loaded-handoff',type=Path,help='Learn when to brake a loaded donor grip and present it to the thumb using these measured-hand waypoints')
    parser.add_argument('--correct-first-flight',action='store_true',help='Allow PPO to adjust seven differential reel pairs after the first flip guide using observed coin pose errors')
    parser.add_argument('--from-connected-origin',action='store_true',help='Evaluate from the physical original coin offset of the connected training example')
    parser.add_argument('--paired-origin-radii-mm',type=float,nargs='+',help='Evaluate equal groups around the certified origin along the same sampled directions at each offset width')
    parser.add_argument('--practice-frames',type=int,default=0,help='Limit only the duration of intermediate practice; intact rollouts keep the full horizon')
    parser.add_argument('--practice-launch-offsets',action='store_true',help='Interleave fresh physical starts around the two training offsets that led to accepted second beats')
    parser.add_argument('--capture-opening-spools',action='store_true',help='Include unbroken physical spool history in new first-catch training snapshots')
    parser.add_argument('--capture-intact-spools',action='store_true',help='Save uninterrupted spools from the original physical reset through later verified training handoffs')
    parser.add_argument('--capture-practice-spools',action='store_true',help='Save each practiced handoff with its parent snapshot and the spool commands since restoration')
    parser.add_argument('--guide-through',choices=HANDOFFS[2:],default='out_RF_LF',
                        help='Last audited handoff offered to the PPO as a spool action in --certified-flips')
    parser.add_argument('--sense-dorsal-gaps',action='store_true',help='Observe clearance and closing speed of each digit; update the reel action on fast approach')
    parser.add_argument('--source-opening',action='store_true',
                        help='Use the frozen PPO that generated the reference grips until an actual middle/ring catch')
    parser.add_argument('--approach-outcomes',type=Path,help='Measure receiver geometry and two-frame motion and shape first-beat PPO credit at three pre-release ages')
    parser.add_argument('--ordered-contact-rows',action='store_true',help='Allocate dense MuJoCo Warp contact rows by geometry pair and depth on the GPU')
    parser.add_argument('--ordered-limit-rows',action='store_true',help='Also allocate active limits by model joint order in the dense GPU solver')
    parser.add_argument('--vbd-convex-contacts',action='store_true',help='Use convex hulls for VBD mesh collision shapes')
    parser.add_argument('--backend',choices=('mujoco-warp','vbd','xpbd'),default='mujoco-warp',
                        help='Newton dynamics backend for both hand and coin; native solvers run from the original opening')
    parser.add_argument('--xpbd-iterations',type=int,default=2)
    parser.add_argument('--xpbd-unweighted-contacts',action='store_true',help='Disable contact-count weighting for native XPBD')
    parser.add_argument('--opening-winch-recording',type=Path,help='Take the initial winch targets from an uninterrupted physical rollout')
    parser.add_argument('--opening-winch-frames',type=int,default=0)
    parser.add_argument('--substeps',type=int,default=32,help='Physics steps per 1/30 s control frame; dwell times in seconds are preserved')
    parser.add_argument('--initial-path',type=Path,help='Initialize only the winch-path head before joint training')
    parser.add_argument('--updates',type=int,default=12)
    parser.add_argument('--worlds',type=int,default=16)
    parser.add_argument('--seed',required=True,type=int)
    parser.add_argument('--loops',type=int,default=3)
    parser.add_argument('--horizon',type=int,default=600)
    parser.add_argument('--jitter-mm',type=float,default=.4)
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--spool-ramp-substeps',type=int,default=0,help='Linear winch retargeting after the initial pinch, in physics ticks')
    parser.add_argument('--opening-spool-ramp-substeps',type=int,default=0,help='Linear winch retargeting within the initial pinch, in physics ticks')
    parser.add_argument('--opening-wrist-gain',type=float,default=1.,help='Scale the four wrist spools during initial capture; restore their full range over six frames')
    parser.add_argument('--paired-spool-ramps',nargs='+',type=int,help='Freeze the policy and compare durations on identical coin offsets')
    parser.add_argument('--relative-second',action='store_true',help='Learn the duration of entry-relative spool motion at the middle/ring handoff')
    parser.add_argument('--extra-second-path',type=Path,help='Select between two physically validated second beats from the actual incoming grip')
    parser.add_argument('--specialize-second',action='store_true',help='Keep the trained opening, first beat and later action heads fixed while training the second beat')
    parser.add_argument('--conditional-grips',type=Path,nargs='+',help='Evaluate frozen actions separately on equal numbers of real training grips at the same frame')
    parser.add_argument('--track-second-flight',action='store_true',help='Shape second-beat PPO reward using measured roll, lateral travel and height before opposed contact')
    parser.add_argument('--ring-reel-limit-mm',nargs='+',type=int,help='Per-frame limit on the ring distal tendon pair at donor release; multiple limits compare matched starts')
    parser.add_argument('--ring-at-wrist-release',action='store_true',help='Require the wrist flexor to pay out while the wrist extensor takes up before easing the ring pair')
    parser.add_argument('--proximal-gains',nargs='+',type=int,help='Receiving MCP recoil through antagonist spools; compare integer gains on matched starts')
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--gravity',type=float,default=9.81,help='Physical acceleration in metres per second squared')
    parser.add_argument('--gravity-curriculum',action='store_true',help='Raise gravity in fresh rollouts up to Earth gravity')
    parser.add_argument('--support-surfaces',action='store_true',help='Offer contact-aware elevation and opposing closure through the physical spools')
    parser.add_argument('--learn-all-stages',action='store_true',help='Jointly train the later handoff PPO and the physical winch-path PPO')
    parser.add_argument('--landing-banks',nargs='+',type=Path,help='Measured Newton training grips for interleaved practice')
    parser.add_argument('--validate-every',type=int,default=0,help='Freeze and evaluate every N updates from intact independent starts at Earth gravity')
    parser.add_argument('--validation-seed',type=int,default=81452736)
    parser.add_argument('--thumb-pickup',type=Path,help='Learn thumb preparation and coordinated loaded ring/little transport from a measured shared-load pickup')
    parser.add_argument('--ready-donor',type=Path,help='Shape the second landing using a measured ring/little pose that led to a thumb pickup')
    parser.add_argument('--supported-thumb',action='store_true',help='Learn sustained donor support and close the thumb against the measured coin surface')
    parser.add_argument('--donor-presentation',type=Path,help='Let PPO select a physically tested coupled donor and thumb path at an actual ring/little receipt')
    parser.add_argument('--seat-pinch',action='store_true',help='Learn how to align the two loaded pads before a dorsal flip using measured coin position')
    parser.add_argument('--opening-bank',type=Path,help='Learn which measured first flip to use from the observed opening coin pose')
    parser.add_argument('--return-grip',action='store_true',help='Learn receiver preparation and opposed FF/MF capture during palmar return')
    parser.add_argument('--receipt-example',type=Path,help='Test an observed thumb pickup from its original coin placement without restoring an intermediate grip')
    parser.add_argument('--two-flip-recording',type=Path,help='Use a measured two-flip roll-in from its own original placement before the thumb example')
    parser.add_argument('--dorsal-teacher',type=int,default=0,help='Collect physical release corrections using this many Newton proposal worlds and one uninterrupted execution world')
    parser.add_argument('--teacher-through-beat',type=int,choices=(1,2),default=2,help='Return control to the frozen PPO after the first or second measured dorsal receipt')
    parser.add_argument('--forecast-repeats',type=int,default=1,help='Independent physics copies for each identical proposed release action')
    parser.add_argument('--forecast-ppo',action='store_true',help='Use on-policy PPO to rank the predicted releases in an uninterrupted execution world')
    parser.add_argument('--receiver-timing',action='store_true',help='Compare early and late receiving-finger strokes using Newton surface clearance and approach speed')
    parser.add_argument('--donor-release-reference',type=Path,help='Learn donor winch timing from live contacts on each dorsal transfer')
    parser.add_argument('--wrist-support-guide',type=Path,help='Learn wrist winch tilt during a loaded palm-side return to a measured grip')
    parser.add_argument('--tension-tracking',action='store_true',help='Learn spool corrections that reproduce distal tension at the observed joint angles throughout the loop')
    parser.add_argument('--ccd-tolerance',type=float,help='MuJoCo Warp convex collision tolerance in metres')
    parser.add_argument('--contact-yield-n',type=float,default=0.,
                        help='Pay out taut finger cables at four-substep intervals above this measured digit load (N)')
    parser.add_argument('--fresh-grip-laps',type=int,nargs='+',
                        help='Start independent whole episodes at the specified stationary FF/MF grasps, zero for the nominal hand')
    parser.add_argument('--cyclic-launch',action='store_true',
                        help='Register first-beat winches to the actual FF/MF grasp at the start of every lap')
    parser.add_argument('--return-specialist',type=Path,help='Use a Newton PPO recovery skill at the real palm-side index receipt')
    parser.add_argument('--release-examples',type=Path,nargs=2,help='Two audited first-flip trajectories offered to the PPO opening selector')
    parser.add_argument('--prime-thumb-from',type=Path,help='Initialize thumb receipt at a measured successful grip before on-policy training')
    args=parser.parse_args()
    if args.ordered_limit_rows and not args.ordered_contact_rows:
        parser.error('Joint limit ordering requires --ordered-contact-rows')
    if args.ordered_contact_rows and args.backend!='mujoco-warp':
        parser.error('Ordered contact rows require the dense MuJoCo Warp solver')
    if args.cyclic_launch and (not args.connected_guide or not args.learn_all_stages or args.dorsal_teacher
                               or args.opening_bank or args.tension_tracking):
        parser.error('Train the cyclic first-flip selector with its connected guide and whole-hand fallback')
    if args.fresh_grip_laps and (min(args.fresh_grip_laps)<0 or args.worlds%len(args.fresh_grip_laps)
            or args.conditional_grips or args.from_connected_origin or args.practice_launch_offsets or args.dorsal_teacher):
        parser.error('Use balanced fresh FF/MF starts, with a free coin perturbation and no restored boundary or lookahead')
    if not np.isfinite(args.contact_yield_n) or args.contact_yield_n<0:
        parser.error('Choose a nonnegative finite contact load')
    if args.capture_practice_spools and (args.mode!='train' or args.donor_release_reference or args.spool_ramp_substeps
            or args.opening_spool_ramp_substeps or args.paired_spool_ramps or args.contact_yield_n or args.dorsal_teacher):
        parser.error('Practice tapes record a single applied command per frame in training')
    if args.donor_release_reference and (args.mode=='screen' or args.substeps!=32 or args.contact_yield_n
            or args.spool_ramp_substeps or args.opening_spool_ramp_substeps or args.paired_spool_ramps
            or args.dorsal_teacher or args.capture_opening_spools or args.capture_intact_spools):
        parser.error('Learn timed releases at 32 substeps with direct reel commands and interval-resolved recordings')
    if args.contact_yield_n and (args.spool_ramp_substeps or args.paired_spool_ramps or
                                 args.opening_spool_ramp_substeps or args.dorsal_teacher):
        parser.error('Fast tactile payout requires directly commanded reels and matched physical rollouts')
    if args.return_specialist and (not args.connected_guide or args.backend!='mujoco-warp'
                                    or not args.learn_all_stages or args.mode=='screen'):
        parser.error('Use the local recovery weights within the complete Newton winch policy')
    if args.tension_tracking and (not args.connected_guide or args.backend!='mujoco-warp' or args.dorsal_teacher
                                 or not args.learn_all_stages or args.mode=='screen'):
        parser.error('Use the whole-cycle MuJoCo Warp controller with its connected dorsal reference for tension tracking')
    if args.receiver_timing and (args.forecast_repeats<1 or args.dorsal_teacher//args.forecast_repeats<6):
        parser.error('Receiver timing requires at least six separate tendon programs per decision')
    if ((args.forecast_ppo or args.forecast_repeats!=1) and not args.dorsal_teacher
            or args.forecast_repeats<1 or args.dorsal_teacher and (args.dorsal_teacher%args.forecast_repeats
            or args.dorsal_teacher//args.forecast_repeats<5)):
        parser.error('Use equal replica counts and at least five distinct commands per forecast')
    if args.teacher_through_beat==1 and not args.dorsal_teacher:
        parser.error('Select the physical release teacher to specify its last beat')
    if args.release_examples and (not args.connected_guide or args.mode=='screen' or args.dorsal_teacher or args.opening_bank):
        parser.error('Learn and evaluate the release actions with the connected first-flip policy')
    if args.dorsal_teacher and (args.dorsal_teacher<5 or (args.mode!='evaluate' and not (args.forecast_ppo and args.mode=='train')) or not args.connected_guide or
                                args.backend!='mujoco-warp' or args.worlds!=1 or args.conditional_grips
                                or args.receipt_example or args.opening_bank or args.substeps!=32):
        parser.error('Dorsal teaching uses one intact MuJoCo Warp world and at least five separate proposal worlds')
    if args.two_flip_recording and not args.receipt_example:
        parser.error('Use a qualified thumb example after the recorded two-flip opening')
    if args.receipt_example and (args.mode!='evaluate' or not args.supported_thumb or args.conditional_grips or
                                 args.from_connected_origin or args.practice_launch_offsets or args.opening_bank):
        parser.error('Re-integrate the demonstrated receipt with a single original placement and the supported thumb policy')
    if args.return_grip and (args.backend!='mujoco-warp' or not args.learn_all_stages or args.mode=='screen'):
        parser.error('Use the whole-cycle MuJoCo Warp policy to learn and verify return grips')
    if args.opening_bank and (not args.connected_guide or args.substeps!=32 or args.backend!='mujoco-warp' or args.mode=='screen'):
        parser.error('The captured opening library requires the connected MuJoCo Warp policy at 32 substeps')
    if args.thumb_pickup and (not args.connected_guide or args.backend!='mujoco-warp' or args.mode=='screen'):
        parser.error('Use the complete connected winch policy on MuJoCo Warp for learned thumb receipt')
    if args.ready_donor and not args.thumb_pickup:parser.error('A return-ready donor requires the thumb receipt policy')
    if args.supported_thumb and not args.ready_donor:parser.error('Supported thumb receipt uses the measured donor and pickup poses')
    if args.seat_pinch and not args.connected_guide:parser.error('Initial pinch seating needs a connected physical flip recording')
    if args.prime_thumb_from and (args.mode!='train' or not args.supported_thumb or not args.weights):
        parser.error('Thumb initialization needs training of the complete supported policy from a checkpoint')
    if args.connected_guide and not args.handoff_launch:parser.error('A connected demonstration needs the measured handoff action policy')
    if args.paired_origin_radii_mm and (not args.from_connected_origin or not args.certified_flips or args.mode!='evaluate'):
        parser.error('Use paired origin offsets for a frozen evaluation of the certified two-beat PPO')
    if args.guide_through!='out_RF_LF' and (not args.certified_flips or args.loaded_handoff):
        parser.error('Use a verified continuous reference and give its PPO selector control during the return')
    if args.loaded_handoff and (not args.certified_flips or not args.supported_thumb or not args.thumb_pickup):
        parser.error('Loaded handoff learning requires certified flips and the supported thumb receipt reward')
    if args.correct_first_flight and not (args.certified_flips and args.reel_residual):
        parser.error('First-flip feedback requires a measured two-beat guide and a continuous reel policy')
    if args.certified_flips and (not args.connected_guide or not args.learn_all_stages or args.backend!='mujoco-warp'
            or args.release_examples or args.cyclic_launch or args.dorsal_teacher or args.receipt_example or args.opening_bank
            or args.fresh_grip_laps or args.practice_launch_offsets or not args.weights):
        parser.error('Use the full MuJoCo Warp PPO checkpoint with one outward program selector for certified flips')
    if args.from_connected_origin and (args.mode!='evaluate' or not args.connected_guide or args.conditional_grips or
                                      args.paired_spool_ramps or args.proximal_gains or args.ring_reel_limit_mm):
        parser.error('Use one independent frozen opening-origin protocol at a time')
    if args.practice_frames<0:parser.error('Practice length must be nonnegative')
    if args.learn_launch_rate and (not args.handoff_launch or args.donor_release_reference or args.dorsal_teacher or args.receipt_example or args.opening_bank):
        parser.error('Learning the launch rate requires second-beat control by the launch policy')
    if args.donor_presentation and (not args.supported_thumb or not args.learn_all_stages or args.prime_thumb_from or args.receipt_example):
        parser.error('Learn the coordinated donor path in the all-stage supported thumb policy')
    if args.handoff_launch and (not args.specialize_second or not args.extra_second_path or args.mode=='screen'):
        parser.error('Handoff selection requires both measured second beats and a frozen first-beat policy')
    if args.practice_launch_offsets and (args.mode!='train' or not args.handoff_launch or not args.landing_banks):
        parser.error('Use launch-offset practice with training on measured handoff boundaries')
    if args.sense_dorsal_gaps and not args.reel_residual:parser.error('Dorsal gap observations belong to the continuous reel policy')
    if args.proximal_gains and (min(args.proximal_gains)<0 or
            (len(args.proximal_gains)>1 and (args.mode!='evaluate' or args.paired_spool_ramps or args.ring_reel_limit_mm or args.conditional_grips))):
        parser.error('Compare nonnegative proximal gains on matched fresh starts with the policy frozen')
    if args.reel_residual and (not args.weights or not args.learn_all_stages or args.mode=='screen'):
        parser.error('Continuous reel control requires a complete guide checkpoint supplied via --weights')
    if args.source_opening and (args.mode!='evaluate' or not args.learn_all_stages or args.conditional_grips):
        parser.error('Compare the source opening from a fresh reset with a frozen whole-cycle checkpoint')
    if args.backend!='mujoco-warp' and (args.conditional_grips or args.landing_banks):
        parser.error('Native solvers roll out from the opening. Saved intermediate states use MuJoCo Warp solver history.')
    if (args.opening_winch_recording is None)!=(args.opening_winch_frames==0) or args.opening_winch_frames<0:
        parser.error('Supply an opening recording with a positive number of initial target frames')
    if min(args.worlds,args.loops,args.horizon,args.updates)<1 or args.jitter_mm<0 or not np.isfinite(args.jitter_mm):
        parser.error('Positive world count and horizon and nonnegative finite perturbations are required')
    if args.record and args.mode=='train':parser.error('Record a frozen policy or a screen')
    if args.initial_path and args.mode!='train':parser.error('--initial-path is a training initializer')
    if args.specialize_second and (not args.learn_all_stages or (args.mode=='train' and not args.weights)):
        parser.error('Second-beat specialization starts with the complete trained checkpoint supplied via --weights')
    if args.track_second_flight and not args.specialize_second:parser.error('Flight tracking is a reward for second-beat specialization')
    if args.conditional_grips and (args.mode!='evaluate' or args.record or args.paired_spool_ramps or
            args.worlds%len(args.conditional_grips) or (args.ring_reel_limit_mm and len(args.ring_reel_limit_mm)>1)):
        parser.error('Frozen conditional evaluation needs equal trials per grip and its separate conditional output')
    if args.substeps<4 or args.substeps%4:parser.error('Use a multiple of four physics steps per control frame')
    if not 0<=args.spool_ramp_substeps<=args.substeps:parser.error('A spool ramp must fit within one control frame')
    if not 0<=args.opening_spool_ramp_substeps<=args.substeps or not 0<=args.opening_wrist_gain<=1:
        parser.error('Choose an opening ramp within one control interval and a wrist spool gain between zero and one')
    if args.ring_reel_limit_mm and (min(args.ring_reel_limit_mm)<0 or
            (len(args.ring_reel_limit_mm)>1 and (args.mode!='evaluate' or args.paired_spool_ramps))):
        parser.error('Use nonnegative ring spool limits; a paired comparison needs frozen evaluation and one varied factor')
    if args.ring_at_wrist_release and not args.ring_reel_limit_mm:parser.error('Choose a ring spool limit for the wrist-triggered test')
    if args.paired_spool_ramps and (args.mode!='evaluate' or args.spool_ramp_substeps or
                                    any(not 0<=k<=args.substeps for k in args.paired_spool_ramps)):
        parser.error('Paired ramps require frozen evaluation with durations within one control frame')
    if args.gravity_curriculum and args.mode!='train':parser.error('A gravity curriculum applies only during training')
    if args.validate_every<0 or (args.validate_every and args.mode!='train'):parser.error('Use a nonnegative training validation interval')
    if not np.isfinite(args.gravity) or args.gravity<0:parser.error('Use finite nonnegative gravity')
    run(args)
