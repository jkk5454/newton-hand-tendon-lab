"""Follow observed tendon tension through the physical winches in a new contact state."""
import json
from types import SimpleNamespace

import numpy as np
import warp as wp

from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from transmission import delivered, span


@wp.func
def inverse_stroke(target: float, preferred: float, dl: float, bend: float, limit: float,
                   x: float, y: float, z: float, params: wp.array[float]):
    eta=wp.exp(-params[1]*(params[2]+params[3]*bend))
    center=(target/eta-params[8])/params[0]+params[4]-dl
    width=params[5]+params[6]/params[0]
    lo=wp.max(-params[10],x-limit)
    hi=wp.min(params[10],x+limit)
    best=wp.clamp(preferred,lo,hi)
    loss=float(1.e6)
    # Evaluate the play and Dahl states on both sides of the inverse estimate.
    # Only the plant subsequently commits a new hysteresis state.
    for i in range(21):
        u=center+width*float(i-8)/8.0
        if i==17:
            u=preferred
        elif i==18:
            u=x
        elif i==19:
            u=lo
        elif i==20:
            u=hi
        u=wp.clamp(u,lo,hi)
        achieved=delivered(u,dl,bend,params,x,y,z)[3]
        cost=wp.abs(achieved-target)+1.5*wp.abs(u-preferred)+0.5*wp.abs(u-x)
        if cost<loss:
            loss=cost
            best=u
    return best


@wp.func
def tension_stroke(w: int, c: int, q: wp.array[float], coords: wp.array3d[int], params: wp.array[float],
                   geometry: wp.array2d[float], radii: wp.array[float], history: wp.array3d[float],
                   target: wp.array2d[float], prefer: wp.array2d[float], limits: wp.array[float],
                   take_up_slack: bool):
    pair=c//2
    a,b=coords[w,pair,0],coords[w,pair,1]
    qa=q[a]
    qb=float(0)
    r=radii[pair]
    sign=1.-2.*float(c%2)
    delta=-sign*r*qa
    if b>=0:
        qb=q[b]
        if c%2==0:
            delta=span(qa,geometry[pair,0],geometry[pair,1],r)[0]+span(qb,geometry[pair,1],geometry[pair,2],r)[0]
        else:
            delta=r*(qa+qb)
    x, y, z = history[w,c,0], history[w,c,1], history[w,c,2]
    tension = wp.clamp(target[w,c], 0., params[9])
    if take_up_slack and tension > 1.e-6:
        most = wp.min(params[10], x + limits[w])
        bend = wp.abs(qa) + wp.abs(qb)
        current = delivered(x, delta, bend, params, x, y, z)[3]
        reachable = delivered(most, delta, bend, params, x, y, z)[3]
        # Neither holding nor a full winding step transmits force yet. Keep moving
        # within the slew bound through geometric slack, play and breakaway friction.
        if current <= 1.e-6 and reachable <= 1.e-6:
            return most
    return inverse_stroke(tension, prefer[w,c], delta, wp.abs(qa)+wp.abs(qb), limits[w], x, y, z, params)


@wp.kernel
def invert_tensions(q: wp.array[float], coords: wp.array3d[int], params: wp.array[float],
                    geometry: wp.array2d[float], radii: wp.array[float], history: wp.array3d[float],
                    target: wp.array2d[float], prefer: wp.array2d[float], limits: wp.array[float],
                    output: wp.array2d[float]):
    w,c=wp.tid()
    output[w,c]=tension_stroke(w,c,q,coords,params,geometry,radii,history,target,prefer,limits,False)


@wp.kernel
def invert_tensions_with_takeup(q: wp.array[float], coords: wp.array3d[int], params: wp.array[float],
                    geometry: wp.array2d[float], radii: wp.array[float], history: wp.array3d[float],
                    target: wp.array2d[float], prefer: wp.array2d[float], limits: wp.array[float],
                    output: wp.array2d[float]):
    w,c=wp.tid()
    output[w,c]=tension_stroke(w,c,q,coords,params,geometry,radii,history,target,prefer,limits,True)


EVENTS=('initial_FF_MF','out_MF_RF','out_RF_LF','thumb_pickup','little_release','palmar_carry','index_receives','return_FF_MF')


class LittleFingerTension:
    """Interpret the distal little-finger reel pair as force requests during the second dorsal beat."""
    def __init__(self, env):
        self.pair=[env.drive.labels.index('LF2_LF1_'+side) for side in ('flex','extend')]
        if self.pair[0]%2 or self.pair[1]!=self.pair[0]+1:
            raise ValueError('The distal little-finger antagonist reels must belong to the same transmission')
        self.env=env
        n=env.n
        self.target=np.zeros((n,len(env.drive.labels)),np.float32)
        self.device_target,self.preferred,self.output=[wp.zeros(self.target.shape,device=env.model.device) for _ in range(3)]
        self.limits=wp.array(np.full(n,.006,np.float32),device=env.model.device)
        self.frames=np.zeros(n,int)
        self.requested=np.zeros((n,2))
        self.delivered=np.zeros((n,2))

    @staticmethod
    def newtons(actions):
        # Neutral actions request the flexor and extensor tensions of the measured contact trial.
        return np.clip([.1,1.5]+np.tanh(actions)*[2.9,2.],0.,3.)

    def apply(self, commands, held, active):
        if not np.any(active):
            return
        ix=np.ix_(active,self.pair)
        self.target[ix]=self.newtons(held[ix])
        self.device_target.assign(self.target)
        self.preferred.assign(commands)
        e=self.env
        d=e.drive
        wp.launch(invert_tensions_with_takeup,dim=self.target.shape,device=e.model.device,
                  inputs=[e.state.joint_q,d.coords,d.config,d.geom,d.rad,d.history,self.device_target,
                          self.preferred,self.limits,self.output])
        commands[ix]=self.output.numpy()[ix]
        self.frames+=active
        self.requested[active]+=self.target[ix]

    def measure(self, active):
        if np.any(active):
            self.delivered[active]+=self.env.drive.tension.numpy()[np.ix_(active,self.pair)]

    def report(self):
        denominator=np.maximum(self.frames,1)[:,None]
        return dict(frames=self.frames.tolist(),channels=self.pair,
                    mean_requested_flex_ext_N=(self.requested/denominator).tolist(),
                    mean_frame_end_flex_ext_N=(self.delivered/denominator).tolist())


class TensionReferences:
    @staticmethod
    def samples(task,folder):
        frames=json.loads((folder/'frames.json').read_text())
        with np.load(folder/'rollout.npz') as z:
            if z['cable_labels'].tolist()!=task.env.drive.labels or z['hand_joints'].tolist()!=task.names:
                raise ValueError('Tension reference needs the same hand and cable ordering')
            sample={k:z[k] for k in ('tendon_N','motor_m','q_rad','qd_rad_s')}
        sample['pose']=np.array([r['center_palm_mm']+r['axis_palm'] for r in frames])
        sample['load']=np.log1p(np.array([r['loads'][:5] for r in frames])/.08)
        if any(len(a)!=len(frames) or not np.isfinite(a).all() for a in sample.values()):
            raise ValueError('Reference telemetry has missing frames or nonfinite values')
        return sample,frames

    @classmethod
    def local_recovery(cls,task,folder):
        """Only the measured approach to a new grip, including its seven-frame dwell."""
        info=json.loads((folder/'evaluation.json').read_text())
        audit=json.loads((folder/'audit.json').read_text())
        if (info.get('controller')!='conditional_local_grip' or info.get('backend')!=task.backend
                or not info['conditional'] or info['first_sample_eligible'] or info['gravity']!=9.81
                or info['certified_loops']!=0 or not audit['conditional'] or audit['certified_loops']!=0):
            raise ValueError('Use a free Newton local regrip from an initially ineligible observation')
        sample,frames=cls.samples(task,folder)
        end=info['first_grip_frame']
        if (not 7<=end<=len(frames) or audit['events']!=[dict(event='local_FF_MF',frame=end)]
                or frames[0]['local_grip_frames']!=0
                or [r['local_grip_frames'] for r in frames[end-7:end]]!=list(range(1,8))):
            raise ValueError('Local grip needs the first measured seven-frame hold')
        return {k:v[:end] for k,v in sample.items()}

    def __init__(self,task,folders):
        self.paths=[[] for _ in EVENTS]
        for folder in folders:
            audit=json.loads((folder/'audit.json').read_text())
            sample,frames=self.samples(task,folder)
            previous=0
            for j,event in enumerate(audit['events']):
                phase=0 if j==0 else (j-1)%7+1
                if event['event']!=EVENTS[phase]:
                    raise ValueError('Use only ordered, measured whole-hand events')
                last=int(event['frame'])
                if last<=previous or last>len(frames):raise ValueError('Invalid reference frame interval')
                self.paths[phase].append({k:v[max(previous-1,0):last] for k,v in sample.items()})
                previous=last
        if any(not group for group in self.paths):
            raise ValueError('Provide a complete return reference and a measured dorsal reference')

    @staticmethod
    def distance(path,idx,pose,joints,loads):
        ref=path['pose'][idx]
        position=np.linalg.norm((ref[:,:3]-pose[:3])/[14.,12.,10.],axis=1)
        plane=1.-np.abs(ref[:,3:]@pose[3:]).clip(0.,1.)
        joint=np.abs(path['q_rad'][idx]-joints).mean(axis=1)
        load=np.abs(path['load'][idx]-np.log1p(loads/.08)).mean(axis=1)
        return position+2.*plane+1.5*joint+.25*load


class TensionTracking(Selector):
    """PPO picks a force tracking law. All actions sent to the plant remain motor lengths."""
    options=5
    extra_features=4

    def __init__(self,torch,net,training,task,references,*,return_only=False,local_recovery=None):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.references=references
        self.return_only=return_only
        self.local_recovery=local_recovery
        self.return_paths=references.paths[7] if local_recovery is None else [*references.paths[7],local_recovery]
        n=task.env.n
        self.force=wp.zeros((n,38))
        self.prefer=wp.zeros_like(self.force)
        self.output=wp.zeros_like(self.force)
        self.limit=wp.zeros(n)
        self.reset(task)

    def reset(self,task):
        n=task.env.n
        self.count=np.full(n,-1)
        self.path=np.zeros(n,int)
        self.index=np.zeros(n,int)
        self.next_choice=np.zeros(n,int)
        self.option=np.zeros(n,int)
        self.seat_dwell=np.zeros(n,int)
        self.best_seat=np.zeros(n,int)
        self.seat_awarded=np.zeros(n,bool)
        self.seat_reward=np.zeros(n)
        self.entry_potential=np.zeros(n)
        self.previous_return=np.full(n,-1)
        self.log=[[] for _ in range(n)]
        self.records.clear()

    def measure_seat(self,t,p,before,live):
        from coin_winch_return_grip import supported_opposition
        returning=live & (before>0) & ((before-1)%7==6)
        opposed,shared=supported_opposition(t.env)
        seated=returning & p.valid & shared & (opposed>=.012) & (np.abs(t.env.s[:,0,4])>.55)
        self.seat_dwell=np.where(seated,self.seat_dwell+1,0)
        self.best_seat=np.maximum(self.best_seat,self.seat_dwell)
        self.seat_awarded &= returning
        new=(self.seat_dwell>=4)&~self.seat_awarded
        self.seat_awarded |= new
        self.seat_reward=2.*new+.15*returning*p.valid*shared*np.minimum(1.,opposed/.05)*np.abs(t.env.s[:,0,4])
        if self.local_recovery is not None:
            value=self.approach_value(t.env)
            continuing=returning&(before==self.previous_return)
            self.seat_reward+=np.where(continuing,4.*(np.where(p.valid,value,0.)-self.entry_potential),0.)
            self.entry_potential=value
            self.previous_return=np.where(returning,before,-1)

    def approach_value(self,env):
        """Approach the measured entry while the index shares the load with thumb or middle."""
        entry=self.local_recovery['pose'][0]
        pose=env.s[:,0,:6]
        distance=np.linalg.norm(pose[:,:3]-entry[:3],axis=1)
        plane=np.clip(np.abs(pose[:,3:]@entry[3:]),0.,1.)
        bits=env.bits[:,0,:,0]
        shared=(((bits&1)!=0)&((bits&18)!=0)).mean(axis=1)
        return np.minimum(1.,4.*shared)*np.exp(-distance/30.)*(.35+.65*plane)

    def locate(self,t,p,w):
        stage=p.stage[w]
        paths=self.return_paths if stage==7 else self.references.paths[stage]
        pose=np.r_[p.origin[w],p.face[w]] if t.frame==0 else t.env.s[w,0,:6]
        query=(pose,t.live_q[w],t.env.load[w,:5])
        if p.count[w]!=self.count[w]:
            candidates=[]
            for i,path in enumerate(paths):
                if stage==0:idx=np.array([0])
                elif self.return_only:idx=np.arange(len(path['pose']))
                else:idx=np.arange(min(8,len(path['pose'])))
                cost=self.references.distance(path,idx,*query)
                if not self.return_only:cost+=.10*idx
                j=cost.argmin()
                if path is self.local_recovery and cost[j]>=1.25:continue
                candidates.append((cost[j],i,int(idx[j])))
            _,self.path[w],self.index[w]=min(candidates)
            self.count[w]=p.count[w]
            self.next_choice[w]=t.frame
        else:
            path=paths[self.path[w]]
            idx=np.unique(np.minimum(self.index[w]+np.array([0,1,2]),len(path['pose'])-1))
            cost=self.references.distance(path,idx,*query)+.45*np.abs(idx-self.index[w]-1)
            self.index[w]=idx[cost.argmin()]
            if self.local_recovery is not None and stage==7 and self.path[w]!=len(paths)-1:
                # Switch to the Newton demonstration only at a compatible physical entry.
                tip=self.local_recovery
                j=np.arange(min(4,len(tip['pose'])))
                d=self.references.distance(tip,j,*query)
                best=d.argmin()
                if d[best]<1.25 and d[best]+.15<self.references.distance(path,[self.index[w]],*query)[0]:
                    self.path[w],self.index[w]=len(paths)-1,j[best]
        path=paths[self.path[w]]
        return path,min(self.index[w]+int(stage!=0),len(path['pose'])-1)

    def apply(self,t,p,baseline,live,forced=None):
        active=np.flatnonzero(live & (p.stage==7)) if self.return_only else np.flatnonzero(live)
        if not len(active):return baseline
        located={w:self.locate(t,p,w) for w in active}
        if baseline is None or self.return_only:
            baseline=t.prev.copy() if baseline is None else baseline.copy()
            for w,(path,i) in located.items():
                baseline[w]=path['motor_m'][i]
        decisions=active[t.frame>=self.next_choice[active]]
        if len(decisions):
            if forced is None:
                extra=np.array([[p.stage[w]/7.,self.index[w]/len(located[w][0]['pose']),
                                 np.mean(np.abs(t.live_q[w]-located[w][0]['q_rad'][located[w][1]])),
                                 min(t.env.s[w,0,34]/.25,2.) if t.frame else 0.] for w in decisions])
                observed=p
                if self.return_only:
                    # The local recovery skill has the same physical observation in isolated
                    # practice and after a real thumb handoff. No prior task events are assumed.
                    blank=np.zeros(t.env.n)
                    center=t.env.s[:,0,:3] if t.frame else p.origin
                    face=t.env.s[:,0,3:6] if t.frame else p.face
                    observed=SimpleNamespace(parity=np.where(face[:,1]<0,1,-1),cross=blank,hold=blank,
                                             signed=blank,gap=blank,origin=center)
                    extra[:,0]=np.minimum(t.env.load[decisions,0],t.env.load[decisions,1]).clip(0.,1.)
                obs=np.column_stack((sensors(t,observed,True)[decisions],extra))
                x=self.torch.from_numpy(obs.clip(-10,10).astype(np.float32))
                with self.torch.no_grad():
                    dist,value=self.net(x)
                    action=dist.sample() if self.training else dist.mode
                    lp=dist.log_prob(action)
                self.option[decisions]=action.numpy()
                for j,w in enumerate(decisions):
                    if self.training:
                        self.records.setdefault(w,[]).append([x[j],int(action[j]),lp[j].item(),value[j].item(),
                                                              0.,0,self.torch.empty(0)])
            else:
                self.option[decisions]=forced[decisions]
            self.next_choice[decisions]=t.frame+3
            for w in decisions:
                self.log[w].append([t.frame,int(p.stage[w]),int(self.option[w]),int(self.path[w]),int(self.index[w])])
        # Recovery policies can also choose the physically tested velocity-damped
        # FF/MF/WR spool adjustment or hold the incoming line until the next decision.
        for w in active[self.option[active]==5]:
            path,i=located[w]
            error=path['q_rad'][i]-t.live_q[w]-.02*t.velocity[w]
            a,b=t.pairs.T
            dx=t.radius*(error[a]+np.where(b>=0,error[b],0.))
            dx=np.where([j.startswith(('FF','MF','WR')) for j,_ in t.env.drive.pairs],dx,0.)
            desired=path['motor_m'][i]+np.column_stack((dx,-dx)).ravel().clip(-.004,.004)
            baseline[w]=np.clip(t.prev[w]+(desired-t.prev[w]).clip(-.008,.008),
                                -t.env.drive.params.max_travel,t.env.drive.params.max_travel)
        held=active[self.option[active]==6]
        baseline[held]=t.prev[held]
        worlds=active[(self.option[active]>0)&(self.option[active]<5)]
        if not len(worlds):return baseline
        desired=np.zeros_like(baseline)
        prefer=baseline.copy()
        limit=np.full(t.env.n,.012,np.float32)
        a,b=t.pairs.T
        for w in worlds:
            opt=self.option[w]
            path,i=located[w]
            desired[w]=path['tendon_N'][i]
            prefer[w]=path['motor_m'][i]
            if opt in (2,3,4):
                err=path['q_rad'][i]-t.live_q[w]+.012*(path['qd_rad_s'][i]-t.velocity[w])
                dx=t.radius*(err[a]+np.where(b>=0,err[b],0.))
                differential=np.clip(240.*dx,-2.,2.)
                desired[w]+=np.column_stack((differential,-differential)).ravel()
            if opt==3:limit[w]=.006
            if opt==4:limit[w]=.030
        self.force.assign(desired.astype(np.float32));self.prefer.assign(prefer.astype(np.float32));self.limit.assign(limit)
        e=t.env;d=e.drive
        wp.launch(invert_tensions,dim=(e.n,38),device=e.model.device,
                  inputs=[e.state.joint_q,d.coords,d.config,d.geom,d.rad,d.history,self.force,self.prefer,self.limit,self.output])
        strokes=self.output.numpy()
        result=baseline.copy()
        result[worlds]=strokes[worlds]
        hybrid=worlds[self.option[worlds]==4]
        result[hybrid]=.5*(baseline[hybrid]+strokes[hybrid])
        return result
