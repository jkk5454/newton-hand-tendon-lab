"""Learn small differential strokes around the frozen dorsal handoff policies."""
import numpy as np
import json
from scipy.spatial.transform import Rotation

from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_digit_timing import actor_critic
from coin_winch_gap_sensor import DorsalGapSensor


def relative_disk_motion(palm,disk,palm_velocity,disk_velocity,palm_com,disk_com):
    """Palm-frame velocity of the disk origin (m/s) and derivative of its unit normal (/s)."""
    hand=Rotation.from_quat(palm[...,3:])
    coin=Rotation.from_quat(disk[...,3:])
    lever=disk[...,:3]-palm[...,:3]-hand.apply(palm_com)
    velocity=(disk_velocity[...,:3]-np.cross(disk_velocity[...,3:],coin.apply(disk_com))
              -palm_velocity[...,:3]-np.cross(palm_velocity[...,3:],lever))
    axis=coin.apply([0.,0.,1.])
    return np.concatenate((hand.inv().apply(velocity),
                           hand.inv().apply(np.cross(disk_velocity[...,3:]-palm_velocity[...,3:],axis))),axis=-1)


def snapshot_arrival(snap,e,wrist,com):
    q=snap['body_q'].reshape(-1,7)
    v=snap['body_qd'].reshape(-1,6)
    speed=relative_disk_motion(q[e.palm],q[e.coin],v[e.palm],v[e.coin],*com)
    return np.r_[snap['s'][0,:6],speed,snap['joint_q'][e.qi[wrist]],snap['joint_qd'][e.vi[wrist]]]


def live_arrival(t,ids,wrist,com):
    e=t.env
    v=e.state.body_qd.numpy().reshape(e.n,e.nb,6)[ids]
    q=e.q[ids]
    speed=relative_disk_motion(q[:,e.palm],q[:,e.coin],v[:,e.palm],v[:,e.coin],*com)
    return np.column_stack((e.s[ids,0,:6],speed,t.live_q[ids][:,wrist],t.velocity[ids][:,wrist]))


def arrival_errors(features,targets,scales):
    targets=np.asarray(targets)
    diff=features[:,None,:]-targets
    parity=np.where(np.einsum('wi,ki->wk',features[:,3:6],targets[:,3:6])<0,-1,1)
    for col in (3,9):
        diff[:,:,col:col+3]=features[:,None,col:col+3]*parity[:,:,None]-targets[:,col:col+3]
    return diff/scales


LAUNCH_SCALES=np.repeat([3.,.18,.045,2.5,.14,1.5],[3,3,3,3,2,2])


class LittlePreparation:
    """Prepare only the free little finger during the first pair's seven-frame dwell."""
    def __init__(self,t,folder):
        events=json.loads((folder/'audit.json').read_text())['events']
        catch=next(e for e in events if e['event']=='out_MF_RF')
        if catch['frame']-catch['held_since']!=6:raise ValueError('Use a measured seven-frame middle/ring catch')
        self.slots=np.array([i for i,name in enumerate(t.env.drive.labels) if name.startswith('LF')])
        with np.load(folder/'rollout.npz') as z:
            if z['cable_labels'].tolist()!=t.env.drive.labels:raise ValueError('Little-finger spool order differs')
            self.tape=z['motor_m'][catch['held_since']-1:catch['frame'],self.slots]
        n=t.env.n
        self.touched=np.zeros(n,int)
        self.first_frame=np.full(n,-1)
        self.peak=np.zeros(n)

    def apply(self,t,p,commands,live,gain):
        ids=np.flatnonzero(live & (p.stage==1) & p.cross & (p.hold>0) & (gain>0))
        if not len(ids):return commands
        ix=np.ix_(ids,self.slots)
        before=commands[ix]
        target=self.tape[np.minimum(p.hold[ids],6)]
        goal=before+gain[ids,None]*(target-before)
        prev=t.prev[ix]
        commands[ix]=prev+np.clip(goal-prev,-.004,.004)
        change=1000*np.abs(commands[ix]-before).max(1)
        self.peak[ids]=np.maximum(self.peak[ids],change)
        changed=ids[change>1e-3]
        self.first_frame[changed[self.touched[changed]==0]]=t.frame
        self.touched[changed]+=1
        return commands


def limit_motor_change(command,previous,step_m):
    return previous+np.clip(command-previous,-step_m,step_m)


class HandoffLaunch(Selector):
    """PPO selects a measured transfer, wrist length offset and release delay at a real catch."""
    width=36
    limited_step_m=.004

    def __init__(self,torch,net,t,sources,refs,training):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        e=t.env
        self.wrist=[t.names.index(j) for j in ('WR1','WR2')]
        self.pairs=np.array([e.drive.pairs.index((j,None)) for j in ('WR1','WR2')])
        self.com=e.model.body_com.numpy()[[e.palm,e.coin]]
        self.targets=np.stack([snapshot_arrival(s,e,self.wrist,self.com) for s in sources])
        self.refs=refs

    def reset(self,t):
        n=t.env.n
        self.records.clear()
        self.count=np.full(n,-1)
        self.start=np.zeros(n,int)
        self.delay=np.zeros(n,int)
        self.rate_limited=np.zeros(n,bool)
        self.choice=np.zeros(n,int)
        self.offset=np.zeros((n,2))
        self.incoming=np.zeros_like(t.prev)
        self.log=[[] for _ in range(n)]

    def adapt(self,t,p,live):
        ids=np.flatnonzero(live & (p.stage==2) & (self.count!=p.count))
        if not len(ids):return
        state=live_arrival(t,ids,self.wrist,self.com)
        x,ranking=self.features(state,t.env.load[ids,:4])
        with self.torch.no_grad():
            dist,val=self.net(x)
            actions=dist.sample() if self.training else dist.mode
            lp=dist.log_prob(actions)
        options=actions.numpy()
        if getattr(self,'example',None) is not None:
            self.example.launch_options(options,ids,p,ranking)
        self.count[ids]=p.count[ids]
        self.start[ids]=t.frame
        self.delay[ids]=2*(options//4%2)
        self.rate_limited[ids]=options>=8
        self.incoming[ids]=t.prev[ids]
        ref=ranking[np.arange(len(ids)),options//2%2]
        self.choice[ids]=ref
        self.offset[ids]=(options%2)[:,None]*t.radius[self.pairs]*(state[:,12:14]-self.targets[ref,12:14])
        for j,w in enumerate(ids):
            self.log[w].append(dict(frame=t.frame,option=int(options[j]),path=int(ref[j]),speed_mm_s=(1000*state[j,6:9]).tolist(),
                                    wrist_deg=np.rad2deg(state[j,12:14]).tolist(),delay_frames=int(self.delay[w]),
                                    max_step_mm=1000*self.limited_step_m if self.rate_limited[w] else None))
            if self.training:
                self.records.setdefault(w,[]).append([x[j],int(options[j]),lp[j].item(),val[j].item(),0.,0,self.torch.empty(0)])

    def limit_selected(self,t,p,commands,live):
        ids=np.flatnonzero(live & (p.stage==2) & (p.count==self.count) & self.rate_limited)
        if len(ids):
            commands[ids]=limit_motor_change(commands[ids],t.prev[ids],self.limited_step_m)
        return commands

    def features(self,state,loads):
        errors=arrival_errors(state,self.targets,LAUNCH_SCALES).clip(-8,8)
        ranking=np.argsort(np.mean(errors**2,axis=2),axis=1,kind='stable')
        relative=np.take_along_axis(errors,ranking[:,:,None],axis=1)
        x=np.column_stack((relative.reshape(len(state),32),np.log1p(loads/.05)))
        return self.torch.from_numpy(x.astype(np.float32)),ranking

    def learn_demonstration(self,state,loads,path,gain,source_loads):
        # Both measured conditional transfers and the unbroken transfer have physical action labels.
        features,rank=self.features(np.vstack((self.targets,state)),np.vstack((source_loads,loads)))
        paths=np.array([0,1,path])
        steps=2*(rank[:,0]!=paths).astype(int)+[0,0,int(gain)]
        labels=self.torch.tensor(steps,dtype=self.torch.long)
        opt=self.torch.optim.Adam(self.net.parameters(),lr=.001)
        for _ in range(1000):
            dist,_=self.net(features)
            logp=dist.log_prob(labels)
            if (logp.detach().exp()>.9).all():break
            opt.zero_grad()
            (-logp.mean()).backward()
            opt.step()
        with self.torch.no_grad():probs=self.net(features)[0].log_prob(labels).exp().tolist()
        return dict(physical_path=paths.tolist(),actions=steps.tolist(),probabilities=probs)

    def apply(self,t,p,commands,live):
        for w in np.flatnonzero(live & (p.stage==2) & (p.count==self.count)):
            age=t.frame-self.start[w]-self.delay[w]+1
            if age<=0:commands[w]=self.incoming[w]
            else:
                tape=self.refs[self.choice[w]]['strokes']
                commands[w]=tape[min(age,len(tape)-1)]
                commands[w,2*self.pairs]+=self.offset[w]
                commands[w,2*self.pairs+1]-=self.offset[w]
        return np.clip(commands,-t.env.drive.params.max_travel,t.env.drive.params.max_travel)


class FirstTape(Selector):
    """Choose the existing PPO or a physically measured first-beat winch sequence with feedback."""
    def __init__(self,torch,net,tape,joints,training,release_examples=()):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.tape,self.joints=tape,joints
        self.release_examples=release_examples
        self.cyclic_paths=None

    def reset(self,t):
        self.records.clear()
        self.previous=np.full(t.env.n,-1)
        self.option=np.zeros(t.env.n,int)
        self.log=[[] for _ in range(t.env.n)]
        if self.cyclic_paths is not None:
            self.entry_count=np.full(t.env.n,-1)
            self.entry_frame=np.zeros(t.env.n,int)
            self.entry_motor=t.prev.copy()
            self.path_choices=np.zeros((t.env.n,2),int)
            self.cyclic_log=[[] for _ in range(t.env.n)]

    def adapt(self,t,p,live):
        # The policy can change its first-beat program when the initial clamp loads or the pivot turns.
        phase=p.count.astype(int)+p.cross.astype(int)
        enabled=p.count<=1
        refresh=np.zeros(t.env.n,bool)
        if self.cyclic_paths is not None:
            from coin_winch_tension_tracking import TensionReferences
            enabled=p.stage<=1
            phase=2*p.count.astype(int)+p.cross.astype(int)
            entering=np.flatnonzero(live & (p.stage==1) & (self.entry_count!=p.count))
            for w in entering:
                state=t.env.s[w,0,:6]
                distances=[float(TensionReferences.distance(path,np.array([0]),state,t.live_q[w],t.env.load[w,:5])[0])
                           +np.abs(t.prev[w]-path['motor_m'][0]).mean()/.012 for path in self.cyclic_paths]
                rank=np.argsort(distances,kind='stable')[:2]
                self.path_choices[w]=rank
                self.entry_frame[w]=t.frame
                self.entry_count[w]=p.count[w]
                self.entry_motor[w]=t.prev[w]
                self.cyclic_log[w].append(dict(frame=t.frame,event_count=int(p.count[w]),paths=rank.tolist(),
                                               distances=np.asarray(distances)[rank].tolist()))
            refresh=(p.stage==1)&((t.frame-self.entry_frame)%6==0)
        ids=np.flatnonzero(live & enabled & ((self.previous!=phase)|refresh))
        if not len(ids):return
        x=self.torch.from_numpy(sensors(t,p,True)[ids].astype(np.float32))
        with self.torch.no_grad():
            dist,val=self.net(x)
            choice=dist.sample() if self.training else dist.mode
            logp=dist.log_prob(choice)
        self.option[ids]=choice.numpy()
        self.previous[ids]=phase[ids]
        for j,w in enumerate(ids):
            self.log[w].append([int(t.frame),int(phase[w]),int(self.option[w])])
            if self.training:
                self.records.setdefault(w,[]).append([x[j],int(self.option[w]),logp[j].item(),val[j].item(),0.,0,self.torch.empty(0)])

    def apply(self,t,p,commands,live):
        ids=np.flatnonzero(live & (p.count<=1) & (self.option!=0))
        if self.cyclic_paths is not None:
            for w in np.flatnonzero(live & (p.stage==1) & (self.option!=0)):
                option=self.option[w]
                path=self.cyclic_paths[self.path_choices[w,int(option==3)]]
                elapsed=t.frame-self.entry_frame[w]+1
                if elapsed>=len(path['motor_m'])+20:continue
                commands[w]=self.restart_command(path['motor_m'],elapsed,self.entry_motor[w],t.prev[w],option)
            ids=ids[p.stage[ids]==0]
            if not len(ids):return commands.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)
        if not len(ids):return commands
        for option in np.unique(self.option[ids]):
            worlds=ids[self.option[ids]==option]
            strokes,joints=((self.tape,self.joints) if option==1 or not self.release_examples
                            else self.release_examples[option-2])
            if t.frame>=len(strokes)+20:continue
            k=min(t.frame,len(strokes)-1)
            # Joint-angle feedback changes antagonistic cable travel only.
            error=joints[max(k-1,0)]-t.live_q[worlds]
            a,b=t.pairs.T
            diff=t.radius*(error[:,a]+np.where(b>=0,error[:,b],0.))
            gain=(0.,.65,1.3)[option-1]
            extra=(gain*diff).clip(-.002,.002)
            commands[worlds]=strokes[k]+np.stack((extra,-extra),axis=2).reshape(len(worlds),38)
        return np.clip(commands,-t.env.drive.params.max_travel,t.env.drive.params.max_travel)

    @staticmethod
    def restart_command(strokes,elapsed,incoming,previous,option):
        k=min(elapsed,len(strokes)-1)
        remaining=1. if option==1 else max(0.,1.-elapsed/12.)
        desired=strokes[k]+remaining*(incoming-strokes[0])
        rate=.012 if option==1 else .008
        return previous+np.clip(desired-previous,-rate,rate)


class ReelCorrection(Selector):
    # Released finger, supporting finger, receiving finger and wrist. Both strands move.
    scales_mm=np.array([3.,4.,5.,4.,4.,5.,3.])

    def __init__(self,torch,task,input_width,references,training,net=None,*,sense_gaps=False,second_only=False,first_flight=None):
        if net is None:
            net=actor_critic(torch,input_width+16+4+7+8*int(sense_gaps)+6*int(first_flight is not None),np.zeros(7,np.float32))
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        e=task.env
        self.sensor=DorsalGapSensor(e.model,e.n) if sense_gaps else None
        self.second_only=second_only
        self.first_flight=first_flight
        self.wrist=[task.names.index(k) for k in ('WR1','WR2')]
        self.com=e.model.body_com.numpy()[[e.palm,e.coin]]
        self.targets=[snapshot_arrival(s,e,self.wrist,self.com) for s in references]
        self.scales=np.repeat([6.,.28,.15,5.,.20,2.5],[3,3,3,3,2,2])
        self.channels={}
        for stage,(donor,pivot,receiver) in enumerate([('FF','MF','RF'),('MF','RF','LF')],1):
            names=[donor+'2',pivot+'2',receiver+'2',receiver+'3',receiver+'4','WR1','WR2']
            self.channels[stage]=[next(i for i,(first,_) in enumerate(e.drive.pairs) if first==name) for name in names]

    def reset(self,t):
        n=t.env.n
        self.records.clear()
        self.next=np.zeros(n,int)
        self.count=np.full(n,-1)
        self.desired=np.zeros((n,19))
        self.applied=np.zeros_like(self.desired)
        self.previous_quality=np.zeros(n)
        self.penalty=np.zeros(n)
        self.bonus=np.zeros(n)
        self.peak_mm=0.
        self.changes=np.zeros(3,int)
        self.early_decisions=0
        self.decisions=0
        self.track_error=np.zeros((n,6))
        self.track_quality=np.ones(n)
        if self.first_flight is not None:self.previous_correction=np.zeros_like(t.prev)

    @staticmethod
    def flight_error(reference,age,measured):
        target=reference[np.asarray(age).clip(0,len(reference)-1)]
        # Scale translation by 3 mm and changes in the face normal by 0.25.
        return (target-measured)/np.array([3.,3.,3.,.25,.25,.25])

    def entry_error(self,t):
        ids=np.arange(t.env.n)
        errors=arrival_errors(live_arrival(t,ids,self.wrist,self.com),self.targets,self.scales)
        return errors[ids,np.mean(errors.clip(-8,8)**2,axis=2).argmin(1)]

    def adapt(self,t,p,live):
        phase=p.stage
        eligible=live & ((phase==1) if self.first_flight is not None else ((phase==2) if self.second_only else np.isin(phase,[1,2])))
        changed=(self.count!=p.count)
        self.previous_quality[changed]=0.
        self.count=p.count.copy()
        self.desired[~eligible]=0.
        if self.first_flight is not None and eligible.any():
            self.track_error[eligible]=self.flight_error(self.first_flight,t.frame-p.last[eligible],t.env.s[eligible,0,:6])
            entering=changed & eligible
            self.track_quality[entering]=np.exp(-np.linalg.norm(self.track_error[entering],axis=1))
        choose=eligible & ((t.frame>=self.next)|changed)
        if self.sensor and eligible.any():
            readings=self.sensor.readings(t.env.state.body_q,t.env.state.body_qd)
            receiver=readings[np.arange(t.env.n),np.where(phase==2,3,2)]
            urgent=eligible & (receiver[:,0]<.024) & (receiver[:,1]>.06)
            self.early_decisions+=int(np.count_nonzero(urgent & ~choose))
            choose|=urgent
        if not choose.any():return
        ids=np.flatnonzero(choose)
        idx=np.stack([self.channels[s] for s in phase[ids]])
        seen=self.applied[ids[:,None],idx]/(.001*self.scales_mm)
        context=np.column_stack((phase[ids]-1,np.minimum(t.frame-p.last[ids],90)/30,
                                 p.cross[ids],p.hold[ids]/7))
        x=np.column_stack((sensors(t,p,True)[ids],self.entry_error(t)[ids],context,seen))
        if self.sensor:
            gap_features=readings[ids]/np.array([.02,.2])
            x=np.column_stack((x,gap_features.reshape(len(ids),8)))
        if self.first_flight is not None:x=np.column_stack((x,self.track_error[ids]))
        x=self.torch.from_numpy(x.clip(-10,10).astype(np.float32))
        with self.torch.no_grad():
            dist,value=self.net(x)
            raw=dist.sample() if self.training else dist.mean
            logp=dist.log_prob(raw)
        self.desired[ids]=0.
        self.desired[ids[:,None],idx]=.001*self.scales_mm*np.tanh(raw.numpy())
        self.next[ids]=t.frame+3
        self.decisions+=len(ids)
        if self.training:
            for j,w in enumerate(ids):
                self.records.setdefault(w,[]).append([x[j],raw[j],logp[j].item(),value[j].item(),0.,0,self.torch.empty(0)])

    def apply(self,t,p,commands,live):
        if self.first_flight is not None:
            self.applied[p.stage!=1]=0.
            self.desired[p.stage!=1]=0.
        if self.second_only:
            # On receipt the next controller anchors to the measured last spool
            # position. Carrying the offset into its anchored command adds it twice.
            self.applied[p.stage!=2]=0.
            self.desired[p.stage!=2]=0.
        previous=self.applied.copy()
        self.applied[live]+=np.clip(self.desired[live]-self.applied[live],-.0015,.0015)
        delivered=self.applied
        if self.first_flight is not None:
            # Protect exact demonstration states while allowing a smooth
            # response to the measured free disk's position and face normal.
            gain=np.clip((np.linalg.norm(self.track_error,axis=1)-.01)/.35,0.,1.)
            delivered=gain[:,None]*self.applied
        correction=np.stack((delivered,-delivered),axis=2).reshape(commands.shape)
        limit=t.env.drive.params.max_travel
        output=np.clip(commands+correction,-limit,limit)
        actual=np.max(abs(output-commands),axis=1)*1000.
        if live.any():self.peak_mm=max(self.peak_mm,float(actual[live].max()))
        for stage in (1,2):self.changes[stage]+=int(np.sum(live & (p.stage==stage) & (actual>.001)))
        self.penalty=.012*np.max(abs(self.applied-previous),axis=1)*1000
        if self.first_flight is not None:
            measured=output-commands
            self.penalty=.012*np.max(abs(measured-self.previous_correction),axis=1)*1000
            self.previous_correction=measured.copy()
        return output

    def after_step(self,t,p,before,live):
        self.bonus.fill(0.)
        first=live & p.valid & (before%7==1)
        if self.first_flight is not None:
            tracking=first & (p.stage==1)
            if tracking.any():
                error=self.flight_error(self.first_flight,t.frame-p.last[tracking],t.env.s[tracking,0,:6])
                quality=np.exp(-np.linalg.norm(error,axis=1))
                self.bonus[tracking]=1.5*(quality-self.track_quality[tracking])
                self.track_quality[tracking]=quality
        near=first & ((p.count>before)|p.cross)
        if not near.any():return
        error=self.entry_error(t)[near]
        quality=np.exp(-.5*np.mean(error.clip(-8,8)**2,axis=1))
        quality*=np.clip(np.min(t.env.load[near,1:3],axis=1)/.08,0.,1.)
        self.bonus[near]+=3*(quality-self.previous_quality[near])+5*(p.count[near]>before[near])*quality
        self.previous_quality[near]=quality

    def credit(self,reward,live):
        self.reward(reward+self.bonus-self.penalty,live)
