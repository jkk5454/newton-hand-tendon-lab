"""PPO-controlled winch preparation and loaded donor motion for thumb receipt."""
import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_gap_sensor import DorsalGapSensor


def surface_approach(jacobian,normal,gap,step,angles,low,high):
    """Limited joint displacement that moves a material point toward the disk."""
    gradient=jacobian.T@normal
    gradient[((angles<=low+.015)&(gradient<0))|((angles>=high-.015)&(gradient>0))]=0.
    advance=min(gap+.0005,step)
    delta=(advance*gradient/(gradient@gradient+.004**2)).clip(-.30,.30)
    return np.clip(angles+delta,low,high)


class PalmarReceipt(Selector):
    options = 8
    extra_observations = 8

    def __init__(self, torch, net, training, task, pickup, donor=None, supported=False, presentation=None):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.sensor = DorsalGapSensor(task.env.model,task.env.n,digits=('TH',))
        self.target_q = pickup['joint_q'][task.env.qi]
        self.station = pickup['s'][0,:3]
        self.target_motor = pickup['previous']
        self.proximal = np.array([a.startswith(('TH4','TH3')) for a in task.env.drive.labels])
        self.carry = np.array([a.startswith(('TH','RF','LF','WR')) for a in task.env.drive.labels])
        self.donor = donor
        self.supported = supported
        self.presentation=None
        if presentation is not None:
            from coin_winch_donor_path import PresentationPath
            self.presentation=PresentationPath(task,presentation)
            self.presentation.cases=(*self.presentation.receipt_cases,('partial_bias',30),('partial_bias',60))
        if supported:
            env=task.env
            names=['TH'+n for n in '4321']
            self.thumb_joints=[task.names.index(n) for n in names]
            joints=[env.joints[n] for n in names]
            dofs=env.model.joint_qd_start.numpy()[joints]
            local=env.model.joint_X_c.numpy()[joints]
            self.bodies=env.model.joint_child.numpy()[joints]
            self.origins=local[:,:3]
            self.axes=Rotation.from_quat(local[:,3:]).apply(env.model.joint_axis.numpy()[dofs])
            self.low=env.model.joint_limit_lower.numpy()[dofs]
            self.high=env.model.joint_limit_upper.numpy()[dofs]
            self.thumb_mask=np.array([n.startswith('TH') for n in env.drive.labels])
        if donor is not None:
            self.ready_q = donor['joint_q'][task.env.qi]
            self.ready_position = donor['s'][0,:3]
            self.donor_pairs = np.array([k for k,(a,b) in enumerate(task.env.drive.pairs)
                                         if a.startswith(('RF','LF')) and a[-1] in ('3','2')])

    def reset(self,t):
        n=t.env.n
        if self.presentation:
            self.presentation.reset(t)
            self.presentation_start=np.full(n,-1)
        self.option=np.zeros(n,int)
        self.count=np.full(n,-1)
        self.entry=np.zeros(n,int)
        self.next=np.zeros(n,int)
        self.anchor=t.prev.copy()
        self.posture=t.live_q.copy()
        self.bias=np.zeros_like(t.prev)
        self.gaps=np.zeros((n,3,2))
        self.quality=np.zeros(n)
        self.shaping=np.zeros(n)
        self.was_loaded=np.zeros(n,bool)
        self.seat_quality=np.zeros(n)
        if self.supported:
            self.thumb_goal=t.live_q[:,self.thumb_joints].copy()
            self.release=np.full(n,-1)
            self.release_motor=t.prev.copy()
            self.pad_quality=np.zeros(n)
            self.release_quality=np.zeros(n)
        self.log=[[] for _ in range(n)]
        self.records.clear()
        self.decisions=0

    def features(self,t,p,ids,age):
        geometry=self.gaps[ids].copy()
        geometry[:,:,0]*=20.
        x=np.column_stack((sensors(t,p,True)[ids],geometry.reshape(-1,6),p.stage[ids]==3,age/30.))
        return self.torch.from_numpy(x.astype(np.float32).clip(-10,10))

    def prime(self,t,success,opening,choice):
        """Favor the observed physical option at its incoming grip, preserving the opening logits."""
        from coin_winch_cycle import restore
        from coin_winch_motion_search import Progress
        features=[]
        for start in (opening,success):
            t.reset(0)
            p=Progress(t)
            restore(t,p,start)
            self.gaps=self.sensor.links(t.env.state.body_q,t.env.state.body_qd)[:,0]
            features.append(self.features(t,p,np.array([0]),np.zeros(1))[0])
        torch=self.torch
        with torch.no_grad():
            x=torch.stack(features)
            before=self.net(x)[0].probs.clone()
            hidden=self.net.layers(x)
            h=torch.cat((hidden,torch.ones((2,1))),dim=1)
            direction=h[1]-h[0]*(h[0]@h[1])/(h[0]@h[0])
            separation=float(h[1]@direction)
            if separation<1.e-5:raise ValueError('Opening and pickup look identical to the receipt actor')
            probability=before[1,choice].clamp(1.e-6,1-1.e-6)
            change=(np.log(4.)-torch.logit(probability)).clamp_min(0.)*direction/separation
            self.net.actor.weight[choice].add_(change[:-1])
            self.net.actor.bias[choice].add_(change[-1])
            after=self.net(x)[0].probs
            if not torch.allclose(before[0],after[0],atol=2.e-5,rtol=0.) or after[1,choice]<.799:
                raise ValueError('Incoming grip fit failed the protected opening or probability check')
        return dict(action=int(choice),probability_before=float(before[1,choice]),probability_after=float(after[1,choice]),
                    max_opening_probability_change=float((before[0]-after[0]).abs().max()))

    def adapt(self,t,p,live):
        active=live & np.isin(p.stage,(2,3))
        if not active.any():return
        e=t.env
        self.gaps=self.sensor.links(e.state.body_q,e.state.body_qd)[:,0]
        entering=active & (p.count!=self.count)
        if entering.any():
            self.entry[entering]=t.frame
            if self.supported:self.release[entering]=-1
            self.anchor[entering]=t.prev[entering]
            self.posture[entering]=t.live_q[entering]
            zero=np.zeros((e.n,19))
            neutral=t.commands(zero,joint_goal=t.live_q)
            self.bias[entering]=(t.prev-neutral)[entering]
            self.quality[entering]=self.loaded_quality(e.s[entering,0,:3],self.station,e.load[entering])
            if self.supported:
                self.pad_quality[entering]=self.loaded_pad_quality(self.gaps[entering,2,0],e.load[entering])
        loaded=(p.stage==2)&p.cross&(p.hold>0)
        first_load=loaded & ~self.was_loaded if self.donor is not None else np.zeros(e.n,bool)
        self.was_loaded=loaded
        # Retain a loaded approach through the final millimetres. An actual thumb
        # pickup advances the stage immediately; an unloading grip permits an early switch.
        protected=(active & (p.stage==3) & (self.option>=6) & (self.option<8) & (t.frame-self.entry<50)
                   & (np.minimum(e.load[:,2],e.load[:,3])>.05)) if self.supported else False
        if self.presentation:
            protected|=(active & (p.stage==3) & (self.option>=8) & (t.frame-self.presentation_start<160)
                        & (np.minimum(e.load[:,2],e.load[:,3])>=.012))
        ids=np.flatnonzero(active & (entering | first_load | ((t.frame>=self.next) & ~np.asarray(protected))))
        if not len(ids):return
        x=self.features(t,p,ids,t.frame-self.entry[ids])
        with self.torch.no_grad():
            dist,val=self.net(x)
            a=dist.sample() if self.training else dist.mode
            lp=dist.log_prob(a)
        selected=a.numpy()
        if getattr(self,'example',None) is not None:
            self.example.thumb_options(selected,ids,t,p,self.entry)
        if self.presentation:
            new=ids[(selected>=8) & ((self.option[ids]<8) | entering[ids])]
            if len(new):
                self.presentation.start(t,new)
                self.presentation_start[new]=t.frame
        self.option[ids]=selected
        self.count[ids]=p.count[ids]
        self.next[ids]=t.frame+8
        self.decisions+=len(ids)
        for i,w in enumerate(ids):
            self.log[w].append([int(t.frame),int(p.count[w]),int(a[i])])
            if self.training:
                self.records.setdefault(w,[]).append([x[i],a[i].item(),lp[i].item(),val[i].item(),0.,0,self.torch.empty(0)])

    @staticmethod
    def loaded_quality(center,station,loads):
        support=np.maximum(loads[:,2],loads[:,3])
        distance=np.linalg.norm(center-station,axis=1)
        return np.exp(-distance/40.)*np.clip(support/.04,0.,1.)

    @staticmethod
    def loaded_pad_quality(clearance,loads):
        donor=np.maximum(loads[:,2],loads[:,3]).clip(0.,.05)/.05
        return donor*(.75*np.exp(-np.maximum(clearance,0.)/.025)+.25*np.clip(loads[:,4]/.06,0.,1.))

    def apply(self,t,p,command,live):
        age=t.frame-self.entry+1
        early=live & (p.stage==2) & (self.option>=4) & (self.gaps[:,:,0].min(1)>.014)
        if early.any():
            mix=np.minimum(age[early]/12.,1.)*((self.option[early]-3)/4.)
            ids=np.ix_(early,self.proximal)
            desired=(1.-mix[:,None])*command[ids]+mix[:,None]*self.target_motor[self.proximal]
            command[ids]=t.prev[ids]+(desired-t.prev[ids]).clip(-.003,.003)
        if self.donor is not None:
            seated=np.flatnonzero(live & self.was_loaded & (self.option>=4))
            if len(seated):
                k=self.donor_pairs
                a,b=t.pairs[k].T
                error=self.ready_q-t.live_q[seated]
                correction=t.radius[k]*(error[:,a]+np.where(b>=0,error[:,b],0.))
                gain=(self.option[seated]-3)[:,None]/4.
                delta=(gain*correction).clip(-.0015,.0015)
                command[np.ix_(seated,2*k)] += delta
                command[np.ix_(seated,2*k+1)] -= delta
                np.clip(command,-t.env.drive.params.max_travel,t.env.drive.params.max_travel,out=command)
        active=live & (p.stage==3)
        if self.supported:
            releasing=live & (p.stage==4) & (self.count+1==p.count) & (self.option>=6)
            beginning=releasing & (self.release<0)
            self.release[beginning]=t.frame
            self.release_motor[beginning]=t.prev[beginning]
            duration=np.where(self.option[releasing]==6,10.,22.)
            u=np.clip((t.frame-self.release[releasing]+1)/duration,0.,1.)[:,None]
            command[releasing]=self.release_motor[releasing]+u*u*(3.-2.*u)*(command[releasing]-self.release_motor[releasing])
        ids=np.flatnonzero(active)
        if not len(ids):return command
        carrying=active & (self.option>=4) & (self.option<8)
        if self.supported:
            holding=active & (self.option>=6) & (self.option<8)
            carrying&=~holding
            if holding.any():
                targets=t.live_q.copy()
                witness=self.sensor.witness.numpy()[:,2]
                for w in np.flatnonzero(holding):
                    u=min(1.,age[w]/16.)
                    thumb=self.thumb_joints
                    target=(1.-u)*self.posture[w,thumb]+u*self.target_q[thumb]
                    gap=self.gaps[w,2,0]
                    if 0.<gap<.026:
                        bodies=t.env.q[w,self.bodies]
                        rot=Rotation.from_quat(bodies[:,3:])
                        jac=np.cross(rot.apply(self.axes),witness[w,0]-bodies[:,:3]-rot.apply(self.origins)).T
                        step=.0015 if self.option[w]==6 else .006
                        target=surface_approach(jac,witness[w,1],gap,step,t.live_q[w,thumb],self.low,self.high)
                    elif gap<=0. or t.env.load[w,4]>=.012:
                        target=self.thumb_goal[w]
                    targets[w,thumb]=self.thumb_goal[w]=target
                motor=t.commands(np.zeros((t.env.n,19)),joint_goal=targets)
                command[holding]=self.anchor[holding]
                sel=np.ix_(holding,self.thumb_mask)
                command[sel]=t.prev[sel]+(motor[sel]-t.prev[sel]).clip(-.0025,.0025)
        if carrying.any():
            # Preserve the measured loaded command at entry. Gradually bring both donors,
            # wrist and thumb toward the posture of an actual shared-load thumb receipt.
            duration=np.take([15,28,45,65],(self.option-4).clip(0,3))
            u=np.clip(age/duration,0.,1.)
            u=u*u*(3.-2.*u)
            q=self.posture+u[:,None]*(self.target_q-self.posture)
            target=t.commands(np.zeros((t.env.n,19)),joint_goal=q)+(1.-u[:,None])*self.bias
            sel=np.ix_(carrying,self.carry)
            command[sel]=t.prev[sel]+(target[sel]-t.prev[sel]).clip(-.0025,.0025)
        for w in ids:
            a=self.option[w]
            if a==1:
                u=min(age[w]/6.,1.)
                command[w]=self.anchor[w]+u*u*(3.-2.*u)*(command[w]-self.anchor[w])
            elif a==2:
                # Preserve the measured supporting grip while opposing the thumb.
                u=np.clip((age[w]-18.)/10.,0.,1.)
                command[w]=self.anchor[w]+u*u*(3.-2.*u)*(command[w]-self.anchor[w])
                last=t.prev[w,self.proximal]
                command[w,self.proximal]=last+(self.target_motor[self.proximal]-last).clip(-.002,.002)
            elif a==3:
                command[w]=t.prev[w]+(command[w]-t.prev[w]).clip(-.0015,.0015)
        if self.presentation:
            moving=np.flatnonzero(active & (self.option>=8))
            if len(moving):
                planned=self.presentation.command(t,moving,t.frame-self.presentation_start,self.option-8,self.gaps[:,2,0])
                command[moving]=planned[moving]
        return command.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)

    def after_step(self,t,p,before,live):
        self.shaping.fill(0.)
        phase=live & (before>0) & ((before-1)%7==2)
        valid=phase & p.valid
        value=self.loaded_quality(t.env.s[:,0,:3],self.station,t.env.load)
        self.shaping[valid]=8.*(value[valid]-self.quality[valid])
        self.shaping[phase & ~p.valid]=-3.
        self.quality[valid]=value[valid]
        if self.supported:
            if valid.any():
                gap=self.sensor.links(t.env.state.body_q,t.env.state.body_qd)[:,0,2,0]
                potential=self.loaded_pad_quality(gap,t.env.load)
                self.shaping[valid]+=7.*(potential[valid]-self.pad_quality[valid])
                self.pad_quality[valid]=potential[valid]
            releasing=live & p.valid & (before>0) & ((before-1)%7==3)
            # Credit unloading the little finger only while the thumb bears load.
            bits=t.env.bits[:,0,:,0]
            clear=(t.env.bits[:,0,:,1]&8)==0
            quality=(clear & ((bits&16)!=0)).mean(1)
            self.shaping[releasing]+=4.*(quality[releasing]-self.release_quality[releasing])
            self.release_quality=np.where(releasing,quality,0.)
        if self.donor is not None:
            second=live & (before>0) & ((before-1)%7==1)
            seated=second & p.valid & ((p.hold>0) | (p.count>before))
            distance=np.linalg.norm(t.env.s[:,0,:3]-self.ready_position,axis=1)
            grip=np.minimum(t.env.load[:,2],t.env.load[:,3])
            value=np.where(seated,np.exp(-distance/12.)*np.clip(grip/.06,0.,1.),0.)
            self.shaping[second]+=6.*(value[second]-self.seat_quality[second])
            self.seat_quality=value
