"""PPO control of a loaded ring/little catch and its presentation to the thumb."""
import numpy as np

from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_donor_path import PresentationPath
from coin_winch_gap_sensor import DorsalGapSensor
from coin_winch_loaded_grip import closing_signs


class LoadedHandoff(Selector):
    # Option zero leaves all 38 winches to the existing whole-hand policy.
    actions=(('policy',0.),('hold',2.),('hold',7.),('thumb',2.),('thumb',7.),
             ('loaded',2.),('loaded',7.),('partial_bias',2.),('partial_bias',7.),('policy_thumb',2.))

    def __init__(self,torch,actor,training,t,waypoints):
        super().__init__(torch,actor,training,gamma=.998,gae_lambda=.997)
        self.path=PresentationPath(t,waypoints)
        self.sensor=DorsalGapSensor(t.env.model,t.env.n,digits=('TH',))
        self.wrist=np.array([s.startswith('WR') for s in t.env.drive.labels])
        self.donors=np.array([s.startswith(('RF','LF')) for s in t.env.drive.labels])
        self.thumb=self.path.thumb
        self.lateral=np.array([2*t.env.drive.pairs.index((name,None)) for name in ('RF4','LF4')])
        self.styles=np.array([style for style,_ in self.actions])
        self.pressures=np.array([pressure for _,pressure in self.actions])
        self.paths=np.array([self.path.cases.index((style,40 if style=='partial_bias' else 60))
                             if style in ('thumb','loaded','partial_bias') else 0 for style in self.styles])

    def reset(self,t):
        self.path.reset(t)
        self.records.clear()
        n=t.env.n
        self.log=[[] for _ in range(n)]
        self.start=np.full(n,-1)
        self.next_decision=np.zeros(n,int)
        self.path_start=np.full(n,-1)
        self.choice=np.zeros(n,int)
        self.posture=t.live_q.copy()
        self.bias=np.zeros_like(t.prev)
        self.sign=np.zeros((n,2))

    def adapt(self,t,p,live):
        # Capturing the incoming load before the seven-frame certification
        # lets the wrist decelerate while the receiving fingers still oppose.
        receiving=(p.stage==3)
        self.start[~((p.stage==2)|receiving)]=-1
        first=live & (self.start<0) & (((p.stage==2)&(p.hold>0))|receiving)
        if first.any():
            self.start[first]=t.frame
            self.next_decision[first]=t.frame
            self.path_start[first]=-1
            self.posture[first]=t.live_q[first]
            self.sign[first]=closing_signs(t)[first]
            neutral=t.commands(self.path.zero,joint_goal=t.live_q,limit=False)
            self.bias[first]=(t.prev-neutral)[first]
        caught=live & receiving & (self.path_start<0)
        if caught.any():
            self.path_start[caught]=t.frame
            self.path.start(t,np.flatnonzero(caught))
            self.next_decision[caught]=t.frame
        ids=np.flatnonzero(live & (self.start>=0) & (t.frame>=self.next_decision))
        if not len(ids):return
        gap=self.sensor.links(t.env.state.body_q,t.env.state.body_qd)[ids,0,2,0]
        observation=np.column_stack((sensors(t,p,True)[ids],gap*10.,
                                    np.clip((t.frame-self.start[ids])/60.,0.,4.),receiving[ids]))
        x=self.torch.from_numpy(observation.astype(np.float32).clip(-10,10))
        with self.torch.no_grad():
            dist,value=self.net(x)
            actions=dist.sample() if self.training else dist.mode
            logp=dist.log_prob(actions)
        self.choice[ids]=actions.numpy()
        self.next_decision[ids]=t.frame+24
        for i,w in enumerate(ids):
            a=int(self.choice[w])
            self.log[w].append([t.frame,int(p.count[w]),a,float(1000*gap[i])])
            if self.training:
                self.records.setdefault(w,[]).append([x[i],a,logp[i].item(),value[i].item(),0.,0,self.torch.empty(0)])

    def apply(self,t,p,commands,live):
        active=live & (self.start>=0) & (self.choice>0) & np.isin(p.stage,[2,3])
        if not active.any():return commands
        styles=self.styles[self.choice]
        received=active & (p.stage==3)
        # Preserve the momentary grip and wrist preload when changing phase.
        out=commands.copy()
        out[received]=self.path.anchor[received]
        idx=np.ix_(received & (styles=='policy_thumb'),self.thumb)
        out[idx]=commands[idx]
        goal=self.posture-.075*t.velocity.clip(-4.,4.)
        motor=t.commands(self.path.zero,joint_goal=goal,limit=False)+self.bias
        ramp=np.clip((t.frame-self.start+1)/3.,0.,1.)*self.pressures[self.choice]*.001
        motor[:,self.lateral]+=ramp[:,None]*self.sign
        motor[:,self.lateral+1]-=ramp[:,None]*self.sign
        ix=np.ix_(active,self.wrist|self.donors)
        out[ix]=t.prev[ix]+(motor[ix]-t.prev[ix]).clip(-.005,.005)
        moving=received & np.isin(styles,['thumb','loaded','partial_bias'])
        if moving.any():
            observed=self.path.command(t,np.flatnonzero(moving),t.frame-self.path_start,self.paths[self.choice])
            thumb=np.ix_(moving,self.thumb)
            out[thumb]=observed[thumb]
            donor=np.ix_(moving & (styles!='thumb'),self.donors)
            out[donor]+=.5*(observed[donor]-out[donor])
        return out.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)
