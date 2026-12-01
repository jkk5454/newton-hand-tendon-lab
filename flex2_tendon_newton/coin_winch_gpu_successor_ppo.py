"""Train later tendon handoffs from physically reached GPU states and from the original pinch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from coin_first_handoff_ppo import load_torch,save_checkpoint
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_gpu_ppo import Coordination,load_base,make_actor
from coin_winch_handoff_options import episode
from coin_winch_matched_gpu import MatchedTask
from coin_winch_ppo import write
from coin_winch_task import ROOT


COLUMNS = np.r_[0:23,46:65,103:111]
SCALE = np.r_[np.full(23,.35),np.full(3,.15),np.full(3,.3),
              np.full(3,.18),np.full(3,.45),np.full(7,.3),np.full(5,.55),np.full(3,.45)]
WIDTH = 8


def alternatives(book, obs, phase, default):
    pool = np.flatnonzero(book['phase']==phase)
    if not len(pool) or default not in pool:
        raise ValueError('Missing handoff options for the current contact state')
    delta = (book['entry'][pool][:,COLUMNS]-obs[COLUMNS])/SCALE
    clipped = np.clip(delta,-5,5)
    distance = .15*np.mean(clipped[:,:23]**2,axis=1)+np.mean(clipped[:,23:]**2,axis=1)
    ordered = [int(np.flatnonzero(pool==default)[0])]
    ordered += [i for i in np.argsort(distance,kind='stable') if i!=ordered[0]]
    ids = np.resize(ordered,WIDTH) if len(ordered)<WIDTH else np.array(ordered[:WIDTH])
    enabled = np.arange(WIDTH)<len(ordered)
    x = np.column_stack((clipped[ids],np.broadcast_to((obs[COLUMNS]/SCALE).clip(-6,6),(WIDTH,len(SCALE))),
                         distance[ids].clip(0,8),np.arange(WIDTH)==0,
                         np.broadcast_to(np.eye(8)[phase],(WIDTH,8)),enabled)).astype(np.float32)
    return pool[ids],x


def ranker(torch):
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=torch.nn.Sequential(torch.nn.Linear(2*len(COLUMNS)+11,64),torch.nn.Tanh(),
                                             torch.nn.Linear(64,32),torch.nn.Tanh())
            self.rank,self.critic = torch.nn.Linear(32,1),torch.nn.Linear(32,1)
            torch.nn.init.zeros_(self.rank.weight)
            torch.nn.init.zeros_(self.rank.bias)
        def forward(self,x):
            h=self.encoder(x)
            logits=self.rank(h).squeeze(-1)+.2*x[:,:,-10]-.06*x[:,:,-11]
            allowed=x[:,:,-1]>0
            value=self.critic((h*allowed[:,:,None]).sum(1)/allowed.sum(1,keepdim=True)).squeeze(-1)
            return torch.distributions.Categorical(logits=logits.masked_fill(~allowed,-1.e8)),value
    return Network()


class Successor(Selector):
    def __init__(self,torch,net,training,opening,book):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.opening,self.book=opening,book
        self.training_stages=None

    def reset(self,task):
        self.opening.reset(task)
        self.records.clear()
        self.decisions=self.changed=0
        self.seen=np.full(task.env.n,-1)
        self.program=np.full(task.env.n,-1)
        self.chosen=[[] for _ in range(task.env.n)]

    def adapt(self,task,p,selected,offset,live):
        early = live & (p.count<2)
        if early.any():self.opening.adapt(task,p,selected,offset,early)
        idx=np.flatnonzero(live & (p.count>=2) & ((p.count!=self.seen)|(selected!=self.program)))
        if len(idx):
            obs=sensors(task,p,True)
            for w in idx:
                ids,features=alternatives(self.book,obs[w],p.stage[w],selected[w])
                x=self.torch.from_numpy(features)
                train_here=self.training and (self.training_stages is None or p.stage[w] in self.training_stages)
                with self.torch.no_grad():
                    dist,value=self.net(x[None])
                    action=dist.sample() if train_here else dist.mode
                a=action.item()
                if train_here:
                    self.records.setdefault(w,[]).append([x,a,dist.log_prob(action).item(),value.item(),0.,0,self.torch.empty(0)])
                self.chosen[w].append((int(task.frame),int(p.count[w]),int(ids[a]),a))
                selected[w],offset[w]=ids[a],0
                self.decisions+=1
                self.changed+=int(a!=0)
        self.program[:]=selected
        self.seen[:]=p.count

    def correct(self,task,p,action,live):
        early = live & (p.count<2)
        if not early.any():return action
        adjusted=self.opening.correct(task,p,action,early)
        return np.where(early[:,None],adjusted,action)


class BoundaryTrials(Successor):
    """Compare the whole on-phase motor library starting with the same real receiving grip."""
    def __init__(self,torch,net,opening,book,programs,age,blend=None,receiver=None,gains=None,prepare_receiver=False):
        super().__init__(torch,net,False,opening,book)
        self.programs,self.age = programs,age
        self.blend = blend
        self.receiver,self.gains=receiver,gains
        self.prepare_receiver=prepare_receiver

    def reset(self,task):
        super().reset(task)
        self.begin=task.frame
        self.max_hold=np.zeros(task.env.n,int)
        self.cross=np.zeros(task.env.n,bool)
        self.initial_count=None
        self.incoming=task.prev.copy()
        self.receiver_frames=np.zeros(task.env.n,int)
        self.best_error=np.full(task.env.n,np.inf)
        self.crossed_error=np.full(task.env.n,np.inf)
        self.receiving_load=np.zeros(task.env.n)
        self.shared_thumb_steps=np.zeros(task.env.n,int)
        if getattr(self,'capture_clip',False):
            self.frame_rows=[]
            self.qualified_frame=np.zeros(task.env.n,int)
            self.initial_load=task.env.load.copy()
            self.initial_tension=task.env.drive.tension.numpy()
            task.initial_poses=task.env.q.copy()

    def adapt(self,task,p,selected,offset,live):
        super().adapt(task,p,selected,offset,live)
        if task.frame==self.begin:
            selected[:]=self.programs
            offset[:]=np.minimum(self.age,self.book['length'][selected]-1)
            self.program[:]=selected
            self.initial_count=p.count.copy()
    def after_step(self,task,p,previous,live):
        eligible=live & p.valid & (previous==self.initial_count)
        stage=np.where(previous==0,0,(previous-1)%7+1)
        landed=eligible & (p.count>previous)
        if getattr(self,'capture_clip',False):
            self.frame_rows.append(task.env.last_rows)
            self.qualified_frame[landed]=task.frame
        if hasattr(self,'path_directory'):
            if not hasattr(self,'path_samples'):
                self.path_samples=[]
            self.path_samples.append((task.env.s[:,0,:6].copy(),task.live_q.copy(),
                                      task.env.load.copy(),task.prev.copy()))
            for w in np.flatnonzero(landed):
                pose,joints,loads,strokes=[np.stack([frame[k][w] for frame in self.path_samples])
                                           for k in range(4)]
                self.path_directory.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(self.path_directory/f'phase_{stage[w]}_program_{self.programs[w]}_world_{w:03d}.npz',
                                    pose=pose,joints=joints,loads=loads,strokes=strokes,
                                    first_frame=self.begin+1,last_frame=task.frame,
                                    source_file=str(self.entry_sources[w]),
                                    program=self.programs[w],accepted_events=p.count[w])
        dorsal=eligible & np.isin(stage,[1,2])
        # Progress clears its rolling counter and crossing flag on the seventh qualified frame.
        self.max_hold=np.maximum(self.max_hold,np.where(dorsal & landed,7,np.where(eligible,p.hold,0)))
        self.cross |= dorsal & (p.cross | landed)
        for w in np.flatnonzero(dorsal):
            self.receiving_load[w]=max(self.receiving_load[w],task.env.load[w,stage[w]+1])
        for w in np.flatnonzero(eligible & (stage==3)):
            loaded=task.env.bits[w,0,:,0]
            self.receiving_load[w]=max(self.receiving_load[w],task.env.load[w,4])
            shared=np.count_nonzero(((loaded & 16)!=0) & ((loaded & 12)!=0))
            self.shared_thumb_steps[w]=max(self.shared_thumb_steps[w],shared)

    def filter_spools(self,task,p,commands,live):
        if self.blend is None:return commands
        elapsed=task.frame-self.begin+1
        t=np.clip(elapsed/np.maximum(1,self.blend),0,1)
        mix=(t*t*(3-2*t))[:,None]
        return ((1-mix)*self.incoming+mix*commands).astype(np.float32)

    def coordinate(self,task,p,selected,offset,action,live):
        goal=task.base+task.ref[np.minimum(task.policy_frame+1,len(task.ref)-1)]-task.ref[0]
        if self.receiver is None:return action,goal
        for w in np.flatnonzero(live & (p.cross | self.prepare_receiver) & np.isin(p.stage,[1,2]) & (self.gains>0)):
            idx,delta,error=self.receiver.correction(task,p,w,p.stage[w])
            goal[w,idx] = task.live_q[w,idx] + self.gains[w]*delta
            self.receiver_frames[w]+=1
            self.best_error[w]=min(self.best_error[w],error)
            if p.cross[w]:
                self.crossed_error[w]=min(self.crossed_error[w],error)
        return action,goal

    def save_second_clip(self,task,start,directory,source):
        from coin_winch_motion import write_drive_rollout
        qualified=np.flatnonzero(self.qualified_frame)
        if not len(qualified):return
        w=min(qualified,key=lambda i:(self.qualified_frame[i],i))
        if isinstance(start,list):
            source=self.entry_sources[w]
            start=start[w]
        n=int(self.qualified_frame[w]-self.begin)
        frames=[{**rows[w],'source_frame':rows[w]['frame'],'frame':i+1} for i,rows in enumerate(self.frame_rows[:n])]
        measured=[tuple(a[w] for a in frame) for frame in task.all_frames[:n]]
        tail=frames[-7:]
        ref=start[1]['s'][0,:6]
        parity=int(start[2]['parity'][0])
        left,right=('positive_N','negative_N') if parity<0 else ('negative_N','positive_N')
        opposed=min(min(row[left][2],row[right][3]) for row in tail)
        direction=min(float(np.rad2deg(np.arccos(np.clip(ref[3:]@row['axis_palm'],-1,1)))) for row in tail)
        travel=min(ref[1]-row['center_palm_mm'][1] for row in tail)
        worst=max(row['max_overlap_mm'] for row in frames)
        if len(tail)!=7 or opposed<.012 or direction<150 or travel<10 or worst>=.25:
            raise ValueError('The saved ring/little grip failed independent segment checks')
        event=dict(event='out_RF_LF',frame=n,source_frame=int(self.qualified_frame[w]),
                   qualified_frames=7,min_opposed_N=opposed,min_turn_deg=direction,min_lateral_mm=float(travel))
        report=dict(events=[event],failure=None,max_overlap_mm=worst,certified_loops=0,conditional=True)
        write_drive_rollout(directory,task,w,measured,report,frames)
        write(directory/'evaluation.json',dict(controller='conditional_ring_little',backend=task.backend,
              gravity=task.env.gravity_m_s2,source_boundary=str(source),source_frame=self.begin,world=int(w),
              initial_load_N=self.initial_load[w].tolist(),initial_tension_N=float(max(self.initial_tension[w])),
              max_applied_coin_force=task.env.coin_input_peak,max_direct_servo_force=task.env.servo_force_peak))


def boundary(path,*,allow_dwell=False):
    with np.load(path,allow_pickle=False) as z:
        snap={k:z[k] for k in z.files if not k.startswith('progress_')}
        p={k.removeprefix('progress_'):z[k] for k in z.files if k.startswith('progress_')}
    dwell=(allow_dwell and str(snap.get('sample_kind',''))=='first_pair_dwell' and int(p['count'][0])==1
           and bool(p['cross'][0]) and int(p['hold'][0])==1)
    if (int(p['count'][0])<2 and not dwell) or not bool(p['valid'][0]):
        raise ValueError('Boundary must be a valid physical landing')
    return int(snap['frame']),snap,p


class PinchTrials(BoundaryTrials):
    """After the first qualified RF/LF contact, retain measured spool positions for up to seven frames."""
    # Per-frame spool travel in mm, extra common stroke in mm, include wrist.
    settings = ((None,0.,False),(0.,0.,False),(.5,0.,False),(1.5,0.,False),
                (.5,.5,False),(.5,1.,False),(.5,0.,True),(.5,.5,True))

    def seating_setting(self,w):
        return self.settings[w%len(self.settings)]

    def reset(self,task):
        super().reset(task)
        self.trigger=np.full(task.env.n,-1)
        labels=task.env.drive.labels
        self.jaws=np.array([s.startswith(('RF','LF')) for s in labels])
        self.wrist=np.array([s.startswith('WR') for s in labels])
        self.anchor=task.prev.copy()

    def filter_spools(self,task,p,commands,live):
        eligible=live & (p.count==self.initial_count) & (p.stage==2)
        new=eligible & (p.hold>0) & (self.trigger<0)
        self.trigger[new]=task.frame
        self.anchor[new]=task.prev[new]
        out=commands.copy()
        for w in np.flatnonzero(eligible & (self.trigger>=0) & (task.frame-self.trigger<7)):
            rate,common,wrist=self.seating_setting(w)
            if rate is None:
                continue
            mask=self.jaws | (self.wrist & wrist)
            target=commands[w,mask] if common==0 else self.anchor[w,mask]+.001*common*self.jaws[mask]
            # Captured commands are in metres. A zero rate holds the spool at its first contact value.
            out[w,mask]=task.prev[w,mask]+np.clip(target-task.prev[w,mask],-.001*rate,.001*rate)
        return np.clip(out,-task.env.drive.params.max_travel,task.env.drive.params.max_travel)


class LittleCupTrials(PinchTrials):
    """Vary only the little metacarpal's antagonistic spools during the second pivot."""
    pulses=((0.,0),(-1.5,0),(1.5,0),(-3.,0),(3.,0),(-4.5,0),(4.5,0),(3.,3))

    def seating_setting(self,w):
        return .5,0.,False

    def reset(self,task):
        super().reset(task)
        self.channels=[task.env.drive.labels.index('LF5_single_'+side) for side in ('flex','extend')]
        self.peak_change_mm=np.zeros(task.env.n)

    def filter_spools(self,task,p,commands,live):
        proposed=commands.copy()
        limit=task.env.drive.params.max_travel
        for w in np.flatnonzero(live & (p.stage==2) & (p.count==self.initial_count)):
            amplitude,delay=self.pulses[w%len(self.pulses)]
            age=task.frame-self.begin+1-delay
            if 0<age<14:
                change=.001*amplitude*np.sin(np.pi*age/14)**2
                proposed[w,self.channels]=np.clip(commands[w,self.channels]+np.array([change,-change]),-limit,limit)
        out=super().filter_spools(task,p,proposed,live)
        baseline=super().filter_spools(task,p,commands,live)
        self.peak_change_mm=np.maximum(self.peak_change_mm,np.max(abs(out[:,self.channels]-baseline[:,self.channels]),axis=1)*1000)
        return out


class ContactLimitedSuccessor(Successor):
    """Replay a measured physical receiving program and slow its spools once both faces carry load."""
    def __init__(self,*args,pinch_program,rate_mm):
        super().__init__(*args)
        self.pinch_program=pinch_program
        self.rate_m=.001*rate_mm

    def reset(self,task):
        super().reset(task)
        self.landing_count=np.full(task.env.n,-1)
        self.trigger=np.full(task.env.n,-1)
        self.seated=np.zeros(task.env.n,int)
        self.overrides=[[] for _ in range(task.env.n)]
        self.jaws=np.array([s.startswith(('RF','LF')) for s in task.env.drive.labels])

    def adapt(self,task,p,selected,offset,live):
        super().adapt(task,p,selected,offset,live)
        arrival=live & (p.stage==2) & (self.landing_count!=p.count)
        self.landing_count[arrival]=p.count[arrival]
        self.trigger[arrival]=-1
        for w in np.flatnonzero(arrival):
            self.overrides[w].append(dict(frame=int(task.frame),suggested=int(selected[w]),applied=self.pinch_program))
        selected[arrival]=self.pinch_program
        self.program[arrival]=self.pinch_program
        offset[arrival]=0

    def filter_spools(self,task,p,commands,live):
        eligible=live & (p.stage==2)
        new=eligible & (self.trigger<0) & (p.hold>0)
        self.trigger[new]=task.frame
        self.seated[new]+=1
        active=eligible & (self.trigger>=0) & (task.frame-self.trigger<7)
        mask=np.ix_(active,self.jaws)
        out=commands.copy()
        out[mask]=task.prev[mask]+np.clip(commands[mask]-task.prev[mask],-self.rate_m,self.rate_m)
        return out


def run(args):
    torch=load_torch(ROOT.parents[1]/'newton_f/.venv/lib/python3.12/site-packages')
    book,base=load_base(torch,args.base)
    ck_open=torch.load(args.opening,weights_only=True,map_location='cpu')
    opening_actor=make_actor(torch,book['entry'].shape[1]+11,ck_open['bias'])
    opening_actor.load_state_dict(ck_open['actor'])
    opening=Coordination(torch,opening_actor,False,ck_open['elites'],book)
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    net=ranker(torch)
    task=MatchedTask(args.recording,args.worlds,compact=args.compact)
    train=args.mode=='train'
    control=Successor(torch,net,train,opening,book)
    if args.pinch_program is not None:
        if args.pinch_program not in np.flatnonzero(book['phase']==2):
            raise ValueError('The requested motor program must be a second dorsal handoff')
        control=ContactLimitedSuccessor(torch,net,train,opening,book,
                                       pinch_program=args.pinch_program,rate_mm=args.pinch_rate_mm)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('output','updates')}
    if args.peer_boundaries:cfg['peer_boundaries']=[str(v) for v in args.peer_boundaries]
    cfg.update(base_hash=hashlib.sha256(args.base.read_bytes()).hexdigest(),
               opening_hash=hashlib.sha256(args.opening.read_bytes()).hexdigest(),
               model_hash=hashlib.sha256(task.env.source.read_bytes()).hexdigest())
    if ck_open['base_sha256']!=cfg['base_hash'] or ck_open['mjcf_sha256']!=cfg['model_hash']:
        raise ValueError('Incompatible starting policy')
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=args.output/'protocol.json'
    if protocol.exists():
        original=json.loads(protocol.read_text())
        original.setdefault('boundary_file',None)
        original.setdefault('entry_age',0)
        original.setdefault('blend_sweep',False)
        original.setdefault('receiver_sweep',False)
        original.setdefault('candidate_screen',None)
        original.setdefault('prepare_receiver',False)
        original.setdefault('seat_program',None)
        original.setdefault('pinch_program',None)
        original.setdefault('pinch_rate_mm',.5)
        original.setdefault('opening_from',None)
        original.setdefault('save_paths',False)
        original.setdefault('peer_boundaries',None)
        original.setdefault('little_cup',False)
        original.setdefault('cup_retest_mm',None)
        if original!=cfg:raise ValueError('Changed experiment settings')
    write(protocol,cfg)
    if args.mode=='screen':
        if not args.boundary_file: raise ValueError('Select a real GPU training boundary')
        start=boundary(args.boundary_file)
        count=int(start[2]['count'][0])
        entry_sources=[args.boundary_file]*args.worlds
        if args.peer_boundaries:
            sources=[args.boundary_file,*args.peer_boundaries]
            variants=2 if args.cup_retest_mm is not None else len(PinchTrials.settings)
            if len(set(sources))!=len(sources) or args.worlds%(variants*len(sources)):
                raise ValueError('Give each distinct incoming grip equal sets of all requested receiving actions')
            entry_sources=[sources[(w//variants)%len(sources)] for w in range(args.worlds)]
            states={file:boundary(file) for file in sources}
            start=[states[file] for file in entry_sources]
        phase=(count-1)%7+1
        options=np.flatnonzero(book['phase']==phase)
        if args.seat_program is not None:
            if phase!=2 or args.seat_program not in options:
                raise ValueError('Select a second-beat program from a real middle/ring landing')
            options=np.full(args.worlds,args.seat_program)
        blends=np.zeros(len(options),int)
        receiver,gains=None,np.zeros(len(options))
        jacobian_errors=None
        if args.blend_sweep or args.receiver_sweep:
            from coin_winch_motion_search import Progress
            from coin_winch_cycle import restore
            task.reset(args.seed)
            prog=Progress(task)
            restore(task,prog,start)
            obs=sensors(task,prog,True)[0]
            from coin_winch_handoff_options import observations
            with torch.no_grad():
                default=base(torch.from_numpy(observations(obs[None],np.array([phase]))))[0].mode.item()
            nearest,_=alternatives(book,obs,phase,default)
            if args.candidate_screen:
                measured=[]
                for file in sorted(args.candidate_screen.glob('conditional_*.json')):
                    source=json.loads(file.read_text())
                    if source['boundary']!=str(args.boundary_file):raise ValueError('Candidate screening state changed')
                    measured.extend(x for x in source['results'] if x['crossed'])
                if not measured:raise ValueError('Candidate screen contains no measured pivot crossing')
                measured.sort(key=lambda x:(-x['events'],-x['max_hold'],x['program']))
                nearest=np.asarray(list(dict.fromkeys([x['program'] for x in measured]+list(nearest)))[:WIDTH])
            options=np.tile(nearest,4)
            blends=np.repeat([0,4,8,14],len(nearest))
            if args.receiver_sweep:
                from coin_winch_receiver_geometry import ReceiverGeometry
                receiver=ReceiverGeometry(task,args.recording)
                jacobian_errors=receiver.validate(task)
                gains=np.repeat([0.,.45,.9,1.4],len(nearest))
                blends=np.full(len(options),4 if args.blend_sweep else 0)
        task.landing_directory=args.output/'conditional_boundaries'
        offset=int(args.entry_age)
        for lo in range(0,len(options),args.worlds):
            file=args.output/f'conditional_{lo:04d}.json'
            if file.exists():continue
            ids=options[lo:lo+args.worlds]
            blend=blends[lo:lo+args.worlds]
            trials=LittleCupTrials if args.little_cup else PinchTrials if args.seat_program is not None else BoundaryTrials
            controller=trials(torch,net,opening,book,np.resize(ids,args.worlds),offset,
                                      np.resize(blend,args.worlds) if args.blend_sweep else None,receiver,
                                      np.resize(gains[lo:lo+len(ids)],args.worlds) if args.receiver_sweep else None,
                                      args.prepare_receiver)
            controller.entry_sources=entry_sources
            if args.cup_retest_mm is not None:
                controller.pulses=((0.,0),(args.cup_retest_mm,0))
            if args.save_paths:
                controller.path_directory=args.output/'accepted_paths'
            if args.record and count==2:
                task.record_all_worlds()
                controller.capture_clip=True
            _,r=episode(torch,base,book,task,args.seed+lo,0.,args.horizon,args.loops,True,
                        boundary=start,center_mm=np.zeros((args.worlds,3)),rolling=controller)
            results=[dict(program=int(j),events=int(r['world_event_counts'][w]),crossed=bool(controller.cross[w]),
                          max_hold=int(controller.max_hold[w]),entry_age=offset,blend_frames=int(blend[w]),
                          receiver_gain=float(gains[lo+w]) if args.receiver_sweep else 0.,
                          receiver_frames=int(controller.receiver_frames[w]),
                          peak_receiving_load_N=float(controller.receiving_load[w]),
                          max_shared_thumb_substeps=int(controller.shared_thumb_steps[w]),
                          nearest_after_crossing_mm=float(controller.crossed_error[w]) if np.isfinite(controller.crossed_error[w]) else None,
                          nearest_tip_target_mm=float(controller.best_error[w]) if np.isfinite(controller.best_error[w]) else None) for w,j in enumerate(ids)]
            if args.seat_program is not None:
                for w,row in enumerate(results):
                    rate,common,wrist=controller.seating_setting(w)
                    row.update(trigger_frame=int(controller.trigger[w]),rate_mm=rate,common_mm=common,wrist=wrist,
                               source=str(entry_sources[w]))
                    if args.little_cup:
                        amplitude,delay=controller.pulses[w%len(controller.pulses)]
                        row.update(little_cup_mm=amplitude,delay_frames=delay,
                                   peak_applied_change_mm=float(controller.peak_change_mm[w]))
            if args.record and count==2:
                controller.save_second_clip(task,start,args.output/f'clip_{lo:04d}',args.boundary_file)
            write(file,dict(start_events=count,results=results,boundary=str(args.boundary_file),jacobian_error_mm_per_rad=jacobian_errors,
                            conditional=True,frames=r['frames']))
            print('conditional',lo,[(x['program'],x['events']) for x in results if x['events']>count],flush=True)
        return
    paths=sorted(args.output.glob('successor_*.pt')) if train else []
    weights=paths[-1] if paths else args.weights
    ck=torch.load(weights,weights_only=True,map_location='cpu') if weights else None
    if ck:
        if any(ck[k]!=cfg[k] for k in ('base_hash','opening_hash','model_hash')):raise ValueError('Checkpoint model mismatch')
        net.load_state_dict(ck['policy'])
    if not train:
        if args.record: task.record_all_worlds()
        center=None
        if args.opening_from:
            _,snap,_=boundary(args.opening_from)
            if snap['model_hash'].item()!=cfg['model_hash']:
                raise ValueError('Training origin must be from the same physical hand')
            center=np.broadcast_to(snap['reset_offset_mm'],(args.worlds,3))
        _,r=episode(torch,base,book,task,args.seed,args.jitter_mm,args.horizon,args.loops,False,rolling=control,
                    center_mm=center,record=args.output if args.record else None)
        r.update(controller='gpu_successor_ppo',weights=str(weights),successor_selections=control.chosen)
        if center is not None:
            r.update(training_origin=True,training_origin_mm=center[0].tolist())
        if args.pinch_program is not None:
            r.update(controller='gpu_successor_ppo_with_measured_pinch_feedback',pinch_program=args.pinch_program,
                     pinch_rate_mm=args.pinch_rate_mm,pinch_feedback_activations=control.seated.tolist(),
                     pinch_program_overrides=control.overrides)
        write(args.output/'evaluation.json',r)
        return
    if args.collect:
        task.landing_directory = args.output/'training_boundaries'
    optimizer=torch.optim.Adam(net.parameters(),lr=.0008)
    history=[]
    if paths:
        optimizer.load_state_dict(ck['optimizer']);history=ck['history']
        torch.set_rng_state(ck['torch_rng']);rng.bit_generator.state=json.loads(ck['rng'])
    def save():
        save_checkpoint(torch,dict(policy=net.state_dict(),optimizer=optimizer.state_dict(),history=history,
                        torch_rng=torch.get_rng_state(),rng=json.dumps(rng.bit_generator.state),
                        **{k:cfg[k] for k in ('base_hash','opening_hash','model_hash')}),
                        args.output/f'successor_{len(history):04d}.pt')
        write(args.output/'training.json',history)
    if not paths:save()
    while len(history)<args.updates:
        i=len(history)+1
        seeds = sorted(args.boundaries.glob('events_*.npz')) if args.boundaries else []
        if args.collect:seeds+=sorted((args.output/'training_boundaries').glob('events_*.npz'))
        start=seeds[int(rng.integers(len(seeds)))] if seeds and i%4!=0 else None
        seed=int(rng.integers(2**30))
        if args.collect:
            task.landing_directory = args.output/'training_boundaries'
        _,r=episode(torch,base,book,task,seed,args.jitter_mm,args.horizon,args.loops,True,
                    boundary=boundary(start) if start else None,center_mm=np.zeros((args.worlds,3)),rolling=control)
        count=np.array(r['world_event_counts'])
        history.append(dict(batch=i,start=str(start) if start else 'uninterrupted',start_events=r['start_count'],seed=seed,
                frames=r['frames'],trainable_decisions=control.update(optimizer,rng),first=int((count>=2).sum()),
                second=int((count>=3).sum()),thumb=int((count>=4).sum()),returned=int((count>=8).sum()),
                fresh_events=int((count-r['start_count']).sum())))
        save()
        print(history[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('screen','train','evaluate'))
    for k in ('base','opening','recording','output'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--boundaries',type=Path)
    p.add_argument('--boundary-file',type=Path)
    p.add_argument('--peer-boundaries',nargs='+',type=Path,help='Test the same receiving actions from additional genuine grips at the same frame')
    p.add_argument('--little-cup',action='store_true',help='Test eight early LF5 spindle pulses with identical post-contact seating')
    p.add_argument('--cup-retest-mm',type=float,help='Repeat one early LF5 spool displacement against zero in alternating worlds')
    p.add_argument('--entry-age',type=int,default=0)
    p.add_argument('--blend-sweep',action='store_true')
    p.add_argument('--receiver-sweep',action='store_true')
    p.add_argument('--prepare-receiver',action='store_true',
                   help='Track the receiving digit from the measured grip through the pivot crossing')
    p.add_argument('--seat-program',type=int,
                   help='Compare spool feedback after the first qualified ring/little pinch in this program')
    p.add_argument('--pinch-program',type=int,help='Deploy this measured second-beat choice from an uninterrupted reset')
    p.add_argument('--pinch-rate-mm',type=float,default=.5,help='Maximum jaw spool stroke per frame just after capture')
    p.add_argument('--opening-from',type=Path,help='Start a full evaluation at the original coin placement of a training trajectory')
    p.add_argument('--candidate-screen',type=Path)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--worlds',type=int,default=16)
    p.add_argument('--updates',type=int,default=12)
    p.add_argument('--jitter-mm',type=float,default=.4)
    p.add_argument('--horizon',type=int,default=1500)
    p.add_argument('--loops',type=int,default=5)
    p.add_argument('--collect',action='store_true')
    p.add_argument('--compact',action='store_true')
    p.add_argument('--record',action='store_true')
    p.add_argument('--save-paths',action='store_true',help='Save measured training paths to each newly qualified handoff')
    args=p.parse_args()
    if args.opening_from and args.mode!='evaluate':
        p.error('--opening-from applies to uninterrupted training-origin evaluations')
    if args.peer_boundaries and (args.mode!='screen' or args.seat_program is None):
        p.error('Multiple incoming states require a second-beat receiving-action screen')
    variants=2 if args.cup_retest_mm is not None else len(LittleCupTrials.pulses)
    if args.little_cup and (args.mode!='screen' or args.seat_program is None or args.worlds%variants):
        p.error('The little metacarpal screen needs a receiving program and equal numbers of trials per pulse')
    if args.cup_retest_mm is not None and (not args.little_cup or not np.isfinite(args.cup_retest_mm) or
                                            not 0<abs(args.cup_retest_mm)<=4.5):
        p.error('Retest a nonzero little metacarpal pulse in the screened range of ±4.5 mm')
    if args.prepare_receiver and (args.mode!='screen' or not args.receiver_sweep):
        p.error('--prepare-receiver requires screen --receiver-sweep')
    if args.seat_program is not None and (args.mode!='screen' or args.receiver_sweep or args.blend_sweep):
        p.error('--seat-program is an independent conditional screening experiment')
    if args.pinch_program is not None and (args.mode!='evaluate' or not np.isfinite(args.pinch_rate_mm) or args.pinch_rate_mm<0):
        p.error('--pinch-program requires evaluate and a non-negative finite spool rate')
    if min(args.worlds,args.updates,args.horizon,args.loops)<1 or not np.isfinite(args.jitter_mm) or args.jitter_mm<0 or args.entry_age<0:
        p.error('Invalid sampling parameters')
    run(args)
