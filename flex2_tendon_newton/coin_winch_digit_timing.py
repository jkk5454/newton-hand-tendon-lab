"""Search and learn per-finger timing of continuous tendon handoffs on Newton GPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from coin_first_handoff_ppo import load_torch, save_checkpoint
from coin_pinch_bridge import measurements
from coin_winch_cycle import sensors
from coin_winch_gpu_ppo import load_base
from coin_winch_handoff_options import episode, observations
from coin_winch_matched_gpu import MatchedTask
from coin_winch_ppo import write
from coin_winch_task import ROOT


# Three finger timing offsets and one wrist offset in 30 Hz frames, followed
# by three signed differential spool offsets in mm. All approach zero smoothly.
SCALES = np.array([3.,3.,4.,2.,4.,3.,4.],np.float32)
ROLES = (('FF','MF','RF'),('FF','MF','RF'),('MF','RF','LF'),('LF','RF','TH'),
         ('LF','TH','FF'),('RF','TH','FF'),('TH','FF','MF'),('TH','FF','MF'))


def candidates(seed, batch, n):
    generator = qmc.Sobol(len(SCALES),scramble=True,seed=seed)
    start = batch*n
    if start:
        generator.fast_forward(start)
    commands = (2*generator.random(n)-1).astype(np.float32)
    if not batch:
        commands[0] = 0
        for i in range(1,min(1+2*len(SCALES),n)):
            commands[i] = 0
            commands[i,(i-1)//2] = (.67 if i%2 else -.67)
    return commands


def actor_critic(torch, width, anchor, *, trailing_features=0):
    stage_one_column = -7 - trailing_features
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.Tanh(),
                                            torch.nn.Linear(64,48),torch.nn.Tanh())
            self.actor = torch.nn.Linear(48,len(anchor))
            self.critic = torch.nn.Linear(48,1)
            self.logstd = torch.nn.Parameter(torch.full((len(anchor),),-.8))
            torch.nn.init.zeros_(self.actor.weight)
            torch.nn.init.zeros_(self.actor.bias)
            self.register_buffer('center',torch.from_numpy(np.arctanh(np.clip(anchor,-.95,.95)).astype(np.float32)))

        def forward(self, x):
            h = self.body(x)
            center = self.actor(h) + self.center*x[:,stage_one_column:stage_one_column+1]  # Stage 1, after the initial grip.
            normal = torch.distributions.Normal(center,self.logstd.clamp(-2,0).exp())
            return torch.distributions.Independent(normal,1), self.critic(h).squeeze(-1)
    return Network()


class DigitTiming:
    def __init__(self, torch, book, actor=None, trials=None, train=False, opening=61):
        self.torch,self.book,self.actor,self.trials,self.train = torch,book,actor,trials,train
        self.opening = opening

    def reset(self, task):
        n = task.env.n
        self.last_count = np.zeros(n,int)
        self.parameters = np.zeros((n,len(SCALES)),np.float32)
        self.applied = np.zeros_like(self.parameters)
        self.decisions = self.changed = 0
        self.records = [[] for _ in range(n)]
        self.first_quality = np.zeros(n)
        self.crossed = np.zeros(n,bool)
        self.opposed_hold = np.zeros(n,int)
        self.phases = np.zeros((n,8),int)
        self.joint_group = np.array([s[:2] for s in task.names])
        self.names = [s for s,_ in task.env.drive.pairs]
        self.pair_group = np.array([s[:2] for s in self.names])

    def adapt(self, task, p, selected, offset, live):
        if task.frame == 0:
            # The canonical opening completes the very first physical pinch on GPU.
            selected[:] = self.opening
            offset[:] = 0
        idx = np.flatnonzero(live & (p.count!=self.last_count))
        if len(idx):
            if self.trials is not None:
                self.parameters[idx] = self.trials[idx]
            else:
                x = self.torch.from_numpy(observations(sensors(task,p,True)[idx],p.stage[idx]))
                with self.torch.no_grad():
                    dist,v = self.actor(x)
                    a = dist.sample() if self.train else dist.mean
                    lp = dist.log_prob(a)
                self.parameters[idx] = a.tanh().numpy()
                if self.train:
                    for i,w in enumerate(idx):
                        self.records[w].append([x[i],a[i],lp[i].item(),v[i].item(),0.,0,self.torch.empty(0)])
            self.phases[idx,p.stage[idx]] += 1
            self.decisions += len(idx)
            self.changed += int(np.any(np.abs(self.parameters[idx])>1.e-6,axis=1).sum())
        self.last_count[:] = p.count
        if task.frame:
            phase = live & p.valid & (p.count==1)
            center,axis = measurements(task.env)
            flip = (1.-np.sum(p.face*axis,axis=1)).clip(0,2)*.5
            travel = ((p.origin[:,1]-center[:,1]*1000)/16.).clip(0,1)
            pivot = (task.env.load[:,1]/.035).clip(0,1)
            landing = np.minimum(np.where(p.parity>0,task.env.positive[:,1],task.env.negative[:,1]),
                                 np.where(p.parity>0,task.env.negative[:,2],task.env.positive[:,2]))
            loaded = (landing/.035).clip(0,1)
            quality = pivot*flip*travel + p.cross*(.8+loaded*flip*travel) + .5*p.hold
            new = np.where(phase,np.maximum(self.first_quality,quality),self.first_quality)
            if self.train:
                for w in np.flatnonzero(new>self.first_quality):
                    if self.records[w]:
                        row = self.records[w][-1]
                        row[4] += .998**row[5]*1.5*(new[w]-self.first_quality[w])
            self.first_quality = new
            self.crossed |= phase & p.cross
            self.opposed_hold = np.maximum(self.opposed_hold,np.where(phase,p.hold,0))

    def reward(self, reward, live):
        if self.train:
            for w in np.flatnonzero(live):
                if self.records[w]:
                    row = self.records[w][-1]
                    row[4] += .998**row[5]*float(reward[w])
                    row[5] += 1

    def coordinate(self, task, p, selected, offset, action, live):
        # Smooth over three control frames; no direct torque or disk input.
        self.applied[live] += .45*(self.parameters[live]-self.applied[live])
        u = self.applied*SCALES
        base_index = self.book['start'][selected]
        length = self.book['length'][selected]
        reference = self.book['posture']
        def at(age):
            k = np.clip(age,0,length-1)
            low = k.astype(int)
            left,right = base_index+low,base_index+np.minimum(low+1,length-1)
            weight = (k-low)[:,None]
            action = (1-weight)*self.book['actions'][left]+weight*self.book['actions'][right]
            q = task.ref[np.minimum(reference[left]+1,len(task.ref)-1)]
            v = task.ref[np.minimum(reference[right]+1,len(task.ref)-1)]
            return action, task.base+(1-weight)*q+weight*v-task.ref[0]
        out, goal = at(offset)
        roles = np.asarray(ROLES)[p.stage]
        for j in range(4):
            digit = roles[:,j] if j<3 else np.full(len(live),'WR')
            source,posture = at(offset+u[:,j])
            joint_mask = digit[:,None]==self.joint_group
            motor_mask = digit[:,None]==self.pair_group
            out = np.where(np.tile(motor_mask,(1,2)),source,out)
            goal = np.where(joint_mask,posture,goal)
        for j,role,suffix in ((4,1,'2'),(5,0,'4'),(6,2,'3')):
            names = np.char.add(roles[:,role],suffix)
            mask = names[:,None]==np.asarray(self.names)
            out[:,:19] += mask*(u[:,j:j+1]/task.action_mm)
        return out.astype(np.float32),goal


def run(args):
    torch = load_torch(ROOT.parents[1]/'newton_f/.venv/lib/python3.12/site-packages')
    book,base = load_base(torch,args.base)
    if book['phase'][61]!=0:
        raise ValueError('This repertoire must include the verified opening at index 61')
    task = MatchedTask(args.recording,args.worlds)
    if args.mode=='train':
        task.landing_directory = args.output/'training_boundaries'
    if args.mode=='evaluate' and args.record and args.worlds>1:
        task.record_all_worlds()
    args.output.mkdir(exist_ok=True,parents=True)
    cfg = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('updates','output')}
    for key,file in [('base_sha256',args.base),('model_sha256',task.env.source)]:
        cfg[key] = hashlib.sha256(file.read_bytes()).hexdigest()
    opening, center = 61,None
    if args.landing_trials:
        protocol = json.loads((args.landing_trials.parent/'protocol.json').read_text())
        if protocol['base_sha256']!=cfg['base_sha256'] or protocol['mjcf_sha256']!=cfg['model_sha256']:
            raise ValueError('Verified opening came from a different model')
        baselines = [(r,x) for r in json.loads(args.landing_trials.read_text()) for x in r['cases'] if len(x['events'])>=2]
        if not baselines:raise ValueError('No audited landing to start from')
        r,x=max(baselines,key=lambda rx:(len(rx[1]['events']),rx[1]['loops'],rx[1]['frames']))
        opening,center = int(x['program']),np.asarray(r['offset_mm'])
        cfg.update(opening=opening,landing_center=center.tolist())
    manifest = args.output/'protocol.json'
    if manifest.exists() and cfg!=json.loads(manifest.read_text()):
        raise ValueError('Cannot resume with a changed evaluation or training protocol')
    write(manifest,cfg)
    def rollout(control,seed,training,record=False):
        centers = np.zeros((args.worlds,3))
        noise = args.jitter_mm
        if center is not None and (args.mode=='search' or args.training_start):
            centers[:] = center
        if center is not None and training:
            # Train on actual landings plus independent full-range starts, with a single reset per trajectory.
            split = max(1,args.worlds//2)
            centers[:split] = center
            noise = np.full(args.worlds,args.jitter_mm)
            noise[:split] = min(.02,args.jitter_mm)
            noise[0] = 0.
        r = episode(torch,base,book,task,seed,noise,args.horizon,args.loops,training,
                    center_mm=centers,rolling=control,record=args.output if record else None)[1]
        if not training:r.update(start_center_mm=centers[0].tolist(),training_start=bool(args.training_start or args.mode=='search'))
        return r
    if args.mode=='search':
        for batch in range(args.updates):
            file = args.output/f'sweep_{batch:04d}.json'
            if file.exists():continue
            u = candidates(args.seed,batch,args.worlds)
            control = DigitTiming(torch,book,trials=u,opening=opening)
            r = rollout(control,args.seed,False)
            for i,trial in enumerate(r['results']):
                trial.update(command=u[i].tolist(),quality=float(control.first_quality[i]),
                             crossed=bool(control.crossed[i]),hold=int(control.opposed_hold[i]))
            write(file,r)
            print(batch,max(len(t['events']) for t in r['results']),control.first_quality.max(),flush=True)
        return
    weights = sorted(args.output.glob('timing_*.pt')) if args.mode=='train' else []
    path = weights[-1] if weights else args.weights
    ck = torch.load(path,weights_only=True,map_location='cpu') if path else None
    if ck and (ck['base_sha256']!=cfg['base_sha256'] or ck['model_sha256']!=cfg['model_sha256'] or ck.get('opening',61)!=opening):
        raise ValueError('Checkpoint model or action library differs')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if ck:
        anchor = np.array(ck['anchor'])
    else:
        if args.mode!='train':raise ValueError('Evaluation needs frozen weights')
        anchor = np.zeros(len(SCALES))
        if args.search:
            old = json.loads((args.search.parent/'protocol.json').read_text())
            if any(old[k]!=cfg[k] for k in ('base_sha256','model_sha256')) or old.get('opening',61)!=opening or old['mode']!='search':
                raise ValueError('Incompatible search')
            trials = json.loads(args.search.read_text())['results']
            best = max(trials,key=lambda t:(len(t['events']),t['hold'],t['quality']))
            anchor = np.array(best['command'])
    actor = actor_critic(torch,book['entry'].shape[1]+8,anchor)
    if ck: actor.load_state_dict(ck['actor'])
    control = DigitTiming(torch,book,actor=actor,train=args.mode=='train',opening=opening)
    if args.mode=='evaluate':
        r = rollout(control,args.seed,False,args.record)
        r.update(controller='digit_timing_ppo',weights=str(args.weights),
                 first_phase_quality=control.first_quality.tolist(),decision_counts=control.phases.tolist())
        write(args.output/'evaluation.json',r)
        return
    optimizer = torch.optim.Adam(actor.parameters(),lr=.0006)
    history = []
    def save():
        save_checkpoint(torch,dict(actor=actor.state_dict(),base_sha256=cfg['base_sha256'],model_sha256=cfg['model_sha256'],
                        anchor=anchor.tolist(),opening=opening,optimizer=optimizer.state_dict(),history=history,
                        torch_rng=torch.get_rng_state(),rng=json.dumps(rng.bit_generator.state)),
                        args.output/f'timing_{len(history):04d}.pt')
        write(args.output/'training.json',history)
    if weights:
        history = ck['history']
        optimizer.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['torch_rng'])
        rng.bit_generator.state=json.loads(ck['rng'])
    else:
        save()
    from coin_winch_choice_ppo import Selector
    updater = Selector(torch,actor,True,gamma=.998,gae_lambda=.997)
    while len(history)<args.updates:
        seed = int(rng.integers(2**30))
        r = rollout(control,seed,True)
        updater.records = {w:steps for w,steps in enumerate(control.records) if steps}
        cnt = np.array(r['world_event_counts'])
        history.append(dict(update=len(history)+1,frames=r['frames'],initial=int((cnt>=1).sum()),
                            first=int((cnt>=2).sum()),second=int((cnt>=3).sum()),full=int((cnt>=8).sum()),
                            max_loops=int(max(0,cnt.max()-1)//7),crossed=int(control.crossed.sum()),
                            max_hold=int(control.opposed_hold.max()),decisions=updater.update(optimizer,rng)))
        save()
        print(history[-1],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('search','train','evaluate'))
    for flag in ('base','recording','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--search',type=Path)
    parser.add_argument('--landing-trials',type=Path)
    parser.add_argument('--training-start',action='store_true',help='Evaluate the previously used training start')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--worlds',type=int,default=32)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--updates',type=int,default=1)
    parser.add_argument('--loops',type=int,default=10)
    parser.add_argument('--horizon',type=int,default=3500)
    parser.add_argument('--jitter-mm',type=float,default=0.)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    if min(args.worlds,args.updates,args.horizon,args.loops)<1 or not np.isfinite(args.jitter_mm) or args.jitter_mm<0:
        parser.error('Invalid world count, duration or start displacement')
    run(args)
