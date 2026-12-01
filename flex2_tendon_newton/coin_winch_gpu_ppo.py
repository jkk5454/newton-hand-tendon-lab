"""Learn closed-loop tendon coordination on Newton MuJoCo Warp using the seven-lap MJCF."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from coin_first_handoff_ppo import load_torch, save_checkpoint
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors
from coin_winch_handoff_options import episode, observations, policy
from coin_winch_matched_gpu import MatchedTask
from coin_winch_ppo import write
from coin_winch_task import ROOT


class OpeningTrials:
    def __init__(self, programs):
        self.programs = programs

    def reset(self, task):
        self.decisions = self.changed = 0

    def adapt(self, task, progress, selected, offset, live):
        if task.frame == 0:
            selected[:] = self.programs
            offset[:] = 0

    def reward(self, reward, live):
        pass


def load_base(torch, path):
    ck = torch.load(path, weights_only=True, map_location='cpu')
    book = {k:v.numpy() for k,v in ck['catalogue'].items()}
    frozen = policy(torch,book)
    frozen.anchor(ck['max_logit_correction'])
    frozen.load_state_dict(ck['policy'])
    return book,frozen


def run_trials(torch, base, book, task, args):
    path = args.output/'opening_trials.json'
    programs = np.flatnonzero(book['phase']==0)
    history = json.loads(path.read_text()) if path.exists() else []
    rng = np.random.default_rng(args.seed)
    for repetition in range(args.updates):
        order = rng.permutation(programs)
        # Every program in a sweep gets the same displacement of the free coin.
        shift = (rng.uniform(-1,1,3)*[1,1,.25])*args.jitter_mm if repetition else np.zeros(3)
        for start in range(0,len(order),task.env.n):
            if any(r['sweep']==repetition and r['start']==start for r in history):
                continue
            chunk = order[start:start+task.env.n]
            assigned = np.resize(chunk,task.env.n)
            _, r = episode(torch,base,book,task,args.seed,0.,args.horizon,args.loops,False,
                           center_mm=np.broadcast_to(shift,(task.env.n,3)),rolling=OpeningTrials(assigned))
            cases = [dict(program=int(a),events=x['events'],failure=x['failure'],frames=x['frames'],loops=x['loops'])
                     for a,x in zip(chunk,r['results'])]
            history.append(dict(sweep=repetition,start=start,offset_mm=shift.tolist(),cases=cases))
            write(path,history)
            print('opening',repetition,start,[(x['program'],len(x['events'])) for x in cases],flush=True)


# Action zero continues the stroke. The other choices ease/advance the stroke
# timing, or alter an antagonist pair on the donor or receiver by up to 0.8 mm.
ADJUSTMENTS = 7


def rank_openings(batches, book):
    cases = [x for batch in batches for x in batch['cases']]
    programs = np.unique([x['program'] for x in cases])
    if not len(programs) or np.any(book['phase'][programs] != 0):
        raise ValueError('Expected measured opening programs from the same action library')
    scores = {}
    for k in programs:
        runs = [x for x in cases if x['program'] == k]
        scores[int(k)] = np.mean([4*(len(x['events']) >= 2) + 2*(len(x['events']) >= 3)
                                  + .5*(len(x['events']) >= 1) + .1*min(1,x['frames']/100) for x in runs])
    elite = sorted(scores,key=lambda k:(-scores[k],k))[:8]
    # Keep exploration even if one opening passed and another fell.
    bias = np.array([scores[k] for k in elite])
    return elite, (bias-bias.max()).clip(-1.5,0.).tolist()


def make_actor(torch, width, bias):
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.Tanh(),torch.nn.Linear(64,48),torch.nn.Tanh())
            self.head = torch.nn.Linear(48,len(bias)+ADJUSTMENTS)
            self.value = torch.nn.Linear(48,1)
            torch.nn.init.zeros_(self.head.weight)
            with torch.no_grad():
                self.head.bias.copy_(torch.tensor([*bias,.6,0.,0.,0.,0.,0.,0.]))
            self.register_buffer('is_opening',torch.arange(self.head.out_features)<len(bias))

        def forward(self, x):
            h = self.hidden(x)
            allowed = self.is_opening == (x[:,-1:] > .5)
            logits = self.head(h).masked_fill(~allowed,-1.e8)
            return torch.distributions.Categorical(logits=logits),self.value(h).squeeze(-1)
    return Actor()


class Coordination(Selector):
    def __init__(self, torch, actor, train, elites, book):
        super().__init__(torch,actor,train,gamma=.998,gae_lambda=.997)
        self.elites, self.book = np.asarray(elites), book

    def reset(self,task):
        self.records.clear()
        self.decisions = self.changed = 0
        self.next = np.zeros(task.env.n,int)
        self.target = np.zeros((task.env.n,19))
        self.delta = np.zeros_like(self.target)
        self.history = [[] for _ in range(task.env.n)]
        thumb_pair = next(i for i,(a,_) in enumerate(task.env.drive.pairs) if a == 'TH2')
        # Finger-pair index at each transition, including thumb return and next opening.
        self.donor = np.array([0,0,1,3,3,thumb_pair,thumb_pair,thumb_pair])
        self.receiver = np.array([1,2,3,thumb_pair,thumb_pair,0,0,1])

    def adapt(self, task, p, selected, offset, live):
        idx = np.flatnonzero(live & (task.frame >= self.next))
        if not len(idx):
            return
        initial = task.frame == 0
        obs = observations(sensors(task,p,True)[idx],p.stage[idx])
        context = np.column_stack((np.minimum(task.frame-p.last[idx],120)/60,
                                   np.minimum(offset[idx]/self.book['length'][selected[idx]],2),
                                   np.full(len(idx),float(initial))))
        x = self.torch.from_numpy(np.column_stack((obs,context)).clip(-10,10).astype(np.float32))
        with self.torch.no_grad():
            d,v = self.net(x)
            a = d.sample() if self.training else d.mode
            logp = d.log_prob(a)
        for j,w in enumerate(idx):
            choice = a[j].item()
            if self.training:
                self.records.setdefault(w,[]).append([x[j],choice,logp[j].item(),v[j].item(),0.,0,self.torch.empty(0)])
            previous = int(selected[w])
            if initial:
                selected[w] = self.elites[choice]
                offset[w] = 0
                self.changed += int(previous != selected[w])
                self.next[w] = 14
            else:
                adjustment = choice-len(self.elites)
                self.target[w] = 0
                if adjustment in (1,2):
                    offset[w] = np.clip(offset[w]+(-2 if adjustment==1 else 2),0,self.book['length'][selected[w]]-1)
                elif adjustment >= 3:
                    pair = (self.receiver if adjustment < 5 else self.donor)[p.stage[w]]
                    self.target[w,pair] = (.8 if adjustment in (3,5) else -.8)/task.action_mm
                self.changed += int(adjustment != 0)
                self.next[w] = task.frame+6
            if not self.training:
                self.history[w].append(dict(frame=task.frame,stage=int(p.stage[w]),choice=choice,
                                            program=int(selected[w]),offset=int(offset[w])))
        self.decisions += len(idx)

    def correct(self, task, progress, action, live):
        self.delta[live] += .35*(self.target[live]-self.delta[live])
        corrected = action.copy()
        corrected[:,:19] += self.delta
        return corrected


def run_ppo(torch, base, book, task, args, config):
    training = args.mode == 'train'
    paths = sorted(args.output.glob('ppo_*.pt')) if training else []
    path = paths[-1] if paths else args.weights
    ck = torch.load(path,weights_only=True,map_location='cpu') if path else None
    if ck:
        if ck.get('backend','mujoco-warp') != task.backend or any(ck[k] != config[k] for k in ('base_sha256','mjcf_sha256')):
            raise ValueError('Training and evaluation must use the same hand and action library')
        elites,bias = ck['elites'],ck['bias']
    else:
        if not args.trials:
            raise ValueError('A fresh training run requires GPU opening trials')
        provenance = json.loads((args.trials.parent/'protocol.json').read_text())
        if (provenance.get('backend','mujoco-warp') != task.backend or provenance['mode'] != 'screen'
                or any(provenance[k] != config[k] for k in ('base_sha256','mjcf_sha256'))):
            raise ValueError('Opening trial data came from another scene or policy')
        batches = json.loads(args.trials.read_text())
        elites,bias = rank_openings(batches,book)
        write(args.output/'training_openings.json',batches)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    actor = make_actor(torch,book['entry'].shape[1]+8+3,bias)
    if ck:
        actor.load_state_dict(ck['actor'])
    control = Coordination(torch,actor,training,elites,book)
    if not training:
        _,r = episode(torch,base,book,task,args.seed,args.jitter_mm,args.horizon,args.loops,False,
                      record=args.output if args.record else None,rolling=control)
        r.update(controller='matched_gpu_stroke_ppo',weights=str(path),elites=elites)
        for case,history in zip(r['results'],control.history,strict=True):
            case['adjustments'] = history
        write(args.output/'evaluation.json',r)
        return
    optimizer = torch.optim.Adam(actor.parameters(),lr=.0007)
    history = []
    def save():
        save_checkpoint(torch,dict(backend=task.backend,base_sha256=config['base_sha256'],mjcf_sha256=config['mjcf_sha256'],
                             elites=elites,bias=bias,actor=actor.state_dict(),optimizer=optimizer.state_dict(),
                             history=history,rng=json.dumps(rng.bit_generator.state),torch_rng=torch.get_rng_state()),
                        args.output/f'ppo_{len(history):04d}.pt')
        write(args.output/'training.json',history)
    if paths:
        history = ck['history']
        optimizer.load_state_dict(ck['optimizer'])
        rng.bit_generator.state = json.loads(ck['rng'])
        torch.set_rng_state(ck['torch_rng'])
    else:
        save()
    while len(history)<args.updates:
        seed = int(rng.integers(2**30))
        _,r = episode(torch,base,book,task,seed,args.jitter_mm,args.horizon,args.loops,True,
                      rolling=control,center_mm=np.zeros((task.env.n,3)))
        count = np.array(r['world_event_counts'])
        history.append(dict(update=len(history)+1,seed=seed,decisions=control.update(optimizer,rng),
                            frames=r['frames'],initial=int((count>=1).sum()),first=int((count>=2).sum()),
                            second=int((count>=3).sum()),complete=int((count>=8).sum()),
                            max_loops=int(np.maximum(0,count-1).max()//7)))
        save()
        print(history[-1],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('inspect','screen','train','evaluate'))
    p.add_argument('--base',required=True,type=Path)
    p.add_argument('--recording',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--worlds',type=int,default=16)
    p.add_argument('--backend',choices=('mujoco-warp','vbd'),default='mujoco-warp')
    p.add_argument('--jitter-mm',type=float,default=.4)
    p.add_argument('--updates',type=int,default=24)
    p.add_argument('--loops',type=int,default=10)
    p.add_argument('--horizon',type=int,default=3500)
    p.add_argument('--trials',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    if min(args.worlds,args.horizon,args.updates,args.loops)<1 or not np.isfinite(args.jitter_mm) or args.jitter_mm<0:
        p.error('Use positive world counts, durations and update counts and non-negative jitter')
    args.output.mkdir(exist_ok=True,parents=True)
    torch=load_torch(ROOT.parents[1]/'newton_f/.venv/lib/python3.12/site-packages')
    book,base=load_base(torch,args.base)
    if args.mode=='inspect' and args.worlds != 1:
        p.error('Inspect the nominal single-world model with --worlds 1')
    task=MatchedTask(args.recording,args.worlds,args.backend,mute_drive=args.mode=='inspect' and args.backend=='vbd')
    if args.record and args.mode=='evaluate' and args.worlds>1:
        task.record_all_worlds()
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('updates','output')}
    config['base_sha256']=hashlib.sha256(args.base.read_bytes()).hexdigest()
    config['mjcf_sha256']=hashlib.sha256(task.env.source.read_bytes()).hexdigest()
    manifest=args.output/'protocol.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        saved.setdefault('backend','mujoco-warp')
        if saved!=config:
            raise ValueError('Run configuration differs from its saved protocol')
    write(manifest,config)
    if args.mode=='inspect':
        if task.backend=='vbd':
            write(args.output/'initial_contacts.json',task.env.initial_vbd_contacts())
        else:
            write(args.output/'model_comparison.json',task.env.compare_compiled_model())
    elif args.mode=='screen':
        run_trials(torch,base,book,task,args)
    elif args.mode=='evaluate' and not args.weights:
        _,r=episode(torch,base,book,task,args.seed,args.jitter_mm,args.horizon,args.loops,False,
                    record=args.output if args.record else None)
        write(args.output/'evaluation.json',r)
    else:
        run_ppo(torch,base,book,task,args,config)


if __name__=='__main__':main()
