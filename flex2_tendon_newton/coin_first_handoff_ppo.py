"""Train a contact-conditioned residual policy for the FF/MF to MF/RF coin roll."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import warp as wp

from coin_pinch_bridge import CLAMP_FORCE, FF, MF, RF, evaluate_episode
from coin_rl import CoinPhysics, make_policy, perturbations, write_json
from coin_validation import FPS, GRAPH_STEPS, ROOT


ACTIONS = ('index_release','ring_adduction','ring_raise','middle_raise','catch_advance')
OBSERVATIONS = 20
DECISION_FRAMES = 3


class FirstHandoffPolicy:
    def __init__(self,torch,network,explore=False):
        self.torch,self.network,self.explore = torch,network,explore

    def reset(self,env,origin,direction):
        self.env,self.origin,self.direction = env,origin.copy(),direction
        self.previous_center = origin.copy()
        self.action = np.zeros((env.n,len(ACTIONS)),np.float32)
        self.failed = np.zeros(env.n,bool)
        self.decisions = []
        self.joints = [env.joints[k] for k in ('FF4','FF3','RF4','RF3','MF3')]
        self.lo = env.model.joint_limit_lower.numpy()[self.joints]
        self.hi = env.model.joint_limit_upper.numpy()[self.joints]

    def decide(self,step,center,axis,bridge,seen_start):
        env = self.env
        delta = center-self.origin
        speed = (center-self.previous_center)*FPS
        self.previous_center = center.copy()
        self.failed |= (delta[:,2]<-.040)|(np.max(env.load[:,RF+1:],axis=1)>=.004)
        self.enabled = seen_start & ~self.failed & ~np.isfinite(bridge.latched)
        if (step-1)%DECISION_FRAMES==0:
            forces = np.column_stack((env.load[:,[FF,MF,RF]],env.up[:,[MF,RF]],
                                      env.positive[:,MF],env.negative[:,RF]))
            obs = np.column_stack((delta/.025,axis,speed/.25,np.tanh(5.*forces),
                                   np.isfinite(bridge.started),np.isfinite(bridge.caught),
                                   np.full(env.n,min(step/FPS,1.5)),self.direction))
            x = self.torch.from_numpy(np.clip(obs,-4.,4.).astype(np.float32))
            with self.torch.no_grad():
                dist,value = self.network(x)
                raw = dist.sample() if self.explore else dist.mean
                self.action = self.torch.tanh(raw).numpy()
                if self.explore:
                    self.decisions.append((step,self.enabled.copy(),x,raw,dist.log_prob(raw).sum(-1),value))
            # Wait for the next observation if the initial grip is confirmed inside this block.
            self.action[~self.enabled] = 0.
        return -.13*self.action[:,4]*self.enabled

    def apply(self,target,bridge):
        d = self.direction
        active = self.enabled & ~np.isfinite(bridge.latched)
        a = self.action
        degrees = np.column_stack((-7.*d*a[:,0],10.*a[:,0],-15.*d*a[:,1],-18.*a[:,2],-12.*a[:,3]))
        base = target[:,self.joints]
        # A zero residual reproduces the original target, even where a scripted target saturates.
        adjusted = np.clip(base+np.radians(degrees),np.minimum(self.lo,base),np.maximum(self.hi,base))
        target[np.ix_(active,self.joints)] = adjusted[active]


def discounted_rewards(rows,summary):
    """Discounted physical rewards, stopping at the first forbidden contact, overlap or drop."""
    end = len(rows)-1 if summary['first_failure_s'] is None else round(summary['first_failure_s']*FPS)
    start = rows[0]
    rewards = np.zeros(len(rows),np.float32)
    initial_axis = start['face_axis_palm']
    direction = np.sign(initial_axis[1])
    potential = 0.
    crossed = False
    for i in range(1,end+1):
        row = rows[i]
        axis = row['face_axis_palm']
        moved = direction*(row['coin_center_palm_mm'][1]-start['coin_center_palm_mm'][1])
        load = row['group_load_N']
        opposed = min(row['face_force_plus_N']['MF'],row['face_force_minus_N']['RF'])
        cosine = np.clip(np.dot(axis,initial_axis),-1.,1.)
        crossed |= abs(axis[2])>=.65 and load['MF']>.012
        supported = max(load['MF'],load['RF'])>.012
        progress = .5*(1.-cosine)*supported
        pressure = min(opposed/.12,1.)
        pose = crossed and moved>=12. and cosine<=np.cos(np.deg2rad(150.)) and abs(axis[2])<=.31
        grip = pose and opposed>=CLAMP_FORCE and load['FF']<.004
        next_potential = progress + .4*np.clip(moved/16.,0.,1.)*supported + .7*pressure*progress
        rewards[i] = .99*next_potential-potential + .10*pressure*progress + .55*grip
        potential = next_potential
    rewards[end] += 8.*summary['passed'] - 3.*bool(summary['failure'])
    for i in range(end-1,0,-1):
        rewards[i] += .99*rewards[i+1]
    return rewards,end


def gather_batch(actor,histories,results):
    torch = actor.torch
    returns,ends = zip(*(discounted_rewards(h,r) for h,r in zip(histories,results,strict=True)),strict=True)
    returns = np.stack(returns)
    batch = []
    for step,enabled,x,raw,old_logp,value in actor.decisions:
        mask = torch.from_numpy(enabled & (step<=np.asarray(ends)))
        if mask.any():
            batch.append((x[mask],raw[mask],old_logp[mask],value[mask],torch.from_numpy(returns[:,step])[mask]))
    return batch


def update_ppo(torch,network,optimizer,batch):
    x,raw,old_logp,old_value,returns = (torch.cat(parts) for parts in zip(*batch,strict=True))
    advantage = returns-old_value
    advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-6)
    for _ in range(5):
        for ids in torch.randperm(len(x)).split(128):
            dist,value = network(x[ids])
            ratio = (dist.log_prob(raw[ids]).sum(-1)-old_logp[ids]).exp()
            objective = torch.minimum(ratio*advantage[ids],ratio.clamp(.8,1.2)*advantage[ids])
            loss = -objective.mean()+.25*(value-returns[ids]).square().mean()-.003*dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(),.5)
            optimizer.step()
    with torch.no_grad():
        dist,_ = network(x)
        change = dist.log_prob(raw).sum(-1)-old_logp
        kl = (change.exp()-1.-change).mean().item()
    return dict(decisions=len(x),mean_return=returns.mean().item(),approx_kl=kl)


def load_torch(site):
    if site:
        sys.path.append(str(site))
    import torch
    torch.set_num_threads(2)
    return torch


def load_policy(path,torch):
    data = torch.load(path,map_location='cpu',weights_only=True)
    if data['actions']!=list(ACTIONS) or data['observations']!=OBSERVATIONS or data['decision_frames']!=DECISION_FRAMES:
        raise ValueError('Incompatible first-handoff policy interface')
    network = make_policy(torch,OBSERVATIONS,len(ACTIONS))
    network.load_state_dict(data['network'])
    return FirstHandoffPolicy(torch,network)


def save_checkpoint(torch,checkpoint,path):
    temp = path.with_suffix('.partial.pt')
    torch.save(checkpoint,temp)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--first-parameters',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--torch-site',type=Path)
    ap.add_argument('--evaluate',type=Path,help='Freeze this checkpoint and compare with the scripted controller')
    ap.add_argument('--worlds',type=int,default=32)
    ap.add_argument('--horizon',type=int,default=54)
    ap.add_argument('--substeps',type=int,default=64)
    ap.add_argument('--seed',type=int,default=80473)
    ap.add_argument('--eval-seed',type=int,default=90617)
    ap.add_argument('--batches-per-round',type=int,default=3)
    ap.add_argument('--jitter-mm',type=float,default=.18)
    ap.add_argument('--tilt-deg',type=float,default=.35)
    ap.add_argument('--deterministic',action='store_true')
    args = ap.parse_args()
    if args.worlds<2 or args.horizon<25 or args.substeps<GRAPH_STEPS or args.substeps%GRAPH_STEPS or args.batches_per_round<1:
        ap.error('Invalid physics or training batch dimensions')
    if args.seed==args.eval_seed or min(args.jitter_mm,args.tilt_deg)<0:
        ap.error('Use independent seeds and nonnegative perturbations')
    torch = load_torch(args.torch_site)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    validation = perturbations(np.random.default_rng(args.eval_seed),args.worlds,args.jitter_mm,args.tilt_deg)
    args.output.mkdir(parents=True,exist_ok=True)
    record = json.loads(args.source.read_text())
    spec = json.loads(args.first_parameters.read_text())
    profiles = {k:np.full(args.worlds,v) for k,v in spec['parameters'].items()}
    args.windowed_load = args.measure_faces = True
    wp.config.kernel_cache_dir = str(ROOT/'.runtime'/'warp_cache')
    wp.config.enable_backward = False

    with wp.ScopedDevice('cuda:0'):
        env = CoinPhysics(args,record)

        def rollout(starts,actor=None):
            return evaluate_episode(env,record,starts,profiles,spec['opening_deg'],spec['entry_delay_s'],
                                    spec['initial_wrist_deg'],residual=actor)

        def evaluate(label,actor):
            results,history = rollout(validation,actor)
            for result,rows in zip(results,history,strict=True):
                if result['passed_s'] is not None:
                    frame = round(result['passed_s']*FPS)
                    result['first_grip_height_mm'] = rows[frame]['coin_center_palm_mm'][2]
                result['terminal_height_mm'] = rows[-1]['coin_center_palm_mm'][2]
            best = max(range(env.n),key=lambda j:(results[j]['passed'],results[j]['terminal_hold_s'],results[j]['score']))
            summary = dict(passed=sum(r['passed'] for r in results),worlds=env.n,
                           ever_held=sum(r['passed_s'] is not None for r in results),
                           mean_score=float(np.mean([r['score'] for r in results])),best_world=best,best=results[best])
            folder = args.output/label
            folder.mkdir(exist_ok=True)
            write_json(folder/'evaluation.json',summary|{'offsets':validation.tolist(),'trials':results})
            replay = {k:record[k] for k in ('body_labels','support_centers','coin_mass_g','coin_radius_mm','coin_bevel_mm')}
            write_json(folder/'trajectory.json',replay|{'fps':FPS,'frames':history[best],'summary':results[best],
                       'settings':record['settings']|{'coin_bridge':True,'continuous_route':True,
                                                     'first_handoff_ppo':actor is not None,'pinch_average_load':True}})
            print(label,json.dumps(summary),flush=True)
            return summary

        baseline = evaluate('baseline',None)
        config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        if args.evaluate:
            policy = evaluate('policy',load_policy(args.evaluate,torch))
            write_json(args.output/'report.json',dict(config=config,baseline=baseline,policy=policy))
            return
        network = make_policy(torch,OBSERVATIONS,len(ACTIONS))
        optimizer = torch.optim.Adam(network.parameters(),lr=.0012)
        logs = []
        best_key = (-1,-np.inf)
        best_round = 0
        previous_best,stale = baseline['passed'],0
        while stale<3:
            k = len(logs)+1
            updates = []
            for batch_index in range(args.batches_per_round):
                actor = FirstHandoffPolicy(torch,network,explore=True)
                starts = perturbations(rng,env.n,args.jitter_mm,args.tilt_deg)
                results,history = rollout(starts,actor)
                update = update_ppo(torch,network,optimizer,gather_batch(actor,history,results))
                update['training_successes'] = sum(r['passed'] for r in results)
                updates.append(update)
                write_json(args.output/'training_progress.json',dict(round=k,batches=updates))
                print('PPO',k,batch_index+1,json.dumps(update),flush=True)
            label = f'round_{k:02}'
            checkpoint = dict(network=network.state_dict(),actions=list(ACTIONS),observations=OBSERVATIONS,
                              decision_frames=DECISION_FRAMES)
            folder = args.output/label
            folder.mkdir(exist_ok=True)
            save_checkpoint(torch,checkpoint,folder/'policy.pt')
            scores = evaluate(label,FirstHandoffPolicy(torch,network))
            key = (scores['passed'],scores['mean_score'])
            if key>best_key:
                best_key,best_round = key,k
                save_checkpoint(torch,checkpoint,args.output/'policy.pt')
            gain = (scores['passed']-previous_best)/env.n
            stale = 0 if gain>=.05 else stale+1
            previous_best = max(previous_best,scores['passed'])
            logs.append(dict(round=k,updates=updates,validation=scores,stagnant_rounds=stale))
            write_json(args.output/'report.json',dict(config=config,baseline=baseline,rounds=logs,best_round=best_round))
            if scores['passed']==env.n:
                break


if __name__=='__main__':
    main()
