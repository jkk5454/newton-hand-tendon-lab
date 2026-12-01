"""PPO routing of two demonstrated tendon flips, synchronized to live contact events."""
import hashlib
import json

import numpy as np

from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors


HANDOFFS=('initial_FF_MF','out_MF_RF','out_RF_LF','thumb_pickup','little_release','palmar_carry','index_receives','return_FF_MF')


def measured_guide(folder, task, through='out_RF_LF'):
    evaluation=json.loads((folder/'evaluation.json').read_text())
    audit=json.loads((folder/'audit.json').read_text())
    expected=HANDOFFS[:HANDOFFS.index(through)+1]
    events=audit['events'][:len(expected)]
    if (tuple(e['event'] for e in events)!=expected or evaluation['solver_resets_per_world']!=1
            or evaluation.get('start_count')!=0 or evaluation['backend']!=task.backend
            or not np.isclose(evaluation['gravity_m_s2'],9.81) or evaluation['substeps']!=task.env.substeps
            or evaluation['max_direct_servo_force'] or evaluation['max_applied_coin_force']):
        raise ValueError('Use a continuous two-flip training roll-out with only tendon inputs')
    for key in ('contact_row_order','joint_limit_row_order'):
        if evaluation['physics'].get(key)!=task.env.physics_info.get(key):
            raise ValueError('The demonstrated grip uses a different GPU constraint order')
    w=evaluation['recorded_world']
    bounds=np.array([0]+[e['frame'] for e in events],np.int32)
    end=int(bounds[-1])
    capture=folder/'training_boundaries'/f"events_{len(expected):02d}_seed_{evaluation['seed']}_frame_{end:04d}_world_{w:03d}.npz"
    with np.load(capture) as state,np.load(folder/'rollout.npz') as tape:
        strokes=tape['motor_m'][:end].copy()
        joints=tape['q_rad'][:end].copy()
        if (np.any(np.diff(bounds)<=0) or state['model_hash'].item()!=hashlib.sha256(task.env.source.read_bytes()).hexdigest()
                or not state['progress_valid'][0] or int(state['progress_count'][0])!=len(expected)
                or tape['cable_labels'].tolist()!=task.env.drive.labels or tape['hand_joints'].tolist()!=task.names
                or not np.array_equal(strokes,state['intact_motor_m']) or len(joints)!=end
                or not np.isfinite(strokes).all() or not np.isfinite(joints).all()):
            raise ValueError('Spool history or model differs from the measured handoff')
    origin=np.asarray(evaluation['initial_offsets_mm'][w],dtype=float)
    digest=hashlib.sha256(bounds.tobytes()+strokes.tobytes()+joints.tobytes()+origin.tobytes()).hexdigest()
    return dict(bounds=bounds,strokes=strokes,joints=joints,origin=origin,digest=digest)


class CertifiedFlips(Selector):
    def __init__(self,torch,net,training,guide):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.guide=guide

    def reset(self,t):
        n=t.env.n
        self.records.clear()
        self.log=[[] for _ in range(n)]
        self.count=np.full(n,-1)
        self.option=np.zeros(n,int)
        self.start=np.zeros(n,int)
        self.grip_seen=np.zeros(n,bool)
        self.wrist=np.array([name.startswith('WR') for name in t.env.drive.labels])
        self.wrist_command=np.zeros((n,self.wrist.sum()))

    def adapt(self,t,p,live):
        active=live & (p.stage<len(self.guide['bounds'])-1)
        entering=active & (self.count!=p.count)
        self.grip_seen[entering]=False
        self.start[entering]=t.frame
        self.count[entering]=p.count[entering]
        seated=active & (p.stage==2) & (p.hold>0) & ~self.grip_seen
        self.wrist_command[seated]=t.prev[seated][:,self.wrist]
        self.grip_seen[seated]=True
        ids=np.flatnonzero(entering | seated)
        if not len(ids):return
        x=self.torch.from_numpy(sensors(t,p,True)[ids].astype(np.float32).clip(-10,10))
        with self.torch.no_grad():
            dist,value=self.net(x)
            action=dist.sample() if self.training else dist.mode
            logp=dist.log_prob(action)
        self.option[ids]=action.numpy()
        for i,w in enumerate(ids):
            choice=int(action[i])
            self.log[w].append([t.frame,int(p.count[w]),choice,int(p.hold[w])])
            if self.training:
                self.records.setdefault(w,[]).append([x[i],choice,logp[i].item(),value[i].item(),0.,0,self.torch.empty(0)])

    def apply(self,t,p,commands,live):
        bounds=self.guide['bounds']
        for w in np.flatnonzero(live & (p.stage<len(bounds)-1) & (self.option!=0)):
            stage=p.stage[w]
            tick=bounds[stage]+t.frame-self.start[w]
            if tick>=bounds[stage+1]+10:continue
            index=min(tick,bounds[stage+1]-1)
            command=self.guide['strokes'][index].copy()
            if self.option[w]==2 and index>0:
                error=self.guide['joints'][index-1]-t.live_q[w]
                a,b=t.pairs.T
                extra=(.65*t.radius*(error[a]+np.where(b>=0,error[b],0.))).clip(-.002,.002)
                command+=np.column_stack((extra,-extra)).ravel()
            if self.option[w]==3 and stage==2 and self.grip_seen[w]:
                command[self.wrist]=self.wrist_command[w]
            elif self.option[w]==3 and stage>=3:
                wrist=t.prev[w,self.wrist]
                command[self.wrist]=wrist+(command[self.wrist]-wrist).clip(-.002,.002)
            commands[w]=np.clip(command,-t.env.drive.params.max_travel,t.env.drive.params.max_travel)
        return commands
