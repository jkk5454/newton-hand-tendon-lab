"""Tilt the wrist through its four winches while the free disk is jointly supported during return."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import restore,sensors
from coin_winch_gpu_successor_ppo import boundary
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_return_grip import readings


def gravity_table(xml):
    """Use FK only to tabulate world down in the palm over the two physical wrist limits."""
    model=mj.MjModel.from_xml_path(str(xml))
    data=mj.MjData(model)
    joints=[model.joint(name) for name in ('WR1','WR2')]
    angles=np.stack(np.meshgrid(*(np.linspace(*j.range,25) for j in joints),indexing='ij'),axis=-1).reshape(-1,2)
    addresses=[j.qposadr.item() for j in joints]
    palm=model.body('WR2_Link').id
    down=np.empty((len(angles),3))
    for i,q in enumerate(angles):
        data.qpos[addresses]=q
        mj.mj_kinematics(model,data)
        down[i]=-data.xmat[palm].reshape(3,3)[2]
    return angles,down


def grip_center(folder):
    meta=json.loads((folder/'evaluation.json').read_text())
    rows=json.loads((folder/'frames.json').read_text())
    first=meta.get('first_grip_frame',0)
    if (meta.get('backend')!='mujoco-warp' or not first or meta.get('first_sample_eligible',True)
            or rows[first-1]['local_grip_frames']!=7):
        raise ValueError('Use a measured Newton acquisition with seven clean FF/MF frames')
    return np.array(rows[first-1]['center_palm_mm'])


class WristSupport:
    def __init__(self,t,guide):
        self.angles,self.down=gravity_table(t.env.source)
        self.target=grip_center(guide)
        self.joints=[t.names.index(name) for name in ('WR1','WR2')]
        pairs=np.array([t.env.drive.pairs.index((name,None)) for name in ('WR1','WR2')])
        self.plus,self.minus,self.radius=2*pairs,2*pairs+1,t.radius[pairs]
        self.reset(t)

    def reset(self,t):
        self.offset=np.zeros((t.env.n,2))
        self.used=np.zeros(t.env.n,int)
        self.peak=np.zeros(t.env.n)

    def apply(self,t,p,command,live,strength):
        e=t.env
        phase=live & np.isin(p.stage,[6,7])
        if not phase.any():
            self.offset.fill(0.)
            return command
        bits=e.bits[:,0,:,0]
        paired=((bits & 1)!=0)&((bits & 18)!=0)
        supported=phase & (paired.sum(axis=1)>=(e.substeps+7)//8)
        direction=self.target-e.s[:,0,:3]
        distance=np.linalg.norm(direction,axis=1)
        direction/=np.maximum(distance[:,None],1.e-6)
        gain=np.broadcast_to(np.asarray(strength),(e.n,))
        q=t.live_q[:,self.joints]
        # Favor nearby angles when they provide a similar gravity projection.
        score=np.sign(gain[:,None])*(direction@self.down.T)-.18*((q[:,None]-self.angles)**2).sum(axis=2)
        target=self.angles[score.argmax(axis=1)]
        wished=abs(gain[:,None])*self.radius*(target-q-.09*t.velocity[:,self.joints])
        wished*=np.clip((distance-4.)/12.,0.,1.)[:,None]
        wished=np.where(supported[:,None],wished.clip(-.020,.020),0.)
        self.offset+=np.clip(wished-self.offset,-.0012,.0012)
        self.offset[~phase]=0.
        bound=e.drive.params.max_travel
        lower=np.maximum(-bound-command[:,self.plus],command[:,self.minus]-bound)
        upper=np.minimum(bound-command[:,self.plus],command[:,self.minus]+bound)
        delta=self.offset.clip(lower,upper)
        result=command.copy()
        result[:,self.plus]+=delta
        result[:,self.minus]-=delta
        actual=np.abs(delta).max(axis=1)
        self.used+=phase & (actual>1.e-7)
        self.peak=np.maximum(self.peak,actual)
        return result


class WristSupportPolicy(Selector):
    gains=np.array([0.,.5,1.,-1.])
    extra_features=9

    def __init__(self,torch,net,training,task,guide):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        self.control=WristSupport(task,guide)
        self.reset(task)

    def reset(self,t):
        self.control.reset(t)
        self.records.clear()
        self.last_count=np.full(t.env.n,-1)
        self.option=np.zeros(t.env.n,int)
        self.next=np.zeros(t.env.n,int)
        self.log=[[] for _ in range(t.env.n)]
        self.potential=np.zeros(t.env.n)
        self.shaping=np.zeros(t.env.n)

    def features(self,e):
        delta=self.control.target-e.s[:,0,:3]
        dist=np.linalg.norm(delta,axis=1)
        direction=delta/np.maximum(1.e-6,dist[:,None])
        projection=(direction*e.gravity_direction_palm).sum(axis=1)
        bits=e.bits[:,0,:,0]
        shared=(((bits&1)!=0)&((bits&18)!=0)).mean(axis=1)
        return np.column_stack((delta/30.,e.gravity_direction_palm,projection,shared,np.abs(e.s[:,0,4])))

    def apply(self,t,p,commands,live):
        active=live & np.isin(p.stage,[6,7])
        ids=np.flatnonzero(active & ((t.frame>=self.next)|(p.count!=self.last_count)))
        if len(ids):
            extra=self.features(t.env)
            entering=ids[p.count[ids]!=self.last_count[ids]]
            self.potential[entering]=self.supported_proximity(extra[entering])
            x=self.torch.from_numpy(np.column_stack((sensors(t,p,True)[ids],extra[ids])).clip(-10,10).astype(np.float32))
            with self.torch.no_grad():
                d,v=self.net(x)
                a=d.sample() if self.training else d.mode
                lp=d.log_prob(a)
            for j,w in enumerate(ids):
                k=int(a[j])
                self.option[w]=k
                self.log[w].append([t.frame,int(p.stage[w]),k,round(float(extra[w,6]),3)])
                if self.training:self.records.setdefault(w,[]).append([x[j],k,float(lp[j]),float(v[j]),0.,0,self.torch.empty(0)])
            self.next[ids]=t.frame+4
            self.last_count[ids]=p.count[ids]
        return self.control.apply(t,p,commands,live,self.gains[self.option])

    @staticmethod
    def supported_proximity(features):
        return np.exp(-np.linalg.norm(features[:,:3],axis=1))*features[:,7]*(.5+.5*features[:,8])

    def after_step(self,t,p,before,live):
        active=live & (before>0) & np.isin((before-1)%7+1,[6,7])
        self.shaping.fill(0.)
        if not active.any():return
        features=self.features(t.env)
        # Tilt alone earns no reward. Progress must bring a supported coin toward the measured grip.
        value=self.supported_proximity(features)
        value=np.where(p.valid,value,0.)
        self.shaping[active]=3.*(value[active]-self.potential[active])
        self.potential=np.where(active,value,0.)


def run(a):
    t=MatchedTask(a.recording,a.worlds)
    ctrl=WristSupport(t,a.guide)
    with np.load(a.reference/'spools.npz') as archive:
        if archive['cable_labels'].tolist()!=t.env.drive.labels:
            raise ValueError('The measured return commands have another cable order')
        base=archive['motor_m']
        source=Path(archive['source'].item())
    origin=boundary(source)
    if int(origin[2]['count'][0])!=7 or not bool(origin[2]['valid'][0]):
        raise ValueError('Start this test at a measured, valid index receipt')
    a.output.mkdir(exist_ok=True,parents=True)
    gains=np.array([0.,.5,1.,-1.])
    write(a.output/'protocol.json',dict(seed=a.seed,worlds=a.worlds,reference=str(a.reference),source=str(source),
          target_mm=ctrl.target.tolist(),guide=str(a.guide),substeps=t.env.substeps,gravity=t.env.gravity_m_s2,
          gains=gains.tolist(),horizon=a.frames,matching='each gain in each original world slot'))
    cases=[]
    for run_idx in range(len(gains)):
        t.reset(a.seed)
        p=Progress(t)
        restore(t,p,origin)
        ctrl.reset(t)
        multipliers=np.roll(np.resize(gains,a.worlds),run_idx)
        live=p.valid.copy()
        history=[[readings(t,p,w)] for w in range(a.worlds)]
        saved=np.zeros((a.worlds,4),bool)
        t.landing_directory=a.output/f'states_{run_idx}'
        for tick in range(min(a.frames,len(base))):
            cmd=np.broadcast_to(base[tick],(a.worlds,38))
            cmd=ctrl.apply(t,p,cmd,live,multipliers)
            t.step_spools(cmd,active_worlds=np.flatnonzero(live))
            p.step(t)
            bits=t.env.bits[:,0,:,0]
            shared=(((bits&1)!=0)&((bits&18)!=0)).sum(1)>=(t.env.substeps+7)//8
            for w in np.flatnonzero(live):
                row=readings(t,p,w)
                direction=ctrl.target-t.env.s[w,0,:3]
                row.update(gravity_projection=float(direction@t.env.gravity_direction_palm[w]/max(1.e-6,np.linalg.norm(direction))),
                           shared=bool(shared[w]),wrist_deg=np.rad2deg(t.live_q[w,ctrl.joints]).tolist())
                history[w].append(row)
                crossed=(row['depth_mm']<=np.array([32.,24.,16.,8.]))&~saved[w]
                if p.valid[w] and (p.count[w]>=8 or shared[w] and crossed.any()):
                    t.save_landing(p,w,continuing_return=p.count[w]==7)
                    saved[w]|=crossed
            live&=p.valid & (p.count<8)
            if not live.any():break
        for w,path in enumerate(history):
            cases.append(dict(world=w,batch=run_idx,gain=float(multipliers[w]),trace=path,
                    corrected_frames=int(ctrl.used[w]),peak_wrist_correction_mm=1000*float(ctrl.peak[w]),
                    qualified_return=bool(p.count[w]>=8 and p.valid[w])))
        write(a.output/'experiment.json',dict(cases=cases,completed_batches=run_idx+1,conditional=True,
              backend=t.backend,physics=t.env.physics_info,direct_servo_force=t.env.servo_force_peak,applied_coin_force=t.env.coin_input_peak))
        print('finished batch',run_idx+1,'frames',[len(x)-1 for x in history],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('recording','reference','guide','output'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--worlds',type=int,default=8)
    ap.add_argument('--frames',type=int,default=80)
    ap.add_argument('--seed',type=int,required=True)
    args=ap.parse_args()
    if args.worlds<4 or args.worlds%4 or args.frames<1:ap.error('Use equal trial counts for all four wrist responses')
    run(args)
