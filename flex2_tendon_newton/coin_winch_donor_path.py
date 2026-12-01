"""Plan a loaded ring/little presentation to the thumb using Newton hand kinematics."""
import argparse
import hashlib
import json
from pathlib import Path

import newton
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from coin_winch_gap_sensor import DorsalGapSensor
from coin_winch_ppo import write
from coin_winch_thumb_reach import newton_geometry_model


GROUPS=(('TH4',),('TH3',),('TH2',),('TH1',),('RF4',),('RF3',),('RF2','RF1'),
        ('LF5',),('LF4',),('LF3',),('LF2','LF1'))


class PresentationPath:
    """Track coordinated motions through bounded changes to the thumb, ring and little winches."""
    cases=(('hold',60),('thumb',60),('loaded',30),('loaded',60),('unbias',60),('partial_bias',40))
    receipt_cases=(('partial_bias',40),('thumb_25',40),('thumb_0',40),('thumb_75',40),('donor_40',40),('donor_60',40))
    late_bias={'thumb_25':(.25,.5),'thumb_0':(0.,.5),'thumb_75':(.75,.5),
               'donor_40':(.5,.4),'donor_60':(.5,.6)}

    def __init__(self,t,file):
        path=json.loads(file.read_text())
        if path['joint_names']!=list(t.names) or path['model_hash']!=hashlib.sha256(t.env.source.read_bytes()).hexdigest():
            raise ValueError('Use a presentation path for the same Newton hand and joint ordering')
        self.rows=np.array([k['hand_rad'] for k in path['waypoints']])
        self.phases=np.array([k['phase'] for k in path['waypoints']])
        self.centers=np.array([k['ring_prediction_center_palm_mm'] for k in path['waypoints']])
        if (self.rows.shape!=(len(self.phases),len(t.names)) or len(self.rows)<2
                or not np.isfinite(self.rows).all() or not np.all(np.diff(self.phases)>0)
                or self.phases[0]!=0 or self.phases[-1]!=1):
            raise ValueError('Invalid presentation waypoints')
        self.fingers=np.array([n.startswith(('RF','LF','TH')) for n in t.env.drive.labels])
        self.thumb=np.array([n.startswith('TH') for n in t.env.drive.labels])

    def reset(self,t):
        self.anchor=t.prev.copy()
        self.posture=t.live_q.copy()
        self.bias=np.zeros_like(t.prev)
        self.zero=np.zeros((t.env.n,19))
        self.phase=np.zeros(t.env.n)
        self.center=np.zeros((t.env.n,3))
        self.goal=self.posture.copy()
        self.tracked=[i for i,n in enumerate(t.names) if n.startswith(('RF','LF','TH'))]
        self.near_frame=np.full(t.env.n,-1)

    def start(self,t,ids):
        self.anchor[ids]=t.prev[ids]
        self.posture[ids]=t.live_q[ids]
        self.near_frame[ids]=-1
        neutral=t.commands(self.zero,joint_goal=t.live_q,limit=False)
        self.bias[ids]=t.prev[ids]-neutral[ids]

    def command(self,t,ids,ages,options,gaps_m=None):
        goals=t.live_q.copy()
        out=self.anchor.copy()
        weights=np.ones_like(t.prev)
        for w in ids:
            style,duration=self.cases[options[w]]
            u=np.clip((ages[w]+1)/duration,0.,1.)
            phase=u*u*(3.-2.*u)
            if style=='hold':phase=0.
            hi=np.searchsorted(self.phases,phase,side='right').clip(1,len(self.phases)-1)
            fraction=(phase-self.phases[hi-1])/(self.phases[hi]-self.phases[hi-1])
            offset=self.rows[hi-1]+fraction*(self.rows[hi]-self.rows[hi-1])-self.rows[0]
            goals[w]=self.posture[w]+offset
            self.phase[w]=phase
            self.center[w]=self.centers[hi-1]+fraction*(self.centers[hi]-self.centers[hi-1])
            self.goal[w]=goals[w]
            if style=='unbias':weights[w]=1.-phase
            if style=='partial_bias' or style in self.late_bias:weights[w]=1.-.5*phase
            if style in self.late_bias:
                if self.near_frame[w]<0 and phase==1. and gaps_m[w]<.008 and min(t.env.load[w,2:4])>=.012:
                    self.near_frame[w]=t.frame
                if self.near_frame[w]>=0:
                    blend=np.clip((t.frame-self.near_frame[w]+1)/12.,0.,1.)
                    thumb,donor=self.late_bias[style]
                    weights[w]=.5+blend*(np.where(self.thumb,thumb,donor)-.5)
        motor=t.commands(self.zero,joint_goal=goals,limit=False)+weights*self.bias
        for w in ids:
            style,_=self.cases[options[w]]
            if style=='hold':continue
            mask=self.thumb if style=='thumb' else self.fingers
            out[w,mask]=t.prev[w,mask]+(motor[w,mask]-t.prev[w,mask]).clip(-.0015,.0015)
        return out.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)


def attach(body,coin):
    inverse=Rotation.from_quat(body[3:]).inv()
    return inverse.apply(coin[:3]-body[:3]),inverse*Rotation.from_quat(coin[3:])


def carried_pose(bodies,attached):
    offset,orientation=attached
    rot=Rotation.from_quat(bodies[:,3:])
    return bodies[:,:3]+rot.apply(offset), rot*orientation


def plan(xml,start,pickup):
    size=len(GROUPS)+1
    model=newton_geometry_model(xml,size)
    state=model.state()
    sensor=DorsalGapSensor(model,size,digits=('RF','LF','TH'))
    nb=model.body_count//size
    bodies=[n.rsplit('/',1)[-1] for n in model.body_label[:nb]]
    labels=[n.rsplit('/',1)[-1] for n in model.joint_label[:model.joint_count//size]]
    digest=hashlib.sha256(xml.read_bytes()).hexdigest()
    with np.load(start) as z, np.load(pickup) as ref:
        if (z['model_hash'].item()!=digest or ref['model_hash'].item()!=digest or
                z['progress_count'].item()!=3 or ref['progress_count'].item()!=4 or
                not z['progress_valid'].item() or not ref['progress_valid'].item() or
                min(z['load'][2:4])<.012 or ref['load'][4]<.012):
            raise ValueError('Use a qualified loaded ring/little grip and thumb pickup of the same hand')
        q0=z['joint_q'].copy()
        original=z['body_q'].reshape(nb,7)
        reference=ref['body_q'].reshape(nb,7)
        joint_names=z['joint_names'].tolist()
        station=ref['s'][0,:3]*.001
    coin_index=bodies.index('training_coin')
    palm=original[bodies.index('WR2_Link')]
    target=palm[:3]+Rotation.from_quat(palm[3:]).apply(station)
    start_center=original[coin_index,:3]
    qbase=np.tile(q0,(size,1))
    directions=np.zeros((len(GROUPS),len(q0)))
    joint_q=model.joint_q_start.numpy()
    joint_dof=model.joint_qd_start.numpy()
    low,high=model.joint_limit_lower.numpy(),model.joint_limit_upper.numpy()
    lower,upper=[],[]
    for i,group in enumerate(GROUPS):
        ids=[labels.index(n) for n in group]
        coordinates=joint_q[ids]
        directions[i,coordinates]=1.
        lower.append(min(0.,float(np.max(low[joint_dof[ids]]-q0[coordinates]))))
        upper.append(max(0.,float(np.min(high[joint_dof[ids]]-q0[coordinates]))))
    def fk(deltas):
        state.joint_q.assign((qbase+deltas@directions).astype(np.float32).ravel())
        newton.eval_fk(model,state.joint_q,state.joint_qd,state)
        return state.body_q.numpy().reshape(size,nb,7)
    zero=np.zeros((size,len(GROUPS)))
    initial=fk(zero)
    checked=[bodies.index(d+i+'_Link') for d in ('TH','RF','LF') for i in '321']+[coin_index]
    fk_error=1000*np.max(np.linalg.norm(initial[0,checked,:3]-original[checked,:3],axis=1))
    if fk_error>.05:raise ValueError(f'Geometry differs from the acquired pose by {fk_error:.4f} mm')
    distances=sensor.links(state.body_q,state.body_qd)[0,:,:,0]
    digits=('RF','LF','TH')
    nearest=[int(np.argmin(d)) for d in distances[:2]]
    if max(distances[0,nearest[0]],distances[1,nearest[1]])>.0003:
        raise ValueError('Both loaded donor links must be identifiable in the measured geometry')
    links=[digit+'321'[k]+'_Link' for digit,k in zip(digits,nearest+[2],strict=True)]
    ids=[bodies.index(n) for n in links]
    attached=[attach(poses[i],poses[coin_index]) for poses,i in zip((original,original,reference),ids,strict=True)]
    unit_z=np.array([0.,0.,1.])
    def predictions(poses):
        return [carried_pose(poses[:,i],a) for i,a in zip(ids,attached,strict=True)]
    def surface_gaps(poses,ring):
        # Only scratch FK worlds use the predicted coin pose. The dynamics receive spools.
        poses[:,coin_index,:3]=ring[0]
        poses[:,coin_index,3:]=ring[1].as_quat()
        state.body_q.assign(poses.reshape(-1,7))
        return sensor.links(state.body_q,state.body_qd)[:,:,:,0]
    first,_,thumb=predictions(initial)
    sign=1 if first[1].apply(unit_z)[0]@thumb[1].apply(unit_z)[0]>=0 else -1
    center_diff=thumb[0][0]-start_center
    axis_diff=sign*thumb[1].apply(unit_z)[0]-first[1].apply(unit_z)[0]
    hand_coords=joint_q[[labels.index(n) for n in joint_names]]
    results=[]
    x=np.zeros(len(GROUPS))
    eps=.001
    for phase in np.linspace(0.,1.,9):
        prior=x.copy()
        def residual(deltas):
            poses=fk(deltas)
            ring,little,thumb=predictions(poses)
            axis=ring[1].apply(unit_z)
            gap=surface_gaps(poses,ring)[:,2,2]
            target_gap=(1-phase)*distances[2,2]+phase*.00008
            return np.column_stack(((ring[0]-little[0])/.00065,
                (axis-little[1].apply(unit_z))*.013/.0015,
                (gap-target_gap)/.00035,
                (thumb[0]-ring[0]-(1.-phase)*center_diff)/.004,
                (sign*thumb[1].apply(unit_z)-axis-(1.-phase)*axis_diff)*.013/.003,
                (ring[0]-(start_center+phase*(target-start_center)))/.010,
                .25*deltas,.3*(deltas-prior)))
        if phase:
            def jac(angles):
                values=np.tile(angles,(size,1))
                values[1:]+=np.eye(len(GROUPS))*eps
                diff=residual(values)
                return ((diff[1:]-diff[0])/eps).T
            x=least_squares(lambda a:residual(np.tile(a,(size,1)))[0],x,jac=jac,
                            bounds=(lower,upper),max_nfev=45,ftol=1.e-4,xtol=1.e-4).x
        poses=fk(np.tile(x,(size,1)))
        ring,little,thumb=predictions(poses)
        gaps=surface_gaps(poses,ring)[0]*1000
        results.append(dict(phase=float(phase),hand_rad=(q0+x@directions)[hand_coords].tolist(),
            ring_prediction_center_palm_mm=(1000*Rotation.from_quat(palm[3:]).inv().apply(ring[0][0]-palm[:3])).tolist(),
            donor_prediction_disagreement_mm=float(1000*np.linalg.norm(ring[0][0]-little[0][0])),
            donor_face_disagreement_deg=float(np.degrees(np.arccos(np.clip(ring[1].apply(unit_z)[0]@little[1].apply(unit_z)[0],-1.,1.)))),
            predicted_gaps_mm=gaps.tolist()))
    return dict(model_hash=digest,start=str(start),pickup=str(pickup),joint_names=joint_names,
                backend='Newton scratch forward kinematics',finger_order=list(digits),geometry_link_order=['3','2','1'],
                anchor_links=links,initial_fk_error_mm=float(fk_error),waypoints=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('xml','start','pickup','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    write(args.output,plan(args.xml,args.start,args.pickup))
