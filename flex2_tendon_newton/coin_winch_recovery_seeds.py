"""Measure Newton FF/MF recovery from recorded return postures with a free disk."""
import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from coin_winch_matched_gpu import MatchedTask
from coin_winch_ppo import write
from coin_winch_return_grip import supported_opposition
from coin_winch_motion import write_drive_rollout


def hysteresis_at(strokes,params):
    """Play and Dahl memory depend only on the previous motor strokes."""
    history=np.zeros((strokes.shape[1],3),np.float32)
    states=[]
    for x in strokes:
        dx=x-history[:,0]
        limit=np.sign(dx)*params.dahl_length
        history[:,2]=limit+(history[:,2]-limit)*np.exp(-np.abs(dx)/params.dahl_length)
        history[:,1]=np.clip(history[:,1],x-params.backlash,x+params.backlash)
        history[:,0]=x
        states.append(history.copy())
    return np.stack(states)


def local_grip(env):
    opposed,shared=supported_opposition(env)
    s=env.s[:,0]
    clean=s[:,29:34].max(axis=1)<.004
    lateral=np.abs(s[:,4])>.55
    seated=(opposed>=.012)&shared&lateral
    grasp=seated&clean&(np.abs(s[:,5])<=.26)&(s[:,38]>=.55)&(s[:,39]<=2.)
    return seated,grasp


def deepest_static_coin_contact(env):
    """Resolve each world's closest contact into point separation and collision margins."""
    c=env.hand_contacts.contacts
    n=int(c.rigid_contact_count.numpy()[0])
    bodies=env.model.shape_body.numpy()
    a,b=(bodies[getattr(c,f'rigid_contact_shape{i}').numpy()[:n]] for i in (0,1))
    selected=(a>=0)&(b>=0)&((a%env.nb==env.coin)|(b%env.nb==env.coin))
    result=[None]*env.n
    if not selected.any():return result
    a,b=a[selected],b[selected]
    poses=env.q.reshape(-1,7)
    world_points=[]
    for side,ids in enumerate((a,b)):
        local=getattr(c,f'rigid_contact_point{side}').numpy()[:n][selected]
        world_points.append(poses[ids,:3]+Rotation.from_quat(poses[ids,3:]).apply(local))
    normal=c.rigid_contact_normal.numpy()[:n][selected]
    gap=np.sum((world_points[1]-world_points[0])*normal,axis=1)*1000.
    margin=(c.rigid_contact_margin0.numpy()[:n][selected]+c.rigid_contact_margin1.numpy()[:n][selected])*1000.
    for w in range(env.n):
        ids=np.flatnonzero(a//env.nb==w)
        if not len(ids):continue
        i=ids[np.argmin((gap-margin)[ids])]
        other=b[i] if a[i]%env.nb==env.coin else a[i]
        result[w]=dict(other_body=env.labels[other%env.nb].rsplit('/',1)[-1],normal_separation_mm=float(gap[i]),
                       summed_margin_mm=float(margin[i]),effective_separation_mm=float(gap[i]-margin[i]))
    return result


class RecoveryPostures:
    def __init__(self,task,folder):
        e=task.env
        with np.load(folder/'rollout.npz') as archive:
            if archive['hand_joints'].tolist()!=task.names or archive['cable_labels'].tolist()!=e.drive.labels:
                raise ValueError('Return pose and cable order differ')
            self.q=archive['q_rad']
            self.motors=archive['motor_m']
            names=[s.rsplit('/',1)[-1].split('worldbody_')[-1] for s in archive['body_labels'].tolist()]
            self.expected_hand=archive['body_q']
            self.disk=self.expected_hand[:,next(i for i,name in enumerate(names) if name.endswith('training_coin'))]
        self.history=hysteresis_at(self.motors,e.drive.params)
        audit=json.loads((folder/'audit.json').read_text())['events']
        self.ends=np.array([x['frame']-1 for x in audit if x['event']=='return_FF_MF'])
        self.starts=np.array([x['frame']-1 for x in audit if x['event']=='index_receives'])
        self.bodies=[]
        for j,name in enumerate(e.labels):
            leaf=name.rsplit('/',1)[-1]
            matches=[i for i,s in enumerate(names) if s==leaf or s.endswith('_'+leaf)]
            if len(matches)==1:self.bodies.append((j,matches[0]))
        expected=set(range(e.nb))-getattr(e,'rotor_body_indices',set())
        if {body for body,_ in self.bodies}!=expected:
            raise ValueError('All physical hand and coin bodies must match the recording')

    def opening(self,env,laps):
        """Physical start with no inherited task events. Zero selects the usual opening."""
        laps=np.asarray(laps,int)
        if laps.shape!=(env.n,) or (laps<0).any() or (laps>len(self.ends)).any():
            raise ValueError('Expected one available start posture for each world')
        kept=laps>0
        at=self.ends[laps[kept]-1]
        coords=env.nominal_coords.copy()
        coords[np.ix_(kept,env.qi)]=self.q[at]
        coords[kept,env.coin_coord:env.coin_coord+7]=self.disk[at]
        palms=np.broadcast_to(env.nominal_palm,(env.n,4)).copy()
        palms[kept]=self.expected_hand[at,dict(self.bodies)[env.palm],3:]
        strokes=np.zeros((env.n,38),np.float32)
        history=np.zeros((env.n,38,3),np.float32)
        strokes[kept]=self.motors[at]
        history[kept]=self.history[at]
        return coords,palms,strokes,history

    def place(self,task,laps,lead,seed):
        e=task.env
        laps=np.asarray(laps,dtype=int)-1
        at=np.maximum(self.starts[laps],self.ends[laps]-lead)
        task.reset(seed)
        coords=e.nominal_coords.copy()
        coords[:,e.qi]=self.q[at]
        coords[:,e.coin_coord:e.coin_coord+7]=self.disk[at]
        e._set_coords(coords)
        e.drive.history.assign(self.history[at])
        e.drive.strokes.assign(self.motors[at])
        task.prev=self.motors[at].copy()
        task.initial_poses=e.q.copy()
        task.refresh()
        errors=[np.linalg.norm(self.expected_hand[at,k,:3]-e.q[:,j,:3],axis=1)*1000. for j,k in self.bodies]
        fk_error=np.max(errors,axis=0)
        if fk_error.max()>.1:raise ValueError(f'Pose transfer failed FK verification ({fk_error.max():.4f} mm)')
        return at,self.ends[laps],fk_error


def run(a):
    n=len(a.laps)*3
    task=MatchedTask(a.recording,n,backend=a.backend,substeps=a.substeps,mute_drive=a.mute_drive,
                     vbd_convex_contacts=a.vbd_convex_contacts)
    e=task.env
    poses=RecoveryPostures(task,a.recording)
    motors,q=poses.motors,poses.q
    if max(a.laps)>len(poses.ends) or min(a.laps)<1:raise ValueError('Use measured successful returns')
    modes=np.tile(np.arange(3),len(a.laps))
    pairs=task.pairs
    controlled=np.array([j.startswith(('FF','MF','WR')) for j,_ in e.drive.pairs])
    a.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for lead in a.lead:
        at,stop,fk_error=poses.place(task,np.repeat(a.laps,3),lead,a.seed)
        valid=np.ones(n,bool);gap=np.zeros(n,int);dwell=np.zeros(n,int);seat=np.zeros(n,int)
        best=np.zeros(n,int);best_seat=np.zeros(n,int);first=np.zeros(n,int)
        series=[]
        failures=[None]*n
        if a.initial_audit:
            # Query exactly the two current collision surfaces before integrating any time.
            e.pipeline.collide(e.state,e.hand_contacts.contacts,dt=e.dt)
            initial_pairs=deepest_static_coin_contact(e)
            e.audit.start_frame()
            wp.copy(e.audit.pre_pose,e.state.body_q)
            e.audit.capture(e.state,e.state)
            static_depth=e.audit.depth.numpy()[0]
            e.audit.tick.zero_()
        if a.record:
            task.record_all_worlds()
            rows=[[] for _ in range(n)]
        for tick in range(a.frames):
            upcoming=np.minimum(at+tick+1,stop)
            cmd=motors[at].copy()
            cmd[modes==1]=motors[upcoming[modes==1]]
            error=q[upcoming]-task.live_q-.02*task.velocity
            correction=task.radius*(error[:,pairs[:,0]]+np.where(pairs[:,1]>=0,error[:,pairs[:,1]],0.))
            correction[:,~controlled]=0.
            desired=motors[upcoming]+np.stack((correction,-correction),axis=-1).reshape(n,38).clip(-.004,.004)
            ids=modes==2
            cmd[ids]=task.prev[ids]+(desired[ids]-task.prev[ids]).clip(-.008,.008)
            cmd=cmd.clip(-e.drive.params.max_travel,e.drive.params.max_travel)
            incoming_valid=valid.copy()
            task.step_spools(cmd,active_worlds=np.flatnonzero(valid))
            if a.initial_audit and tick==0:
                write(a.output/f'initial_{lead:03d}.json',dict(backend=e.backend,substep_s=e.dt,
                      joint_drive_disabled=a.mute_drive,static_overlap_mm=static_depth.tolist(),
                      deepest_static_contact=initial_pairs,
                      overlap_by_substep_mm=e.audit.depth.numpy().T.tolist(),
                      overlap_by_digit_mm=e.audit.finger_depth.numpy().tolist(),
                      digit_order=['FF','MF','RF','LF','TH','palm','other']))
            for bits in e.bits[:,0,:,0].T:
                gap=np.where((bits&63)!=0,0,gap+1)
                valid&=gap<=2*e.substeps
            valid&=(e.s[:,0,34]<.25)&(e.s[:,0,33]<.004)
            seated,grasp=local_grip(e)
            dwell=np.where(valid&grasp,dwell+1,0)
            seat=np.where(valid&seated,seat+1,0)
            best=np.maximum(best,dwell);best_seat=np.maximum(best_seat,seat)
            first=np.where((first==0)&(dwell>=7),tick+1,first)
            for w in np.flatnonzero(incoming_valid&~valid):
                failures[w]=dict(frame=tick+1,reason='coin_penetration' if e.s[w,0,34]>=.25 else
                                 'excluded_contact' if e.s[w,0,33]>=.004 else 'unsupported_coin_during_return',
                                 max_overlap_mm=float(e.s[w,0,34]))
            if a.record:
                task.record_actions(np.zeros((n,38),np.float32),np.full(n,-1))
                for w in np.flatnonzero(incoming_valid):
                    rows[w].append(dict(e.last_rows[w],local_grip_frames=int(dwell[w])))
            series.append(np.column_stack((valid,dwell,seat,e.s[:,0,39],np.abs(e.s[:,0,4]),e.s[:,0,34])))
            if not valid.any():break
        for w in range(n):
            results.append(dict(lap=a.laps[w//3],lead=lead,reference_frame=int(at[w]+1),option=int(modes[w]),
                                max_pose_frames=int(best[w]),max_seated_frames=int(best_seat[w]),first_pose_frame=int(first[w]),
                                max_fk_error_mm=float(fk_error[w]),failure=failures[w]))
        np.savez_compressed(a.output/f'lead_{lead:03d}.npz',series=series)
        if a.record:
            start_grip=series[0][:,1]>0
            w=max(range(n),key=lambda i:(first[i]>0 and not start_grip[i],first[i]>0,best[i],len(rows[i])))
            stop=len(rows[w])
            measured=[tuple(value[w] for value in frame) for frame in task.all_frames[:stop]]
            events=[dict(event='local_FF_MF',frame=int(first[w]))] if first[w] else []
            clip=a.output/f'record_{lead:03d}'
            write_drive_rollout(clip,task,w,measured,dict(events=events,failure=failures[w],certified_loops=0,
                                conditional=True),rows[w])
            write(clip/'evaluation.json',dict(controller='conditional_local_grip',conditional=True,
                  start_posture_lap=a.laps[w//3],lead_frames=int(lead),reel_policy=['hold','replay','spool_impedance'][modes[w]],
                  first_sample_eligible=bool(start_grip[w]),max_hold_frames=int(best[w]),first_grip_frame=int(first[w]),
                  backend=task.backend,gravity=e.gravity_m_s2,initial_load_N=[0.]*7,initial_tension_N=0.,
                  certified_loops=0,world=w,valid_frames=len(rows[w])-int(not valid[w]),seed=a.seed))
        write(a.output/'experiment.json',dict(backend=task.backend,substeps=e.substeps,joint_drive_disabled=a.mute_drive,
              convex_contact_meshes=e.convex_contact_meshes,
              gravity_m_s2=e.gravity_m_s2,conditional=True,
              seed_source='recorded CPU return poses and spool history, all velocities zero at initialization',
              recorded_loops=0,criterion='local opposed FF/MF support, grip geometry and seven clean frames; prior thumb travel untested',
              options=['hold','replay','spool_impedance'],results=results,
              direct_servo_force=e.servo_force_peak,applied_coin_force=e.coin_input_peak))
        print('lead',lead,'qualified steady grip',int((best>=7).sum()),'of',n,'deeply seated',int((best_seat>=4).sum()),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('recording','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--laps',nargs='+',type=int,default=list(range(1,8)))
    ap.add_argument('--backend',choices=('mujoco-warp','vbd'),default='mujoco-warp')
    ap.add_argument('--substeps',type=int,default=32)
    ap.add_argument('--initial-audit',action='store_true',help='Log VBD static overlap and each substep of the first frame')
    ap.add_argument('--vbd-convex-contacts',action='store_true',help='Use convex hulls for VBD mesh collision shapes')
    ap.add_argument('--mute-drive',action='store_true',help='Set generalized tendon effort to zero during a diagnostic trial')
    ap.add_argument('--lead',nargs='+',type=int,default=[0,7,20,40])
    ap.add_argument('--frames',type=int,default=65)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--record',action='store_true',help='Save measured motion and substep contacts for fixed cameras')
    a=ap.parse_args()
    if a.initial_audit and a.backend!='vbd':ap.error('The static collision pipeline is available with VBD')
    if a.record and a.mute_drive:ap.error('Record measured grasp demonstrations with the hand driven')
    if min(a.lead)<0 or a.frames<7:ap.error('Test a nonnegative lead and at least seven physical frames')
    run(a)
