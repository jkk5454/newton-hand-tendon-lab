"""Practice a measured dorsal handoff from one physical reset, preserving the incoming dynamics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_pinch_bridge import measurements
from coin_roll_loop_verify import anatomy,evaluate
from coin_winch_gpu_path_ppo import interpolate, relative_handoff, second_path
from coin_winch_gpu_successor_ppo import boundary
from coin_winch_gap_sensor import DorsalGapSensor
from coin_winch_matched_gpu import MatchedTask
from coin_winch_pinch_seat import PinchSeat, RingLead, summarize_pairs
from coin_winch_motion import write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_reel_residual import HandoffLaunch,LAUNCH_SCALES,LittlePreparation,arrival_errors,limit_motor_change,live_arrival,snapshot_arrival


def measured_opening(folder,t):
    if folder.is_file():
        with np.load(folder) as z:
            if (int(z['progress_count'][0])!=2 or 'opening_motor_m' not in z or not z['progress_valid'][0]
                    or int(z.get('starting_grip_reference_lap',0)) or float(z.get('contact_yield_N',0.))
                    or z['opening_motor_m'].shape!=(int(z['frame']),38)
                    or z['cable_labels'].tolist()!=t.env.drive.labels or z['backend'].item()!=t.backend
                    or int(z['substeps'])!=32 or not np.isclose(z['gravity_m_s2'],9.81)
                    or z['model_hash'].item()!=hashlib.sha256(t.env.source.read_bytes()).hexdigest()):
                raise ValueError('Use a complete physical first-catch tape from the same training model')
            return z['opening_motor_m'].copy(),z['reset_offset_mm'].copy()
    info=json.loads((folder/'evaluation.json').read_text())
    audit=json.loads((folder/'audit.json').read_text())
    events=audit['events']
    if (info.get('backend')!='mujoco-warp' or info.get('substeps',32)!=32
            or [e['event'] for e in events[:2]]!=['initial_FF_MF','out_MF_RF']):
        raise ValueError('Use a recorded live Newton opening that reached the first dorsal handoff')
    world=info['recorded_world']
    if ((info.get('starting_grip_reference_laps') or [0]*info['worlds'])[world]
            or info.get('contact_yield_N',0.)):
        raise ValueError('This opening replay expects the nominal hand and direct winch commands')
    ramp=np.broadcast_to(info.get('spool_ramp_substeps',0),(info['worlds'],))[world]
    if ramp or info.get('opening_spool_ramp_substeps',0):
        raise ValueError('This replay uses instantaneous measured winch targets')
    with np.load(folder/'rollout.npz') as z:
        if 'motor_m_by_interval' in z and np.any(z['motor_m_by_interval']!=z['motor_m'][:,None,:]):
            raise ValueError('This opening has within-frame motor changes; replay its interval tape')
        if z['cable_labels'].tolist()!=t.env.drive.labels:
            raise ValueError('Tendon channel order differs from the recorded opening')
        q=z['initial_body_q']
        names=[s.rsplit('/',1)[-1] for s in z['body_labels'].tolist()]
        disk=q[names.index('training_coin'),:3]
        canonical=t.env.nominal_coords[0,t.env.coin_coord:t.env.coin_coord+3]
        offset=1000*Rotation.from_quat(t.env.nominal_palm[0]).inv().apply(disk-canonical)
        if 'initial_offsets_mm' in info:
            np.testing.assert_allclose(offset,info['initial_offsets_mm'][world],atol=.0001)
            offset=np.asarray(info['initial_offsets_mm'][world])
        elif info.get('seed') is not None and 'jitter_mm' in info:
            rng=np.random.default_rng(info['seed'])
            rng.random((info.get('sample_offset',0)+world,3))
            candidate=rng.uniform(-1,1,3)*info['jitter_mm']*[1.,1.,.25]
            if np.allclose(candidate,offset,rtol=0.,atol=.0001):offset=candidate
        strokes=z['motor_m'][:events[1]['frame']].copy()
    return strokes,offset


def transfer_stroke(tape, incoming, elapsed, transition, rate, delay, wrist_channels, wrist_offset):
    """Sample the second beat from the actual caught spools, in 30 Hz control frames."""
    tick=elapsed-delay
    if tick<0:
        return incoming.copy()
    index=min((tick+1)*rate,len(tape)-1)
    recorded=interpolate(tape,index)
    absolute=recorded.copy()
    absolute[wrist_channels]+=wrist_offset
    return relative_handoff(absolute,incoming,recorded-tape[0],tick,transition)


class CatchSettle:
    """Change the supplying finger and wrist strokes only after opposed ring/little support."""
    cases=(('reference',0),)+tuple((mode,start) for start in (1,3,5,6)
                                  for mode in ('hold_wrist','hold_donors','hold_all','slew'))

    def __init__(self,labels,worlds):
        self.frame=np.full(worlds,-1)
        self.anchor=np.zeros((worlds,len(labels)))
        wrist=np.array([name.startswith('WR') for name in labels])
        donors=np.array([name.startswith(('RF','LF')) for name in labels])
        self.masks={'hold_wrist':wrist,'hold_donors':donors,'hold_all':np.ones(len(labels),bool)}

    def apply(self,t,p,commands,live):
        for w in np.flatnonzero(live & (p.count==2)):
            mode,dwell=self.cases[w%len(self.cases)]
            if mode=='reference':continue
            if self.frame[w]<0:
                if p.hold[w]<dwell:continue
                self.frame[w]=t.frame
                self.anchor[w]=t.prev[w]
            if mode=='slew':
                commands[w]=limit_motor_change(commands[w],t.prev[w],.001)
            else:
                channels=self.masks[mode]
                commands[w,channels]=self.anchor[w,channels]
        return commands


def run(a):
    t=MatchedTask(a.recording,a.worlds,ordered_contact_rows=a.ordered_contact_rows,ordered_limit_rows=a.ordered_limit_rows)
    t.capture_opening_spools=a.capture_training
    t.capture_intact_spools=a.capture_training
    t.landing_directory=a.output/'training_boundaries' if a.capture_training else None
    e=t.env
    prefix,offset=measured_opening(a.prefix,t)
    original_arrival=None
    source_poses=None
    if a.prefix.is_file():
        with np.load(a.prefix) as z:
            original_arrival=z['s'][0,:6].copy()
    elif (a.prefix/'frames.json').is_file():
        rows=json.loads((a.prefix/'frames.json').read_text())[:len(prefix)]
        if len(rows)!=len(prefix) or any(row['frame']!=i for i,row in enumerate(rows,1)):
            raise ValueError('Opening samples and recorded spool frames must use the same clock')
        source_poses=np.array([row['center_palm_mm']+row['axis_palm'] for row in rows])
        original_arrival=source_poses[-1]
    seeds=np.random.default_rng(a.seed)
    perturb=seeds.uniform(-1,1,(a.worlds,3))*[a.jitter_mm,a.jitter_mm,.25*a.jitter_mm]
    refs=[]; targets=[];source_offsets=[]
    wrist=[t.names.index(i) for i in ('WR1','WR2')]
    pairs=[e.drive.pairs.index((name,None)) for name in ('WR1','WR2')]
    com=e.model.body_com.numpy()[[e.palm,e.coin]]
    for file in a.paths:
        with np.load(file) as z:
            source=Path(z['source_file'].item() if 'source_file' in z else
                        json.loads((file.parent.parent/'protocol.json').read_text())['boundary_file'])
        refs.append(second_path(file,source,t))
        snap=boundary(source)[1]
        targets.append(snapshot_arrival(snap,e,wrist,com))
        source_offsets.append(snap['reset_offset_mm'])
    targets=np.stack(targets)
    n=a.worlds
    index=np.arange(n)
    transitions=np.full(n,a.transition_frames)
    rates=np.full(n,a.phase_rate)
    delays=np.full(n,a.delay_frames)
    max_steps=np.full(n,a.max_step_mm)
    if a.launch_sweep:
        transitions=np.where(index//4%2,8,0)
        rates=np.where(index//8%2,.75,1.)
        max_steps=np.where(index//16%2,1000*HandoffLaunch.limited_step_m,0.)
    centers=perturb+(offset if a.around_prefix else 0)
    if a.reference_origins:centers=perturb+np.array(source_offsets)[(np.arange(n)//4)%2]
    if a.prepare:
        if n%2:raise ValueError('Use even world counts for paired little-finger preparation')
        centers=np.repeat(centers[::2],2,axis=0)
    seat=None
    if a.seat_guide:
        seat=(RingLead if a.ring_lead else PinchSeat)(t,a.seat_guide)
        gains=np.asarray(a.seat_gains)
        groups=n//len(gains)
        centers=np.repeat(centers[::len(gains)],len(gains),axis=0)
        gains=np.concatenate([np.roll(gains,j) for j in range(groups)])
        receiver=None if a.ring_lead else DorsalGapSensor(e.model,n,digits=('RF',))
        approach=[[] for _ in range(n)]
    t.reset(a.seed,0,center_mm=centers)
    p=Progress(t)
    init,axis=measurements(e)
    initial_anatomy=[anatomy(pose,t.ids) for pose in e.q]
    live=np.ones(n,bool); caught=np.full(n,-1); choice=np.full(n,-1)
    replayed_arrival=[None]*n
    entry_digest=[None]*n
    max_opening_error=np.zeros(n)
    first_deviation=np.zeros(n,int)
    measured_frames=np.zeros(n,int)
    incoming=np.zeros((n,16)); score=np.full((n,len(refs)),np.nan)
    # Four distinct physical controls, balanced at identical training starts.
    mode=index%4 if a.screen or a.launch_sweep else np.zeros(n,int)
    prep=LittlePreparation(t,a.prepare) if a.prepare else None
    prep_gain=(np.arange(n)%2).astype(float)
    gain=np.zeros(n)
    arrival_strokes=np.zeros_like(t.prev)
    switch_mm=np.full(n,np.nan)
    max_change_mm=np.zeros(n)
    max_dwell=np.zeros(n,int)
    crossed=np.zeros(n,bool)
    wrist_channels=np.column_stack((2*np.array(pairs),2*np.array(pairs)+1)).ravel()
    rows=[[] for _ in range(n)]
    t.record_all_worlds()
    saved_first_dwell=np.zeros(n,bool)
    settle=CatchSettle(e.drive.labels,n) if a.settle_second else None
    a.output.mkdir(exist_ok=True,parents=True)
    write(a.output/'protocol.json',dict(prefix=str(a.prefix),recording=str(a.recording),paths=list(map(str,a.paths)),
          prefix_sha256=hashlib.sha256((a.prefix if a.prefix.is_file() else a.prefix/'rollout.npz').read_bytes()).hexdigest(),seed=a.seed,
          original_offset_mm=offset.tolist(),offsets_mm=centers.tolist(),around_prefix=a.around_prefix,
          jitter_mm=a.jitter_mm,screen=a.screen,reference_origins=a.reference_origins,committed_path=a.committed_path,
          wrist_gain=a.wrist_gain,physics=e.physics_info,launch_sweep=a.launch_sweep,
          settle_second=list(settle.cases) if settle else None,
          transition_frames=transitions.tolist(),phase_rate=rates.tolist(),delay_frames=delays.tolist(),max_step_mm=max_steps.tolist(),
          prepare=str(a.prepare) if prep else None,gravity_m_s2=e.gravity_m_s2,substeps=e.substeps,
          seat_guide=str(a.seat_guide) if seat else None,seat_gains=gains.tolist() if seat else None,ring_lead=a.ring_lead))
    while live.any() and t.frame<a.horizon:
        entry=live & (p.count==2) & (caught<0)
        if entry.any():
            ids=np.flatnonzero(entry)
            if a.launch_sweep:
                # Record physical equivalence before assigning different second-beat commands.
                comparisons=[getattr(e.state,k).numpy().reshape(n,-1) for k in ('joint_q','joint_qd','body_q','body_qd')]
                comparisons.extend([e.drive.history.numpy(),e.drive.tension.numpy(),t.prev,e.load,p.origin,p.face])
                for w in ids:
                    digest=hashlib.sha256()
                    for data in comparisons:digest.update(data[w].tobytes())
                    entry_digest[w]=digest.hexdigest()
            if original_arrival is not None:
                for w in ids:
                    pose=e.s[w,0,:6]
                    replayed_arrival[w]=dict(frame=t.frame,source_frame=len(prefix),
                           center_difference_mm=float(np.linalg.norm(pose[:3]-original_arrival[:3])),
                           face_difference_deg=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(pose[3:],original_arrival[3:])),
                                                                           pose[3:]@original_arrival[3:]))))
            incoming[ids]=live_arrival(t,ids,wrist,com)
            score[ids]=np.square(arrival_errors(incoming[ids],targets,LAUNCH_SCALES).clip(-8,8)).mean(2)
            near=np.argmin(score[ids],axis=1)
            choice[ids]=np.where(mode[ids]>=2,1-near,near)
            gain[ids]=np.where(mode[ids]%2,1.,0.)
            if a.committed_path is not None:choice[ids]=a.committed_path
            if a.wrist_gain is not None:gain[ids]=a.wrist_gain
            caught[ids]=t.frame
            arrival_strokes[ids]=t.prev[ids]
        cmds=np.tile(prefix[min(t.frame,len(prefix)-1)],(n,1))
        for w in np.flatnonzero(live & (caught>=0)):
            ref=refs[choice[w]]
            correction=gain[w]*e.drive.radii[pairs]*(incoming[w,12:14]-targets[choice[w],12:14])
            elapsed=t.frame-caught[w]
            cmds[w]=transfer_stroke(ref['strokes'],arrival_strokes[w],elapsed,transitions[w],rates[w],delays[w],
                                    wrist_channels,np.column_stack((correction,-correction)).ravel())
            if max_steps[w]>0:
                cmds[w]=limit_motor_change(cmds[w],t.prev[w],.001*max_steps[w])
            limited=np.clip(cmds[w],-e.drive.params.max_travel,e.drive.params.max_travel)
            max_change_mm[w]=max(max_change_mm[w],1000*np.max(np.abs(limited-t.prev[w])))
            if elapsed==delays[w]:
                switch_mm[w]=1000*np.max(np.abs(limited-arrival_strokes[w]))
        before=p.count.copy()
        if settle:cmds=settle.apply(t,p,cmds,live)
        if prep:cmds=prep.apply(t,p,cmds,live,prep_gain)
        if seat:
            cmds=seat.apply(t,p,cmds,live,gains)
            if t.frame >= seat.start_frame and np.any(live & (p.count==1)):
                gaps=seat.reading if a.ring_lead else receiver.readings(e.state.body_q,e.state.body_qd)[:,0,:]
                for w in np.flatnonzero(live & (p.count==1)):
                    approach[w].append(dict(frame=t.frame,center_mm=e.s[w,0,:3].tolist(),
                        axis=e.s[w,0,3:6].tolist(),loads_N=e.load[w,:3].tolist(),
                        ring_gap_mm=float(1000*gaps[w,0]),ring_closing_m_s=float(gaps[w,1])))
        t.step_spools(cmds.clip(-e.drive.params.max_travel,e.drive.params.max_travel),active_worlds=np.flatnonzero(live))
        t.record_actions(np.zeros((n,19)),np.zeros(n,int))
        if source_poses is not None and t.frame<=len(prefix):
            ids=np.flatnonzero(live & (caught<0))
            error=np.linalg.norm(e.s[ids,0,:3]-source_poses[t.frame-1,:3],axis=1)
            max_opening_error[ids]=np.maximum(max_opening_error[ids],error)
            first_deviation[ids[(error>.1) & (first_deviation[ids]==0)]]=t.frame
            measured_frames[ids]=t.frame
        for w in np.flatnonzero(live):rows[w].append(e.last_rows[w])
        p.step(t)
        second=live & (before==2) & p.valid
        crossed|=second & (p.cross | (p.count==3))
        max_dwell[second]=np.maximum(max_dwell[second],np.where(p.count[second]==3,7,p.hold[second]))
        if t.landing_directory is not None:
            new=live & p.valid & (p.count==1) & p.cross & (p.hold==1) & ~saved_first_dwell
            for w in np.flatnonzero(new):t.save_landing(p,w,dwell=True)
            saved_first_dwell|=new
            for w in np.flatnonzero(live & p.valid & (p.count>before) & (p.count>=2)):t.save_landing(p,w)
        live&=p.valid & (p.count<3)
        if t.frame%10==0:print(t.frame,int(live.sum()),int(np.sum(caught>=0)),int(np.sum(p.count>=3)),flush=True)
    reports=[evaluate(r,init[w]*1000,axis[w],e.substeps,requested_loops=1,initial_anatomy=initial_anatomy[w])
             for w,r in enumerate(rows)]
    best=max(range(n),key=lambda w:(len(reports[w]['events']),len(rows[w])))
    if settle:
        best=max(range(n),key=lambda w:(len(reports[w]['events']),max_dwell[w],len(rows[w])))
    frames=[tuple(v[best] for v in row) for row in t.all_frames[:len(rows[best])]]
    write_drive_rollout(a.output,t,best,frames,reports[best],rows[best])
    cases=[dict(events=[(x['event'],x['frame']) for x in r['events']],failure=r['failure'],choice=int(choice[w]),
            replayed_arrival=replayed_arrival[w],launch_entry_state_sha256=entry_digest[w],
            catch_settle=settle.cases[w%len(settle.cases)] if settle else None,
            catch_settle_start_frame=int(settle.frame[w]) if settle and settle.frame[w]>=0 else None,
            opening_pose_comparison=(dict(frames=int(measured_frames[w]),max_center_error_mm=float(max_opening_error[w]),
                 first_center_error_over_point_one_mm_frame=int(first_deviation[w]) or None) if source_poses is not None else None),
            wrist_gain=float(gain[w]),transition_frames=int(transitions[w]),phase_rate=float(rates[w]),
            delay_frames=int(delays[w]),first_launch_change_mm=float(switch_mm[w]) if np.isfinite(switch_mm[w]) else None,
            max_step_mm=float(max_steps[w]) or None,measured_peak_second_change_mm=float(max_change_mm[w]) if caught[w]>=0 else None,
            crossed_second=bool(crossed[w]),longest_qualified_second_dwell=int(max_dwell[w]),
            incoming_features=incoming[w].tolist() if caught[w]>=0 else None,
            squared_error=score[w].tolist() if caught[w]>=0 else None) for w,r in enumerate(reports)]
    if prep:
        for w,case in enumerate(cases):
            case.update(preparation_gain=float(prep_gain[w]),first_preparation_frame=int(prep.first_frame[w]),
                        preparation_frames=int(prep.touched[w]),max_preparation_mm=float(prep.peak[w]))
    if seat:
        for w,case in enumerate(cases):
            case.update(seating_gain=float(gains[w]),max_seating_travel_mm=float(seat.peak_mm[w]),
                        approach=approach[w])
        write(a.output/'paired_summary.json',summarize_pairs(seat.reference,seat.release_frame,cases,centers,gains))
    write(a.output/'evaluation.json',dict(backend=t.backend,physics=e.physics_info,controller='measured_spool_connection',worlds=n,recorded_world=best,
          gravity=e.gravity_m_s2,gravity_m_s2=e.gravity_m_s2,start_count=0,substeps=e.substeps,seed=a.seed,jitter_mm=a.jitter_mm,initial_offsets_mm=centers.tolist(),
          starts_from_original_pinch=True,solver_resets_per_world=t.initialization_calls+t.boundary_restore_calls,max_direct_servo_force=e.servo_force_peak,
          max_applied_coin_force=e.coin_input_peak,results=cases))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('recording','prefix','output'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--paths',type=Path,nargs=2,required=True)
    ap.add_argument('--worlds',type=int,default=16)
    ap.add_argument('--horizon',type=int,default=140)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--jitter-mm',type=float,default=.4)
    ap.add_argument('--around-prefix',action='store_true',help='Practice around the measured initial coin offset')
    ap.add_argument('--reference-origins',action='store_true',help='Start at the original coin offsets associated with the two successful training grips')
    ap.add_argument('--screen',action='store_true',help='Compare both references and optional wrist-length shift')
    ap.add_argument('--launch-sweep',action='store_true',help='From one identical opening compare both paths, wrist offsets, transitions, phase rates and reel step limits in 32 worlds')
    ap.add_argument('--transition-frames',type=int,default=0,help='Fade from measured incoming strokes to the second tape over this many frames')
    ap.add_argument('--phase-rate',type=float,default=1.,help='Reference samples advanced per second-beat control frame')
    ap.add_argument('--delay-frames',type=int,default=0,help='Keep the measured grip command for these frames before the second beat')
    ap.add_argument('--max-step-mm',type=float,default=0.,help='Limit each commanded cable change per second-beat frame, 0 disables')
    ap.add_argument('--ordered-contact-rows',action='store_true',help='Use the geometry-ordered contact allocation from the original PPO trajectory')
    ap.add_argument('--ordered-limit-rows',action='store_true',help='Also allocate the joint limit rows in model order on the GPU')
    ap.add_argument('--committed-path',type=int,choices=(0,1),help='Freeze the previously selected second-beat reference')
    ap.add_argument('--wrist-gain',type=int,choices=(0,1),help='Freeze the previously selected wrist compensation gain')
    ap.add_argument('--prepare',type=Path,help='Pair untouched and prepared little-finger spools in the loaded middle/ring dwell')
    ap.add_argument('--capture-training',action='store_true',help='Store new training catches from a designated training prefix')
    ap.add_argument('--settle-second',action='store_true',help='Compare wrist and donor holds after opposed ring/little grip in identical complete openings')
    ap.add_argument('--seat-guide',type=Path,help='Measure and steer the initial loaded pinch against this first-flip recording')
    ap.add_argument('--seat-gains',type=float,nargs='+',default=[0.,1.,3.],help='Rotate these gains over groups with identical initial offsets')
    ap.add_argument('--ring-lead',action='store_true',help='Use the same paired openings to move the receiving ring pad before release')
    a=ap.parse_args()
    if a.settle_second and (a.worlds!=len(CatchSettle.cases) or a.committed_path is None or a.wrist_gain is None
            or a.jitter_mm or not a.around_prefix or a.seat_guide or a.launch_sweep or a.screen or a.prepare or a.reference_origins):
        ap.error('Use one fixed second beat on seventeen identical original starts for the catch settling comparison')
    if a.worlds<1 or a.horizon<1 or not np.isfinite(a.jitter_mm) or a.jitter_mm<0:ap.error('Invalid physical trial size')
    if a.prepare and a.screen:ap.error('Compare one handoff intervention at a time')
    if a.transition_frames<0 or a.delay_frames<0 or not np.isfinite(a.phase_rate) or a.phase_rate<=0 or not np.isfinite(a.max_step_mm) or a.max_step_mm<0:
        ap.error('Use nonnegative frame counts and a finite positive reference rate')
    if a.launch_sweep and (a.worlds!=32 or a.jitter_mm!=0 or not a.around_prefix or a.reference_origins
            or a.prepare or a.screen or a.seat_guide or a.committed_path is not None or a.wrist_gain is not None
            or a.transition_frames or a.delay_frames or a.phase_rate!=1. or a.max_step_mm):
        ap.error('A launch sweep uses 32 identical original starts and the full predefined set of second-beat commands')
    if a.screen and (a.committed_path is not None or a.wrist_gain is not None):ap.error('Screen or freeze the second beat')
    if a.reference_origins and a.around_prefix:ap.error('Choose one physical origin distribution')
    if a.seat_guide and (a.prepare or a.screen or a.reference_origins or not np.isfinite(a.seat_gains).all()
                         or 0. not in a.seat_gains or a.worlds%len(a.seat_gains) or len(set(a.seat_gains))!=len(a.seat_gains)):
        ap.error('Use one seating comparison with equal replicates per distinct gain')
    if a.ring_lead and not a.seat_guide:ap.error('The early receiver test requires a measured guide and paired gains')
    run(a)
