"""Test donor grip retention at actual qualified ring/little catches before thumb receipt."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_cycle import restore
from coin_winch_gpu_successor_ppo import boundary
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_certified_flips import measured_guide
from coin_winch_donor_path import PresentationPath
from coin_winch_gap_sensor import DorsalGapSensor
from coin_pinch_bridge import measurements
from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_motion import write_drive_rollout


def closing_signs(t, digits=('RF', 'LF')):
    """Sign of each abduction-spool correction that moves its finger toward the other face."""
    e=t.env
    coin=e.q[:,e.coin]
    normal=Rotation.from_quat(coin[:,3:]).apply([0.,0.,1.])
    signs=[]
    for digit in digits:
        joint=e.joints[digit+'4']
        body=e.q[:,int(e.model.joint_child.numpy()[joint])]
        rotation=Rotation.from_quat(body[:,3:])
        local=e.model.joint_X_c.numpy()[joint]
        axis=e.model.joint_axis.numpy()[int(e.model.joint_qd_start.numpy()[joint])]
        axis_world=rotation.apply(Rotation.from_quat(local[3:]).apply(axis))
        origin=body[:,:3]+rotation.apply(local[:3])
        finger=e.q[:,e.ids[digit+'3_Link'],:3]
        facing=np.sign(np.sum((coin[:,:3]-finger)*normal,axis=1))[:,None]*normal
        signs.append(np.sign(np.sum(np.cross(axis_world,coin[:,:3]-origin)*facing,axis=1)))
    return np.column_stack(signs)


def run(a):
    cases=[('hold',0.),('hold',2.),('hold',5.),('impedance',0.),('impedance',2.),('impedance',5.),
           ('brake',2.),('brake',5.)]
    files=sorted(a.catches.glob('events_03_*.npz'))
    if not files:raise ValueError('No verified donor grips')
    starts=[boundary(file) for file in files]
    if any(int(p['count'][0])!=3 or not p['valid'][0] or not np.isclose(s['gravity_m_s2'],9.81)
           or not s.get('ordered_limit_rows') or not s.get('ordered_contact_rows') for _,s,p in starts):
        raise ValueError('Use matched ordered-constraint ring/little catches at Earth gravity')
    n=len(files)*len(cases)
    task=MatchedTask(a.recording,n,ordered_contact_rows=True,ordered_limit_rows=True)
    e=task.env
    task.reset(a.seed,0.)
    p=Progress(task)
    restore(task,p,[start for start in starts for _ in cases])
    initial=task.frame
    zero=np.zeros((n,19))
    previous=task.prev.copy()
    posture=task.live_q.copy()
    bias=previous-task.commands(zero,joint_goal=posture,limit=False)
    closing=closing_signs(task)
    motors=[e.drive.pairs.index((name,None)) for name in ('RF4','LF4')]
    controlled=np.array([name.startswith(('RF','LF','WR')) for name in e.drive.labels])
    options=cases*len(files)
    mode=np.array([name for name,_ in options])
    squeeze=.001*np.array([v for _,v in options])[:,None]*closing
    valid=np.ones(n,bool)
    trace=[[] for _ in range(n)]
    for step in range(a.frames):
        desired=posture.copy()
        brake=mode=='brake'
        desired[brake]-=.06*task.velocity[brake].clip(-3.,3.)
        motor=task.commands(zero,joint_goal=desired,limit=False)+bias
        commands=previous.copy()
        channels=np.ix_(mode!='hold',controlled)
        commands[channels]=motor[channels]
        strength=min(1.,(step+1)/2.)
        commands[:,np.multiply(motors,2)]+=strength*squeeze
        commands[:,np.multiply(motors,2)+1]-=strength*squeeze
        commands=task.prev+np.clip(commands-task.prev,-.004,.004)
        task.step_spools(commands.clip(-e.drive.params.max_travel,e.drive.params.max_travel),active_worlds=np.flatnonzero(valid))
        p.step(task)
        for w in np.flatnonzero(valid):
            row=e.last_rows[w]
            trace[w].append(dict(frame=task.frame,valid=bool(p.valid[w]),loads_N=row['loads'][2:5],
                    center_mm=row['center_palm_mm'],peak_overlap_mm=row['max_overlap_mm'],
                    unsupported_substeps=int(p.gap[w]),peak_other_N=row['peak_window_N'][6]))
        valid &= p.valid
        if not valid.any():break
    results=[dict(source=str(files[w//len(cases)]),mode=options[w][0],squeeze_mm=options[w][1],
                  closing_signs=closing[w].tolist(),valid_frames=sum(r['valid'] for r in rows),
                  terminal=not bool(valid[w]),trace=rows) for w,rows in enumerate(trace)]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write(a.output,dict(conditional=True,source_frame=initial,horizon=a.frames,gravity_m_s2=e.gravity_m_s2,
               physics=e.physics_info,max_direct_servo_force=e.servo_force_peak,max_applied_coin_force=e.coin_input_peak,
               results=results))


def from_opening(a):
    # Same original free disk in every world. Pre-opposition and the moment
    # when the wrist arrests are independently varied.
    cases=[('reference',0.,0)]+[(trigger,pressure,thumb_stage)
          for trigger in ('pivot','loaded','dwell3') for pressure in (2.,7.)
          for thumb_stage in (0,1,2)]
    approaches=[]
    if a.presentation:
        # Keep the loaded donor response while approaching. Include a control
        # at each squeeze level using the identical initial coin position.
        approaches=[(style,delay) for _ in (2.,7.) for style,delay in
                    [('hold',0),('thumb',0),('loaded',0),('partial_bias',0),
                     ('thumb',12),('loaded',12),('partial_bias',12)]]
        cases=[('loaded',pressure,0) for pressure in (2.,7.) for _ in range(len(approaches)//2)]
    if a.carry_reach:
        carry_cases=[(pressure,integral,sampled) for pressure in (2.,7.)
                     for integral in (0.,.20,.60,1.20) for sampled in (False,True)]
        cases=[('loaded',pressure,0) for pressure,_,_ in carry_cases]
        approaches=[('partial_bias',0)]*len(cases)
    n=len(cases)
    t=MatchedTask(a.recording,n,ordered_contact_rows=True,ordered_limit_rows=True)
    e=t.env
    guide=measured_guide(a.opening,t)
    _,pickup,_=boundary(a.pickup)
    if pickup['model_hash'].item()!=hashlib.sha256(e.source.read_bytes()).hexdigest():
        raise ValueError('Different pickup model')
    thumb_pose=pickup['joint_q'][e.qi]
    t.capture_intact_spools=t.capture_opening_spools=True
    t.landing_directory=a.output/'training_boundaries'
    t.landing_directory.mkdir(parents=True,exist_ok=True)
    t.reset(a.seed,0.,center_mm=np.tile(guide['origin'],(n,1)))
    p=Progress(t)
    center,face=measurements(e)
    anatomy0=[anatomy(pose,t.ids) for pose in e.q]
    t.record_all_worlds()
    if approaches:
        path=PresentationPath(t,a.presentation)
        path.reset(t)
        styles=np.array([s for s,_ in approaches])
        delay=np.array([d for _,d in approaches])
        path_option=np.array([path.cases.index((s,40 if s=='partial_bias' else 60)) for s in styles])
        start=np.full(n,-1)
        gap_sensor=DorsalGapSensor(e.model,e.n,digits=('TH',))
        closest=np.full(n,np.inf)
    wrist=np.array([x.startswith('WR') for x in e.drive.labels])
    donors=np.array([x.startswith(('RF','LF')) for x in e.drive.labels])
    thumb=np.array([x.startswith('TH') for x in e.drive.labels])
    thumb_j=np.array([x.startswith('TH') for x in t.names])
    lateral=np.array([2*e.drive.pairs.index((digit+'4',None)) for digit in ('RF','LF')])
    zero=np.zeros((n,19))
    trigger=np.array([k for k,_,_ in cases])
    pressures=np.array([v for _,v,_ in cases])
    thumb_stage=np.array([k for _,_,k in cases])
    active=np.ones(n,bool)
    wrist_at=np.full(n,-1)
    donor_at=wrist_at.copy()
    arrived=wrist_at.copy()
    thumb_at=wrist_at.copy()
    wrist_ref=t.live_q.copy()
    donor_ref=wrist_ref.copy()
    wrist_bias=t.prev.copy()
    donor_bias=t.prev.copy()
    direction=np.zeros((n,2))
    rows=[[] for _ in cases]
    if a.carry_reach:
        from coin_winch_gpu_path_ppo import LoadedSurfaces
        from coin_winch_receiver_shift import pad_strokes
        reach=json.loads(a.carry_reach.read_text())
        samples=reach['results']
        if {r['source'] for r in samples}!={samples[0]['source']} or reach['joints']!=['TH4','TH3','TH2','TH1']:
            raise ValueError('Use one measured rollout and four ordered thumb axes for carry targets')
        source_rows=json.loads(Path(samples[0]['source']).with_name('frames.json').read_text())
        thumb_coords=[t.names.index(j) for j in reach['joints']]
        thumb_q=np.deg2rad([r['search'][-1]['angles_deg'] for r in samples])
        sample_center=np.array([source_rows[r['frame']-1]['center_palm_mm'] for r in samples])
        sample_face=np.array([source_rows[r['frame']-1]['axis_palm'] for r in samples])
        integrals=np.zeros((n,38))
        surfaces=LoadedSurfaces(t,digits=('RF','LF'))
        best_supported=np.full(n,np.inf)
        best_location=np.full((n,3),np.nan)
        max_integral=np.zeros(n)
    while active.any() and t.frame<a.frames:
        st=p.stage
        base=guide['strokes'][min(t.frame,guide['bounds'][-1]-1)]
        cmd=np.tile(base,(n,1))
        thumb_move=active & (thumb_stage>0) & ((st>=thumb_stage)|(thumb_at>=0))
        thumb_at[(thumb_at<0)&thumb_move]=t.frame
        begin=active & (st==2) & (wrist_at<0) & (
            ((trigger=='pivot') & p.cross) | ((trigger=='loaded') & (p.hold>=1)) | ((trigger=='dwell3') & (p.hold>=3)))
        seat=active & ((wrist_at>=0)|begin) & (donor_at<0) & (p.hold>=1)
        if begin.any() or seat.any():
            neutral=t.commands(zero,joint_goal=t.live_q,limit=False)
            wrist_ref[begin]=t.live_q[begin]
            wrist_bias[begin]=(t.prev-neutral)[begin]
            wrist_at[begin]=t.frame
            donor_ref[seat]=t.live_q[seat]
            donor_bias[seat]=(t.prev-neutral)[seat]
            donor_at[seat]=t.frame
            if seat.any():direction[seat]=closing_signs(t)[seat]
        # Spool lengths are the only actuator input. Arrest wrist speed,
        # then hold the opposed fingers with their measured load at capture.
        for indices,reference,bias,mask in ((wrist_at,wrist_ref,wrist_bias,wrist),(donor_at,donor_ref,donor_bias,donors)):
            who=active & (indices>=0)
            if not who.any():continue
            desired=reference-.075*t.velocity.clip(-4.,4.)
            motor=t.commands(zero,joint_goal=desired,limit=False)+bias
            if mask is donors:
                extra=np.clip((t.frame-indices+1)/3.,0.,1.)[:,None]*.001*pressures[:,None]*direction
                motor[:,lateral]+=extra
                motor[:,lateral+1]-=extra
            ix=np.ix_(who,mask)
            cmd[ix]=t.prev[ix]+(motor[ix]-t.prev[ix]).clip(-.005,.005)
        if thumb_move.any():
            goal=t.live_q.copy()
            goal[:,thumb_j]=thumb_pose[thumb_j]
            motor=t.commands(zero,joint_goal=goal,limit=False)
            ix=np.ix_(thumb_move,thumb)
            cmd[ix]=t.prev[ix]+(motor[ix]-t.prev[ix]).clip(-.002,.002)
        if approaches:
            receiving=active & (p.stage==3)
            ready=receiving & (t.frame-arrived>=delay) & (styles!='hold')
            new=np.flatnonzero(ready & (start<0))
            if len(new):
                start[new]=t.frame
                path.start(t,new)
            if receiving.any():
                thumb_gap=gap_sensor.links(e.state.body_q,e.state.body_qd)[:,0,2,0]*1000.
                closest[receiving]=np.minimum(closest[receiving],thumb_gap[receiving])
            moving=np.flatnonzero(ready)
            if len(moving):
                next_cmd=path.command(t,moving,t.frame-start,path_option)
                # The path drives the thumb; blend donor motion into the live
                # load-holding command to preserve the pressure on the coin.
                cmd[np.ix_(moving,thumb)]=next_cmd[np.ix_(moving,thumb)]
                ix=np.ix_(np.flatnonzero(ready & (styles!='thumb')),donors)
                cmd[ix]+=.5*(next_cmd[ix]-cmd[ix])
                if a.carry_reach:
                    thumb_goal=t.live_q.copy()
                    for w in moving:
                        _,gain,sample=carry_cases[w]
                        current=e.s[w,0,:3]
                        loaded=min(e.load[w,2:4])>=.012
                        if loaded and thumb_gap[w]<best_supported[w]:
                            best_supported[w]=thumb_gap[w]
                            best_location[w]=current
                        if gain and loaded:
                            shift=(path.center[w]-current).clip(-10.,10.)
                            delta=pad_strokes(t,surfaces,w,{'RF':shift,'LF':shift})
                            integrals[w]=(integrals[w]+(gain*delta).clip(-.0006,.0006)).clip(-.012,.012)
                            max_integral[w]=max(max_integral[w],1000*abs(integrals[w]).max())
                        if gain:
                            cmd[w,donors]=t.prev[w,donors]+(cmd[w,donors]+integrals[w,donors]-t.prev[w,donors]).clip(-.003,.003)
                        if sample:
                            distances=np.linalg.norm(sample_center-current,axis=1)+8*(1-sample_face@e.s[w,0,3:6])
                            thumb_goal[w,thumb_coords]=thumb_q[distances.argmin()]
                    use=np.array([sample for _,_,sample in carry_cases]) & ready
                    if use.any():
                        targets=t.commands(zero,joint_goal=thumb_goal,limit=False)
                        ix=np.ix_(use,thumb)
                        cmd[ix]=t.prev[ix]+(targets[ix]-t.prev[ix]).clip(-.002,.002)
        before=p.count.copy()
        t.step_spools(cmd.clip(-e.drive.params.max_travel,e.drive.params.max_travel),active_worlds=np.flatnonzero(active))
        t.record_actions(zero,np.zeros(n,int))
        for w in np.flatnonzero(active):rows[w].append(e.last_rows[w])
        p.step(t)
        arrived[active & (before==2) & (p.count==3)]=t.frame
        for w in np.flatnonzero(active & p.valid & (p.count>before) & (p.count>=2)):t.save_landing(p,w)
        active &= p.valid & (p.count<4)
    reports=[evaluate(r,center[w]*1000,face[w],e.substeps,requested_loops=1,initial_anatomy=anatomy0[w])
             for w,r in enumerate(rows)]
    def support(w):
        if arrived[w]<0:return 0
        return sum(max(r['loads'][2:5])>=.012 for r in rows[w][arrived[w]:])
    best=max(range(n),key=lambda w:(len(reports[w]['events']),-best_supported[w] if a.carry_reach else 0.,support(w),len(rows[w])))
    frames=[tuple(values[best] for values in row) for row in t.all_frames[:len(rows[best])]]
    write_drive_rollout(a.output,t,best,frames,reports[best],rows[best])
    results=[dict(case=cases[w],wrist_at=int(wrist_at[w]),donors_at=int(donor_at[w]),thumb_at=int(thumb_at[w]),
            supported_frames_after_catch=support(w),events=[(e['event'],e['frame']) for e in r['events']],
            failure=r['failure']) for w,r in enumerate(reports)]
    for w,(style,delay_frames) in enumerate(approaches):
        results[w].update(approach=style,delay_frames=delay_frames,
                minimum_distal_thumb_gap_mm=float(closest[w]) if np.isfinite(closest[w]) else None)
    if a.carry_reach:
        for w,(_,gain,sampled) in enumerate(carry_cases):
            results[w].update(carry_integral_gain=gain,sampled_thumb_posture=sampled,
                peak_integral_spool_mm=float(max_integral[w]),supported_thumb_gap_mm=float(best_supported[w]) if np.isfinite(best_supported[w]) else None,
                coin_center_at_supported_minimum_mm=best_location[w].tolist() if np.isfinite(best_supported[w]) else None)
    write(a.output/'evaluation.json',dict(controller='contact_triggered_donor_grip',source=str(a.opening),gravity_m_s2=e.gravity_m_s2,
            backend=t.backend,physics=e.physics_info,substeps=e.substeps,start_count=0,solver_resets_per_world=1,
            starts_from_original_pinch=True,worlds=n,seed=a.seed,recorded_world=best,initial_offsets_mm=t.reset_offsets.tolist(),
            max_applied_coin_force=e.coin_input_peak,max_direct_servo_force=e.servo_force_peak,results=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('recording','output'):parser.add_argument('--'+name,type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--catches',type=Path)
    group.add_argument('--opening',type=Path)
    parser.add_argument('--pickup',type=Path)
    parser.add_argument('--presentation',type=Path,help='Coordinated waypoints from the measured donor grip')
    parser.add_argument('--carry-reach',type=Path,help='Test donor position feedback and bounded thumb postures measured along a loaded trajectory')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--frames',type=int,default=40)
    args=parser.parse_args()
    if args.opening and args.pickup is None:parser.error('An intact opening experiment uses a measured thumb receiving pose')
    if args.presentation and not args.opening:parser.error('Presentation requires a complete opening')
    if args.carry_reach and not args.presentation:parser.error('Carry feedback needs coordinated presentation waypoints')
    (from_opening if args.opening else run)(args)
