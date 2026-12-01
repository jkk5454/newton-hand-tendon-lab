"""Test the second flip at distinct measured first catches, replayed from their true openings."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_pinch_bridge import measurements
from coin_roll_loop_verify import anatomy,evaluate
from coin_winch_certified_flips import measured_guide
from coin_winch_connected_replay import measured_opening
from coin_winch_gpu_path_ppo import LoadedSurfaces
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion import write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import write


def pad_strokes(t,surfaces,world,shifts_mm):
    """Change the selected pad locations in the palm frame through opposing spools."""
    e=t.env
    poses=e.q[world]
    palm=Rotation.from_quat(poses[e.palm,3:])
    error=np.zeros(len(t.names))
    for digit,shift in shifts_mm.items():
        desired=palm.apply(shift)*.001
        children,xc,axis,tip,hand=surfaces.digits[digit]
        bodies=poses[children]
        rot=Rotation.from_quat(bodies[:,3:])
        _,jac=surfaces.point_jacobian(bodies,poses[tip,:3],bodies[:,:3]+rot.apply(xc),
                                      rot.apply(axis),poses[e.coin,:3])
        dq=jac.T@np.linalg.solve(jac@jac.T+np.eye(3)*.006**2,desired)
        error[hand]=np.r_[dq,dq[-1]].clip(-.4,.4)
    a,b=t.pairs.T
    travel=(t.radius*(error[a]+np.where(b>=0,error[b],0.))).clip(-.004,.004)
    return np.column_stack((travel,-travel)).ravel()


def run(args):
    cases=[('reference',0.),('entry',1.),('live',.5),('live',1.),('both',.5),('both',1.),('phase',0.)]
    n=len(args.prefix)*len(cases)
    t=MatchedTask(args.recording,n,ordered_contact_rows=True,ordered_limit_rows=True)
    e=t.env
    guide=measured_guide(args.guide,t)
    beg,end=guide['bounds'][-2:]
    reference=json.loads((args.guide/'frames.json').read_text())
    centers=np.array([r['center_palm_mm'] for r in reference])
    faces=np.array([r['axis_palm'] for r in reference])
    tapes,offsets=zip(*(measured_opening(file,t) for file in args.prefix),strict=True)
    if len(set(tuple(x) for x in offsets))!=len(offsets):raise ValueError('Opening positions must be distinct')
    t.landing_directory=args.output/'training_boundaries'
    t.landing_directory.mkdir(parents=True,exist_ok=True)
    t.capture_intact_spools=t.capture_opening_spools=True
    idx=np.repeat(np.arange(len(tapes)),len(cases))
    t.reset(args.seed,center_mm=np.array(offsets)[idx])
    p=Progress(t)
    center,face=measurements(e)
    opening=[anatomy(pose,t.ids) for pose in e.q]
    t.record_all_worlds()
    surfaces=LoadedSurfaces(t,digits=('RF','LF'))
    arrival=np.full(n,-1)
    error=np.zeros((n,3))
    clock=np.zeros(n,int)
    active=np.ones(n,bool)
    rows=[[] for _ in range(n)]
    zeros=np.zeros((n,19))
    options=[cases[w%len(cases)] for w in range(n)]
    while active.any() and t.frame<args.frames:
        commands=t.prev.copy()
        for w in np.flatnonzero(active):
            if p.count[w]<2:
                tape=tapes[idx[w]]
                commands[w]=tape[min(t.frame,len(tape)-1)]
                continue
            if arrival[w]<0:
                arrival[w]=t.frame
                error[w]=e.s[w,0,:3]-centers[beg-1]
            age=t.frame-arrival[w]
            sample=min(beg+age,end-1)
            mode,gain=options[w]
            if mode=='phase' and age>0:
                # Compare the current measured face to the poses preceding a candidate stroke.
                possible=np.arange(max(int(beg),clock[w],sample-3),min(int(end),sample+4))
                loss=1.-faces[possible-1]@e.s[w,0,3:6]+.012*abs(possible-sample)
                sample=possible[np.argmin(loss)]
            clock[w]=sample
            commands[w]=guide['strokes'][sample]
            if gain:
                delta=error[w] if mode=='entry' else e.s[w,0,:3]-centers[sample-1]
                digits=('RF','LF') if mode=='both' else ('LF',)
                commands[w]+=pad_strokes(t,surfaces,w,{d:(gain*delta).clip(-9.,9.) for d in digits})
        before=p.count.copy()
        t.step_spools(commands.clip(-e.drive.params.max_travel,e.drive.params.max_travel),active_worlds=np.flatnonzero(active))
        t.record_actions(zeros,np.zeros(n,int))
        for w in np.flatnonzero(active):rows[w].append(e.last_rows[w])
        p.step(t)
        for w in np.flatnonzero(active & p.valid & (p.count>before) & (p.count>=2)):t.save_landing(p,w)
        active &= p.valid & (p.count<3)
    audits=[evaluate(r,center[w]*1000,face[w],e.substeps,requested_loops=1,initial_anatomy=opening[w])
            for w,r in enumerate(rows)]
    results=[dict(source=str(args.prefix[idx[w]]),mode=mode,gain=gain,arrival_frame=int(arrival[w]),
          arrival_error_mm=error[w].tolist() if arrival[w]>=0 else None,
          events=[(v['event'],v['frame']) for v in audits[w]['events']],failure=audits[w]['failure'])
          for w,(mode,gain) in enumerate(options)]
    # Prefer a two-beat catch away from the existing demonstrated start for the saved recording.
    best=max(range(n),key=lambda w:(len(results[w]['events']),np.linalg.norm(offsets[idx[w]]-guide['origin']),
                                    len(rows[w])))
    frames=[tuple(col[best] for col in frame) for frame in t.all_frames[:len(rows[best])]]
    write_drive_rollout(args.output,t,best,frames,audits[best],rows[best])
    write(args.output/'evaluation.json',dict(backend=t.backend,physics=e.physics_info,substeps=e.substeps,
        controller='receiver_pad_offset',initial_offsets_mm=t.reset_offsets.tolist(),seed=args.seed,worlds=n,
        gravity_m_s2=e.gravity_m_s2,start_count=0,solver_resets_per_world=t.initialization_calls,recorded_world=best,
        max_direct_servo_force=e.servo_force_peak,max_applied_coin_force=e.coin_input_peak,results=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('recording','guide','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--prefix',nargs='+',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=165)
    parser.add_argument('--seed',type=int,required=True)
    run(parser.parse_args())
