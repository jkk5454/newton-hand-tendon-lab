"""Test phase-aligned finger winches on a live native XPBD first flip."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion import write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_task import ROOT, measurements

RUNS=ROOT/"outputs/coin_validation/winch_cycle"

# Ring preparation, middle pivot, index release, maximum change per control frame (mm), velocity feedback (s).
PROFILES = np.array([
    [0, 0, 0, 8, 0], [.35, 0, 0, 6, 0], [.75, 0, 0, 8, 0], [1, 0, 0, 16, 0],
    [0, .55, 0, 8, 0], [.45, .40, 0, 6, 0], [.75, .65, 0, 10, 0],
    [.85, .45, .35, 10, 0], [.55, .55, .55, 7, .02], [1, .7, .2, 12, .04],
    [.4, .8, 0, 10, .035], [.8, 0, .5, 8, .03],
])


def capture_measurement(row, parity, face, origin):
    axis = np.array(row["axis_palm"])
    turn = np.degrees(np.arccos(np.clip(axis @ face,-1.,1.)))
    travel = origin[1] - row["center_palm_mm"][1]
    positive, negative = np.asarray(row["positive_N"]), np.asarray(row["negative_N"])
    donor, receiver = (positive, negative) if parity == 1 else (negative, positive)
    return dict(turn_deg=float(turn), travel_mm=float(travel), middle_N=float(donor[1]),
                ring_N=float(receiver[2]), other_ring_N=float(donor[2]),
                opposed_N=float(min(donor[1],receiver[2])))


class CatchGuide:
    def __init__(self, task, recording, profiles):
        width=np.asarray(profiles).shape[-1]
        if width not in (5,8):
            raise ValueError("Expected a phase profile and optionally one timed pair correction")
        self.profiles = np.broadcast_to(profiles,(task.env.n,width)).copy()
        names={a:i for i,(a,b) in enumerate(task.env.drive.pairs)}
        self.pulse_pairs=[names[d+s] for d in ('MF','RF') for s in ('4','3','2')]
        events = json.loads((recording/'audit.json').read_text())['events']
        start = next(e['frame'] for e in events if e['event']=='initial_FF_MF')
        end = next(e['frame'] for e in events if e['event']=='out_MF_RF')
        rows = json.loads((recording/'frames.json').read_text())
        axes = np.array([r['axis_palm'] for r in rows[start-1:end]])
        angle = np.degrees(np.arccos((axes@axes[0]).clip(-1.,1.)))
        pivot = np.flatnonzero(angle>=35.)
        if not len(pivot):
            raise ValueError('Opening recording must show a loaded first flip')
        self.launch = start-1+int(pivot[0])
        self.caught = end-1
        with np.load(recording/'rollout.npz') as tape:
            if tape['cable_labels'].tolist()!=task.env.drive.labels or tape['hand_joints'].tolist()!=task.names:
                raise ValueError('Opening finger or tendon order changed')
            self.motor = tape['motor_m'].copy()
        self.masks = [np.array([s.startswith(d) for s in task.env.drive.labels]) for d in ('RF','MF','FF')]
        self.clock = np.zeros(task.env.n)
        self.previous_count = np.full(task.env.n,-1)

    def apply(self, task, p, command, alive):
        """Use observed disk rotation on each lap and leave the other winches under policy control."""
        out = command.copy()
        if not task.frame:
            return out
        for w in np.flatnonzero(alive & (p.stage==1)):
            gains = self.profiles[w,:3]
            pulse = self.profiles[w,5:] if self.profiles.shape[1]==8 else None
            if not np.any(gains) and (pulse is None or not pulse[1]):
                continue
            elapsed = task.frame - p.last[w]
            if self.previous_count[w]!=p.count[w]:
                self.clock[w] = self.launch-4
            self.previous_count[w] = p.count[w]
            m = capture_measurement(task.env.last_rows[w],p.parity[w],p.face[w],p.origin[w])
            # The reference's four fast rolling frames precede the seven-frame certified hold.
            if m['turn_deg']<115.:
                desired = self.launch-2 + min(m['turn_deg']/35.,3.)
            else:
                desired = self.launch+2 + (self.caught-6-self.launch-2)*min((m['turn_deg']-115.)/45.,1.)
            if m['opposed_N']>=.012 and m['turn_deg']>145.:
                desired = self.caught-6 + min(p.hold[w],6)
            self.clock[w] = min(max(self.clock[w],desired),self.clock[w]+4.)
            step = max(0,int(round(self.clock[w])))
            strength = min(1.,(elapsed+1)/3.)
            for gain,mask in zip(gains,self.masks,strict=True):
                if not gain:
                    continue
                a,b=task.pairs.T
                pair=mask[::2]
                rate=task.velocity[w,a[pair]]+np.where(b[pair]>=0,task.velocity[w,b[pair]],0.)
                brake=(self.profiles[w,4]*task.radius[pair]*rate).clip(-.009,.009)
                target=self.motor[step,mask]+np.column_stack((-brake,brake)).ravel()
                # Match the original command continuously as the intervention gain tends to zero.
                limit=self.profiles[w,3]*.001
                bounded=task.prev[w,mask]+(target-task.prev[w,mask]).clip(-limit,limit)
                out[w,mask]+=strength*gain*(bounded-out[w,mask])
            if pulse is not None and pulse[1]:
                pair,amplitude,onset=pulse
                phase=elapsed-onset
                strength=np.clip((phase+1.)/2.,0.,1.)*np.clip((9.-phase)/3.,0.,1.)
                channel=2*self.pulse_pairs[int(pair)]
                delta=.001*amplitude*strength
                out[w,channel]+=delta
                out[w,channel+1]-=delta
        return out.clip(-task.env.drive.params.max_travel,task.env.drive.params.max_travel)


class PairedWinchPreload(CatchGuide):
    """Change flexor and extensor motor travel together on the receiving digits."""
    def __init__(self, task, recording, profiles):
        values=np.broadcast_to(profiles,(task.env.n,8))
        super().__init__(task,recording,values[:,:5])
        self.preload=values[:,5:8].copy()  # MF mm, RF mm, frames after the initial grasp

    def apply(self,task,p,command,alive):
        out=super().apply(task,p,command,alive)
        amplitude=np.clip((task.frame-p.last-self.preload[:,2]+1.)/2.,0.,1.)
        amplitude*=alive & (p.stage==1)
        for i,mask in enumerate((self.masks[1],self.masks[0])):
            out[:,mask]+=(.001*self.preload[:,i]*amplitude)[:,None]
        return out.clip(-task.env.drive.params.max_travel,task.env.drive.params.max_travel)


class WristCapture(CatchGuide):
    """Blend the last applied wrist strokes toward torque balance at the live receiving pose."""
    def __init__(self,task,recording,profiles):
        values=np.broadcast_to(profiles,(task.env.n,8))
        super().__init__(task,recording,values[:,:5])
        self.balance=values[:,5:].copy()  # balance fraction, trigger angle in degrees, normal-z feedback
        self.wrist=np.array([a.startswith('WR') for a,b in task.env.drive.pairs])
        self.channels=np.repeat(self.wrist,2)
        self.anchor=np.zeros((task.env.n,self.channels.sum()))
        self.neutral=self.anchor.copy()
        self.latched=np.zeros(task.env.n,bool)

    def apply(self,t,p,command,alive):
        out=super().apply(t,p,command,alive)
        if not t.frame:
            self.latched.fill(False)
        active=alive & (p.stage==1) & (self.balance[:,0]>0.)
        self.latched &= active
        if not active.any():return out
        _,axis=measurements(t.env)
        turn=np.rad2deg(np.arccos(np.einsum('ij,ij->i',axis,p.face).clip(-1.,1.)))
        new=active & ~self.latched & (turn>=self.balance[:,1])
        if new.any():
            self.anchor[new]=t.prev[new][:,self.channels]
            q=t.live_q[new][:,t.pairs[self.wrist,0]]
            params=t.env.drive.params
            efficiency=np.exp(-params.mu*(params.wrap+params.wrap_gain*abs(q)))
            center=(.3/efficiency-params.preload)/params.stiffness+params.slack
            span=q*t.radius[self.wrist]
            self.neutral[new]=np.stack((center+span,center-span),axis=-1).reshape(len(q),-1)
        self.latched |= new
        selected=np.flatnonzero(self.latched)
        gain=(self.balance[:,0]+self.balance[:,2]*axis[:,2]*p.parity).clip(0.,1.)
        out[np.ix_(selected,self.channels)]=(self.anchor[selected]+gain[selected,None]*
                                             (self.neutral[selected]-self.anchor[selected]))
        return out.clip(-t.env.drive.params.max_travel,t.env.drive.params.max_travel)


def quality(trace):
    return max((min(e['opposed_N']/.012,1.)*(.4+min(e['turn_deg']/150.,1.)+np.clip(e['travel_mm']/12.,0.,1.))
                + .5*min(e['middle_N']/.012,1.)*min(e['turn_deg']/150.,1.) for e in trace), default=0.)


def capture_rank(case):
    failure=case.get("failure")
    stop=failure["frame"] if isinstance(failure,dict) else float("inf")
    approaching=[m for m in case["measurements"] if m["frame"]<stop and m["travel_mm"]>=8. and m["turn_deg"]>=65.]
    opposed=max((m["opposed_N"] for m in approaching),default=0.)
    ring=max((m["ring_N"] for m in approaching),default=0.)
    return (len(case["events"]),case["hold"],opposed>=.004,ring>=.004,opposed,ring,case["quality"])


def selected_case(screen):
    return max(screen["cases"],key=capture_rank)


def run(args):
    from coin_winch_native_ppo import distance_from_hand, unsupported_escape

    args.output.mkdir(parents=True,exist_ok=True)
    source=json.loads((args.origin/'evaluation.json').read_text())
    origin=np.array(source['initial_offsets_mm'][source['recorded_world']])
    profiles=PROFILES.copy()
    damping=None
    kind='phase'
    if args.length_screen:
        from coin_winch_geometric_stroke import LENGTH_PROFILES
        profiles=LENGTH_PROFILES.copy()
        kind='length'
    if args.pad_screen:
        from coin_winch_dorsal_pads import PAD_PROFILES
        profiles=PAD_PROFILES.copy()
        kind='pads'
    comparison=None
    parent_case=None
    if args.pulse_screen or args.preload_screen or args.wrist_balance_screen:
        parent=json.loads((args.pulse_screen or args.preload_screen or args.wrist_balance_screen).read_text())
        if parent.get('kind','phase')!='phase' or parent['source']!=str(args.reference.resolve()) or parent['gravity_m_s2']!=args.gravity:
            raise ValueError("A pulse sweep needs the calibrated phase trajectory")
        parent_case=selected_case(parent)
        anchor=parent_case['profile']
        if len(anchor)!=5:raise ValueError('Pulse sweep already has a pair correction')
        comparison=[*anchor,0.,0.,2.]
        if args.wrist_balance_screen:
            kind='wrist_balance'
            comparison=[*anchor,0.,0.,0.]
            changes=[(g,angle,k) for angle in (25,65,90,125) for g,k in ((.28,0.),(.5,0.),(.4,.5))]
            profiles=np.array([comparison]+[[*anchor,*v] for v in changes])
        elif args.preload_screen:
            kind='preload'
            changes=[(m,r,d) for m,r in ((-5,0),(5,0),(0,-5),(0,5),(-5,5),(5,5)) for d in (0,3)]
            profiles=np.array([comparison]+[[*anchor,*v] for v in changes])
        else:
            profiles=np.array([comparison]+[[*anchor,axis,delta,2.] for axis in range(6) for delta in (-7.,7.)])
    offsets=np.broadcast_to(origin,(len(profiles),3)).copy()
    if args.paired_check:
        candidate=json.loads(args.paired_check.read_text())
        if candidate['source']!=str(args.reference.resolve()) or candidate['gravity_m_s2']!=args.gravity:
            raise ValueError('Paired test requires the same reference and gravity')
        winner=selected_case(candidate)
        kind=candidate.get('kind','phase')
        half=len(profiles)//2
        comparator=candidate.get('comparison_profile') or PROFILES[0].tolist()
        profiles=np.tile(comparator,(len(profiles),1)).astype(float)
        profiles[half:]=winner['profile']
        offsets[:half]=np.random.default_rng(args.seed).uniform(-1.,1.,(half,3))*[.4,.4,.1]
        offsets[half:]=offsets[:half]
        if winner.get('reel_damping_s') is not None:
            damping=np.zeros((len(profiles),2))
            damping[half:]=winner['reel_damping_s']
    if args.damping_screen:
        damping=np.array([[0,0],[.015,0],[.04,0],[.08,0],[.16,0],[0,.02],[0,.06],[.02,.02],[.04,.04],[.08,.04],[.12,.07],[.2,.09]])
        profiles[:,:3]=0.
    if args.refine:
        previous=json.loads((args.refine/'screen.json').read_text())
        if previous.get('kind','phase')!='phase' or previous['source']!=str(args.reference.resolve()) or not np.allclose(previous['origin_mm'],origin):
            raise ValueError('Refine on the same reference and training origin')
        ranking=sorted(previous['cases'],key=capture_rank,reverse=True)
        rng=np.random.default_rng(args.seed)
        parents=np.array([x['profile'] for x in ranking[:3]])
        profiles[1:4]=parents
        profiles[4:]=(parents[np.arange(len(profiles)-4)%len(parents)] +
                      rng.normal(size=profiles[4:].shape)*[.22,.22,.2,2.5,.012]).clip([0,0,0,2,0],[1,1,1,22,.07])
    t=MatchedTask(args.reference,len(profiles),backend='xpbd',substeps=256,xpbd_iterations=16,
                  vbd_convex_contacts=True,spool_ramp_substeps=256,opening_spool_ramp_substeps=256,reel_damping=damping)
    e=t.env
    t.hand_points=[i for n,i in t.ids.items() if n[:2] in ('FF','MF','RF','LF','TH') or n=='WR2_Link']
    e.set_gravity_m_s2(args.gravity)
    t.reset(args.seed,center_mm=offsets)
    e.ramp_duration.fill_(e.substeps)
    tape=CatchGuide(t,args.reference,profiles)
    guide=tape
    if kind=='preload':
        guide=PairedWinchPreload(t,args.reference,profiles)
    if kind=='wrist_balance':
        guide=WristCapture(t,args.reference,profiles)
    if kind=='length':
        from coin_winch_geometric_stroke import GeometricStroke
        guide=GeometricStroke(t,args.reference,profiles)
    if kind=='pads':
        from coin_winch_dorsal_pads import PadCapture
        guide=PadCapture(t,args.reference,profiles)
    p=Progress(t)
    t.record_all_worlds()
    ctr,axis=measurements(e)
    geometry=[anatomy(z,t.ids) for z in e.q]
    alive=np.ones(e.n,bool)
    escaped=np.zeros(e.n,bool)
    streak=np.zeros(e.n,int)
    hold=np.zeros(e.n,int)
    joint_speeds=[[] for _ in profiles]
    last_speed=t.velocity.copy()
    joint_acceleration=[[] for _ in profiles]
    start_time=np.full(e.n,-1,int)
    rows=[[] for _ in profiles]
    diagnostics=[[] for _ in profiles]
    wrist=np.array([s.startswith('WR') for s in e.drive.labels])
    # Scale with the same precision as the original matched recording, then round once at the winch.
    reference=tape.motor.copy()
    reference[:,wrist]=(reference[:,wrist].astype(np.float64)*.45).astype(reference.dtype)
    with np.load(args.origin/'rollout.npz') as recorded:
        expected_motor=recorded['motor_m']
        expected_load=recorded['contact_N']
    if source.get("controller")=="matched_wrist_winch_probe" and not np.array_equal(reference[:len(expected_motor)],expected_motor):
        raise ValueError("Candidate control baseline must reproduce the recorded physical motor commands exactly")
    baseline_force_errors=[]
    for frame in range(min(args.frames,len(tape.motor))):
        base=np.tile(reference[frame],(e.n,1))
        commands=guide.apply(t,p,base,alive)
        t.step_spools(commands,active_worlds=np.flatnonzero(alive))
        t.record_actions(np.zeros((e.n,0)),p.stage)
        if (not args.paired_check and parent_case is None and alive[0] and frame<len(expected_load)
                and source.get("controller")=="matched_wrist_winch_probe"):
            baseline_force_errors.append(float(abs(e.load[0]-expected_load[frame]).max()))
        for w in np.flatnonzero(alive):
            row=e.last_rows[w]
            rows[w].append(row)
            joint_speeds[w].append(float(np.mean(t.velocity[w]**2)))
            joint_acceleration[w].append(float(np.sqrt(np.mean(((t.velocity[w]-last_speed[w])*30.)**2))))
            if p.stage[w]==1:
                m=capture_measurement(row,p.parity[w],p.face[w],p.origin[w])
                diagnostics[w].append(dict(frame=t.frame,**m))
        last_speed=t.velocity.copy()
        p.step(t)
        newly_clamped=alive & (start_time<0) & (p.count==1)
        start_time[newly_clamped]=t.frame
        hold[alive]=np.maximum(hold[alive],p.hold[alive]*(p.stage[alive]==1))
        hold[alive & (p.count>=2)]=7
        streak=np.where(e.load[:,:6].max(1)<.004,streak+1,0)
        escaped |= alive & unsupported_escape(distance_from_hand(t),streak)
        alive &= p.valid & ~escaped & (p.count<3)
        if not alive.any(): break
    audits=[evaluate(trace,ctr[w]*1000,axis[w],e.substeps,requested_loops=1,initial_anatomy=geometry[w])
            for w,trace in enumerate(rows)]
    cases=[dict(profile=v.tolist(),world=w,offset_mm=offsets[w].tolist(),frames=len(rows[w]),joint_rms_velocity_rad_s=float(np.sqrt(np.mean(joint_speeds[w]))),
                initial_frame=int(start_time[w]),joint_rms_speed_by_frame_rad_s=np.sqrt(joint_speeds[w]).tolist(),
                joint_rms_acceleration_by_frame_rad_s2=joint_acceleration[w],
                reel_damping_s=None if damping is None else damping[w].tolist(),hold=int(hold[w]),quality=float(quality(diagnostics[w])),
                events=[(e['event'],e['frame']) for e in audits[w]['events']],failure=audits[w]['failure'],
                measurements=diagnostics[w]) for w,v in enumerate(profiles)]
    best=max(range(len(cases)),key=lambda w:capture_rank(cases[w]))
    measured=[tuple(col[best] for col in frame) for frame in t.all_frames[:len(rows[best])]]
    write_drive_rollout(args.output,t,best,measured,audits[best],rows[best])
    parent_error=None
    if parent_case:
        original={m['frame']:m for m in parent_case['measurements']}
        common=[m for m in diagnostics[0] if m['frame'] in original]
        parent_error=max((abs(m[k]-original[m['frame']][k]) for m in common for k in ('middle_N','ring_N','other_ring_N')),default=None)
    metadata=dict(comparison_profile=comparison,parent_contact_error_N=parent_error,backend=t.backend,kind=kind,model_sha256=hashlib.sha256(e.source.read_bytes()).hexdigest(),physics=e.physics_info,gravity_m_s2=e.gravity_m_s2,seed=args.seed,
                  source=str(args.reference.resolve()),tape_sha256=hashlib.sha256(tape.motor.tobytes()).hexdigest(),
                  baseline_max_contact_load_error_N=max(baseline_force_errors,default=None),
                  baseline_compared_frames=len(baseline_force_errors),
                  origin_mm=origin.tolist(),paired_check=str(args.paired_check) if args.paired_check else None,recorded_world=best,initial_offsets_mm=t.reset_offsets.tolist(),escaped=escaped.tolist(),
                  solver_resets_per_world=t.initialization_calls,max_applied_coin_force=e.coin_input_peak,max_direct_servo_force=e.servo_force_peak)
    write(args.output/'evaluation.json',dict(metadata,controller='native_receiver_timing'))
    write(args.output/'screen.json',dict(metadata,cases=cases,selected_profile=profiles[best].tolist()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',type=Path,default=RUNS/'two_beat_ppo_41967513/nominal_0002')
    ap.add_argument('--origin',type=Path,default=RUNS/'native_solver_training_70835126/wrist45_receiver')
    ap.add_argument('--output',type=Path,required=True)
    opt=ap.add_mutually_exclusive_group()
    opt.add_argument('--refine',type=Path)
    opt.add_argument('--paired-check',type=Path,help='Freeze the selected profile and pair with control on six fresh coin offsets')
    opt.add_argument('--pulse-screen',type=Path,help='Perturb one of six antagonist pairs around a measured receiving trajectory')
    opt.add_argument('--preload-screen',type=Path,help='Adjust both antagonist strokes together on each receiving digit')
    opt.add_argument('--wrist-balance-screen',type=Path,help='Test seated wrist balance during a real first flip at several observed disk angles')
    opt.add_argument('--length-screen',action='store_true',help='Compare position-dependent routed cable lengths and physical distal pretension')
    opt.add_argument('--pad-screen',action='store_true',help='Move proximal and distal points of both receiving fingers through their winches')
    opt.add_argument('--damping-screen',action='store_true',help='Compare finger/wrist substep reel braking before the Bowden force law')
    ap.add_argument('--gravity',type=float,default=.5)
    ap.add_argument('--seed',type=int,default=83427016)
    ap.add_argument('--frames',type=int,default=65)
    run(ap.parse_args())
