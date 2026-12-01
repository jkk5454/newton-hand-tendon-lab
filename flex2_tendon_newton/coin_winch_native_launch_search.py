"""Plan smooth winch motions around a real XPBD catch, then verify from the original pinch."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_audit import Samples
from coin_winch_matched_gpu import MatchedTask
from coin_winch_motion import write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_task import measurements


class Branch:
    """A control-boundary snapshot for open-loop planning on the same live rig."""

    def __init__(self, task):
        e = task.env
        if (e.backend != 'xpbd' or e.reel_damping or e.contact_yield or e.opening_impulse
                or not e.has_spool_ramp or task.frame != e.frame or e.audit.tick.numpy()[0] != 0):
            raise ValueError('Expected a completed frame on the ramped native XPBD winch rig')
        self.e = e
        self.frame = task.frame
        self.reset_number = task.initialization_calls
        self.previous = task.prev.copy()
        self.state, self.other = e.model.state(), e.model.state()
        self.state.assign(e.state)
        self.other.assign(e.other)
        arrays = [e.drive.strokes, e.drive.history, e.drive.tension, e.drive.passive, e.drive.moment,
                  e.previous_spool, e.applied_spool, e.ramp_duration, e.capacity_peak, e.overflow,
                  e.control.joint_f, e.audit.tick]
        self.arrays = [(a, wp.clone(a)) for a in arrays]
        self.coin_peak = e.coin_input_peak

    def restore(self, task):
        e = task.env
        if e is not self.e or task.initialization_calls != self.reset_number:
            raise ValueError('A branch is local to its original live episode')
        e.state.assign(self.state)
        e.other.assign(self.other)
        for dst, src in self.arrays:
            wp.copy(dst, src)
        e.frame = task.frame = self.frame
        e.coin_input_peak = self.coin_peak
        e.q = e.state.body_q.numpy().reshape(e.n, e.nb, 7)
        task.prev = self.previous.copy()
        task.refresh()
        # The first new step overwrites every frame measurement before planning reads it.


def load_rig(source, n, *, audit_class=Samples):
    report = json.loads((source/'evaluation.json').read_text())
    with np.load(source/'rollout.npz') as data:
        tape = data['motor_m'].copy()
        labels = data['cable_labels'].tolist()
    task = MatchedTask(source, n, backend='xpbd', substeps=256, xpbd_iterations=16,
                       xpbd_contact_weighting=True, vbd_convex_contacts=True, spool_ramp_substeps=256,
                       opening_spool_ramp_substeps=256, passive_hinge_scale=1., reflected_rotors=True,
                       rotor_drag=True, track_pivot_roll=True, audit_class=audit_class)
    task.env.set_gravity_m_s2(9.81)
    offset = np.array(report['offsets_mm'][report['recorded_world']])
    return task, tape, labels, offset


def reset(task, offset):
    task.reset(70835126, center_mm=np.tile(offset, (task.env.n, 1)))
    task.env.ramp_duration.fill_(task.env.substeps)


def observed(e):
    return dict(pose=e.q.copy(), velocity=e.state.body_qd.numpy(), joint=e.state.joint_q.numpy(),
                history=e.drive.history.numpy(), tension=e.drive.tension.numpy(), load=e.load.copy(),
                bits=e.bits.copy(), delta=e.dx.copy(), roll=e.audit.pivot_roll.numpy())


def same(actual, reference):
    return {k:float(np.max(np.abs(v.astype(float)-reference[k].astype(float)))) for k,v in actual.items()}


def identity(task, tape, offset):
    e = task.env
    reset(task, offset)
    def advance(i):
        task.step_spools(np.tile(tape[i], (e.n, 1)))
    for i in range(4):
        advance(i)
    initial_load = e.load[:,:2].copy()
    branch = Branch(task)
    references = []
    for i in (4, 5):
        advance(i)
        references.append(observed(e))
    task.step_spools(np.tile(-tape[5], (e.n, 1)))
    disturbed = float(np.max(abs(e.q-references[-1]['pose'])))
    start = perf_counter()
    branch.restore(task)
    restore_s = perf_counter()-start
    errors = []
    for i, ref in zip((4,5), references):
        advance(i)
        errors.append(same(observed(e), ref))
    result = dict(worlds=e.n, branch_frame=4, shared_finger_load_min_N=float(initial_load.min()),
                  restore_seconds=restore_s, intervening_pose_change=disturbed, max_errors=errors)
    result['exact'] = bool(initial_load.min() >= .012 and disturbed>0 and all(
        v==0 for row in errors for v in row.values()))
    return result


PARAMETERS = ('wrist1', 'wrist2', 'middle_roll', 'ring_roll', 'ring_sweep', 'middle_release',
              'little_reach', 'little_roll', 'onset_shift')
LIMITS = np.array([14., 13., 11., 11., 12., 10., 12., 10., 3.])

# Millimetres of stroke during launch and seating, timed from the accepted MF/RF catch.
POST_GRIP_AXES = ('WR1', 'WR2', 'RF4', 'RF3', 'RF2', 'MF4', 'MF3', 'LF4', 'LF3', 'LF2')
POST_GRIP_LIMITS = np.array([11., 11., 12., 12., 9., 8., 8., 10., 10., 9.])


def post_grip_command(frame, tape, genes, channels, max_travel, catch, axes=POST_GRIP_AXES):
    base = np.broadcast_to(tape[min(frame, len(tape))-1], (len(genes), 38)).copy()
    def blend(elapsed, duration):
        u = np.clip(elapsed/duration, 0., 1.)
        return u*u*(3.-2.*u)
    age = frame-catch
    launch, receive = blend(age, 5.), blend(age-4, 6.)
    first, second = np.split(genes, 2, axis=1)
    displacement = .001*((1.-receive)*launch*first+receive*second)
    flex = [channels[k] for k in axes]
    base[:,flex] += displacement
    base[:,np.asarray(flex)+1] -= displacement
    return np.clip(base, -max_travel, max_travel)


def receiving_profiles(task):
    """Seed a receiver lift and an ulnar donor sweep using the live wrist-frame Jacobians."""
    from coin_winch_receipt_transport import ReceiptTransport
    route=ReceiptTransport(task,np.arange(6))
    # Transverse coordinates are ulnar and dorsal. The free disk starts above and
    # indexward of LF. RF should carry it laterally while LF lifts underneath.
    target_mm=np.array([[0.,0.],[10.,2.],[-9.,7.]])
    raw=np.arctanh(target_mm.reshape(1,6)/12.)
    corrections=1000.*route.correction(np.array([0]),raw)[0]
    pulse=np.zeros((2,len(POST_GRIP_AXES)))
    pulse[:,2:4]=corrections[1]
    pulse[:,7:9]=corrections[2]
    receiver=pulse.copy()
    receiver[:,:7]=0.
    return np.asarray([receiver.ravel(),pulse.ravel(),(2.*pulse).ravel()])


def metacarpal_profiles(axes,angle_change_deg,radii_mm,donor):
    """Matched differential strokes with and without the LF5 contribution."""
    angle=np.deg2rad(angle_change_deg)
    # Two distal joints share the LF2/LF1 tendon. Both excursions consume cable.
    use=[axes.index(j) for j in ('LF5','LF4','LF3','LF2')]
    pulse=np.zeros((2,len(axes)))
    pulse[:,use]=radii_mm*np.array([angle[0],angle[1],angle[2],angle[3]+angle[4]])
    locked=pulse.copy()
    locked[:,use[0]]=0.
    coordinated=2.5*pulse
    coordinated[:,2:7]+=donor.reshape(2,len(POST_GRIP_AXES))[:,2:7]
    return np.asarray([q.ravel() for q in (locked,pulse,2.5*pulse,coordinated)])


def command_at(frame, tape, genes, channels, max_travel, little_chain=False):
    base = np.tile(tape[min(frame, len(tape))-1], (len(genes),1)).astype(float)
    def ramp(start, duration):
        x = np.clip((frame-start-genes[:,-1])/duration, 0., 1.)
        return x*x*(3.-2.*x)
    prepare, launch = ramp(32., 6.), ramp(37., 5.)
    for j, joint in enumerate(('WR1','WR2','MF3','RF3','RF4','MF4','LF4','LF3')):
        env = launch if j in (4,5) else prepare
        if j==2:
            env = prepare*(1.-launch)
        if little_chain and j==6:
            env = ramp(35., 5.)
        ch = channels[joint]
        delta = .001*genes[:,j]*env
        base[:,ch] += delta
        base[:,ch+1] -= delta
    if little_chain:
        for j, joint in ((8,'LF5'),(9,'LF2')):
            ch = channels[joint]
            delta = .001*genes[:,j]*ramp(31.,6.)
            base[:,ch] += delta
            base[:,ch+1] -= delta
    return np.clip(base, -max_travel, max_travel).astype(np.float32)


def describe(rows, audit, roll, initial_axis, *, start_after=None):
    accepted = audit['events']
    metrics = dict(events=len(accepted), failure=audit['failure'], second_streak=audit['longest_qualified_outward_streak'][1],
                   receiver_loaded_frames=0, shared_rf_lf_substeps=0, opposed_mN=0.,
                   supported_turn_deg=0., supported_travel_mm=0.,
                   concurrent_progress=0., dorsal_travel_mm=0., support_substeps=0, released_opposed_substeps=0)
    if len(accepted)<2:
        return metrics
    catch = max(accepted[1]['frame'],start_after or 0)
    y = rows[catch-1]['center_palm_mm'][1]
    start_gap = rows[catch-1].get('little_gap_mm') if start_after is not None else None
    if start_gap is not None:
        metrics.update(launch_gap_mm=start_gap, nearest_supported_gap_mm=None, supported_receiving_progress=0.)
    turn, travel = 0., 0.
    previous_depth = rows[catch-1]['loop_measurement']['palmar_depth_mm']
    endpoint = audit['failure']['frame']-1 if audit['failure'] else len(rows)
    if len(accepted)>2 and accepted[2]['event']=='out_RF_LF':
        endpoint=min(endpoint,accepted[2]['frame'])
    for idx in range(catch,endpoint):
        row = rows[idx]
        m = row['loop_measurement']
        depth = m['palmar_depth_mm']
        if max(previous_depth,depth)<=0.:
            load = np.asarray(m['loaded_bits'])
            touch = np.asarray(m['contact_bits'])
            support = ((load & 4)!=0) & ((touch & 2)==0)
            turn += np.degrees(roll[idx][support].sum())
            travel -= np.asarray(m['indexward_step_delta_mm'])[support].sum()
            metrics['receiver_loaded_frames'] += int(row['loads'][3]>=.012)
            metrics['shared_rf_lf_substeps'] += int(np.count_nonzero((load & 12)==12))
            metrics['support_substeps'] += int(support.sum())
            metrics['supported_turn_deg'] = max(metrics['supported_turn_deg'],float(turn))
            metrics['supported_travel_mm'] = max(metrics['supported_travel_mm'],float(travel))
            metrics['concurrent_progress'] = max(metrics['concurrent_progress'],float(min(turn/50.,travel/8.)))
            if start_gap is not None and 8*support.sum()>=len(support):
                gap = row['little_gap_mm']
                nearest = metrics['nearest_supported_gap_mm']
                metrics['nearest_supported_gap_mm'] = gap if nearest is None else min(nearest,gap)
                # Count approach while RF supports the turn and MF has released.
                # Use progress attained by this frame at the measured LF collision hull.
                approach = (start_gap-gap)/max(start_gap,1.)
                metrics['supported_receiving_progress'] = max(metrics['supported_receiving_progress'],
                                                              float(min(turn/50.,travel/8.,approach)))
            parity = -1 if initial_axis[1]>=0 else 1
            if 'released_opposed_face_counts' in m:
                metrics['released_opposed_substeps'] += int(m['released_opposed_face_counts'][1][int(parity==-1)])
            pos, neg = row['positive_N'],row['negative_N']
            opposed = min(pos[2],neg[3]) if parity==-1 else min(neg[2],pos[3])
            metrics['opposed_mN'] = max(metrics['opposed_mN'],float(opposed)*1000.)
            metrics['dorsal_travel_mm'] = max(metrics['dorsal_travel_mm'],float(y-row['center_palm_mm'][1]))
        previous_depth = depth
    return metrics


def rank(m):
    return (m['events'],m['second_streak'],m['shared_rf_lf_substeps'],m['opposed_mN'],m['receiver_loaded_frames'],
            m['concurrent_progress'],m['supported_travel_mm'],m['supported_turn_deg'],m['dorsal_travel_mm'])


def post_grip_rank(metric):
    physical = (metric['events'], metric['second_streak'], metric['released_opposed_substeps'],
                metric['shared_rf_lf_substeps'])
    motion = (metric['concurrent_progress'], metric['supported_travel_mm'], metric['supported_turn_deg'])
    if 'launch_gap_mm' not in metric:
        return (*physical, *motion)
    gap = metric['nearest_supported_gap_mm']
    # When the signed turn is near zero, a real RF-supported approach can still
    # give the next generation a receiving posture. Unloaded fly-bys get no gap.
    return (*physical, metric['receiver_loaded_frames'], metric['supported_receiving_progress'],
            gap is not None, -gap if gap is not None else 0., *motion)


def receiver_elites(generations, parameters, fork, gap, limits, count):
    candidates = []
    for generation in generations:
        strokes = np.asarray(generation['genes'], float)
        metrics = generation['stats']
        if (generation['parameter_order'] != list(parameters) or generation['branch_frame'] != fork
                or generation['neutral_source_pose_max_error'] >= 1.e-6
                or strokes.shape != (len(metrics), len(parameters)) or not np.isfinite(strokes).all()
                or np.any(abs(strokes)>limits+1.e-6)
                or not all(abs(m['launch_gap_mm']-gap)<=.025 for m in metrics)):
            raise ValueError('Warm candidates must share the verified launch pose, stroke limits and parameter order')
        for w, (stroke, metric) in enumerate(zip(strokes, metrics, strict=True)):
            observed = (metric['nearest_supported_gap_mm'] is not None or metric['receiver_loaded_frames']>0
                        or metric['shared_rf_lf_substeps']>0)
            if np.any(stroke) and observed:
                candidates.append((post_grip_rank(metric), generation['generation'], w, stroke))
    selected = []
    for _, generation, world, stroke in sorted(candidates, key=lambda candidate:candidate[0], reverse=True):
        if any(np.array_equal(stroke, item[2]) for item in selected):
            continue
        selected.append((generation, world, stroke))
        if len(selected)==count:
            break
    if not selected:
        raise ValueError('No non-neutral stroke has a measured receiving contact or a supported gap')
    return selected


def search(task, tape, labels, offset, dest, generations, exact, little_chain, *, catch=None, reference_poses=None,
           launch_frame=None, workspace=None, warm_generations=None):
    import copy
    e = task.env
    n, fork = e.n, 30 if catch is None else (launch_frame or catch)
    if n<4 or generations<1:
        raise ValueError('Use at least four candidates and one generation')
    rng = np.random.default_rng(8151462)
    channels = {name.split('_')[0]:i for i,name in enumerate(labels) if name.endswith('_flex')}
    axes = POST_GRIP_AXES if workspace is None else (*POST_GRIP_AXES,'LF5')
    if catch is not None:
        e.audit.track_opposed_faces = True
    gap_sensor = None
    if launch_frame is not None:
        from coin_winch_gap_sensor import DorsalGapSensor
        gap_sensor = DorsalGapSensor(e.model,n,digits=('LF',))
    def record_gap():
        if gap_sensor is not None and task.frame>=fork:
            gaps = gap_sensor.readings(e.state.body_q,e.state.body_qd)[:,0,0]*1000.
            for row,gap in zip(e.last_rows,gaps,strict=True):
                row['little_gap_mm'] = float(gap)
    def command(frame, genes):
        if catch is not None:
            return post_grip_command(frame, tape, genes, channels, e.drive.params.max_travel, fork,axes)
        return command_at(frame,tape,genes,channels,e.drive.params.max_travel,little_chain)
    def prefix():
        reset(task,offset)
        prog = Progress(task)
        center,axis = measurements(e)
        initial = [anatomy(q,task.ids) for q in e.q]
        rows = [[] for _ in range(n)]
        rolls = []
        poses = []
        for i in range(fork):
            task.step_spools(np.tile(tape[i],(n,1)))
            record_gap()
            prog.step(task)
            for w,row in enumerate(e.last_rows):
                rows[w].append(row)
            rolls.append(e.audit.pivot_roll.numpy().T)
            poses.append(e.q.copy())
        if catch is not None and not np.all(prog.valid & (prog.count==2) & (prog.last==catch)):
            raise RuntimeError('Every post-grip candidate must reach the measured first catch from reset')
        if launch_frame is not None:
            error=np.max(np.abs(np.stack(poses)-reference_poses[:fork,None]))
            duty=np.mean((e.bits[:,0,:,0]&4)!=0,axis=1)
            if error>=1.e-6 or np.any(duty<.125):
                raise RuntimeError('A delayed launch must reproduce all original poses and its measured ring support')
        return prog,center,axis,initial,rows,rolls,poses
    started = perf_counter()
    base = prefix()
    if workspace is not None and not np.allclose([row['little_gap_mm'] for row in e.last_rows],
                                                workspace['measured_gap_mm'],rtol=0.,atol=.025):
        raise ValueError('Measured starting LF gap differs from the geometry used for the proposed strokes')
    branch = Branch(task) if exact else None
    prefix_s = perf_counter()-started
    params, limits = PARAMETERS, LIMITS
    if little_chain:
        params = (*PARAMETERS[:-1],'little_metacarpal','little_distal',PARAMETERS[-1])
        limits = np.r_[LIMITS[:-1],16.,24.,LIMITS[-1]]
    if catch is not None:
        params = tuple(f'{phase}_{name}' for phase in ('launch','receive') for name in axes)
        bounds=POST_GRIP_LIMITS if workspace is None else np.r_[POST_GRIP_LIMITS,[12.]]
        if workspace is not None:bounds[axes.index('LF2')]=18.
        limits = np.tile(bounds,2)
    means = np.zeros(len(limits))
    if little_chain:
        # The static 81-posture sweep measured the largest approach with increased LF4,
        # reduced LF3, and a more extended distal pair. Servo gains stay zero.
        means[6:10] = [6.,-3.,-4.,-12.]
    spread = .65*limits
    elite = means.copy()
    seeds = []
    if warm_generations:
        seeds = receiver_elites(warm_generations,params,fork,workspace['measured_gap_mm'],limits,max(2,n//4))
        retained = np.stack([stroke for _,_,stroke in seeds])
        means = retained.mean(axis=0)
        spread = np.clip(retained.std(axis=0)+.22*limits,.3*limits,.65*limits)
        elite = retained[0].copy()
    overall = None
    for g in range(generations):
        if g:
            if branch:
                branch.restore(task)
            else:
                base = prefix()
        pg,center,axis,initial,history,rot,poses = base
        prog = copy.deepcopy(pg)
        rows,rolls = [list(row) for row in history],list(rot)
        genes = np.clip(rng.normal(means,spread,(n,len(means))),-limits,limits)
        genes[0],genes[1] = 0.,elite
        if seeds and g==0:
            genes[1:1+len(seeds)] = retained
        elif catch is not None and g==0:
            # Compare receiver alone with the same receiver plus donor, wrist, or both.
            # The second quartet has an independently drawn stroke profile.
            quartet_end=n-(4 if workspace is not None else 3) if n>=16 else n
            for start in range(1,quartet_end-3,4):
                candidate=genes[start+3].reshape(2,-1).copy()
                for j in range(4):
                    profile=candidate.copy()
                    if j not in (2,3):profile[:,:2]=0.
                    if j not in (1,3):profile[:,2:7]=0.
                    genes[start+j]=profile.ravel()
            if n>=16:
                profiles=receiving_profiles(task)
                if workspace is None:
                    genes[-3:]=profiles
                else:
                    radii=1000.*e.drive.radii[[channels[j]//2 for j in ('LF5','LF4','LF3','LF2')]]
                    seeds=metacarpal_profiles(axes,workspace['free_metacarpal']['angle_change_deg'],radii,profiles[1])
                    genes[-4:]=np.clip(seeds,-limits,limits)
        if little_chain and g==0:
            # Matched controls isolate distal extension with and without metacarpal preparation.
            for w in range(2,min(8,n)):
                genes[w] = means
                genes[w,8] = -5. if w%2 else 0.
                genes[w,9] = (-6.,-12.,-20.)[(w-2)//2]
        paths = list(poses)
        for frame in range(fork+1,max(71,fork+40)):
            commands = command(frame,genes)
            task.step_spools(commands)
            record_gap()
            prog.step(task)
            for w,row in enumerate(e.last_rows):
                rows[w].append(row)
            rolls.append(e.audit.pivot_roll.numpy().T)
            paths.append(e.q.copy())
            if not prog.valid.any() or (catch is not None and not np.any(prog.valid & (prog.count<3))):
                break
        audits = [evaluate(rr,c*1000,a,e.substeps,requested_loops=1,initial_anatomy=init)
                  for rr,c,a,init in zip(rows,center,axis,initial)]
        turns = np.stack(rolls)
        stats = [describe(rr,a,turns[:,w],axis[w],start_after=launch_frame) for w,(rr,a) in enumerate(zip(rows,audits))]
        baseline_error=None
        if reference_poses is not None:
            checked=min(len(reference_poses),len(paths))
            baseline_error=float(np.abs(np.asarray(paths[:checked])[:,0]-reference_poses[:checked]).max())
            if checked!=len(reference_poses) or baseline_error>=1.e-6:
                raise RuntimeError(f'Neutral candidate failed to reproduce the complete source: {checked} frames, {baseline_error=}')
        priority = rank if catch is None else post_grip_rank
        order = sorted(range(n),key=lambda w:priority(stats[w]),reverse=True)
        w = order[0]
        top = genes[order[:max(2,n//4)]]
        elite = genes[w].copy()
        means = .25*means+.75*top.mean(0)
        spread = np.maximum(.16*limits,.35*spread+.65*top.std(0))
        if overall is None or priority(stats[w])>priority(overall['metrics']):
            end = stats[w]['failure']['frame'] if stats[w]['failure'] else len(rows[w])
            overall = dict(metrics=stats[w],genes=elite.copy(),world=w,poses=np.array(paths[:end])[:,w].copy(),
                           generation=g+1,events=audits[w]['events'])
        trial = dict(generation=g+1,worlds=n,branch_frame=fork,exact_checkpoint=exact,prefix_seconds=prefix_s,
                     parameter_order=params,genes=genes.tolist(),stats=stats,winner=w,
                     initial=sum(s['events']>=1 for s in stats),first=sum(s['events']>=2 for s in stats),
                     second=sum(s['events']>=3 for s in stats))
        if baseline_error is not None:trial['neutral_source_pose_max_error']=baseline_error
        if seeds and g==0:
            source_metrics = {v['generation']:v['stats'] for v in warm_generations}
            for i,(gen,slot,_) in enumerate(seeds,1):
                old=source_metrics[gen][slot]
                new=stats[i]
                fields=('events','failure','second_streak','released_opposed_substeps','shared_rf_lf_substeps','receiver_loaded_frames')
                if any(new[k]!=old[k] for k in fields):
                    raise RuntimeError('A retained receiving stroke did not reproduce its original contacts')
                a,b=old['nearest_supported_gap_mm'],new['nearest_supported_gap_mm']
                if (a is None)!=(b is None) or (a is not None and abs(a-b)>.025):
                    raise RuntimeError('The supported clearance of a retained receiving stroke changed')
            trial['reintegrated_strokes']=[dict(candidate=i,source_generation=gen,source_world=slot)
                                           for i,(gen,slot,_) in enumerate(seeds,1)]
        (dest/f'generation_{g+1:03}.json').write_text(json.dumps(trial,indent=2)+'\n')
        print('Generation',g+1,'first',trial['first'],'second',trial['second'],'best',stats[w],flush=True)
    # Independent forward integration, including every original contact before the launch.
    reset(task,offset)
    task.record_all_worlds()
    center,axis = measurements(e)
    w = overall['world']
    initial = anatomy(e.q[w],task.ids)
    rows, errors, roll = [],[],[]
    replay_genes = np.tile(overall['genes'],(n,1))
    for i,expected in enumerate(overall['poses']):
        u = (np.tile(tape[i],(n,1)) if i<fork else
             command(i+1,replay_genes))
        task.step_spools(u)
        record_gap()
        task.record_actions(np.empty((n,0)),np.full(n,-1))
        rows.append(e.last_rows[w])
        roll.append(e.audit.pivot_roll.numpy()[:,w])
        errors.append(float(np.abs(e.q[w]-expected).max()))
    verified = evaluate(rows,center[w]*1000,axis[w],e.substeps,requested_loops=1,initial_anatomy=initial)
    new_metrics = describe(rows,verified,roll,axis[w],start_after=launch_frame)
    passed = max(errors)<1.e-6 and verified['events']==overall['events'] and e.coin_input_peak==e.servo_force_peak==0.
    if catch is not None:
        passed = passed and new_metrics==overall['metrics']
    result = dict(backend='xpbd',controller='planning_candidate_full_forward_verification',physics=e.physics_info,
                  initializations_per_verification_trial=1,initializations_per_trial=1,gravity_m_s2=9.81,
                  recorded_world=w,offsets_mm=[offset.tolist()]*n,
                  max_pose_replay_error=max(errors),verified=bool(passed),selected_generation=overall['generation'],
                  metrics=new_metrics,max_applied_coin_force=e.coin_input_peak,max_direct_servo_force=e.servo_force_peak)
    if catch is not None:
        result.update(search_start='after_verified_MF_RF',first_catch_frame=catch,
                      original_starts=1,independent_validation=False,parameter_order=params,
                      selected_strokes_mm=overall['genes'].tolist())
        if launch_frame is not None:result.update(launch_frame=launch_frame,post_launch_metrics=True)
        if workspace is not None:result['receiver_workspace_seed']=workspace
    (dest/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not passed:
        raise RuntimeError('Fresh integrated trajectory diverged from selected candidate; do not use for learning')
    write_drive_rollout(dest,task,w,[tuple(v[w] for v in f) for f in task.all_frames],verified,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--worlds', type=int, default=16)
    parser.add_argument('--identity-only', action='store_true')
    parser.add_argument('--little-chain', action='store_true', help='Also explore little metacarpal and distal winches')
    parser.add_argument('--after-first-catch',action='store_true',help='Search coordinated donor, receiver and wrist strokes after the recorded MF/RF catch')
    parser.add_argument('--launch-frame',type=int,help='Preserve a measured post-catch dorsal approach through this RF-loaded frame')
    parser.add_argument('--receiver-workspace',type=Path,help='Use measured LF geometry at launch to seed metacarpal and distal tendon strokes')
    parser.add_argument('--warm-receiver-search',type=Path,help='Reintegrate RF-supported receiving strokes from earlier generations at this same launch')
    parser.add_argument('--generations', type=int, default=3)
    args = parser.parse_args()
    if args.after_first_catch and args.little_chain:
        parser.error('Select one stroke parameterization')
    if args.launch_frame is not None and not args.after_first_catch:
        parser.error('A later launch requires an audited first catch')
    workspace=None
    if args.receiver_workspace is not None:
        if args.launch_frame is None or args.worlds<16:
            parser.error('Matched LF5 profiles require a delayed launch with at least 16 worlds')
        report=json.loads(args.receiver_workspace.read_bytes())
        if Path(report['source']).resolve()!=args.source.resolve() or report['joint_names']!=['LF5','LF4','LF3','LF2','LF1']:
            parser.error('Static LF5 geometry must belong to this source and joint order')
        candidates=[row for row in report['results'] if row['frame']==args.launch_frame and row['free_metacarpal']]
        if not candidates:parser.error('The workspace has no screened posture at the launch frame')
        workspace=min(candidates,key=lambda row:row['free_metacarpal']['best_gap_mm'])
    warm=None
    if args.warm_receiver_search:
        if workspace is None:
            parser.error('Warm receiver strokes require an observed receiver workspace')
        prior=json.loads((args.warm_receiver_search/'protocol.json').read_bytes())
        if (Path(prior['source']).resolve()!=args.source.resolve()
                or prior['free_tendon_control_begins']!=args.launch_frame+1
                or args.output.resolve()==args.warm_receiver_search.resolve()):
            parser.error('Use a separate output and the same measured source and launch boundary')
        warm=[json.loads(f.read_bytes()) for f in sorted(args.warm_receiver_search.glob('generation_*.json'))]
        if not warm:
            parser.error('The earlier search has no measured generations')
    catch,reference_poses=None,None
    if args.after_first_catch:
        events=json.loads((args.source/'audit.json').read_bytes())['events']
        if len(events)<2 or events[1]['event']!='out_MF_RF':
            parser.error('A verified first catch is required for post-grip exploration')
        catch=events[1]['frame']
        if args.launch_frame is not None:
            rows=json.loads((args.source/'frames.json').read_bytes())
            audit=json.loads((args.source/'audit.json').read_bytes())
            k=args.launch_frame
            if (not catch<k<=len(rows) or (audit['failure'] and audit['failure']['frame']<=k)
                    or (len(events)>2 and events[2]['frame']<=k)
                    or any(r['loop_measurement']['palmar_depth_mm']>0. for r in rows[catch-1:k])
                    or np.mean((np.asarray(rows[k-1]['loop_measurement']['loaded_bits'])&4)!=0)<.125):
                parser.error('Choose a continuously dorsal interval ending with RF loaded for at least 1/8 frame')
        with np.load(args.source/'rollout.npz') as data:
            reference_poses=data['body_q'].copy()
    args.output.mkdir(exist_ok=True, parents=True)
    task,tape,labels,offset = load_rig(args.source, args.worlds)
    check = identity(task, tape, offset)
    (args.output/'branch_identity.json').write_text(json.dumps(check,indent=2)+'\n')
    print('Loaded-pinch replay',check,flush=True)
    if not args.identity_only:
        search(task,tape,labels,offset,args.output,args.generations,check['exact'],args.little_chain,
               catch=catch,reference_poses=reference_poses,launch_frame=args.launch_frame,workspace=workspace,
               warm_generations=warm)


if __name__ == '__main__':
    main()
