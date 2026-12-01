"""Train return actions after XPBD re-establishes a measured grip or thumb pickup."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_roll_loop_verify import continuous_solver_sample


def ring_little_grip(row, parity):
    left, right = ((row['negative_N'], row['positive_N']) if parity == 1
                   else (row['positive_N'], row['negative_N']))
    return (min(left[2], right[3]) >= .012 and
            max(row['peak_window_N'][i] for i in (0, 1, 4, 5, 6)) < .004 and
            row['max_overlap_mm'] < .25)


def thumb_release_fraction(loaded, touching):
    """Fraction of a frame supported by the thumb with the little finger clear at the same instant."""
    return (((loaded & 16) != 0) & ((touching & 8) == 0)).mean(axis=1)


class IndexApproach:
    """Observe all three receiving phalanges and credit new clearance closed under thumb load."""

    def __init__(self, worlds):
        self.best = np.full(worlds, np.inf)
        self.credited_mm = np.zeros(worlds)

    def step(self, stages, valid, thumb_load_bits, before_mm, after_mm, substep_gaps_mm=None):
        active = valid & np.isin(stages, (4, 5, 6))
        self.best[~active] = np.inf
        self.credited_mm[~active] = 0.
        best_before = np.minimum(self.best, before_mm)
        improvement = np.maximum(best_before - after_mm, 0.)
        loaded = (thumb_load_bits & 16) != 0
        if substep_gaps_mm is None:
            gain = np.where(active & loaded.all(axis=1), improvement, 0.)
        else:
            # Positive and negative increments cancel on supported ticks. Airborne
            # approach, oscillation, and previously visited clearances earn no new credit.
            closing = substep_gaps_mm[:,:-1] - substep_gaps_mm[:,1:]
            net_supported = np.sum(np.where(loaded,closing,0.),axis=1)
            gain = np.where(active,np.minimum(improvement,np.maximum(net_supported,0.)),0.)
        gain = np.minimum(gain, np.maximum(40. - self.credited_mm, 0.))
        self.best[active] = np.minimum(best_before, after_mm)[active]
        self.credited_mm += gain
        return gain * .15


def index_geometry(task):
    state = task.env.state
    return task.index_probe.links(state.body_q, state.body_qd)[:, 0]


class RegraspProgress:
    """Credit middle-finger approach while held and dorsal travel under opposing finger loads."""
    def __init__(self, worlds):
        self.active=np.zeros(worlds,bool)
        self.best_gap=np.full(worlds,np.inf)
        self.entry_depth=np.zeros(worlds)
        self.entry_z=np.zeros(worlds)
        self.best_lift=np.zeros(worlds)
        self.earned=np.zeros((worlds,2))

    def step(self,active,valid,bits,opposed,before,after):
        # Columns are middle clearance, anatomical palmar depth and palm-frame coin Z, all in mm.
        entering=active & ~self.active
        self.entry_depth[entering]=before[entering,1]
        self.entry_z[entering]=before[entering,2]
        self.best_lift[entering]=0.
        self.best_gap[entering]=before[entering,0]
        self.earned[entering]=0.
        self.active=active.copy()
        continuous=np.all((bits&17)!=0,axis=1)
        threshold=(bits.shape[1]+7)//8
        thumb_index=np.sum((bits&17)==17,axis=1)>=threshold
        index_middle=np.sum((bits&3)==3,axis=1)>=threshold
        held=active & valid & continuous & thumb_index
        gap_gain=np.maximum(np.minimum(self.best_gap,before[:,0])-after[:,0],0.)
        gap_gain=np.where(held,np.minimum(gap_gain,40.-self.earned[:,0]),0.)
        self.best_gap[active]=np.minimum(self.best_gap[active],after[active,0])
        lift=np.clip(np.minimum(self.entry_depth-after[:,1],after[:,2]-self.entry_z),0.,50.)
        supported=active & valid & index_middle & (opposed>=.012) & np.all((bits&19)!=0,axis=1)
        # Also bound the gain by this interval's displacement; preceding free flight earns no lift.
        advance=np.maximum(np.minimum(before[:,1]-after[:,1],after[:,2]-before[:,2]),0.)
        lift_gain=np.where(supported,np.minimum(np.maximum(lift-self.best_lift,0.),advance),0.)
        self.best_lift[active]=np.maximum(self.best_lift[active],lift[active])
        self.earned+=np.column_stack((gap_gain,lift_gain))
        return .15*gap_gain+.20*lift_gain


class PalmarReelIncrements:
    """Fine incremental winch control around the actual position at thumb pickup."""

    rates_mm = {4: .25, 5: .60, 6: 1.5}

    def __init__(self, worlds, labels, response=.4, index_range_mm=0., continuous_regrasp=False, *, index_actions=None):
        if not 0.<response<=1.:
            raise ValueError('Use a finite command filter response in (0, 1]')
        self.response=float(response)
        if continuous_regrasp:
            self.rates_mm={**self.rates_mm,7:self.rates_mm[6]}
        self.motion = np.zeros((worlds,38))
        self.thumb = np.array([s.startswith(('TH1_', 'TH2_')) for s in labels])
        self.little = np.array([s.startswith(('LF3_', 'LF4_')) for s in labels])
        self.index = np.array([s.startswith('FF') for s in labels])
        self.index_actions = tuple(range(23,29)) if index_actions is None else tuple(index_actions)
        if len(self.index_actions)!=6 or len(set(self.index_actions))!=6 or min(self.index_actions)<23:
            raise ValueError('Expected six distinct independent index action channels above the shared controls')
        self.index_range_mm = float(index_range_mm)
        if self.index_range_mm and (self.index.sum()!=6 or not np.isfinite(self.index_range_mm)
                                    or self.index_range_mm<max(self.rates_mm.values())):
            raise ValueError('Independent index control requires six cables and sufficient stroke range')
        if len(labels)!=38 or self.thumb.sum()!=4 or self.little.sum()!=4:
            raise ValueError('Expected 38 paired Flex2 winches, including thumb and little antagonists')

    def command(self, stages, live, action, previous, target, residual, max_travel):
        active = live & np.isin(stages, list(self.rates_mm))
        self.motion[~active] = 0.
        if not active.any():
            return
        a = action[active]
        demand = np.stack((a[:,:19], -a[:,:19]), axis=2).reshape(-1,38)
        demand[:,self.thumb] += .5*a[:,21,None]
        demand[:,self.little] += .5*a[:,22,None]
        rate = np.array([self.rates_mm[int(s)] for s in stages[active]])
        # Speed and stroke authority remain policy actions. The physical rate cap is absolute.
        scale = rate*.001*np.exp(.7*a[:,19])*(1.+.45*a[:,20])
        velocity = np.clip(demand*scale[:,None], -rate[:,None]*.001, rate[:,None]*.001)
        self.motion[active] += self.response*(velocity-self.motion[active])
        bounded = np.clip(self.motion[active], -rate[:,None]*.001, rate[:,None]*.001)
        if self.index_range_mm:
            if a.shape[1]<=max(self.index_actions):
                raise ValueError('Missing policy action for an independent index cable')
            extra = a[:,self.index_actions]
            current=bounded[:,self.index]
            # Each motor can wind or unwind on its own. Zero preserves the parent's increment.
            headroom=self.index_range_mm*.001-np.sign(extra)*current
            bounded[:,self.index]=current+extra*headroom
        target[active] = np.clip(previous[active]+bounded, -max_travel, max_travel)
        actual = target[active]-previous[active]
        self.motion[active] = actual
        residual[active] = .5*(actual[:,::2]-actual[:,1::2])


class ThumbSupport:
    """World-vertical support and opposed-face loads in the preceding native physics interval."""
    width=8

    def __init__(self,worlds,coin_mass):
        self.mass=float(coin_mass)
        self.features=np.zeros((worlds,self.width))
        self.lift=None

    def record(self,signal,gravity):
        # The force components have already been oriented onto the disk by sample_contacts.
        # A fixed 12 mN floor retains the same load criterion used by the contact verifier.
        weight=max(.012,self.mass*gravity)
        th,rf,lf=(signal[:,:,i] for i in (4,2,3))
        lifted=(th[:,:,0]>=.012) & (th[:,:,3]>=max(.012,.25*weight))
        opposed=(np.minimum(th[:,:,1],rf[:,:,2])>=.012)|(np.minimum(th[:,:,2],rf[:,:,1])>=.012)
        same=(np.minimum(th[:,:,1],rf[:,:,1])>=.012)|(np.minimum(th[:,:,2],rf[:,:,2])>=.012)
        self.lift=lifted.T
        self.features=np.column_stack((th[:,:,3].mean(0)/weight,rf[:,:,3].mean(0)/weight,lf[:,:,3].mean(0)/weight,
            lifted.mean(0),(lifted & (lf[:,:,0]<.004)).mean(0),opposed.mean(0),same.mean(0),
            (th[:,:,0]>=.012).mean(0))).clip(-6.,6.)

    def observation(self,stage,frame):
        return self.features*np.isin(stage,[3,4,5])[:,None] if frame else np.zeros_like(self.features)


class RelativeThumbRelease:
    """Transfer the reference spool increments from the grip that actually received the coin."""

    def __init__(self,worlds,labels,reference):
        self.reference=np.array(reference,dtype=float)
        self.thumb=np.array([label.startswith(('TH1_','TH2_')) for label in labels])
        self.little=np.array([label.startswith(('LF3_','LF4_')) for label in labels])
        if self.reference.shape!=(38,) or self.thumb.sum()!=4 or self.little.sum()!=4:
            raise ValueError('Expected distal thumb and MCP little-finger antagonist channels')
        self.worlds=worlds
        self.reset()

    def reset(self):
        self.count=np.full(self.worlds,-1)
        self.offset=np.zeros((self.worlds,38))
        self.entry_load=np.zeros(self.worlds)
        self.lost_steps=np.zeros(self.worlds,int)
        self.connected=np.zeros(self.worlds,bool)
        self.best=np.zeros((self.worlds,2))
        self.lift_best=np.zeros((self.worlds,2))

    def command(self,progress,live,previous,target,action,age,load):
        active=live & (progress.stage==4)
        enter=active & (progress.count!=self.count)
        self.offset[enter]=previous[enter]-self.reference
        self.entry_load[enter]=load[enter,3]
        self.connected[enter]=True
        self.lost_steps[enter]=0
        self.best[enter]=0.
        self.lift_best[enter]=0.
        self.count[enter]=progress.count[enter]
        # The caller adds its smoothed differential PPO actions and applies travel/slew limits.
        # Reuse the two aperture actions for phase-specific antagonist co-contraction.
        if active.any():
            # Reference phases include other opening controls. Apply their original increment.
            target[active]+=self.offset[active]
            ramp=np.minimum((age[active]+1.)/4.,1.)
            for j,mask in enumerate((self.thumb,self.little)):
                target[np.ix_(active,mask)]+=(.004*ramp*action[active,21+j])[:,None]

    def credit(self,count,stage,valid,bits,touch,load,lift=None):
        """Reward unloading with thumb support until a full control interval loses the thumb."""
        active=valid & (stage==4) & (self.count==count) & self.connected
        reward=np.zeros(self.worlds)
        if not active.any():
            return reward
        ids=np.flatnonzero(active)
        thumb=(bits[ids]&16)!=0
        width=thumb.shape[1]
        tick=np.arange(1,width+1)
        last=np.maximum.accumulate(np.where(thumb,tick,-self.lost_steps[ids,None]),axis=1)
        gaps=tick-last
        continuous=np.maximum.accumulate(gaps,axis=1)<width
        self.lost_steps[ids]=gaps[:,-1]
        self.connected[ids]=continuous[:,-1]
        supported=thumb & continuous
        duty=supported.mean(axis=1)
        reduce=np.clip(1.-load[ids,3]/np.maximum(self.entry_load[ids],.012),0.,1.)
        free=(supported & ((touch[ids]&8)==0)).mean(axis=1)
        next_best=np.maximum(self.best[ids],np.column_stack((duty*reduce,free)))
        reward[ids]=(next_best-self.best[ids]) @ np.array([1.,2.])
        self.best[ids]=next_best
        if lift is not None:
            carried=supported & lift[ids]
            clear=carried & ((touch[ids]&8)==0)
            achieved=np.column_stack((carried.mean(axis=1),clear.mean(axis=1)))
            improved=np.maximum(self.lift_best[ids],achieved)
            reward[ids]+=(improved-self.lift_best[ids]) @ np.array([1.,2.])
            self.lift_best[ids]=improved
        return reward


class SupportedPalmarCarry:
    """Transfer spool increments from the real release and credit indexward travel with thumb contact."""

    def __init__(self,worlds,reference,event_travel_mm=0.):
        self.reference=np.asarray(reference)
        self.worlds=worlds
        self.event_travel_mm=event_travel_mm
        self.reset()

    def reset(self):
        self.count=np.full(self.worlds,-1)
        self.offset=np.zeros((self.worlds,38))
        self.traveled=np.zeros(self.worlds)
        self.best=np.zeros(self.worlds)
        self.connected=np.zeros(self.worlds,bool)
        self.gap=np.zeros(self.worlds,int)
        self.accepted=np.zeros(self.worlds,bool)
        self.paid=np.zeros(self.worlds)

    def command(self,progress,live,previous,target):
        active=live & (progress.stage==5)
        enter=active & (self.count!=progress.count)
        self.count[enter]=progress.count[enter]
        self.offset[enter]=previous[enter]-self.reference
        self.traveled[enter]=self.best[enter]=self.gap[enter]=0
        self.connected[enter]=True
        self.accepted[enter]=False
        self.paid[enter]=0.
        target[active]+=self.offset[active]

    def credit(self,count,stage,valid,loaded,touched,travel_mm,width_mm,event=None):
        transport=(stage==5) & (self.count==count)
        if self.event_travel_mm:
            transport|=(stage==6) & (self.count==count-1) & self.accepted
        indices=np.flatnonzero(valid & transport & self.connected)
        reward=np.zeros(self.worlds)
        if self.event_travel_mm:
            if event is None:raise ValueError('Observed stage transitions are required for the supported travel bonus')
            accepted=valid & (stage==5) & event
            self.accepted|=accepted
            # The caller grants 18 per event. Defer this event's payout until the post-release travel is measured.
            reward[accepted]-=18.
        if not indices.size:return reward
        supported=(loaded[indices]&16)!=0
        clear=(touched[indices]&8)==0
        ticks=np.arange(1,supported.shape[1]+1)
        previous=np.maximum.accumulate(np.where(supported,ticks,-self.gap[indices,None]),axis=1)
        gaps=ticks-previous
        intact=np.maximum.accumulate(gaps,axis=1)<supported.shape[1]
        self.connected[indices]=intact[:,-1]
        self.gap[indices]=gaps[:,-1]
        # Use signed substep travel. Reversing and replaying a movement earns no extra reward.
        self.traveled[indices]+=(travel_mm[indices]*supported*clear*intact).sum(axis=1)
        scale=np.maximum(.25*width_mm[indices],1.)
        best=np.maximum(self.best[indices],np.clip(self.traveled[indices]/scale,0.,1.))
        reward[indices]+=3.*(best-self.best[indices])
        self.best[indices]=best
        if self.event_travel_mm:
            earned=18.*np.clip(self.traveled[indices]/self.event_travel_mm,0.,1.)*self.accepted[indices]
            increment=np.maximum(earned-self.paid[indices],0.)
            reward[indices]+=increment
            self.paid[indices]+=increment
        return reward


class PickupRecording:
    """Measured prelude and subsequent PPO actions in one conditional episode."""

    def __init__(self, task):
        self.initial = task.env.q.copy()
        self.frames = []

    def sample(self, task):
        e = task.env
        self.frames.append((e.q.copy(), e.drive.tension.numpy().copy(), task.prev.copy(), list(e.last_rows),
                            task.live_q.copy(),task.velocity.copy()))

    def save(self, folder, task, practice, world, length, events, *, policy_kind=None):
        folder.mkdir(parents=True,exist_ok=True)
        prelude = practice.manifest['prelude_frames']
        samples = self.frames[:prelude+length]
        pose, tension, motors, rows, angles, speeds = zip(*[[item[world] for item in frame] for frame in samples])
        if len(rows)!=prelude+length or any(row['frame']!=i for i,row in enumerate(rows,1)):
            raise ValueError('Conditional recording lost a physics interval')
        np.savez_compressed(folder/'rollout.npz', initial_body_q=self.initial[world],body_q=pose,
            body_labels=task.env.labels,tendon_N=tension,motor_m=motors,cable_labels=task.env.drive.labels,
            hand_joints=task.names,q_rad=angles,qd_rad_s=speeds)
        recorded = [*practice.entry_events[world],
                    *[dict(event=v['event'],frame=v['native_frame']) for v in events]]
        audit = dict(events=recorded,failure=None,certified_loops=0)
        meta = dict(controller='native_thumb_release_practice',backend='xpbd',gravity_m_s2=task.env.gravity_m_s2,
            physics=task.env.physics_info,recorded_world=int(world),prelude_frames=prelude,source=practice.manifest,
            initial_load_N=[0.]*7,initial_tension_N=0.,full_loop_trials=0)
        if policy_kind is not None:
            meta.update(policy_kind=policy_kind,first_ppo_frame=prelude+1)
            if getattr(task,'palmar_reels',None) is not None:
                meta.update(increment_limit_mm=task.palmar_reels.rates_mm,reel_response=task.palmar_reels.response)
        if getattr(practice,'entry_offsets',None) is not None:
            meta.update(entry_offset_palm_mm=practice.entry_offsets[world].tolist(),
                        entry_tilt_deg=float(practice.entry_tilts[world]))
        for name,data in [('audit',audit),('frames',rows),('evaluation',meta)]:
            (folder/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


class NativeReturnPractice:
    """Use the moving source joints, twists and winch memory, then reintegrate the native seat."""

    def __init__(self, task, evidence):
        from coin_winch_gap_sensor import DorsalGapSensor

        evidence = Path(evidence).resolve()
        cable_archive = None
        with np.load(evidence) as measured:
            prelude = int(measured['native_frame'])
            self.thumb_pickup = 'practice_kind' in measured and str(measured['practice_kind'])=='thumb_pickup'
            if not measured['conditional'].item():
                raise ValueError('Return practice requires a measured conditional XPBD entry')
            if self.thumb_pickup:
                if int(measured['source_stage'])!=4 or int(measured['native_stage'])!=4 or prelude<1:
                    raise ValueError('Expected fresh thumb/donor pickup from native phase three')
                cable_archive = Path(str(measured['source_cable_order_file']))
                if measured['cable_labels'].tolist()!=task.env.drive.labels:
                    raise ValueError('Native pickup uses different tendon channels')
            elif (measured['case'].item()!=1 or measured['supplied_stage'].item()!=3
                    or measured['native_stage'].item()!=3 or prelude!=7):
                raise ValueError('Expected a seven-frame XPBD ring/little seat with held entry winches')
            source = Path(measured['source_file'].item())
            if list(measured['native_body_labels']) != task.env.labels:
                raise ValueError('XPBD seat and training hand use different bodies')
            self.reference_pose = measured['body_q'].copy()
            if self.thumb_pickup:
                # Express direct pickup perturbations in the palm frame of the measured seat.
                self.initial_palm = self.reference_pose[task.env.palm, 3:].copy()
        with np.load(source) as snapshot:
            self.state = {k:snapshot[k].copy() for k in (
                'joint_q','joint_qd','strokes','history','progress_origin','progress_face','progress_parity',
                'progress_floor','frame')}
            if 'cable_labels' in snapshot:
                labels = snapshot['cable_labels'].tolist()
            else:
                if cable_archive is None or source.parents[2] not in cable_archive.resolve().parents:
                    raise ValueError('A legacy source requires its own producing run’s cable order')
                with np.load(cable_archive) as producer:
                    labels = producer['cable_labels'].tolist()
            if (snapshot['model_hash'].item() != hashlib.sha256(task.env.source.read_bytes()).hexdigest()
                    or snapshot['joint_names'].tolist() != task.names
                    or labels != task.env.drive.labels or float(snapshot['gravity_m_s2'])!=9.81
                    or snapshot['progress_count'].item() != (4 if self.thumb_pickup else 3)
                    or snapshot['backend'].item() != 'mujoco-warp'):
                raise ValueError('Incompatible moving hand, tendon order, or return stage')
        self.manifest = dict(evidence=str(evidence),source=str(source),
            evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_frame=int(self.state['frame']),
            prelude_frames=prelude,initial_phase='thumb_pickup' if self.thumb_pickup else 'ring_little',horizon=24)
        if cable_archive is not None:
            self.manifest['source_cable_order_file'] = str(cable_archive)
        self.thumb = DorsalGapSensor(task.env.model,task.env.n,digits=('TH',))

    def gaps_mm(self,env):
        return 1000.*self.thumb.links(env.state.body_q,env.state.body_qd)[:,0,:,0]

    def use_release_prefix(self,task,folder):
        folder=Path(folder).resolve()
        meta=json.loads((folder/'evaluation.json').read_text())
        audit=json.loads((folder/'audit.json').read_text())
        rows=json.loads((folder/'frames.json').read_text())
        events=audit['events']
        stages=('thumb_pickup','little_release','palmar_carry','index_receives')
        names=tuple(v['event'] for v in events)
        frames=[v['frame'] for v in events]
        if (not self.thumb_pickup or meta['backend']!='xpbd' or meta['source']['source_sha256']!=self.manifest['source_sha256']
            or len(names)<2 or names!=stages[:len(names)] or frames!=sorted(set(frames))
            or frames[0]!=self.manifest['prelude_frames'] or frames[-1]!=len(rows)
            or meta['gravity_m_s2']!=9.81 or audit['failure'] is not None):
            raise ValueError('Expected consecutive native return events ending at the last recorded frame')
        file=folder/'rollout.npz'
        with np.load(file) as z:
            if z['cable_labels'].tolist()!=task.env.drive.labels or z['body_labels'].tolist()!=task.env.labels:
                raise ValueError('Release prefix has incompatible body or winch ordering')
            self.prefix=z['motor_m'].copy()
            self.poses=z['body_q'].copy()
            self.initial_palm=z['initial_body_q'][task.env.palm,3:].copy()
        if self.prefix.shape!=(len(rows),38) or not np.isfinite(self.prefix).all():
            raise ValueError('Invalid measured winch targets in the release prefix')
        if [row['frame'] for row in rows]!=list(range(1,len(rows)+1)) or len(self.poses)!=len(rows):
            raise ValueError('Release prefix lost a physics interval')
        self.reference_pose=self.poses[-1]
        self.manifest.update(release_prefix=str(folder),release_prefix_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            prelude_events=events,prelude_frames=len(rows))

    def takeover_after(self,frame):
        """Replay only the indicated physical prefix, retaining the later target for independent verification."""
        if getattr(self,'prefix',None) is None or not self.manifest['prelude_events'][0]['frame']<=frame<=len(self.prefix):
            raise ValueError('PPO must take over within the recorded native return')
        view=copy.copy(self)
        view.prefix=self.prefix[:frame]
        view.poses=self.poses[:frame]
        view.reference_pose=view.poses[-1]
        release=self.manifest.get('verified_demo_release_frame')
        if release is None:
            release=next(event['frame'] for event in self.manifest['prelude_events'] if event['event']=='little_release')
        view.manifest=dict(self.manifest,prelude_frames=frame,
            prelude_events=[e for e in self.manifest['prelude_events'] if e['frame']<=frame],
            verified_demo_release_frame=release,first_policy_frame=frame+1)
        return view

    def opening(self,e,laps):
        s = self.state
        coords = e.nominal_coords.copy()
        coords[:,e.qi] = s['joint_q'][:23]
        coords[:,e.coin_coord:e.coin_coord+7] = s['joint_q'][-7:]
        if getattr(self,'entry_offsets',None) is not None:
            basis=Rotation.from_quat(self.initial_palm)
            start=e.coin_coord
            coords[1:,start:start+3]+=basis.apply(.001*self.entry_offsets[1:])
            turns=Rotation.from_rotvec(np.deg2rad(self.entry_tilts[1:,None])*basis.apply([1.,0.,0.]))
            coords[1:,start+3:start+7]=(turns*Rotation.from_quat(coords[1:,start+3:start+7])).as_quat()
        velocity = np.zeros((e.n,e.model.joint_dof_count//e.n),np.float32)
        velocity[:,e.vi] = s['joint_qd'][:23]
        velocity[:,e.coin_dof:e.coin_dof+6] = s['joint_qd'][-6:]
        def replicate(value):
            return np.broadcast_to(value,(e.n,*value.shape)).copy()
        return (coords,e.nominal_palm.copy(),replicate(s['strokes']),replicate(s['history']),velocity)

    def reset(self,task,seed):
        if getattr(task,'opening_postures',None) is not None:
            raise ValueError('A return trial needs its own entry posture')
        if 'pickup_jitter_mm' in self.manifest:
            if task.env.n<2:raise ValueError('Random pickup practice requires a nominal control and perturbed worlds')
            rng=np.random.default_rng(seed)
            directions=rng.normal(size=(task.env.n,3))
            radii=rng.uniform(0.,self.manifest['pickup_jitter_mm'],task.env.n)
            self.entry_offsets=directions*(radii/np.linalg.norm(directions,axis=1))[:,None]
            self.entry_tilts=rng.uniform(-.35,.35,task.env.n)
            self.entry_offsets[0]=0.
            self.entry_tilts[0]=0.
        task.opening_postures,task.opening_laps = self,np.ones(task.env.n,int)
        try:
            task.reset(seed)
        finally:
            del task.opening_postures,task.opening_laps

    def acquire(self,task,progress,recording=None):
        e = task.env
        for k in ('origin','face','floor','parity'):
            getattr(progress,k)[:] = self.state['progress_'+k][0]
        progress.count.fill(3)
        good = np.ones(e.n,bool)
        entry = task.prev.copy()
        pickup = self.manifest.get('initial_phase')=='thumb_pickup'
        prefix=getattr(self,'prefix',None)
        jitter=getattr(self,'entry_offsets',None) is not None
        self.entry_events=[[] for _ in range(e.n)]
        for frame in range(1,self.manifest['prelude_frames']+1):
            task.step_spools(entry if prefix is None else np.broadcast_to(prefix[frame-1],entry.shape).copy())
            if recording is not None:
                recording.sample(task)
            before=progress.count.copy()
            progress.step(task)
            for w in np.flatnonzero(progress.valid & (progress.count>before) & (before>=3) & (before<=6)):
                event=('thumb_pickup','little_release','palmar_carry','index_receives')[before[w]-3]
                self.entry_events[w].append(dict(event=event,frame=frame))
            for i,row in enumerate(e.last_rows):
                good[i] &= continuous_solver_sample(row['loop_measurement'],task.frame,e.substeps)
                if not pickup:
                    good[i] &= ring_little_grip(row,progress.parity[i])
            # Phase three is supplied. Only a freshly observed coincident contact earns phase four.
            target = 4 if pickup and frame==self.manifest['prelude_frames'] else 3
            if prefix is not None:
                target=3+sum(event['frame']<=frame for event in self.manifest['prelude_events'])
                exact=np.max(abs(e.q-self.poses[frame-1]),axis=(1,2))<=1.e-6
                if jitter:
                    good[0] &= exact[0] and progress.count[0]==target
                else:
                    good &= exact
            good &= progress.valid
            if not jitter or frame==self.manifest['prelude_frames']:
                good &= progress.count==target
        error = 1000.*np.linalg.norm(e.q[:,:,:3]-self.reference_pose[None,:,:3],axis=2).max(axis=1)
        self.entry_errors = error.tolist()
        if jitter:
            good[0] &= error[0]<=.001
            if not good[0]:raise RuntimeError('The nominal control failed to reproduce the verified pickup prefix')
            return good
        return good & (error<=.001)
