"""A temporally extended PPO action directly controls every winch after the first XPBD catch."""
import numpy as np
import hashlib
import json
from copy import copy
from pathlib import Path

NEAR_START_RADII_MM = (.002, .01, .04, .15, .4)


def near_start_radius(history):
    """Expand unassisted original starts around a native receipt as catches become repeatable."""
    levels = NEAR_START_RADII_MM
    recent = [row['native_free_reels']['near_origin'] for row in history
              if 'near_origin' in row.get('native_free_reels', {})]
    if not recent:
        return levels[0]
    radius = recent[-1]['radius_mm']
    if len(recent) >= 2 and all(row['radius_mm'] == radius and row['worlds'] > 0
                                and 2*row['first'] >= row['worlds'] for row in recent[-2:]):
        return levels[min(levels.index(radius)+1, len(levels)-1)]
    return radius


def takeover_hold(history):
    """Move the first learned action earlier as the actor keeps native rolling catches stable."""
    levels = (5, 3, 1, 0)
    rows = [h['native_free_reels']['early_takeover'] for h in history
            if 'early_takeover' in h.get('native_free_reels', {})]
    if not rows:
        return levels[0]
    hold = rows[-1]['qualified_frames']
    if len(rows) >= 2 and all(r['qualified_frames'] == hold and r['worlds'] > 0
                              and 2*r['caught_after_takeover'] >= r['worlds'] for r in rows[-2:]):
        return levels[min(levels.index(hold)+1, len(levels)-1)]
    return hold


def outcome_counts(audited_events, certified_laps, selected):
    from coin_roll_loop_verify import STAGES

    cases = zip(audited_events, certified_laps, selected, strict=True)
    goal = (*STAGES, *STAGES[1:3])
    totals = dict(worlds=0, initial=0, first=0, second=0, returned=0, reflipped=0)
    for events, laps, include in cases:
        if not include:
            continue
        names = tuple(name for name, frame in events)
        totals['worlds'] += 1
        for index, stage in enumerate(('initial', 'first', 'second'), 1):
            totals[stage] += int(names[:index] == goal[:index])
        totals['returned'] += int(laps >= 1)
        totals['reflipped'] += int(laps >= 1 and names[:len(goal)] == goal)
    return totals


def receiving_windows(rows,audit):
    """Summarize each entire attempted second dorsal transfer, up to its catch or failure."""
    from coin_winch_supported_transfer import receiver_contact_sequence

    windows=[]
    failure=audit['failure']
    last_valid=len(rows) if not isinstance(failure,dict) else failure['frame']-1
    events=audit['events']
    for i,event in enumerate(events):
        if event['event']!='out_MF_RF':continue
        first=event['frame']
        following=events[i+1] if i+1<len(events) else None
        end=min(following['frame'],last_valid) if following else last_valid
        window=rows[first:end]
        shared=opposed=ring_frames=dorsal_frames=0
        best=None
        # After the accepted MF/RF flip the signed coin normal points toward
        # the RF/LF receiver face for positive palm y, and away for negative y.
        lf_positive=rows[first-1]['axis_palm'][1]>0.
        for row in window:
            lm=row['loop_measurement']
            if lm['palmar_depth_mm']>0.:continue
            dorsal_frames+=1
            bits=np.asarray(lm['loaded_bits'])
            ticks=int(np.count_nonzero((bits&12)==12))
            shared+=ticks
            ring_frames+=int(np.count_nonzero(bits&4)>=(len(bits)+7)//8)
            rf,lf=(row['negative_N'],row['positive_N']) if lf_positive else (row['positive_N'],row['negative_N'])
            force=min(rf[2],lf[3])
            opposed+=int(ticks>0 and force>=.012)
            if ticks and (best is None or (ticks,force)>(best['shared_substeps'],best['opposed_frame_N'])):
                best=dict(frame=row['frame'],shared_substeps=ticks,opposed_frame_N=float(force))
        timing=receiver_contact_sequence(rows[first-1:end],stage=2)
        windows.append(dict(first_catch=first,last_valid_frame=end,attempt_frames=len(window),dorsal_frames=dorsal_frames,
                            ring_supported_dorsal_frames=ring_frames,shared_dorsal_substeps=shared,
                            shared_and_opposed_dorsal_frames=opposed,best_shared=best,
                            receiver_contact_timing=timing,
                            accepted=bool(following and following['event']=='out_RF_LF' and following['frame']<=end)))
    return windows


def assign_receipt_starts(offsets, guide_count, nominal_policy, near_policy, origin, prefixes,*,replicate_intact=False):
    """Use each recorded grip at its own start, with direct policy practice nearby."""
    if 2*len(prefixes)>guide_count:
        raise ValueError('Reserve one standard native opening per additional first-catch history')
    assigned=dict(zip(range(guide_count-len(prefixes),guide_count),prefixes,strict=True))
    if replicate_intact:
        intact=[p for p in prefixes if p.intact]
        if not intact:
            raise ValueError('Replicated second-beat practice needs a measured native receipt')
        spare=guide_count-len(prefixes)
        for index,opening in enumerate(intact):
            copies=range(index,spare,len(intact))
            if getattr(opening,'meta',{}).get('through_dorsal_frame'):
                frames=np.linspace(opening.catch_frame,len(opening.strokes),len(copies)+1)[:-1]
                for world,frame in zip(copies,frames,strict=True):
                    assigned[world]=opening.until_supported_frame(frame)
            else:
                for world in copies:assigned[world]=opening
    other=[]
    for w,prefix in assigned.items():
        offsets[w]=prefix.offset
        if not np.array_equal(prefix.offset,origin) and not any(np.array_equal(p,prefix.offset) for p in other):
            other.append(prefix.offset)
    # Keep a policy start at the canonical grip and leave the broad random cohort intact.
    for group in (nominal_policy,near_policy):
        for w,additional in zip(np.flatnonzero(group)[1:],other):
            offsets[w]=additional+(offsets[w]-origin)
    return assigned


class ReceiptPrefix:
    """Roll measured winches forward from rest through a catch or its ensuing dorsal support."""
    def __init__(self, folder, task, *, intact=False, through=None):
        folder=Path(folder)
        ev=json.loads((folder/'evaluation.json').read_bytes())
        audit=json.loads((folder/'audit.json').read_bytes())
        events=audit['events']
        self.world=ev['recorded_world']
        if ev.get('controller')=='planning_candidate_full_forward_verification':
            # A search archives one fully reintegrated world. Its other slots are
            # candidate replays and do not supply independent training starts.
            measured = (ev.get('verified') is True and ev.get('original_starts')==1
                        and ev.get('initializations_per_verification_trial')==1
                        and 0.<=ev.get('max_pose_replay_error',np.inf)<1.e-6
                        and audit.get('substep_telemetry_complete') is True
                        and len(events)>=2 and ev.get('first_catch_frame')==events[1]['frame'])
        else:
            recorded = ev.get('audited_events',[])
            measured = (len(events)>=2 and ev.get('solver_resets_per_world')==1
                        and 0<=self.world<len(recorded) and len(recorded[self.world])>=2
                        and recorded[self.world][1]==['out_MF_RF',events[1]['frame']])
        if ([v['event'] for v in events[:2]]!=['initial_FF_MF','out_MF_RF']
                or not measured
                or ev['physics']['solver']!='SolverXPBD' or ev['backend']!='xpbd'
                or ev['gravity_m_s2']!=9.81 or ev.get('episode_material') is not None
                or ev['max_applied_coin_force'] or ev['max_direct_servo_force']):
            raise ValueError(f'Invalid native first-catch source {folder}')
        self.offset=np.asarray(ev['offsets_mm'][self.world])
        self.catch_frame=events[1]['frame']
        k=self.catch_frame if through is None else through
        if through is not None:
            rows=json.loads((folder/'frames.json').read_bytes())
            if (not intact or not self.catch_frame<k<=len(rows) or not audit['substep_telemetry_complete']
                    or (audit['failure'] and audit['failure']['frame']<=k)
                    or (len(events)>2 and events[2]['frame']<=k)
                    or any(r['loop_measurement']['palmar_depth_mm']>0. for r in rows[self.catch_frame:k])
                    or rows[k-1]['loads'][2]<.012):
                raise ValueError('Extended practice must end on a measured RF load within a continuous dorsal second beat')
        with np.load(folder/'rollout.npz') as z:
            if z['cable_labels'].tolist()!=task.env.drive.labels:
                raise ValueError('Native opening and policy have different cable channels')
            self.initial=z['initial_body_q']
            self.strokes=z['motor_m'][:k]
            self.poses=z['body_q'][:k]
            self.loads=z['contact_N'][:k]
        if self.strokes.shape!=(k,38) or not np.isfinite(self.strokes).all():
            raise ValueError('Incomplete native first-catch winch history')
        self.meta=dict(folder=str(folder.resolve()),source_world=self.world,frames=k,sha256=self.digest())
        self.intact=intact
        if intact:
            self.meta['intact_through_first_catch']=True
        if through is not None:
            self.meta.update(first_catch_frame=self.catch_frame,through_dorsal_frame=k)

    def digest(self):
        h=hashlib.sha256()
        for value in (self.offset,self.initial,self.strokes,self.poses,self.loads):
            h.update(value.tobytes())
        return h.hexdigest()

    def until_supported_frame(self,frame):
        candidates=np.arange(self.catch_frame,len(self.strokes)+1)
        eligible=candidates[(self.loads[candidates-1,2]>=.012)|(candidates==self.catch_frame)]
        k=int(eligible[np.argmin(abs(eligible-frame))])
        opening=copy(self)
        opening.strokes,opening.poses,opening.loads=self.strokes[:k],self.poses[:k],self.loads[:k]
        opening.meta=dict(self.meta,frames=k,through_dorsal_frame=k,sha256=opening.digest())
        return opening

    def apply(self, task, world, command):
        if task.frame==0 and (not np.array_equal(task.reset_offsets[world],self.offset)
                              or not np.array_equal(task.env.q[world],self.initial)):
            raise ValueError('Native opening requires its exact free-coin training start')
        command[world]=self.strokes[task.frame]

    def verify(self, task, world, count):
        k=task.frame-1
        pose_error=float(np.max(abs(task.env.q[world]-self.poses[k])))
        force_error=float(np.max(abs(task.env.load[world]-self.loads[k])))
        if (max(pose_error,force_error)>1.e-5 or (count>=2)!=(task.frame>=self.catch_frame)
                or count>2):
            raise ValueError(f'Native opening failed live replay at frame {k+1}: {pose_error}, {force_error}, {count}')


class FreeReels:
    def __init__(self, worlds, cable_labels, action_channels, *, learn_tempo=False, transport=None):
        self.channels = np.asarray(action_channels, dtype=int)
        if len(cable_labels) != 38 or self.channels.shape != (38,) or len(set(self.channels)) != 38:
            raise ValueError('Direct reel control requires one action per physical winch')
        self.stroke_per_frame = np.array([.008 if name.startswith('WR') else .006 for name in cable_labels])
        self.last_frame = np.full(worlds, -100, int)
        self.last_count = np.full(worlds, -1, int)
        self.last_digit_mask = np.zeros(worlds, int)
        self.held = np.zeros((worlds, 38))
        self.frames = np.zeros(worlds, int)
        self.choices = np.zeros(worlds, int)
        self.motion_mm = np.zeros(worlds)
        self.previous_clearance = np.full(worlds, np.nan)
        self.geometry_due = np.zeros(worlds, bool)
        self.geometry_choices = np.zeros(worlds, int)
        self.tempo = learn_tempo
        self.little = np.array([s.startswith('LF') for s in cable_labels])
        if learn_tempo and (not self.little.any() or self.little.all() or 19 in self.channels):
            raise ValueError('Timed receipt needs separate support and little-finger winches and the phase-speed channel')
        self.held_tempo = np.zeros(worlds)
        self.tempo_frames = np.zeros(worlds,int)
        self.paused_frames = np.zeros(worlds,int)
        self.little_travel_while_paused_mm = np.zeros(worlds)
        self.transport=transport
        if transport is not None:
            self.held_transport=np.zeros((worlds,6))
            self.transport_frames=np.zeros(worlds,int)
            self.transport_change_mm=np.zeros(worlds)

    def tempo_available(self, count, loads):
        dorsal_beat=(count>0) & (((count-1)%7==0) | ((count-2)%7==0))
        return self.tempo & dorsal_beat & (loads[:,2]>=.012)

    def action_mask(self, count, width, loads=None):
        direct = np.zeros(width, bool)
        direct[self.channels] = True
        mask=np.where((count >= 2)[:, None], direct, ~direct)
        if self.tempo:
            mask[:,19] |= self.tempo_available(count,loads)
        if self.transport is not None:
            mask[:,self.transport.channels]=((count>=2)&((count-2)%7==0))[:,None]
        return mask

    def slow(self, action, eligible, previous, target):
        # Neutral and positive actions preserve speed. Strong braking holds the supporting winches
        # while the little finger can still actively approach the coin.
        factor=np.where(eligible,np.clip((np.tanh(action)+.65)/.45,0.,1.),1.)
        change=target-previous
        slowed=np.ix_(factor<1.,~self.little)
        target[slowed]=previous[slowed]+factor[factor<1.,None]*change[slowed]
        self.tempo_frames += eligible
        paused=eligible & (factor==0.)
        self.paused_frames += paused
        self.little_travel_while_paused_mm += np.mean(abs(change[:,self.little]),axis=1)*1000.*paused
        return factor

    def choose(self, count, frame, loads, clearance_mm=None):
        bits = (loads[:,:5] >= .012) @ (1 << np.arange(5))
        due = (count != self.last_count) | (frame-self.last_frame >= 3) | (bits != self.last_digit_mask)
        self.geometry_due.fill(False)
        if clearance_mm is not None:
            # A stable load mask can hide a coin already slipping towards the palm between control decisions.
            prior = self.previous_clearance
            crosses = (prior>=0.) != (clearance_mm>=0.)
            near_plane = (clearance_mm>=-4.) & (clearance_mm<=8.)
            moving = np.abs(clearance_mm-prior)>=1.5
            second_beat = (count>=2) & ((count-2)%7==0)
            self.geometry_due[:] = (~due & np.isfinite(prior) & second_beat & (loads[:,2]>=.012)
                                    & (crosses | (near_plane & moving)))
            self.previous_clearance[:] = clearance_mm
        return due | self.geometry_due

    def apply(self, raw, count, frame, loads, previous, limit, live, choice):
        active = live & (count >= 2)
        take = choice & active
        self.held[take] = raw[np.ix_(take, self.channels)]
        self.last_frame[take] = frame
        self.last_count[take] = count[take]
        self.last_digit_mask[take] = (loads[take,:5] >= .012) @ (1 << np.arange(5))
        self.frames += active
        self.choices += take
        self.geometry_choices += take & self.geometry_due
        stroke = np.clip(previous + np.tanh(self.held)*self.stroke_per_frame, -limit, limit)
        if self.transport is not None:
            transfer=active & ((count-2)%7==0)
            change=transfer & take
            self.held_transport[change]=raw[np.ix_(change,self.transport.channels)]
            ids=np.flatnonzero(transfer)
            if len(ids):
                correction=self.transport.correction(ids,self.held_transport[ids]).reshape(len(ids),6)
                reels=self.transport.flex
                actual=np.zeros(len(ids))
                for channels,delta in ((reels,correction),(reels+1,-correction)):
                    ix=np.ix_(ids,channels)
                    ordinary=stroke[ix].copy()
                    requested=np.tanh(self.held[ix])*self.stroke_per_frame[channels]+delta
                    step=np.clip(requested,-self.stroke_per_frame[channels],self.stroke_per_frame[channels])
                    stroke[ix]=np.clip(previous[ix]+step,-limit,limit)
                    actual+=np.abs(stroke[ix]-ordinary).sum(1)
                self.transport_frames[ids]+=1
                self.transport_change_mm[ids]+=actual*1000./12
        if self.tempo:
            self.held_tempo[take] = raw[take,19]
            self.slow(self.held_tempo,active & self.tempo_available(count,loads),previous,stroke)
        self.motion_mm += 1000.*np.mean(np.abs(stroke-previous),axis=1)*active
        return active, stroke
