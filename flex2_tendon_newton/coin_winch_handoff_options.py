"""Train model-free PPO to select entire measured tendon strokes at physical coin handoffs."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from coin_first_handoff_ppo import load_torch, save_checkpoint
from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_choice_ppo import Selector
from coin_winch_cycle import replay_examples, restore, sensors, task_for
from coin_winch_motion import drive_frame, motion_metrics, summarize, write_drive_rollout
from coin_winch_motion_search import Progress
from coin_winch_ppo import write
from coin_winch_task import ROOT, measurements

FORMAT = "flex2.handoff.winch.options.1"


def segments(stages, final_count):
    """A stroke ends at confirmed reception. The opening includes establishing the initial pinch."""
    stage = np.asarray(stages)
    boundaries = np.flatnonzero(np.r_[True, np.diff(stage) != 0, True])
    for j, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if j >= final_count:
            break
        phase = int(stage[start])
        if phase == 0:
            if final_count >= 2 and j + 2 < len(boundaries):
                yield phase, start, boundaries[j + 2]
        else:
            yield phase, start, end


def catalogue(torch, paths, decision_interval=0, previous=None):
    actions, postures, starts, lengths, phases, entries, sources, boundaries = [], [], [], [], [], [], [], []
    seen, count = set(), 0
    clone_observations, clone_labels = [], []
    if previous is not None:
        old = {k:v.numpy() for k,v in previous['catalogue'].items()}
        if decision_interval or set(old) != {'actions','posture','start','length','phase','entry'}:
            raise ValueError('Practice additions require an ordinary whole-handoff action library')
        actions.append(old['actions'])
        postures.append(old['posture'])
        starts.extend(old['start'])
        lengths.extend(old['length'])
        phases.extend(old['phase'])
        entries.extend(old['entry'])
        sources.extend(previous['sources'])
        count = len(old['actions'])
        for phase, start, length in zip(phases, starts, lengths, strict=True):
            frame = slice(start, start+length)
            seen.add((phase, old['actions'][frame].tobytes(), old['posture'][frame].tobytes()))
    for guide in paths:
        data, snapshots = replay_examples(torch, guide, contact_faces=True)
        last_count = int(snapshots[-1][2]["count"][0])
        for phase, lo, hi in segments(data["stage"], last_count):
            u = data["actions"][lo:hi]
            if u.shape[1] == 19:
                u = np.pad(u, ((0, 0), (0, 19)))
            posture = data["posture"][lo:hi]
            key = (phase, u.tobytes(), posture.tobytes())
            if key in seen:
                continue
            seen.add(key)
            if decision_interval:
                # Each manifest stroke has an observed phase entry and measured poses throughout.
                # The opening also contains the first dorsal roll, which has its own program label.
                same_phase = data["stage"][lo:hi] == phase
                indices = np.flatnonzero(same_phase & (np.arange(hi - lo) % decision_interval == 0)) + lo
                clone_observations.extend(data["sensors"][indices])
                clone_labels.extend([len(phases)] * len(indices))
            phases.append(phase)
            entries.append(data["sensors"][lo])
            starts.append(count)
            lengths.append(len(u))
            sources.append((str(guide), int(lo), int(hi)))
            actions.append(u)
            postures.append(posture)
            count += len(u)
        boundaries.extend(b for b in snapshots if b[0] > 0 and b[0] == b[2]["last"][0]
                          and b[0] < len(data["stage"]) and b[2]["count"][0] > 0)
    if set(phases) != set(range(8)):
        raise ValueError("Full-cycle examples must include every physical handoff")
    book = dict(actions=np.concatenate(actions), posture=np.concatenate(postures), start=np.array(starts),
                length=np.array(lengths), phase=np.array(phases), entry=np.stack(entries))
    if decision_interval:
        book.update(clone_observations=np.stack(clone_observations), clone_labels=np.array(clone_labels))
    return book, boundaries, sources


def training_origins(sources):
    """Recover each unique coin reset used to make this physical action library."""
    origins=set()
    for filename in dict.fromkeys(row[0] for row in sources):
        with np.load(filename,allow_pickle=False) as guide:
            jitter=float(guide['start_jitter_mm'])
            origins.add((int(guide['reset_seed']),jitter,int(guide.get('sample_offset',0))) if jitter else (0,0.,0))
    origins=sorted(origins)
    centers=[]
    for seed,radius,offset in origins:
        rng=np.random.default_rng(seed)
        rng.random((offset,3))
        xyz=rng.uniform(-radius,radius,3)
        xyz[2]*=.25
        centers.append(xyz)
    return origins,np.stack(centers)


def policy(torch, book):
    class HandoffOptions(torch.nn.Module):
        def __init__(self):
            super().__init__()
            phases = book["phase"]
            labels = book.get("clone_labels", np.arange(len(phases)))
            entry = book.get("clone_observations", book["entry"])
            entry_phase = phases[labels]
            self.register_buffer("phases", torch.from_numpy(phases))
            self.register_buffer("center", torch.tensor(np.stack([entry[entry_phase == i].mean(0) for i in range(8)])))
            self.register_buffer("scale", torch.tensor(np.stack([entry[entry_phase == i].std(0) for i in range(8)])))
            self.encoder = torch.nn.Sequential(torch.nn.Linear(entry.shape[1] + 8, 128), torch.nn.Tanh(),
                                               torch.nn.Linear(128, 96), torch.nn.Tanh())
            self.score = torch.nn.Linear(96, len(phases))
            self.value = torch.nn.Linear(96, 1)
            if 'opening_programs' in book:
                self.opening_phase = int(book.get('opening_phase',0))
                self.opening_columns = book.get('opening_features',np.arange(52,55)).tolist()
                self.register_buffer('opening_ids',torch.from_numpy(book['opening_programs']))
                self.register_buffer('opening_center',torch.from_numpy(book['opening_center']))
                self.register_buffer('opening_scale',torch.from_numpy(book['opening_scale']))
                self.opening_model = torch.nn.Sequential(torch.nn.Linear(len(self.opening_columns),48),torch.nn.Tanh(),
                                                         torch.nn.Linear(48,48),torch.nn.Tanh(),
                                                         torch.nn.Linear(48,len(self.opening_ids)))
            self.prior = None
            self.max_correction = 0.0

        def anchor(self, limit):
            """Keep the imitation logits and learn a bounded change to their log odds."""
            if limit:
                self.prior = copy.deepcopy(torch.nn.Sequential(self.encoder, self.score)).requires_grad_(False)
                self.max_correction = limit
                torch.nn.init.zeros_(self.score.weight)
                torch.nn.init.zeros_(self.score.bias)

        def forward(self, x):
            width = self.center.shape[1] + 8
            conditional = getattr(self,'opening_phase',0)==1
            supplied = width+int(conditional)
            initial_pinched = (x[:,width]>0) if conditional and x.shape[1]>width else None
            allowed = x[:, supplied:] > 0 if x.shape[1] > supplied else None
            x = x[:, :width]
            phase = x[:, -8:].argmax(1)
            norm = ((x[:, :-8] - self.center[phase]) / self.scale[phase].clamp_min(0.002)).clamp(-8, 8)
            inputs = torch.cat((norm, x[:, -8:]), 1)
            h = self.encoder(inputs)
            logits = self.score(h)
            if self.prior is not None:
                logits = self.prior(inputs) + self.max_correction * logits.tanh()
            if hasattr(self,'opening_model'):
                normalized = (x[:,self.opening_columns]-self.opening_center)/self.opening_scale
                opening = self.opening_model(normalized.clamp(-6,6) if conditional else normalized)
                prior = logits[:,self.opening_ids]
                # Keep a weak preference from the full-cycle policy in ties. The
                # learned term estimates first-roll success at the measured coin pose.
                initial_logits = opening + .08*(prior-prior.max(1,keepdim=True).values).clamp(-20,0)
                logits = logits.clone()
                use = phase==self.opening_phase
                if conditional:
                    use = use & initial_pinched if initial_pinched is not None else torch.zeros_like(use)
                logits[:,self.opening_ids] = torch.where(use[:,None],initial_logits,prior)
            logits = logits.masked_fill(self.phases[None] != phase[:, None], -1e8)
            if allowed is not None:
                logits = logits.masked_fill(~allowed, -1e8)
            return torch.distributions.Categorical(logits=logits), self.value(h).squeeze(1)

    return HandoffOptions()


def append_programs(torch, net, book, sources, checkpoint, epochs):
    """Keep the deployed scores and fit additional choices to new verified contact transitions."""
    old = checkpoint['catalogue']
    n = len(old['phase'])
    if (checkpoint.get('format') != FORMAT or not checkpoint.get('max_logit_correction')
            or 'entry_shift' in old or checkpoint.get('decision_interval')
            or list(checkpoint['sources']) != sources[:n] or len(sources) <= n):
        raise ValueError('Append verified guides after the original anchored handoff catalogue')
    for key in ('entry','phase','start','length','actions','posture'):
        np.testing.assert_array_equal(book[key][:len(old[key])],old[key].numpy())
    net.anchor(checkpoint['max_logit_correction'])
    with torch.no_grad():
        state = net.state_dict()
        for name, old_value in checkpoint['policy'].items():
            if name in ('phases','score.weight','score.bias','prior.1.weight','prior.1.bias'):
                state[name][:n].copy_(old_value)
            else:
                state[name].copy_(old_value)
        levels = torch.from_numpy(book['phase'])
        x = torch.from_numpy(observations(book['entry'],book['phase']))
        norm = ((x[:,:-8]-net.center[levels])/net.scale[levels].clamp_min(.002)).clamp(-8,8)
        features = torch.cat((norm,x[:,-8:]),1)
        latent = net.prior[0](features)
        old_scores = net.prior[1](latent)[:,:n]
        residual = net.max_correction * net.score(net.encoder(features)).tanh()[:,:n]
    extras = torch.nn.Linear(latent.shape[1],len(sources)-n)
    optimizer = torch.optim.Adam(extras.parameters(),lr=.004)
    # A new recorded continuation at the identical physical state supersedes its
    # short training prefix. Keep all other previous states as retention examples.
    entries = {(int(phase),x.tobytes()):i for i,(phase,x) in enumerate(zip(book['phase'],book['entry']))}
    labels = torch.tensor(list(entries.values()))
    for _ in range(epochs):
        logits = torch.cat((old_scores+residual,extras(latent)),1)
        logits = logits.masked_fill(levels[:,None]!=levels[None,:],-1e8)
        loss = torch.nn.functional.cross_entropy(logits[labels],labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        net.prior[1].weight[n:].copy_(extras.weight)
        net.prior[1].bias[n:].copy_(extras.bias)


def observations(readings, phase):
    return np.column_stack((readings, np.eye(8)[phase])).astype(np.float32)


def restart_stations(book, sources):
    """Observed receiving grips from which the same coin subsequently made both dorsal beats."""
    frames = {}
    for source, _, _ in sources:
        if source in frames:
            continue
        with np.load(source) as data:
            if 'event_names' in data:
                events = list(zip(data['event_names'].tolist(),data['event_frames'].tolist(),strict=True))
            else:
                from coin_winch_motion import audit_guide
                events = audit_guide(source)['events']
        names = [name for name,_ in events]
        frames[source] = {int(f) for i, (_,f) in enumerate(events)
                          if names[i:i+3] == ['return_FF_MF','out_MF_RF','out_RF_LF']}
    selected = [i for i,(source,lo,_) in enumerate(sources)
                if book['phase'][i] == 1 and lo in frames[source]]
    if not selected:
        raise ValueError('The policy has no measured return followed by two dorsal rolls')
    return book['entry'][selected]


def restart_distance(observations, stations):
    """Distance to a physical pinch already proven to permit another pair of dorsal turns."""
    diff = observations[:,None,:] - stations[None,:,:]
    position = np.linalg.norm(diff[:,:,52:55],axis=2) / .128  # 4 mm
    orientation = np.abs(observations[:,55:58] @ stations[:,55:58].T) / 2.25
    tilt = np.sqrt(2*(1.-orientation.clip(0.,1.))) / .26
    velocity = np.linalg.norm(diff[:,:,46:49],axis=2) / .10
    pressure = np.linalg.norm(diff[:,:,58:60],axis=2) / .35
    gravity = np.linalg.norm(diff[:,:,108:111],axis=2) / .35
    return (position+.5*tilt+.20*velocity+.25*pressure+.35*gravity).min(axis=1)


def episode(torch, net, book, task, seed, jitter, horizon, loops, train, boundary=None, record=None, offset_world=0, decision_interval=0, center_mm=None, forecast=None, qualified_choices=None, restart_credit=0., sense_initial_pinch=False, spool_feedback=None, tempo=None, stations=None, rolling=None):
    initializations=getattr(task,'initialization_calls',0)
    restores=getattr(task,'boundary_restore_calls',0)
    task.reset(seed, jitter, sample_offset=offset_world, center_mm=center_mm)
    p = Progress(task)
    if boundary is not None:
        restore(task, p, boundary)
    if spool_feedback is not None:
        spool_feedback.reset(task)
    if tempo is not None:
        tempo.reset(task)
    if rolling is not None:
        rolling.reset(task)
    train_selector = train and spool_feedback is None and tempo is None and rolling is None
    e = task.env
    start_count = p.count.copy()
    saved_first_dwell=np.zeros(task.env.n,bool)
    target = 1 + 7 * (loops + np.maximum(0, (start_count - 1) // 7))
    n = e.n
    row = np.arange(n)
    live = np.ones(n, bool)
    selected = np.full(n, -1, int)
    offset = np.zeros(n)
    rates = np.ones(n)
    catch_limits = np.zeros(n)
    previous_count = p.count.copy()
    reached = p.count.copy()
    ticks, choices = np.zeros(n, int), np.zeros(n, int)
    controller = Selector(torch, net, train, gamma=0.998, gae_lambda=0.997)
    initial, initial_axis = measurements(e)
    initial_geometry = [] if train else [anatomy(q, task.ids) for q in e.q]
    rows, trace, velocity, strokes = [[] for _ in range(n)], [], [], []
    decisions = [[] for _ in range(n)] if not train else None
    last_velocity = task.velocity.copy()
    last_delta = np.zeros_like(last_velocity)
    last_shape = None
    pending_examples = {}
    pending_restart = np.zeros(n, bool)
    prior_distance = np.full(n,np.nan)
    receipt_distances = []
    retry_at = np.full(n, horizon+task.frame+1)
    screened, landed_alternatives = 0, 0
    forecast_before = (forecast.linked_tests, forecast.linked_passes) if forecast else (0, 0)
    for _ in range(horizon):
        phase = p.stage
        # Optionally reconsider the stroke when the initial opposed pinch actually loads.
        changed = (p.count != previous_count) & ((p.count != 1) | sense_initial_pinch)
        expired = offset >= book["length"][selected] + 6
        refresh = np.zeros(n, bool)
        if decision_interval:
            age = task.frame - p.last
            refresh = (p.count != previous_count) | ((age > 0) & (age % decision_interval == 0))
        idx = np.flatnonzero(live & ((selected < 0) | changed | expired | refresh | (task.frame >= retry_at)))
        if len(idx):
            x = torch.from_numpy(observations(sensors(task, p, True)[idx], phase[idx]))
            if int(book.get('opening_phase',0))==1:
                first_pinch = torch.from_numpy((p.count[idx]==1).astype(np.float32))[:,None]
                x = torch.cat((x,first_pinch),1)
            if forecast is not None:
                masks, completions = zip(*(forecast.mask(task,p,w) for w in idx), strict=True)
                x = torch.cat((x,torch.from_numpy(np.stack(masks)).to(x.dtype)),1)
                retry_at[idx] = np.where(np.asarray(completions) > 0, task.frame+horizon+1, task.frame+6)
                screened += len(idx)
                landed_alternatives += sum(c>1 for c in completions)
            with torch.no_grad():
                dist, value = net(x)
                pick = dist.sample() if train_selector else dist.mode
                lp = dist.log_prob(pick)
            selected[idx] = pick.numpy()
            # Unfinished strokes may run beyond their demonstrated duration. Start a retry
            # at the observed age in that handoff and leave at least six commands to execute.
            limits = np.maximum(0, book["length"][selected[idx]] - 6)
            offset[idx] = np.minimum(task.frame - p.last[idx], limits)
            if "entry_shift" in book:
                offset[idx] = np.minimum(offset[idx] + book["entry_shift"][selected[idx]],limits)
                rates[idx] = book["playback"][selected[idx]]
            if forecast is not None:
                for w in idx:
                    offset[w], rates[w], catch_limits[w] = forecast.profiles[w][selected[w]]
            choices[idx] += 1
            if decisions is not None:
                for j, w in enumerate(idx):
                    decisions[w].append(dict(frame=int(task.frame), events=int(p.count[w]), phase=int(phase[w]),
                                             program=int(selected[w]), source_offset=int(offset[w]),
                                             probability=float(lp[j].exp()),
                                             **(dict(predicted_landings=completions[j],program_rate=float(rates[w]),max_receiver_spool_step_mm=float(catch_limits[w])) if forecast is not None else {})))
            if qualified_choices is not None:
                for j,w in enumerate(idx):
                    pending_examples.pop(w,None)
                    if completions[j]:
                        width = book["entry"].shape[1] + 8 + int(int(book.get('opening_phase',0))==1)
                        pending_examples[w] = (max(1 if sense_initial_pinch else 2,int(p.count[w])+1),x[j,:width].clone(),selected[w])
            if train_selector:
                for j, w in enumerate(idx):
                    controller.records.setdefault(w, []).append(
                        [x[j], pick[j].item(), lp[j].item(), value[j].item(), 0.0, 0, torch.empty(0)]
                    )
        if rolling is not None:
            rolling.adapt(task,p,selected,offset,live)
            if decisions is not None:
                for w in idx:
                    if decisions[w][-1]["program"] != selected[w]:
                        decisions[w][-1].update(program=int(selected[w]), source_offset=int(offset[w]), probability=None)
        sample_at = offset.astype(int) if tempo is None else np.floor(offset+.5).astype(int)
        index = book["start"][selected] + np.minimum(sample_at, book["length"][selected] - 1)
        advance = rates if tempo is None else rates*tempo.advance(task,p,selected,index,live)
        action = book["actions"][index]
        posture = book["posture"][index]
        task.policy_frame = posture
        if forecast is not None and np.any(catch_limits):
            from coin_winch_program_forecast import catch_strokes
            action = catch_strokes(task,p,action,catch_limits)
        if spool_feedback is not None:
            action=spool_feedback.correct(task,p,action,index,live)
        if rolling is not None and hasattr(rolling, "correct"):
            action = rolling.correct(task, p, action, live)
        joint_goal = None
        if rolling is not None and hasattr(rolling, "coordinate"):
            action, joint_goal = rolling.coordinate(task,p,selected,offset,action,live)
        if not train:
            old_coin = e.q[:, e.coin].copy()
            old_center, _ = measurements(e)
        before = p.count.copy()
        previous_count[:] = before
        active_worlds=row[live]
        if rolling is not None and hasattr(rolling,'filter_spools'):
            cmd = task.commands(action,joint_goal=joint_goal)
            cmd = rolling.filter_spools(task,p,cmd,live)
            if getattr(rolling,'donor_timing',None) is None:
                task.step_spools(cmd,active_worlds=active_worlds)
            else:
                intervals = rolling.donor_timing.schedule(task,p,cmd,live)
                task.step_spools(cmd,active_worlds=active_worlds,interval_strokes=intervals)
        elif joint_goal is not None:
            task.step_spools(task.commands(action,joint_goal=joint_goal),active_worlds=active_worlds)
        elif len(active_worlds)==n:
            task.step(action)
        else:
            task.step_spools(task.commands(action),active_worlds=active_worlds)
        if hasattr(task,'all_frames'):
            task.record_actions(action,posture)
        shape = p.step(task)
        if rolling is not None and hasattr(rolling,'after_step'):
            rolling.after_step(task,p,before,live)
        ticks += live
        reached = np.where(live & p.valid, p.count, reached)
        advancing = (p.count > before) & p.valid
        if getattr(task,'landing_directory',None) is not None:
            if getattr(task,'capture_opening_spools',False):
                new_dwell=live & p.valid & (start_count==0) & (p.count==1) & p.cross & (p.hold==1) & ~saved_first_dwell
                for w in np.flatnonzero(new_dwell):task.save_landing(p,w,dwell=True)
                saved_first_dwell|=new_dwell
            for w in np.flatnonzero(live & advancing & (p.count>=2)):
                task.save_landing(p,w)
        if qualified_choices is not None:
            for w in np.flatnonzero(advancing & live):
                if w in pending_examples and p.count[w] >= pending_examples[w][0]:
                    _, features, choice = pending_examples.pop(w)
                    qualified_choices.append((features, int(choice)))
        returned = advancing & (p.stage == 1) & (p.count >= 8)
        restarted = pending_restart & advancing & (p.stage == 3)
        pending_restart = (pending_restart | returned) & ~restarted
        reward = 9.0*advancing + 20*((1-restart_credit)*returned + restart_credit*restarted)
        if stations is not None:
            approaching = live & p.valid & ((phase == 6) | (phase == 7))
            if approaching.any():
                current = restart_distance(sensors(task,p,True)[approaching],stations)
                previous = prior_distance[approaching]
                reward[approaching] += 2*np.where(np.isfinite(previous),
                    np.clip(np.log1p(previous)-np.log1p(current),-.75,.75),0.)
                received = returned[approaching]
                # Pay the terminal bonus only on an independently qualified physical regrip.
                reward[approaching] += received * (6./(1+current))
                receipt_distances.extend(current[received].tolist())
                prior_distance[approaching] = current
            prior_distance[~approaching | returned] = np.nan
        if last_shape is not None:
            continued = ~advancing & (before == previous_shape_count)
            reward += 0.08 * continued * np.clip(shape - last_shape, -4, 4)
        v = task.velocity
        delta = v - last_velocity
        reversal = (v[:, 2:] * last_velocity[:, 2:] < 0) & (np.minimum(abs(v[:, 2:]), abs(last_velocity[:, 2:])) > .15)
        reward -= .018 + .06 * reversal.mean(1) + .005 * np.minimum(5, np.abs(delta[:, 2:] - last_delta[:, 2:]).mean(1))
        reward -= 12.0 * ~p.valid
        controller.reward(reward, live)
        if rolling is not None:
            rolling.reward(reward,live)
        if tempo is not None:
            tempo.reward(reward,live)
        if spool_feedback is not None:
            next_offset = (offset + advance).astype(int)
            next_index = book["start"][selected] + np.minimum(next_offset, book["length"][selected]-1)
            same_program = p.valid & ~advancing & (next_offset < book["length"][selected])
            spool_feedback.reward_after_step(task,p,reward,live,next_index,same_program)
        last_shape, previous_shape_count = shape.copy(), before.copy()
        last_velocity, last_delta = v.copy(), delta.copy()
        if not train:
            sampled = e.rows(task.frame, task.ids, old_coin, old_center * 1000, indices=active_worlds)
            for w,sample in zip(active_worlds,sampled,strict=True):
                rows[w].append(sample)
            if record is not None and not hasattr(task,'all_frames') and live[0]:
                trace.append(drive_frame(task, 0, action[0], posture[0]))
                velocity.append(v[0].copy())
                strokes.append(task.prev[0].copy())
        offset += advance
        live &= p.valid & (p.count < target) & (task.frame - p.last <= 360)
        if not live.any():
            break
    metrics = dict(frames=int(ticks.sum()), decisions=int(choices.sum()), max_new_events=int((reached-start_count).max()),
                   mean_new_events=float((reached-start_count).mean()), reached_first=int((reached >= 2).sum()),
                   start_count=int(start_count[0]), worlds=n, max_direct_servo_force=e.servo_force_peak,
                   max_applied_coin_force=e.coin_input_peak)
    if spool_feedback is not None:
        metrics.update(max_reel_correction_mm=spool_feedback.peak_mm, corrected_control_frames=spool_feedback.corrected_frames)
    if tempo is not None:
        metrics.update(tempo_adjusted_frames=tempo.changed_frames,minimum_tempo=tempo.slowest,maximum_tempo=tempo.fastest)
    if stations is not None:
        metrics['restart_station_distances'] = receipt_distances
    if rolling is not None:
        metrics['rolling_choices']=rolling.decisions
        metrics['rolling_switches']=rolling.changed
    if forecast is not None:
        metrics.update(physics_screened_choices=screened, choices_with_multiple_landings=landed_alternatives,
                       continuation_tests=forecast.linked_tests-forecast_before[0],
                       certified_continuations=forecast.linked_passes-forecast_before[1])
    if train:
        metrics["world_event_counts"] = reached.tolist()
    if not train:
        results = []
        substeps=getattr(e,'substeps',32)
        for w, samples in enumerate(rows):
            report = evaluate(samples, initial[w]*1000, initial_axis[w], substeps, requested_loops=loops,
                              initial_anatomy=initial_geometry[w])
            result = dict(loops=report["certified_loops"],events=[(r["event"],r["frame"]) for r in report["events"]],
                          failure=report["failure"],frames=len(samples),decisions=int(choices[w]), selections=decisions[w])
            if result['failure'] and result['failure']['reason']=='coin_penetration':
                hit=next((s for s in samples if s['frame']==result['failure']['frame']),None)
                if hit is not None and 'contact_overlap_mm_by_group' in hit:
                    result['failure']['contact_overlap_mm_by_group']=hit['contact_overlap_mm_by_group']
            if w == 0 and record is not None and not hasattr(task,'all_frames'):
                write_drive_rollout(record, task, w, trace, report, samples)
                result["lap_motion"] = summarize(velocity, strokes, task.names, report["events"])
            if record is not None and hasattr(task,'all_frames') and boundary is None and result['loops']:
                measured_world=task.all_frames[:len(samples)]
                result['lap_motion']=summarize([f[8][w] for f in measured_world],[f[1][w] for f in measured_world],
                                               task.names,report['events'])
            results.append(result)
        if record is not None and hasattr(task,'all_frames'):
            for w,case in enumerate(results):
                stages=[]
                frame_offset=rows[w][0]['frame']-1
                for (start,a),(end,b) in zip(case['events'],case['events'][1:]):
                    if end not in ('out_MF_RF','out_RF_LF') or b-a<3:continue
                    segment=task.all_frames[a-frame_offset:b-frame_offset]
                    stages.append(dict(start=start,end=end,first_control_frame=a+1,last_control_frame=b,
                                       **motion_metrics([f[8][w] for f in segment],[f[1][w] for f in segment],task.names)))
                case['outward_motion']=stages
            best = max(range(n),key=lambda w:(results[w]['loops'],len(results[w]['events'])))
            samples = rows[best]
            audit = evaluate(samples,initial[best]*1000,initial_axis[best],substeps,requested_loops=loops,
                             initial_anatomy=initial_geometry[best])
            measured = [tuple(item[best] for item in frame) for frame in task.all_frames[:len(samples)]]
            write_drive_rollout(record,task,best,measured,audit,samples)
            if 'lap_motion' not in results[best]:
                results[best]['lap_motion'] = summarize([x[8] for x in measured],[x[1] for x in measured],task.names,audit['events'])
            metrics['recorded_world'] = best
        metrics.update(results=results, world_event_counts=[len(case['events']) for case in results],
                       seed=seed, sample_offset=offset_world, jitter_mm=jitter,
                       gravity=getattr(e,"gravity_m_s2",9.81), backend=getattr(task,"backend","cpu"),substeps=substeps,
                       controller="whole_handoff_option_ppo", zero_reference_bypass=True)
    if hasattr(task,'initialization_calls'):
        if hasattr(e,'physics_info'):metrics['physics']=e.physics_info.copy()
        metrics.update(physical_initializations_per_world=task.initialization_calls-initializations,
                       boundary_restores_per_world=task.boundary_restore_calls-restores)
        metrics['solver_resets_per_world']=metrics['physical_initializations_per_world']+metrics['boundary_restores_per_world']
    return controller, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("train","evaluate"))
    ap.add_argument("--append-to",type=Path,help="Initialize new handoff choices while preserving the previous policy scores and physical programs")
    ap.add_argument("--practice-additions", action="store_true",
                    help="Keep the frozen repertoire and sample training boundaries only from the additional guides supplied")
    ap.add_argument("--guides", nargs="+", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--updates", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=700)
    ap.add_argument("--target-loops", type=int, default=3)
    ap.add_argument("--jitter-mm", type=float, default=0.4)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--all-training-origins",action="store_true",help="Measure one full episode at every distinct reset in the frozen action library")
    ap.add_argument("--world-offset", type=int, default=0, help="First independent reset index at evaluation")
    ap.add_argument("--catch-spool-limits", action="store_true", help="Forecast rate-limited receiving tendon strokes after the physical crossing")
    ap.add_argument("--return-timing-search", action="store_true", help="Forecast timing of thumb pickup and palmar return programs")
    ap.add_argument("--dorsal-timing-search", action="store_true", help="Screen seven tendon timing profiles for the second dorsal handoff")
    ap.add_argument("--sense-initial-pinch",action="store_true",help="Choose the first roll again from measured contact after the initial index/middle pinch")
    ap.add_argument("--linked-candidates", type=int, default=0, help="Test the next physical transfer from up to N distinct second-beat or return landings")
    ap.add_argument("--first-landings", type=int, default=0, help="Test the second beat from N predicted middle/ring catches before choosing the first roll")
    ap.add_argument("--without-forecast", action="store_true", help="Run the trained scoring policy alone at evaluation")
    ap.add_argument("--forecast-programs", action="store_true",
                    help="At evaluation screen strokes with separate scratch dynamics and retry failed forecasts after six frames")
    ap.add_argument("--without-policy-scores", action="store_true", help="Use the first feasible program in each phase at evaluation")
    ap.add_argument("--max-logit-correction", type=float, default=0.0,
                    help="Anchor imitation and bound each learned PPO change to the score of a tendon program")
    ap.add_argument("--without-ppo-adjustment", action="store_true",
                    help="Evaluate an anchored checkpoint using only its frozen imitation scores")
    ap.add_argument("--decision-interval", type=int, default=0,
                    help="During training, also choose a tendon program every N frames within a handoff")
    ap.add_argument("--compare-options", action="store_true",
                    help="During training, test all phase programs from shared physical states and teach PPO the outcomes")
    ap.add_argument("--clone-epochs", type=int, default=100)
    args = ap.parse_args()
    if args.append_to and (args.mode!="train" or args.weights or args.decision_interval):
        ap.error("Append programs when starting a new handoff training run")
    if min(args.worlds,args.updates,args.horizon,args.target_loops) < 1 or args.jitter_mm < 0 or args.clone_epochs < 0:
        ap.error("Expected positive simulation durations and a nonnegative disturbance")
    if args.decision_interval < 0 or args.decision_interval and (args.compare_options or args.mode != "train"):
        ap.error("The within-handoff interval applies to ordinary PPO training; evaluation reads its checkpoint")
    if min(args.first_landings,args.linked_candidates) < 0 or (args.first_landings or args.linked_candidates or args.dorsal_timing_search or args.catch_spool_limits or args.return_timing_search) and not args.forecast_programs:
        ap.error("Dorsal timing search requires program forecasts")
    if args.without_forecast and (args.forecast_programs or args.mode != "evaluate"):
        ap.error("Choose a single evaluation forecast mode")
    if args.forecast_programs and args.mode != "evaluate":
        ap.error("Use the long-loop curriculum trainer for PPO with screened strokes")
    if args.world_offset < 0 or args.mode == "train" and (args.world_offset or args.without_policy_scores):
        ap.error("A nonnegative reset offset and the scoring ablation apply to evaluation only")
    if not np.isfinite(args.max_logit_correction) or args.max_logit_correction < 0:
        ap.error("The learned logit correction limit must be nonnegative")
    if args.without_ppo_adjustment and (args.mode != "evaluate" or args.without_policy_scores):
        ap.error("Choose a single evaluation ablation")
    args.output.mkdir(exist_ok=True, parents=True)
    torch = load_torch(ROOT.parents[1]/"newton_f/.venv/lib/python3.12/site-packages")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ck = torch.load(args.weights,map_location="cpu",weights_only=True) if args.weights else None
    origins, centers = None, None
    if args.all_training_origins:
        if args.mode!="evaluate" or not ck or args.world_offset:
            ap.error("Measuring all training origins requires a frozen policy without a world offset")
        origins,centers=training_origins(ck['sources'])
        args.worlds,args.jitter_mm=len(origins),0.
    task = task_for(args.worlds)
    if args.mode == "evaluate":
        if not ck or ck.get("format") != FORMAT:
            ap.error("Supply the frozen handoff option policy weights")
        book = {k:v.numpy() for k,v in ck["catalogue"].items()}
        net = policy(torch, book)
        net.anchor(ck.get("max_logit_correction", 0.0))
        net.load_state_dict(ck["policy"])
        if args.without_ppo_adjustment:
            if net.prior is None:
                ap.error("This checkpoint has no frozen imitation component")
            net.max_correction = 0.0
        if args.without_policy_scores:
            net.prior = None
            with torch.no_grad():
                net.score.weight.zero_()
                net.score.bias.zero_()
        forecast = None
        if not args.without_forecast and (args.forecast_programs or ck.get("forecast_programs",False)):
            from coin_winch_program_forecast import ProgramForecast
            forecast = ProgramForecast(book, args.dorsal_timing_search or ck.get("dorsal_timing_search",False),
                                       args.catch_spool_limits or ck.get("catch_spool_limits",False),
                                       args.return_timing_search or ck.get("return_timing_search",False),
                                       args.linked_candidates or ck.get("linked_candidates",0),
                                       args.sense_initial_pinch or ck.get("sense_initial_pinch",False),
                                       args.first_landings or ck.get("first_landings",0))
        _, report = episode(torch,net,book,task,args.seed,args.jitter_mm,args.horizon,args.target_loops,False,
                            record=args.output if args.record else None, offset_world=args.world_offset, center_mm=centers,
                            decision_interval=ck.get("decision_interval", 0), forecast=forecast,
                            sense_initial_pinch=args.sense_initial_pinch or ck.get("sense_initial_pinch",False))
        if origins is not None:
            report.update(reset_origins=origins,reset_center_mm=centers.tolist(),sampling='all unique coin translations in training catalogue',weights=str(args.weights))
        report["sense_initial_pinch"] = args.sense_initial_pinch or ck.get("sense_initial_pinch",False)
        report["linked_candidates"] = forecast.linked_candidates if forecast else 0
        report["first_landings"] = forecast.first_landings if forecast else 0
        report["return_timing_search"] = bool(forecast and forecast.return_timing)
        report["catch_spool_limits"] = bool(forecast and forecast.catch_limits)
        report["dorsal_timing_search"] = bool(forecast and forecast.dorsal_timing)
        report["online_program_forecast"] = forecast is not None
        report["decision_interval"] = ck.get("decision_interval", 0)
        report["learned_scores"] = not args.without_policy_scores
        report["without_ppo_adjustment"] = args.without_ppo_adjustment
        write(args.output/"evaluation.json",report)
        return
    if not args.guides:
        ap.error("Training requires physically recorded tendon strokes")
    original = torch.load(args.append_to,map_location="cpu",weights_only=True) if args.append_to else None
    if ck and ck.get('practice_base') and args.practice_additions:
        original = torch.load(ck['practice_base'],map_location="cpu",weights_only=True)
    if args.practice_additions and original is None:
        ap.error("Practice additions require an existing library or a checkpoint trained in this mode")
    if ck and bool(ck.get('practice_base')) != args.practice_additions:
        ap.error("Resume with the original boundary sampling setting")
    book, boundaries, sources = catalogue(torch,args.guides,args.decision_interval,
                                           original if args.practice_additions else None)
    if args.practice_additions and not boundaries:
        ap.error("The new guides must include a verified handoff before the end")
    net = policy(torch,book)
    opt = torch.optim.Adam(net.parameters(),lr=0.0006)
    outcomes = None
    if args.compare_options:
        from coin_winch_option_outcomes import OptionOutcomes
        outcomes = OptionOutcomes(book, boundaries, args.seed, args.jitter_mm, sense_initial_pinch=args.sense_initial_pinch)
    if ck:
        if ck["format"] != FORMAT or ck["sources"] != sources or ck["seed"] != args.seed:
            ap.error("The resumed run must use the same physical strokes and training seed")
        if args.sense_initial_pinch != ck.get("sense_initial_pinch",False):
            ap.error("Resume with the original initial pinch observation setting")
        if args.decision_interval != ck.get("decision_interval", 0):
            ap.error("Resuming requires the original within-handoff decision interval")
        if args.max_logit_correction != ck.get("max_logit_correction", 0.0):
            ap.error("Resuming requires the original score correction limit")
        net.anchor(args.max_logit_correction)
        net.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
        rng.bit_generator.state = json.loads(ck["rng_json"])
        history = json.loads(ck["history_json"])
        if args.compare_options != ("outcomes" in ck):
            ap.error("Resuming requires the same physical option comparison setting")
        if outcomes is not None:
            outcomes.load(ck["outcomes"])
    elif args.append_to:
        if original.get('max_logit_correction') != args.max_logit_correction:
            ap.error('Preserve the anchored PPO correction scale while appending programs')
        append_programs(torch,net,book,sources,original,args.clone_epochs)
        opt = torch.optim.Adam((v for v in net.parameters() if v.requires_grad),lr=.0006)
        history = []
    else:
        history = []
        labels = book.get("clone_labels", np.arange(len(book["phase"])))
        target = torch.from_numpy(labels)
        x = torch.from_numpy(observations(book.get("clone_observations", book["entry"]), book["phase"][labels]))
        for _ in range(args.clone_epochs):
            dist, _ = net(x)
            loss = -dist.log_prob(target).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if args.max_logit_correction:
            net.anchor(args.max_logit_correction)
            opt = torch.optim.Adam((v for v in net.parameters() if v.requires_grad), lr=0.0006)
    tensors = {k:torch.from_numpy(v) for k,v in book.items()}
    def save(step):
        save_checkpoint(torch,dict(format=FORMAT,policy=net.state_dict(),catalogue=tensors,sources=sources,
                                   **({"practice_base":str(args.append_to or ck['practice_base'])} if args.practice_additions else {}),
                                   sense_initial_pinch=args.sense_initial_pinch,decision_interval=args.decision_interval,max_logit_correction=args.max_logit_correction,seed=args.seed,optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                                   **({"outcomes": outcomes.state(torch)} if outcomes is not None else {}),
                                   rng_json=json.dumps(rng.bit_generator.state),history_json=json.dumps(history)),
                        args.output/f"ppo_{step:04d}.pt")
    if not ck:
        save(0)
    for i in range(len(history)+1,args.updates+1):
        boundary = boundaries[int(rng.integers(len(boundaries)))] if i % 3 == 0 else None
        ctrl, info = episode(torch,net,book,task,int(rng.integers(2**30)),args.jitter_mm,args.horizon,
                             args.target_loops,True,boundary,decision_interval=args.decision_interval,sense_initial_pinch=args.sense_initial_pinch)
        info["update"] = i
        ctrl.update(opt,rng)
        if outcomes is not None:
            teacher_rng = np.random.default_rng([args.seed, i, 911])
            info["comparisons"] = [outcomes.measure(outcomes.origin(i, branch, teacher_rng)) for branch in range(2)]
            outcomes.fit(torch, net, opt, teacher_rng)
        history.append(info)
        if i % 8 == 0 or i == args.updates:
            save(i)
            write(args.output/"training.json",history)
            print(i, info, flush=True)


if __name__ == "__main__":
    main()
