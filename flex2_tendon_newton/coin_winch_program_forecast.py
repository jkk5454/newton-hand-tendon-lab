"""Screen a frozen PPO's tendon programs in scratch dynamics before choosing in the live hand."""

import numpy as np

from coin_winch_cycle import restore, task_for
from coin_winch_motion_search import Progress


def catch_strokes(task, progress, action, limits_mm):
    """Limit reel motion on the two receiving digits while the turned disk enters their grip."""
    if not np.any(limits_mm):
        return action
    e = task.env
    center, axis = e.s[:, 0, :3], e.s[:, 0, 3:6]
    receiving = ((progress.stage == 2) & progress.cross & (np.sum(progress.face*axis,axis=1) < -.65)
                 & (progress.origin[:, 1] - center[:, 1] >= 7) & (limits_mm > 0))
    if not receiving.any():
        return action
    base = task.commands(np.zeros_like(action),limit=False).reshape(e.n,19,2)
    wanted = task.commands(action).reshape(e.n,19,2)
    prev = task.prev.reshape(e.n,19,2)
    dt_limit = limits_mm[:,None,None] * .001
    target = prev + np.clip(wanted-prev,-dt_limit,dt_limit)
    offsets = (target-base) / (task.action_mm*.001)
    diff = .5*(offsets[:,:,0]-offsets[:,:,1])
    common = .5*(offsets[:,:,0]+offsets[:,:,1])
    axes = np.array([a.startswith(('RF','LF')) for a,_ in e.pairs])
    mask = receiving[:,None] & axes
    moved = action.copy()
    moved[:,:19] = np.where(mask,np.clip(diff,-1,1),action[:,:19])
    moved[:,19:] = np.where(mask,np.clip(common,-1,1),action[:,19:])
    return moved


class ProgramForecast:
    def __init__(self, book, dorsal_timing=False, catch_limits=False, return_timing=False, linked_candidates=0, sense_initial_pinch=False, first_landings=0):
        self.book = book
        self.scratch = {}
        self.dorsal_timing = dorsal_timing
        self.profiles = {}
        self.catch_limits = catch_limits
        self.return_timing = return_timing
        self.sense_initial_pinch = sense_initial_pinch
        self.linked_candidates = linked_candidates
        self.first_landings = first_landings
        self.linked_tests = self.linked_passes = 0
        self.follower = None

    def viable_continuations(self, receptions, limit):
        """Test distinct physical landings for an actual next transfer in a second scratch batch."""
        if len(receptions) < 2:
            return set()
        if self.follower is None:
            self.follower = ProgramForecast(self.book, self.dorsal_timing, self.catch_limits, self.return_timing)
            self.received = task_for(1)
            self.received.reset(0)
        keys = list(receptions)
        features = np.stack([receptions[k][1] for k in keys])
        # Start at the earliest catch, then cover separated coin positions and orientations.
        remaining = np.ones(len(keys), bool)
        nearest = np.full(len(keys), np.inf)
        index = 0
        qualified = set()
        for _ in range(min(len(keys), limit)):
            saved, _ = receptions[keys[index]]
            stage = Progress(self.received)
            restore(self.received, stage, saved)
            _, viable = self.follower.mask(self.received, stage, 0)
            self.linked_tests += 1
            if viable:
                qualified.add(keys[index])
                self.linked_passes += 1
            remaining[index] = False
            nearest = np.minimum(nearest, np.linalg.norm(features-features[index], axis=1))
            if not remaining.any() or nearest[remaining].max() < 1e-7:
                break
            index = int(np.argmax(np.where(remaining, nearest, -1)))
        return qualified

    def mask(self, task, progress, world, on_landing=None, vary_first_roll=False, on_midpoint=None,
             adjacent_programs=()):
        book = self.book
        count = int(progress.count[world])
        phase = int(progress.stage[world])
        # A first dorsal catch is useful if this exact middle/ring pinch can
        # subsequently roll into ring/little contact without resetting the coin.
        continuations_to_check = self.linked_candidates if phase >= 2 else 0
        if phase == 1 or (phase == 0 and not self.sense_initial_pinch):
            continuations_to_check = self.first_landings
        programs = np.flatnonzero(book['phase'] == phase)
        if len(adjacent_programs):
            programs = np.r_[programs,adjacent_programs]
        # An early receiver can meet the coin before the demonstrated program's nominal beat.
        # Retain the original time law as the first candidate for every program.
        timings = [(0,1.,0.)]
        if vary_first_roll and phase in (0,1):
            timings += [(0,.85,0.),(0,1.15,0.),(2,1.,0.)]
        if self.dorsal_timing and phase == 2:
            timings += [(0,.75,0.),(0,1.25,0.),(3,1.,0.),(6,1.,0.),(3,.875,0.),(3,1.125,0.)]
        if self.return_timing and phase >= 3:
            # The ulnar grip may persist for fewer frames than the original handoff.
            # Both a slower unloading segment and an earlier receiving stroke are available.
            timings += [(0,.5,0.),(0,.75,0.),(0,1.25,0.),(2,1.,0.),(5,1.,0.)]
        if self.catch_limits and phase == 2:
            timings += [(0,1.,.8),(0,1.,2.),(3,1.,.8),(0,.75,1.5)]
        ids = np.repeat(programs,len(timings))
        shift, rates, limits = np.tile(timings,(len(programs),1)).T
        n = len(ids)
        if n not in self.scratch:
            self.scratch[n] = task_for(n)
            self.scratch[n].reset(0)
        batch = self.scratch[n]
        candidate = Progress(batch)
        saved = (task.frame, task.capture_rollin(world), {k:v[world:world+1].copy() for k,v in vars(progress).items()})
        restore(batch, candidate, saved)
        starts = np.minimum(task.frame-progress.last[world], np.maximum(0,book['length'][ids]-6))
        if len(adjacent_programs):
            ahead = book['phase'][ids] == phase%7+1
            previous = (book['phase'][ids]!=phase)&~ahead
            # Start an approaching receiver at the beginning of its stroke. For a donor
            # that still carries the coin, try the last eight frames of its loaded stroke.
            starts = np.where(ahead,0,np.where(previous,np.maximum(0,book['length'][ids]-8),starts))
        starts = np.minimum(starts + shift.astype(int),np.maximum(0, book['length'][ids]-6))
        if 'entry_shift' in book:
            starts = np.minimum(starts + book['entry_shift'][ids],np.maximum(0,book['length'][ids]-6))
            rates *= book['playback'][ids]
        remaining = np.ceil((book['length'][ids] + 6 - starts) / rates).astype(int)
        live = np.ones(n, bool)
        landed, best = np.zeros(n, bool), np.full(n,-1e6)
        receptions = {}
        for i in range(int(remaining.max())):
            previous_count = candidate.count.copy() if on_landing is not None else None
            k = book['start'][ids] + np.minimum(starts+(rates*i).astype(int),book['length'][ids]-1)
            batch.policy_frame = book['posture'][k]
            action = catch_strokes(batch,candidate,book['actions'][k],limits)
            if live.all():
                batch.step(action)
            else:
                batch.step_spools(batch.commands(action),active_worlds=np.flatnonzero(live))
            shape = candidate.step(batch)
            safe = live & candidate.valid
            if on_midpoint is not None and i+1 in (6,16,32,48):
                surviving = np.flatnonzero(safe & (candidate.count==count))
                if len(surviving):
                    on_midpoint(batch,candidate,surviving,ids,starts,rates,i+1,shape)
            fresh = safe & (candidate.count >= max(1 if self.sense_initial_pinch else 2, count+1))
            if on_landing is not None:
                for j in np.flatnonzero(safe & (candidate.count > previous_count)):
                    on_landing(batch,candidate,j,int(ids[j]),int(starts[j]),float(rates[j]),i+1)
            if continuations_to_check:
                for j in np.flatnonzero(fresh):
                    physical = (batch.frame, batch.capture_rollin(j),
                                {key:v[j:j+1].copy() for key,v in vars(candidate).items()})
                    signal = batch.env.s[j,0]
                    # Millimetres and scaled face normal, expressed in the instantaneous palm frame.
                    features = np.r_[signal[:3], 8*signal[3:6], candidate.signed[j]]
                    receptions[j] = physical, features
            landed |= fresh
            best = np.where(safe, np.maximum(best, 120*(candidate.count-count) + shape + .25*i), best)
            live = safe & ~landed & (i+1 < remaining)
            if not live.any():
                break
        # Reduce to a program action for the neural policy. A confirmed reception always wins.
        continuations = self.viable_continuations(receptions, continuations_to_check) if receptions else set()
        if continuations:
            landed[:] = False
            landed[list(continuations)] = True
        quality = best + 1e6 * landed
        per_program = quality.reshape(len(programs),-1).argmax(axis=1)
        # Keep the least-modified timing among equally viable receivings.
        wins = landed.reshape(len(programs),-1)
        per_program = np.where(wins.any(axis=1), wins.argmax(axis=1), per_program)
        index = np.arange(len(programs))*len(timings) + per_program
        self.profiles[world] = {int(ids[k]):(int(starts[k]),float(rates[k]),float(limits[k])) for k in index}
        ids,landed,best = ids[index],landed[index],best[index]
        eligible = np.zeros(len(book['phase']), bool)
        if landed.any():
            eligible[ids[landed]] = True
        else:
            eligible[ids[np.argsort(-best,kind='stable')[:4]]] = True
        return eligible, int(landed.sum())
