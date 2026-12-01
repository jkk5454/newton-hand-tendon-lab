"""Let the actor retain the finger reel targets that first carry the disk on opposing faces."""
import numpy as np


def retain_middle_strokes(command, previous, channels, enabled, action):
    """Blend the six MF strokes toward their last physical command during loaded handoff."""
    worlds=np.flatnonzero(enabled)
    changed=np.zeros(len(command))
    if len(worlds):
        indices=np.ix_(worlds,channels)
        base=command[indices]
        fraction=np.clip(2.*np.tanh(action[worlds]),0.,1.)
        update=fraction[:,None]*(previous[indices]-base)
        command[indices]=base+update
        changed[worlds]=1000.*np.max(np.abs(command[indices]-base),axis=1)
    return changed


def ring_approach(command, pair_ids, delta, age_from_grip, active, extra_m, limit_m):
    """Let PPO position RF through its three differential tendon pairs after FF/MF take load."""
    flex, extend = 2*pair_ids, 2*pair_ids+1
    amplitude = extra_m * np.clip((age_from_grip+1.)/5., 0., 1.) * active
    requested = amplitude[:,None] * np.tanh(delta[:,pair_ids])
    # Preserve differential travel when either antagonist reaches its stop.
    lower = np.maximum(-limit_m-command[:,flex], command[:,extend]-limit_m)
    upper = np.minimum(limit_m-command[:,flex], command[:,extend]+limit_m)
    actual = np.clip(requested, lower, upper)
    command[:,flex] += actual
    command[:,extend] -= actual
    return actual


class PinchReelHold:
    def __init__(self, labels, worlds):
        self.channels = np.flatnonzero([s.startswith(('FF','MF')) for s in labels])
        if len(self.channels) != 12:
            raise ValueError('Expected six antagonistic reel pairs on the index and middle fingers')
        self.target = np.zeros((worlds, len(self.channels)), dtype=np.float32)
        self.start_frame = np.full(worlds, -1)
        self.last_mix = np.zeros(worlds)

    def reset(self):
        self.start_frame.fill(-1)
        self.last_mix.fill(0.)

    def observe(self, frame, stages, previous):
        active = (self.start_frame >= 0) & (stages <= 1)
        age = np.where(active, (frame-self.start_frame)/8., 0.)
        difference = (self.target-previous[:,self.channels])/.03
        return np.column_stack((active, age, self.last_mix*active, difference*active[:,None]))

    def apply(self, frame, stages, active, shared, opposed, previous, command, policy_mix):
        eligible = active & (stages <= 1)
        self.start_frame[~eligible] = -1
        capture = eligible & (self.start_frame < 0) & (shared >= .125) & (opposed >= .012)
        self.start_frame[capture] = frame
        self.target[capture] = previous[np.ix_(capture, self.channels)]
        latched = eligible & (self.start_frame >= 0)
        # The action can release immediately. The initial prior lasts four frames, then fades through frame 12.
        age = frame - self.start_frame
        prior = np.clip((12.-age)/8., 0., 1.)
        mix = np.where(latched, np.clip(policy_mix+prior,0.,1.), 0.)
        current = command[:,self.channels]
        command[:,self.channels] = current + mix[:,None]*(self.target-current)
        self.last_mix = mix


class MiddlePivotCurl:
    """Let PPO phase and blend a measured middle PIP/DIP tendon excursion after the donor grip."""
    def __init__(self, labels, worlds, archive):
        with np.load(archive, allow_pickle=False) as data:
            self.channels=np.array([labels.index(name) for name in data['cable_labels'].tolist()])
            self.path=data['stroke_delta_m'].copy()
            if (data['cable_labels'].tolist()!=['MF2_MF1_flex','MF2_MF1_extend']
                    or self.path.ndim!=2 or self.path.shape[1]!=2 or len(self.path)<2
                    or not np.isfinite(self.path).all() or np.any(self.path[0]) or data['sample_hz'].item()!=30.):
                raise ValueError('Expected the measured relative 30 Hz middle tendon pair')
        self.origin=np.zeros((worlds,2))
        self.beat=np.full(worlds,-1)
        self.phase=np.zeros(worlds)
        self.mix=np.zeros(worlds)

    def reset(self):
        self.beat.fill(-1)
        self.phase.fill(0.)
        self.mix.fill(0.)

    def observe(self, count, stage, previous):
        engaged=(stage==1)&(self.beat==count)
        return np.column_stack((self.phase/(len(self.path)-1),self.mix,
                                (self.origin-previous[:,self.channels])/.03))*engaged[:,None]

    def apply(self, count, stage, active, previous, command, action, limit_m):
        engaged=active & (stage==1)
        entering=engaged & (self.beat!=count)
        self.beat[~engaged]=-1
        self.beat[engaged]=count[engaged]
        self.phase[entering | ~engaged]=0.
        self.origin[entering]=previous[np.ix_(entering,self.channels)]
        last=len(self.path)-1
        speed=np.exp(np.log(2.)*np.tanh(action[:,1]))
        self.phase=np.minimum(last+3.,self.phase+speed*engaged)
        sample=np.minimum(self.phase,last)
        lo=sample.astype(int)
        excursion=self.path[lo]+(sample-lo)[:,None]*(self.path[np.minimum(lo+1,last)]-self.path[lo])
        fade=np.clip((last+3.-self.phase)/3.,0.,1.)
        self.mix=engaged*fade*np.clip(.7+np.tanh(action[:,0]),0.,1.)
        current=command[:,self.channels]
        shifted=current+self.mix[:,None]*(self.origin+excursion-current)
        command[:,self.channels]=np.clip(shifted,-limit_m,limit_m)
