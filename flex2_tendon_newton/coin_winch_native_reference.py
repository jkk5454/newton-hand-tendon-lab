"""Original-start native handoff reference and trainable differential spool corrections."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load_reference(folder,labels,*,include_departure=False):
    folder=Path(folder)
    evidence=json.loads((folder/'evaluation.json').read_text())
    audit=json.loads((folder/'audit.json').read_text())
    if (evidence['physics']['solver']!='SolverXPBD' or evidence['initializations_per_trial']!=1 or
            evidence['max_applied_coin_force'] or evidence['max_direct_servo_force']):
        raise ValueError('Expected an original-start, freely integrated XPBD training witness')
    events=audit['events']
    if [v['event'] for v in events[:2]]!=['initial_FF_MF','out_MF_RF']:
        raise ValueError('The native reference must certify the initial grip and the first transfer')
    with np.load(folder/'rollout.npz') as z:
        if z['cable_labels'].tolist()!=labels:
            raise ValueError('Mismatched native reference winches')
        tape=z['motor_m'].copy()
    if not np.isfinite(tape).all() or len(tape)<events[1]['frame']:
        raise ValueError('Incomplete native reference')
    end=events[0]['frame']
    phases=(tape[:end],tape[end:])
    if include_departure:
        catch=events[1]['frame']
        if len(tape)<=catch:raise ValueError('The handoff recording must include the subsequent winch motion')
        phases+= (tape[catch:],)
    return phases


def handoff_command(reference, stages, age, raw_delta, previous, max_travel, receiver_cables, residual, command, speed, *, departure_offset=None, wide_clock_worlds=None):
    """Use continuous policy residuals, with the reference phase starting anew on a measured catch."""
    for stage,segment in enumerate(reference):
        ids=np.flatnonzero(stages==stage)
        if not len(ids):continue
        time=np.clip(age[ids],0.,len(segment)-1)
        left=time.astype(int)
        right=np.minimum(left+1,len(segment)-1)
        target=segment[left].astype(float)+(time-left)[:,None]*(segment[right]-segment[left])
        a=np.tanh(raw_delta[ids])
        # The initial pinch is sensitive to submillimetre preparation. Allow larger corrections during receipt.
        authority=.0007 if stage==0 else (.0015+.0045*np.clip((time-21)/7.,0.,1.))[:,None]
        if stage==2:
            target+=departure_offset[ids]
            authority=(.006+.012*np.minimum(time/5.,1.))[:,None]
        pair=authority*a[:,:19]
        target+=np.stack((pair,-pair),axis=2).reshape(len(ids),38)
        # Record the actual neural differential correction in the next observation.
        residual[ids]=pair
        if a.shape[1]==23 and stage==1:
            for j,mask in enumerate(receiver_cables):
                target[:,mask]+=(.002*a[:,21+j])[:,None]
        # At zero residual the original measured step remains reachable, even across a fast recoil.
        slew=2.*max_travel*np.exp(1.5*np.minimum(a[:,20],0.))
        command[ids]=np.clip(previous[ids]+np.clip(target-previous[ids],-slew[:,None],slew[:,None]),-max_travel,max_travel)
        speed[ids]=np.exp(.12*a[:,19])
        if stage == 1 and wide_clock_worlds is not None:
            selected = wide_clock_worlds[ids]
            speed[ids[selected]] = 1. + .70 * a[selected, 19]
    return command,speed


def early_wrist_reels(command, residual, pairs, delta, age, active, range_mm, max_travel):
    """Increase first-beat wrist correction while keeping both antagonists within their stroke."""
    reference_authority = .0015 + .0045*np.clip((age-21.)/7.,0.,1.)
    requested_authority = range_mm*.001*np.clip((age+1.)/5.,0.,1.)
    extra = np.maximum(0., requested_authority-reference_authority)*active
    demand = extra[:,None]*np.tanh(delta[:,pairs])
    flex,extend = 2*pairs,2*pairs+1
    lower = np.maximum(-max_travel-command[:,flex],command[:,extend]-max_travel)
    upper = np.minimum(max_travel-command[:,flex],command[:,extend]+max_travel)
    actual = np.clip(demand,lower,upper)*active[:,None]
    command[:,flex] += actual
    command[:,extend] -= actual
    residual[:,pairs] += actual
    return actual


DEPARTURE_RADII_MM=(.002,.006,.02,.06,.15,.4)


def departure_radius(history):
    """Advance the near-origin curriculum after two successful groups of four perturbed physical starts."""
    recent=[h['native_departure_rehearsal'] for h in history if 'native_departure_rehearsal' in h]
    if not recent:return DEPARTURE_RADII_MM[0]
    radius=recent[-1]['perturbation_radius_mm']
    if len(recent)>=2 and all(h['perturbation_radius_mm']==radius and h['perturbed_first']>=3 for h in recent[-2:]):
        return DEPARTURE_RADII_MM[min(DEPARTURE_RADII_MM.index(radius)+1,len(DEPARTURE_RADII_MM)-1)]
    return radius


def departure_starts(origin,worlds,radius,seed):
    offsets=np.tile(origin,(worlds,1)).astype(float)
    ids=np.flatnonzero(np.arange(worlds)%4==3)
    rng=np.random.default_rng(seed)
    direction=rng.normal(size=(len(ids),3))
    direction/=np.linalg.norm(direction,axis=1)[:,None]
    offsets[ids]+=direction*(rng.uniform(.6,1.,len(ids))*radius)[:,None]*np.array([1.,1.,.25])
    return offsets,ids


def ring_arc_fraction(points,coin):
    """Closest point along the three measured RF centerline segments, from MCP to tip."""
    direction=np.diff(points,axis=1)
    length=np.linalg.norm(direction,axis=2)
    from_start=coin[:,None,:]-points[:,:-1]
    scale=np.maximum(length**2,1.e-12)
    u=np.clip((from_start*direction).sum(axis=2)/scale,0.,1.)
    nearest=np.linalg.norm(from_start-u[:,:,None]*direction,axis=2).argmin(axis=1)
    arc=np.cumsum(length,axis=1)-length+u*length
    return arc[np.arange(len(points)),nearest]/np.maximum(length.sum(axis=1),1.e-8)


def entry_quality(fraction,clearance):
    """Broad receiving region suggested by the predecessor's uninterrupted two-beat trials."""
    lane_error=np.maximum.reduce((.25-fraction,fraction-.55,np.zeros_like(fraction)))
    height_error=np.maximum.reduce((7.-clearance,clearance-22.,np.zeros_like(clearance)))
    return np.exp(-(lane_error/.18)**2-(height_error/9.)**2)


class OpeningTrace:
    """Palm-frame measurements during the first 0.4 seconds of a certified native roll."""

    horizon = 12
    width = 8

    def __init__(self, folder):
        from scipy.spatial.transform import Rotation

        with np.load(folder / 'rollout.npz') as z:
            pose = z['initial_body_q']
            labels = [name.rsplit('/', 1)[-1] for name in z['body_labels'].tolist()]
        palm, coin = (labels.index(name) for name in ('WR2_Link', 'training_coin'))
        local = Rotation.from_quat(pose[palm, 3:]).inv()
        center = 1000. * local.apply(pose[coin, :3] - pose[palm, :3])
        axis = local.apply(Rotation.from_quat(pose[coin, 3:]).apply([0., 0., 1.]))
        rows = json.loads((folder / 'frames.json').read_text())[:self.horizon]
        if [row['frame'] for row in rows] != list(range(1, self.horizon + 1)):
            raise ValueError('The opening reference must cover consecutive frames from rest')
        self.samples = np.asarray([[*center, *axis, 0., 0.], *[
            [*r['center_palm_mm'], *r['axis_palm'], r['negative_N'][0], r['positive_N'][1]] for r in rows]])

    def error(self, frame, counts, pose, forces):
        """Signed measurement error available after the current frame, before the next command."""
        result = np.zeros((len(counts), self.width))
        if not 0 <= frame <= self.horizon:
            return result
        active = counts < 2
        target = self.samples[frame]
        result[active, :6] = (pose[active] - target[:6]) / [.75, .75, .75, .08, .08, .08]
        result[active, 6:] = np.log1p(forces[active] / .05) - np.log1p(target[6:] / .05)
        return np.clip(result, -8., 8.)

    def read(self, task, counts):
        from coin_pinch_bridge import measurements

        e = task.env
        if task.frame:
            pose = e.s[:, 0, :6]
        else:
            center, axis = measurements(e)
            pose = np.column_stack((1000. * center, axis))
        return self.error(task.frame, counts, pose, np.column_stack((e.negative[:, 0], e.positive[:, 1])))

    @staticmethod
    def cost(error):
        # A bounded cost at fixed opening times leaves the physical handoff as the higher reward.
        return (.30 * np.tanh(np.linalg.norm(error[:, :3], axis=1) / 2.)
                + .18 * np.tanh(np.linalg.norm(error[:, 3:6], axis=1) / 2.)
                + .12 * np.tanh(np.linalg.norm(error[:, 6:], axis=1)))


class RingPivot:
    """Credit a second-beat dorsal roll while RF bears the coin and the outgoing MF has released it."""

    def __init__(self, worlds):
        self.count = np.full(worlds, -1)
        self.motion = np.zeros((worlds, 2))
        self.high = np.zeros(worlds)
        self.worst_depth = np.zeros(worlds)
        self.total = np.zeros((worlds, 2))

    def step(self, counts, second, crossed, valid, old_depth, depth, load, touch, roll_rad, indexward_mm):
        entering = self.count != counts
        self.motion[entering] = 0.
        self.high[entering] = self.worst_depth[entering] = 0.
        self.count = counts.copy()
        launch = second & ~crossed & valid
        supported = (launch & (old_depth <= 0.) & (depth <= 0.))[:, None] & ((load & 4) != 0) & ((touch & 2) == 0)
        self.motion[:, 0] += np.rad2deg((supported * roll_rad).sum(axis=1))
        self.motion[:, 1] -= (supported * indexward_mm).sum(axis=1)
        score = np.clip(np.minimum(self.motion[:, 0]/50., self.motion[:, 1]/8.), 0., 1.)
        gain = 3.*np.maximum(score - self.high, 0.)
        self.high = np.maximum(self.high, score)
        # Penalize new loss of dorsal clearance during launch. Later seating is allowed after crossing.
        lost = np.where(launch, np.clip((depth+3.)/12., 0., 1.), 0.)
        cost = 2.*np.maximum(lost - self.worst_depth, 0.)
        self.worst_depth = np.maximum(self.worst_depth, lost)
        self.total += np.column_stack((gain,cost))
        return gain-cost
