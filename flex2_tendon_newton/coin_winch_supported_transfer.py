"""Reward new receiver approach and signed roll specifically during measured pivot support."""
import numpy as np
from scipy.spatial.transform import Rotation


def signed_roll(before,after):
    """Signed rotation of the disk normal about the palm's longitudinal x axis, in radians."""
    a,b=before[:,1:],after[:,1:]
    valid=np.minimum(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))>=.5
    cross=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    return np.where(valid,np.arctan2(cross,np.sum(a*b,axis=1)),0.)


def dorsal_pivot_runs(rows):
    """Forward roll accumulated during continuous observed MF support, before the first RF touch."""
    if not rows or 'loop_measurement' not in rows[0]:
        return None
    series=[]
    for i,r in enumerate(rows):
        if i and r['loads'][2]>=.004:
            break
        series.append(r)
    axes=np.array([r['axis_palm'] for r in series])
    # A normal close to the palm x axis has an ill-defined projected angle. Break the run at such a sample.
    valid=np.linalg.norm(axes[:,1:],axis=1)>=.5
    angles=np.r_[0.,np.cumsum(np.rad2deg(signed_roll(axes[:-1],axes[1:])))]
    levels=np.array([r['loop_measurement']['palmar_depth_mm'] for r in series])
    loads=np.array([r['loads'][:3] for r in series])
    frames=np.array([r['frame'] for r in series])
    lane=np.array([r['center_palm_mm'][1] for r in series])
    pivot=valid & (levels<0.) & (loads[:,1]>=.012)
    report={}
    for name,mask in [('middle',pivot),('middle_after_index_release',pivot & (loads[:,0]<.004))]:
        start=None
        best=dict(start_frame=None,end_frame=None,forward_deg=0.,ringward_mm=0.)
        for i in range(len(mask)):
            if not mask[i]:
                start=None
                continue
            if start is None or frames[i]!=frames[i-1]+1:
                start=i
            forward=angles[i]-angles[start]
            if forward>best['forward_deg']:
                best=dict(start_frame=int(frames[start]),end_frame=int(frames[i]),forward_deg=float(forward),
                          ringward_mm=float(lane[start]-lane[i]))
        report[name]=best
    return report


def opposed_receiver_counts(signal):
    """Count simultaneous opposed face loads after the preceding finger has released."""
    pivot=signal[:,:,1:3]
    receiver=signal[:,:,2:4]
    released=signal[:,:,:2,0] < .004
    positive_pivot=(pivot[:,:,:,2]>=.012) & (receiver[:,:,:,1]>=.012)
    negative_pivot=(pivot[:,:,:,1]>=.012) & (receiver[:,:,:,2]>=.012)
    # Dimensions are world, dorsal beat (MF/RF or RF/LF), and positive face on the pivot.
    return np.stack(((released & negative_pivot).sum(0),(released & positive_pivot).sum(0)),axis=-1)


def receiver_contact_sequence(rows, stage=1):
    """Time the first receiver load and the subsequent shared support through the audited beat."""
    if stage not in (1, 2):
        raise ValueError('A dorsal handoff has stage 1 or 2')
    if len(rows) < 2 or 'loaded_bits' not in rows[1].get('loop_measurement', {}):
        return None
    # Row zero is the previous verified grip. Search the following continuous physical samples.
    after = rows[1:]
    samples = np.asarray([r['loop_measurement']['loaded_bits'] for r in after], dtype=np.int32)
    steps = samples.shape[1]
    ms = 1000. / (30. * steps)
    loads = samples.ravel()
    pivot, receiver = 1 << stage, 2 << stage
    arrivals = np.flatnonzero(loads & receiver)
    if not len(arrivals):
        return None
    first = int(arrivals[0])
    pair = (loads & (pivot | receiver)) == (pivot | receiver)
    simultaneous = np.flatnonzero(pair)
    def location(i):
        row = after[i // steps]
        depth = row['loop_measurement'].get('palmar_depth_mm')
        return dict(frame=int(row['frame']), substep=int(i % steps + 1),
                    end_frame_dorsal_clearance_mm=None if depth is None else -float(depth))
    # Include shared intervals that span a control-frame boundary.
    boundaries = np.flatnonzero(np.diff(np.r_[False, pair, False]))
    runs = boundaries[1::2] - boundaries[::2]
    result=dict(first_receiver=location(first), first_shared=location(simultaneous[0]) if len(simultaneous) else None,
                receiver_to_shared_ms=float((simultaneous[0]-first)*ms) if len(simultaneous) else None,
                observed_after_arrival_ms=float((len(loads)-first-1)*ms),
                longest_shared_ms=float(runs.max()*ms) if len(runs) else 0.,
                shared_substeps=int(len(simultaneous)), substeps_per_frame=int(steps))
    if 'released_opposed_face_counts' in after[0]['loop_measurement']:
        counts=np.array([r['loop_measurement']['released_opposed_face_counts'][stage-1] for r in after])
        dorsal=np.array([r['loop_measurement']['palmar_depth_mm']<0. for r in after])
        result['released_opposed_substeps']=dict(negative_pivot_positive_receiver=int(counts[:,0].sum()),
            positive_pivot_negative_receiver=int(counts[:,1].sum()),
            dorsal_frame_negative_pivot_positive_receiver=int(counts[dorsal,0].sum()),
            dorsal_frame_positive_pivot_negative_receiver=int(counts[dorsal,1].sum()))
    return result


def ring_arrival_timing(rows):
    """Locate the first loaded RF substep and the preceding unloaded interval after the audited grip."""
    if len(rows)<2 or 'loaded_bits' not in rows[0].get('loop_measurement',{}):
        return None
    records=[r['loop_measurement'] for r in rows]
    substeps=len(records[0]['loaded_bits'])
    active=np.asarray([m['loaded_bits'] for m in records],dtype=np.int32).ravel()
    contacts=np.asarray([m['contact_bits'] for m in records],dtype=np.int32).ravel()
    arrival=np.flatnonzero((active[substeps:]&4)!=0)
    if not len(arrival):
        return None
    i=int(substeps+arrival[0])
    before=np.flatnonzero((contacts[:i]&63)!=0)
    # If the grip frame contained no qualifying substep, the available interval is a lower bound.
    gap=i-(int(before[-1])+1 if len(before) else 0)
    window=active[i//substeps*substeps:(i//substeps+1)*substeps]
    return dict(frame=rows[i//substeps]['frame'],substep=i%substeps+1,substeps_per_frame=substeps,
                no_hand_above_4mN_before_ms=1000.*gap/(30.*substeps),gap_lower_bound=not len(before),
                middle_loaded_on_arrival=bool(active[i]&2),ring_loaded_substeps_in_frame=int(((window&4)!=0).sum()),
                simultaneous_middle_ring_substeps_in_frame=int(((window&6)==6).sum()))


class DorsalSideCost:
    """Charge once for new depth below the dorsal fingers and roll in the palmar direction."""
    def __init__(self, worlds):
        self.count = np.full(worlds, -1)
        self.worst = np.zeros((worlds, 2))
        self.total = np.zeros_like(self.worst)

    def step(self, count, stages, palm_depth_mm, angle_rad, alive):
        # Both successful reference transfers keep the center >=10 mm above the proximal shafts.
        # Allow 2 mm of additional seating and 15 degrees of counter-rotation to prepare the toss.
        depth = np.clip((palm_depth_mm + 8.) / 20., 0., 1.)
        reverse = np.clip((-np.rad2deg(angle_rad) - 15.) / 135., 0., 1.)
        active = alive & (stages == 1) & np.isfinite(depth) & np.isfinite(reverse)
        error = np.column_stack((depth, reverse)) * np.array([3., 2.])
        self.worst[self.count != count] = 0.
        self.count = count.copy()
        cost = np.where(active[:, None], np.maximum(0., error - self.worst), 0.)
        self.worst += cost
        self.total += cost
        return cost.sum(axis=1)


def disk_from_shaft(poses,ids,stage,digits):
    """World displacement from a finger's nearest shaft point to the disk center, in metres."""
    chain_ids=np.array([[ids[digit+link] for link in ('3_Link','2_Link','1_Link','1_tip')] for digit in digits])
    chain=poses[np.arange(len(poses))[:,None],chain_ids[(stage==2).astype(int)],:3]
    disk=poses[:,ids['training_coin'],None,:3]-chain[:,:-1]
    segment=np.diff(chain,axis=1)
    fraction=np.clip((disk*segment).sum(2)/np.maximum((segment**2).sum(2),1.e-12),0.,1.)
    diff=disk-fraction[:,:,None]*segment
    near=np.argmin((diff**2).sum(2),axis=1)
    return diff[np.arange(len(poses)),near]


def pivot_relative_yz(poses,ids,stage):
    """Palm-frame lateral and dorsal offset (mm) from the nearest point on the pivot digit."""
    diff=disk_from_shaft(poses,ids,stage,('MF','RF'))
    local=Rotation.from_quat(poses[:,ids['WR2_Link'],3:]).inv().apply(diff)
    return 1000.*local[:,1:]


def receiver_face_coordinates(poses,ids,stage,parity):
    """Signed desired-face distance and radial distance of the two finger shafts, in millimetres."""
    normal=Rotation.from_quat(poses[:,ids['training_coin'],3:]).apply([0.,0.,1.])
    pivot_side=np.where((stage!=2)==(parity==1),1.,-1.)
    columns=[]
    for digits,side in ((('MF','RF'),pivot_side),(('RF','LF'),-pivot_side)):
        shaft=-1000.*disk_from_shaft(poses,ids,stage,digits)
        axial=(shaft*normal).sum(1)
        radial=np.linalg.norm(shaft-axial[:,None]*normal,axis=1)
        columns.extend([side*axial,radial])
    return np.column_stack(columns)*(stage<=2)[:,None]


def lower_rim_mm(ring_height_mm,axis_z,radius_mm,half_height_mm):
    """Projected lower rim height above the nearest ring centerline in palm coordinates."""
    axial=np.clip(np.abs(axis_z),0.,1.)
    return ring_height_mm-radius_mm*np.sqrt(1.-axial**2)-half_height_mm*axial


class ReleasedMiddleRoll:
    """Reward new forward roll on MF after FF unloads, while RF still has room to receive."""
    def __init__(self, worlds, *, substep_credit=False):
        self.beat = np.full(worlds, -1)
        self.angle = np.zeros(worlds)
        self.best = np.zeros(worlds)
        self.total = np.zeros(worlds)
        self.substep_credit = substep_credit
        self.tick_angle = np.zeros(worlds)
        self.tick_best = np.zeros(worlds)
        self.tick_total = np.zeros(worlds)
        self.frame_total = np.zeros(worlds)
        self.clean_forward_rad = np.zeros(worlds)

    def step(self, count, stage, dorsal, loaded, touched, turn, room_in_radii):
        entering = self.beat != count
        self.angle[entering] = 0.
        self.best[entering] = 0.
        self.tick_best[entering] = 0.
        self.tick_angle[entering] = 0.
        self.beat[:] = count
        supporting = ((loaded & 2) != 0) & ((touched & 1) == 0)
        cap = np.deg2rad(150.)
        eligible = dorsal * (stage == 1)
        room = np.clip(room_in_radii / 2., 0., 1.)
        # Attribute each new maximum to the contact on that solver tick, including peaks
        # followed by recoil before the next 30 Hz observation. Unloaded maxima also
        # advance the watermark, so regaining the same orientation cannot earn credit.
        steps = np.cumsum(turn, axis=1, dtype=np.float64) * (stage == 1)[:, None]
        cumulative = self.tick_angle[:, None] + steps
        peak = np.maximum.accumulate(np.clip(cumulative, 0., cap), axis=1)
        peak = np.maximum(self.tick_best[:, None], peak)
        increase = np.diff(peak, axis=1, prepend=self.tick_best[:, None])
        clean = (increase * supporting).sum(axis=1) * eligible
        tick_gain = (5. / cap) * clean * room
        self.tick_best[:] = peak[:, -1]
        self.tick_angle[:] = cumulative[:, -1]
        self.clean_forward_rad += clean
        self.tick_total += tick_gain
        # Track all physical rotation, so losing contact and unwinding cannot earn the same angle twice.
        self.angle += turn.sum(axis=1) * (stage == 1)
        progress = np.clip(self.angle, 0., cap)
        advance = np.maximum(0., progress - self.best)
        self.best = np.maximum(self.best, progress)
        supported_turn = np.maximum(0., (turn * supporting).sum(axis=1))
        gain = 5. * np.minimum(advance, supported_turn) / cap
        gain *= room * dorsal * (stage == 1)
        self.frame_total += gain
        if self.substep_credit:
            gain = tick_gain
        self.total += gain
        return gain


class HandoffContinuity:
    """Credit a clean shared catch and penalize the longest unsupported interval in each dorsal beat."""

    def __init__(self, worlds):
        self.count=np.full(worlds,-1)
        self.trailing=np.zeros(worlds,int)
        self.longest=np.zeros(worlds,int)
        self.best_shared=np.zeros(worlds)
        self.entry_y=np.zeros(worlds)
        self.best_crossing=np.zeros(worlds)
        self.totals=np.zeros((worlds,3))

    def step(self,count,stage,valid,crossed,dorsal,loaded,touched,opposing_N,dt,pivot_before=None,pivot_after=None,
             opposed_fraction=None):
        enter=count!=self.count
        self.trailing[enter]=self.longest[enter]=0
        self.best_shared[enter]=0.
        self.count=count.copy()
        active=valid & ((stage==1)|(stage==2))
        # The disk may lose all support on either side of a control-frame boundary.
        ticks=np.arange(1,loaded.shape[1]+1)
        no_hand=(touched & 127)==0
        previous=np.maximum.accumulate(np.where(no_hand,-self.trailing[:,None],ticks),axis=1)
        run=ticks-previous
        longest=np.maximum(self.longest,run.max(axis=1))
        def charge(steps):
            return 3.*np.clip((steps*dt-.010)/.090,0.,1.)
        cost=np.where(active,charge(longest)-charge(self.longest),0.)
        self.longest=np.where(active,longest,self.longest)
        self.trailing=np.where(active,run[:,-1],0)
        pivot=np.where(stage==1,2,4)[:,None]
        pair=pivot | (pivot*2)
        shared=((loaded & pair)==pair) & ((touched & (pivot//2))==0)
        # Signed force averages select the required opposing coin faces, with contact duty measured per substep.
        duty=np.minimum(1.,2.*shared.mean(axis=1))*np.clip(opposing_N/.012,0.,1.)
        if opposed_fraction is not None:
            duty=np.minimum(1.,2.*opposed_fraction)
        best=np.where(active & crossed & dorsal,np.maximum(self.best_shared,duty),self.best_shared)
        gain=4.*(best-self.best_shared)
        self.best_shared=best
        crossing=np.zeros_like(gain)
        if pivot_before is not None:
            self.entry_y[enter]=pivot_before[enter,0]
            self.best_crossing[enter]=0.
            scale=np.maximum(self.entry_y+4.,6.)
            before=np.clip((self.entry_y-pivot_before[:,0])/scale,0.,1.)
            after=np.clip((self.entry_y-pivot_after[:,0])/scale,0.,1.)
            advance=np.maximum(after-np.maximum(before,self.best_crossing),0.)
            supported=((loaded & pivot)!=0).mean(1)
            over_ridge=np.minimum(pivot_before[:,1],pivot_after[:,1])>2.
            crossing=4.*advance*supported*(active & dorsal & over_ridge & (self.entry_y>2.))
            self.best_crossing=np.maximum(self.best_crossing,after)
        self.totals+=np.column_stack((gain,cost,crossing))
        return gain-cost+crossing


class SupportedTransfer:
    # The phase totals are bounded even when the hand repeatedly loses and regains the coin.
    weights=np.array([5.,3.,2.])

    def __init__(self,worlds,penalize_slip=False):
        self.count=np.full(worlds,-1)
        self.angle=np.zeros(worlds)
        self.entry_gap=np.zeros(worlds)
        self.high=np.zeros((worlds,3))
        self.penalize_slip=penalize_slip
        self.worst=np.zeros((worlds,2))
        self.earned=np.zeros((worlds,5 if penalize_slip else 3))

    def slip(self,center,origin,gap):
        # Allow 0.5 mm of seating motion; cap each cost at one centimetre of new error.
        errors=np.column_stack((center[:,1]-origin[:,1],1000.*(gap-self.entry_gap)))
        return np.clip((errors-.5)/10.,0.,1.)

    def score(self,theta,center,origin,stage,gap):
        roll=np.clip(theta/np.pi,0.,1.)
        lateral=np.clip((origin[:,1]-center[:,1])/np.where(stage==1,12.,10.),0.,1.)
        approach=np.clip((self.entry_gap-gap)/np.maximum(self.entry_gap,.008),0.,1.)
        return np.column_stack((roll,lateral,np.minimum(approach,.2+roll+lateral)))

    def step(self,count,stage,face,origin,before,after,gap0,gap1,load0,load1,live):
        entering=self.count!=count
        self.entry_gap[entering]=gap0[entering]
        self.angle[entering]=signed_roll(face[entering],before[entering,3:])
        previous=self.score(self.angle,before[:,:3],origin,stage,gap0)
        self.high[entering]=previous[entering]
        self.angle+=signed_roll(before[:,3:],after[:,3:])
        now=self.score(self.angle,after[:,:3],origin,stage,gap1)
        eligible=live & ((stage==1)|(stage==2)) & (load0>=.012) & (load1>=.012)
        gain=np.maximum(0.,now-np.maximum(self.high,previous))
        self.high=np.maximum(self.high,now)
        self.count=count.copy()
        gain*=self.weights
        if self.penalize_slip:
            prior=self.slip(before[:,:3],origin,gap0)
            error=self.slip(after[:,:3],origin,gap1)
            self.worst[entering]=prior[entering]
            loss=np.maximum(0.,error-np.maximum(self.worst,prior))
            self.worst=np.maximum(self.worst,error)
            gain=np.column_stack((gain,-loss*np.array([2.,1.])))
        return gain*eligible[:,None]

    def metrics(self):
        data={'loaded_roll_travel_approach_reward':self.earned[:,:3].tolist()}
        if self.penalize_slip:data['loaded_indexward_slip_and_opening_gap_cost']=(-self.earned[:,3:]).tolist()
        return data


def remove_palmar_roll_credit(gain, stages, previous_depth, depth):
    """First-beat roll and travel earn credit only when both observed coin centers are dorsal."""
    wrong_side=(stages==1) & ~((previous_depth<0.) & (depth<0.))
    removed=np.where(wrong_side[:,None],gain[:,:2],0.)
    gain[:,:2]-=removed
    return removed


def limit_credit_to_pivot_steps(gain, stages, load_bits, indexward_mm, turn_rad):
    """Limit positive high-water rewards to net movement during loaded donor substeps."""
    valid = (stages == 1) | (stages == 2)
    donor = np.where(stages == 1, 2, 4)
    loaded = (load_bits & donor[:,None]) != 0
    turn = (loaded*turn_rad).sum(axis=1)/np.pi
    travel = -(loaded*indexward_mm).sum(axis=1)/np.where(stages == 1,12.,10.)
    cap = np.maximum(0.,np.column_stack((turn,travel))) * SupportedTransfer.weights[:2]
    removed = np.where(valid[:,None],np.maximum(0.,gain[:,:2]-cap),0.)
    gain[:,:2] -= removed
    return removed


def limit_second_beat_progress(gain, stages, previous_depth, depth, loaded, touched, indexward_mm, turn_rad):
    """Attribute second-beat roll and travel to the loaded RF after MF release."""
    dorsal=(previous_depth<=0.) & (depth<=0.)
    pivot=((loaded & 4)!=0) & ((touched & 2)==0)
    # Signed sums retain any backwards motion during the same supported interval.
    rotation=(turn_rad*pivot).sum(axis=1)/np.pi
    travel=-(indexward_mm*pivot).sum(axis=1)/10.
    cap=np.maximum(0.,np.column_stack((rotation,travel)))*SupportedTransfer.weights[:2]
    allowed=np.column_stack((np.minimum(gain[:,:2],cap),gain[:,2]))
    allowed*=dorsal[:,None]
    removed=np.where((stages==2)[:,None],np.maximum(0.,gain[:,:3]-allowed),0.)
    gain[:,:3]-=removed
    return removed
