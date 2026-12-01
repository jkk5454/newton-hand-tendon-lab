"""Map finger motion in the palm's transverse plane to differential tendon strokes."""
import numpy as np
from scipy.spatial.transform import Rotation


def landing_plane(grip_normal,current_normal,remaining_ulnar_m):
    """Estimate the receiving disk plane in the palm frame from the last measured grip."""
    # A half-turn reverses the disk normal. Early in the roll the near face of
    # the incoming disk is on the opposite side from the future receiving face.
    cos_turn=np.einsum('ij,ij->i',grip_normal,current_normal).clip(-1.,1.)
    start,end=np.cos(np.deg2rad([80.,150.]))
    live=np.clip((start-cos_turn)/(start-end),0.,1.)
    direction=-(1.-live[:,None])*grip_normal + live[:,None]*current_normal
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    shift=np.zeros_like(direction)
    shift[:,1]=-(1.-live)*np.maximum(remaining_ulnar_m,0.)
    return direction,shift


def receiving_target(shaft_to_coin_m,grip_normal,current_normal,remaining_ulnar_m,receiver_side):
    """Palm-frame displacement toward the landing face, then toward the actual face at capture."""
    direction,shift=landing_plane(grip_normal,current_normal,remaining_ulnar_m)
    return shaft_to_coin_m+shift+.006*receiver_side[:,None]*direction


def landing_coordinates(poses,ids,stage,parity,grip_center_mm,grip_normal):
    """Signed distances and radial miss for the supporting and receiving shafts, in mm."""
    from coin_winch_supported_transfer import disk_from_shaft

    palm_pose=poses[:,ids['WR2_Link']]
    disk=poses[:,ids['training_coin']]
    palm=Rotation.from_quat(palm_pose[:,3:]).inv()
    normal=(palm*Rotation.from_quat(disk[:,3:])).apply([0.,0.,1.])
    second=(stage==2).astype(int)
    world=np.arange(len(poses))
    starts=np.asarray([ids['FF3_Link'],ids['MF3_Link']])[second]
    ends=np.asarray([ids['RF3_Link'],ids['LF3_Link']])[second]
    pitch=.5*palm.apply(poses[world,starts,:3]-poses[world,ends,:3])[:,1]
    y=palm.apply(disk[:,:3]-palm_pose[:,:3])[:,1]
    remaining=np.clip(y-.001*grip_center_mm[:,1]+pitch,0.,pitch)
    direction,shift=landing_plane(grip_normal,normal,remaining)
    pivot_side=np.where((stage==1)==(parity==1),1.,-1.)
    coordinates=[]
    for digits,side in ((('MF','RF'),pivot_side),(('RF','LF'),-pivot_side)):
        shaft=-1000.*(palm.apply(disk_from_shaft(poses,ids,stage,digits))+shift)
        axial=(shaft*direction).sum(1)
        radial=np.linalg.norm(shaft-axial[:,None]*direction,axis=1)
        coordinates.extend([side*axial,radial])
    return np.column_stack(coordinates)*np.isin(stage,(1,2))[:,None]


def differential_strokes(axes, origins, points, plane, target, radii):
    """Return antagonistic winch displacements in metres from the two MCP moment arms."""
    # axes and origins have shape (world, digit, joint, xyz). The two direction
    # vectors of plane are fixed to the palm and rotate in world coordinates.
    columns=np.cross(axes,points[:,:,None]-origins)
    jac=np.einsum('wcx,wdjx->wdcj',plane,columns)
    transpose=jac.swapaxes(-1,-2)
    dual=np.linalg.solve(jac@transpose + .008**2*np.eye(2),target[...,None])
    return np.clip((transpose@dual)[...,0]*radii,-.004,.004)


class ReceiptTransport:
    """Convert six policy outputs in the moving palm frame to tendon stroke corrections.

    Each finger uses the point on its phalanx centerline nearest the coin. This
    point determines the direction of the winch command. XPBD integrates the
    resulting motion and the collision pipeline supplies the measured contacts.
    """
    def __init__(self, task, channels):
        self.task=task
        self.channels=np.asarray(channels,int)
        env=task.env
        digits=('MF','RF','LF')
        self.chain=np.asarray([[task.ids[d+k] for k in ('3_Link','2_Link','1_Link','1_tip')] for d in digits])
        joints=np.asarray([[env.joints[d+k] for k in ('4','3')] for d in digits])
        self.body=env.model.joint_child.numpy()[joints]
        local=env.model.joint_X_c.numpy()[joints]
        axis=env.model.joint_axis.numpy()[env.model.joint_qd_start.numpy()[joints]]
        self.axes=Rotation.from_quat(local[:,:,3:].reshape(-1,4)).apply(axis.reshape(-1,3)).reshape(3,2,3)
        self.origins=local[:,:,:3]
        pairs=np.asarray([[env.drive.pairs.index((d+k,None)) for k in ('4','3')] for d in digits])
        self.flex=2*pairs.ravel()
        self.radii=env.drive.radii[pairs]
        if self.channels.shape != (6,) or len(np.unique(self.channels)) != 6:
            raise ValueError('Each finger-plane direction needs its own action')

    def geometry(self, worlds):
        env=self.task.env
        pose=env.q[worlds]
        chain=pose[:,self.chain,:3]
        start=chain[:,:,:-1]
        edge=np.diff(chain,axis=2)
        diff=pose[:,None,None,env.coin,:3]-start
        u=np.clip(np.sum(diff*edge,axis=-1)/np.maximum(np.sum(edge**2,axis=-1),1e-12),0.,1.)
        closest=start+u[...,None]*edge
        distance=np.linalg.norm(closest-pose[:,None,None,env.coin,:3],axis=-1)
        nearest=np.argmin(distance,axis=-1)
        points=np.take_along_axis(closest,nearest[:,:,None,None],axis=2)[:,:,0]
        bodies=pose[:,self.body]
        rot=Rotation.from_quat(bodies[:,:,:,3:].reshape(-1,4)).as_matrix().reshape(len(worlds),3,2,3,3)
        axes=np.einsum('wdjab,djb->wdja',rot,self.axes)
        origins=bodies[:,:,:,:3]+np.einsum('wdjab,djb->wdja',rot,self.origins)
        palm=Rotation.from_quat(pose[:,env.palm,3:]).as_matrix()
        return axes,origins,points,palm

    def correction(self, worlds, actions):
        axes,origins,points,palm=self.geometry(worlds)
        plane=np.stack((-palm[:,:,1],palm[:,:,2]),axis=1)
        return differential_strokes(axes,origins,points,plane,.012*np.tanh(actions).reshape(-1,3,2),self.radii)

    def longitudinal(self, worlds, target_m):
        """Project each digit's desired displacement along the palm's wrist-to-tip axis."""
        axes,origins,points,palm=self.geometry(worlds)
        columns=np.cross(axes,points[:,:,None]-origins)
        jac=np.einsum('wx,wdjx->wdj',palm[:,:,0],columns)
        delta=jac*target_m[:,:,None]/(np.sum(jac**2,axis=2,keepdims=True)+.008**2)
        return np.clip(delta*self.radii,-.004,.004)


class AnticipatoryTransport:
    """Start receiver motion under a measured donor grip, before the first catch settles."""
    def __init__(self,routing,axial_channels,worlds):
        self.routing=routing
        self.axial=np.asarray(axial_channels,int)
        self.channels=np.r_[routing.channels,self.axial]
        if self.axial.shape!=(3,) or len(np.unique(self.channels))!=9:
            raise ValueError('Three transverse pairs and three longitudinal actions are required')
        self.latched=np.zeros(worlds,bool)
        self.held=np.zeros((worlds,9))
        self.displacement=np.zeros((worlds,6))
        self.first_frame=np.full(worlds,-1)
        self.before=np.zeros(worlds,int)
        self.after=np.zeros(worlds,int)
        self.changed_mm=np.zeros(worlds)
        self.pass_index=np.full(worlds,-1)
        self.best_miss=np.full(worlds,np.inf)
        self.supported_last=np.zeros(worlds,bool)
        self.pass_credit=np.zeros(worlds)
        self.face_credit=np.zeros(worlds)
        self.preparing=np.zeros(worlds,bool)
        self.preparation_frames=np.zeros(worlds,int)
        self.preparation_credit=np.zeros(worlds)
        self.preparation_best=np.full(worlds,np.inf)
        self.preparation_supported=np.zeros(worlds,bool)
        self.preparation_pass=np.full(worlds,-1)
        self.preparation_paid=np.zeros(worlds)
        self.landing_potential=np.zeros(worlds)
        self.landing_changes=np.zeros((worlds,3),int)

    @staticmethod
    def missed_unassisted_starts(report):
        data=report.get('native_free_reels',{}).get('anticipatory_transport')
        if data is None:return False
        reset=np.asarray(report['receipt_exploration_first_draw'])==1
        return bool(reset.any() and not np.any(np.asarray(data['pre_receipt_frames'])[reset]) and
                    report['native_free_reels']['policy_from_reset']['first']==0)

    def eligible(self,stage,loads,hold,travel,live,*,prepare=None):
        self.latched &= stage==1
        both=(np.minimum(loads[:,1],loads[:,2])>=.012) & (travel>=6.)
        self.latched |= (stage==1) & ((hold>0)|both) & live
        self.preparing &= (stage==1) & live & ~self.latched
        if prepare is not None:
            self.preparing |= prepare & (stage==1) & (loads[:,1]>=.012) & live & ~self.latched
        self.preparation_frames+=self.preparing
        return live & (self.latched|self.preparing|(stage==2))

    def mask(self,mask,enabled,stage,guided,preparing=None):
        mask[np.asarray(guided,bool)]=False
        mask[:,self.axial]=enabled[:,None]
        mask[np.ix_(stage==1,self.routing.channels)]=enabled[stage==1,None]
        if preparing is not None and preparing.any():
            mask[np.ix_(preparing,self.channels)]=False
            mask[np.ix_(preparing,self.channels[[2,3,7]])]=True
        return mask

    def score_ring_preparation(self,count,supported,coordinates):
        index=np.maximum(count-1,0)//7
        entering=index!=self.preparation_pass
        self.preparation_pass[:]=index
        self.preparation_best[entering]=np.inf
        self.preparation_supported[entering]=False
        self.preparation_paid[entering]=0.
        axial,radial=coordinates[:,:2].T
        miss=np.hypot(np.maximum(radial-13.,0.),np.maximum(3.-axial,0.))
        active=supported & self.preparing
        stable=active & self.preparation_supported
        gain=np.zeros(len(count))
        gain[stable]=np.maximum(self.preparation_best[stable]-miss[stable],0.)/5.
        gain=np.minimum(gain,np.maximum(2.-self.preparation_paid,0.))
        self.preparation_best[active]=np.minimum(self.preparation_best[active],miss[active])
        self.preparation_supported[:]=active
        self.preparation_paid+=gain
        self.preparation_credit+=gain
        return gain

    def score_ring_landing(self,supported,coordinates,gamma):
        """Shape RF approach to the observed shaft-to-disk plane band during dorsal MF support."""
        axial,radial=coordinates[:,:2].T
        axial_miss=np.maximum.reduce((8.-axial,axial-10.5,np.zeros_like(axial)))
        miss=np.hypot(axial_miss,np.maximum(radial-13.,0.))
        active=supported & self.preparing
        potential=np.where(active,2./(1.+(miss/5.)**2),0.)
        stable=active & self.preparation_supported
        movement=potential-self.landing_potential
        self.landing_changes+=np.column_stack((stable,stable & (movement>1.e-5),stable & (movement< -1.e-5)))
        reward=gamma*potential-self.landing_potential
        self.landing_potential=potential
        self.preparation_supported[:]=active
        self.preparation_credit+=reward
        return reward

    def score_face_approach(self,count,valid_dorsal_support,coordinates):
        """Credit new progress to the required LF face while RF continuously bears the disk."""
        index=np.maximum(count-1,0)//7
        entering=index!=self.pass_index
        self.pass_index[:]=index
        self.best_miss[entering]=np.inf
        self.supported_last[entering]=False
        self.pass_credit[entering]=0.
        ring_axial,_,little_axial,little_radial=coordinates.T
        # Shaft positions are approach cues. Correctly opposed surface loads and
        # the task's seven-frame dwell remain necessary for an accepted catch.
        miss=np.hypot(np.maximum(little_radial-13.,0.),
                      np.maximum(3.-little_axial,0.))+.5*np.maximum(3.-ring_axial,0.)
        stable=valid_dorsal_support & self.supported_last
        gain=np.zeros(len(count))
        gain[stable]=np.maximum(self.best_miss[stable]-miss[stable],0.)/5.
        gain=np.minimum(gain,np.maximum(3.-self.pass_credit,0.))
        self.best_miss[valid_dorsal_support]=np.minimum(self.best_miss[valid_dorsal_support],miss[valid_dorsal_support])
        self.supported_last[:]=valid_dorsal_support
        self.pass_credit+=gain
        self.face_credit+=gain
        return gain

    def apply(self,worlds,raw,stage,take,frame,previous,target,travel_limit,direct_reels):
        self.held[take]=raw[np.ix_(take,self.channels)]
        if self.preparing.any():
            self.held[np.ix_(self.preparing,[0,1,4,5,6,8])]=0.
        self.displacement[~worlds]=0.
        self.first_frame[(self.first_frame<0)&worlds]=frame
        before=worlds & (stage==1)
        self.before+=before
        self.after+=worlds & (stage==2)
        ids=np.flatnonzero(worlds)
        if not len(ids):return
        # Legacy direct reel control already applies the transverse channels during
        # stage two. On stage one the recorded or on-policy opening supplies the base.
        stroke=self.routing.longitudinal(ids,.012*np.tanh(self.held[ids,6:])).reshape(len(ids),6)
        early=np.flatnonzero(before[ids])
        if len(early):
            w=ids[early]
            stroke[early]+=self.routing.correction(w,self.held[w,:6]).reshape(len(w),6)
        # Absolute offset on a first-beat opening; incremental change on direct reel
        # velocities after its acceptance. Preserve the exact neutral command.
        span=np.where(self.preparing[ids,None],.002,.004)
        rate=np.where(self.preparing[ids,None],.0005,.0015)
        self.displacement[ids]+=np.clip(np.clip(stroke,-span,span)-self.displacement[ids],-rate,rate)
        applied=self.displacement[ids].copy()
        incremental=direct_reels[ids]
        applied[incremental]=np.clip(applied[incremental],-.0015,.0015)
        for reels,sign in ((self.routing.flex,1.),(self.routing.flex+1,-1.)):
            ix=np.ix_(ids,reels)
            base=target[ix].copy()
            lo=np.minimum(previous[ix]-.006,base)
            hi=np.maximum(previous[ix]+.006,base)
            target[ix]=np.clip(np.clip(base+sign*applied,lo,hi),-travel_limit,travel_limit)
            self.changed_mm[ids]+=1000.*np.abs(target[ix]-base).sum(1)/12.
