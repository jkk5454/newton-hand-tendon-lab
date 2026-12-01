"""Recover the reference hand's wrist gravity load using only the existing four antagonistic tendons."""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from transmission import delivered


def wrist_moment_per_gravity(com, mass, pivot, axis):
    """Generalized torque per unit downward acceleration, using all downstream link masses."""
    lever=com-pivot[:,None,:]
    down=np.zeros((len(mass),3))
    down[:,2]=-mass
    return np.einsum('wi,wi->w',np.cross(lever,down).sum(axis=1),axis)


@wp.func
def winch_pair_torque(w:int,k:int,q:float,r:float,u:float,v:float,params:wp.array[float],mem:wp.array3d[float]):
    flex=delivered(u,-r*q,wp.abs(q),params,mem[w,k,0],mem[w,k,1],mem[w,k,2])
    ext=delivered(v,r*q,wp.abs(q),params,mem[w,k+1,0],mem[w,k+1,1],mem[w,k+1,2])
    return r*(flex[3]-ext[3])


@wp.kernel
def invert_gravity_moment(pairs:wp.array[int],coords:wp.array2d[int],radius:wp.array[float],q:wp.array[float],
                          params:wp.array[float],mem:wp.array3d[float],motors:wp.array2d[float],
                          extra:wp.array2d[float],travel:wp.array2d[float],predicted:wp.array2d[float]):
    w,j=wp.tid()
    i=pairs[j]
    channel=2*i
    angle=q[coords[w,j]]
    r=radius[i]
    u,v=motors[w,channel],motors[w,channel+1]
    baseline=winch_pair_torque(w,channel,angle,r,u,v,params,mem)
    best=float(0.)
    error=wp.abs(extra[w,j])
    actual=float(0.)
    # Sample the same play and Dahl law used by the plant. The zero-travel candidate
    # remains preferred at saturation. History is only advanced by the physical step.
    for n in range(65):
        delta=float(n-32)*.00075
        requested=winch_pair_torque(w,channel,angle,r,u+delta,v-delta,params,mem)-baseline
        loss=wp.abs(requested-extra[w,j])+.0001*wp.abs(delta)
        if loss<error:
            error=loss
            best=delta
            actual=requested
    travel[w,j]=best
    predicted[w,j]=actual


class WristGravity:
    def __init__(self,t,gains,source_g=9.81):
        e=t.env;m=e.model
        self.gains=np.broadcast_to(gains,(e.n,)).astype(float)
        if not np.isfinite(self.gains).all() or np.any(self.gains<0):raise ValueError('Use finite nonnegative gravity gains')
        self.source_g=source_g
        self.pairs=np.array([e.drive.pairs.index((n,None)) for n in ('WR1','WR2')])
        joints=[e.joints[n] for n in ('WR1','WR2')]
        nj=m.joint_count//e.n
        parent=m.joint_parent.numpy()[:nj];child=m.joint_child.numpy()[:nj]
        self.body_sets=[]
        for j in joints:
            ids={int(child[j])}
            for _ in range(nj):
                larger=ids|{int(c) for c,p in zip(child,parent) if p in ids}
                if larger==ids:break
                ids=larger
            if e.coin in ids:raise ValueError('The free disk cannot contribute an actuator load')
            self.body_sets.append(np.array(sorted(ids)))
        self.mass=m.body_mass.numpy()[:e.nb];self.com=m.body_com.numpy()[:e.nb]
        self.child=child[joints]
        xc=m.joint_X_c.numpy()[joints]
        self.origin=xc[:,:3]
        idx=m.joint_qd_start.numpy()[joints]
        self.axis=Rotation.from_quat(xc[:,3:]).apply(m.joint_axis.numpy()[idx])
        self.wp_pairs=wp.array(self.pairs.astype(np.int32),device=m.device)
        coords=m.joint_q_start.numpy()[joints]+np.arange(e.n)[:,None]*(m.joint_coord_count//e.n)
        self.coords=wp.array(coords.astype(np.int32),device=m.device)
        self.motor=wp.zeros((e.n,38),device=m.device)
        self.extra=wp.zeros((e.n,2),device=m.device)
        self.delta=wp.zeros_like(self.extra)
        self.prediction=wp.zeros_like(self.extra)

    def moment(self,e):
        body=e.q
        rot=Rotation.from_quat(body[:,:,3:].reshape(-1,4))
        com=body[:,:,:3]+rot.apply(np.tile(self.com,(e.n,1))).reshape(e.n,e.nb,3)
        result=[]
        for i,ids in enumerate(self.body_sets):
            b=body[:,self.child[i]]
            r=Rotation.from_quat(b[:,3:])
            result.append(wrist_moment_per_gravity(com[:,ids],self.mass[ids],b[:,:3]+r.apply(self.origin[i]),r.apply(self.axis[i])))
        return np.column_stack(result)

    def apply(self,t,command):
        e=t.env
        per_world=np.broadcast_to(self.source_g-e.gravity_m_s2,self.gains.shape)*self.gains
        self.target_Nm=self.moment(e)*per_world[:,None]
        self.extra.assign(self.target_Nm.astype(np.float32))
        self.motor.assign(command.astype(np.float32))
        wp.launch(invert_gravity_moment,dim=(e.n,2),inputs=[self.wp_pairs,self.coords,e.drive.rad,e.state.joint_q,
                  e.drive.config,e.drive.history,self.motor,self.extra,self.delta,self.prediction],device=e.model.device)
        delta=self.delta.numpy()
        out=command.copy()
        out[:,2*self.pairs]+=delta
        out[:,2*self.pairs+1]-=delta
        return np.clip(out,-e.drive.params.max_travel,e.drive.params.max_travel)
