"""Implicit passive hinge damping in the native body's pre-constraint force step."""
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp


def damping_map(inverse_mass, damping, dt):
    """Solve net = tendon - D (v + dt W net) for the coupled bearing torques."""
    if dt<=0 or not np.isfinite(dt) or np.any(damping<0) or not np.isfinite(damping).all():
        raise ValueError("Expected positive dt and finite nonnegative hinge damping")
    matrix=np.eye(len(damping))+dt*damping[:,None]*inverse_mass
    return np.linalg.solve(matrix,np.eye(len(damping)))


@wp.kernel
def damp_hinges(dofs: wp.array2d[int], coefficients: wp.array2d[float],
                transfer: wp.array3d[float], velocity: wp.array[float],
                tendon: wp.array[float], net: wp.array[float], passive: wp.array2d[float]):
    w,i=wp.tid()
    dof=dofs[w,i]
    force=tendon[dof]
    if coefficients[w,i]>0.0:
        force=float(0.0)
        for j in range(dofs.shape[1]):
            k=dofs[w,j]
            force+=transfer[w,i,j]*(tendon[k]-coefficients[w,j]*velocity[k])
    net[dof]=force
    passive[w,i]=force-tendon[dof]


class PassiveHinges:
    def __init__(self,env,scale):
        model=env.model
        joints=list(env.joints.values())
        n=len(joints)
        multi=np.broadcast_to(np.asarray(scale,dtype=float),(env.n,))
        self.scale=multi.copy()
        dofs=env.vi[None,:]+np.arange(env.n)[:,None]*(model.joint_dof_count//env.n)
        damping=model.joint_damping.numpy()[dofs].astype(float)
        if np.any(damping<=0):
            raise ValueError("The selected hand hinges must carry the imported passive damping coefficients")
        self.source=damping[0].tolist()
        damping*=multi[:,None]
        # Both hinge axes attached to a given rigid link are fixed in that link's coordinates.
        # W is J I^-1 J^T for the angular bearing impulses in maximal coordinates, before XPBD
        # enforces contacts and joint anchors. Those constraints still run in the native solver.
        jac=np.zeros((n,env.nb,3))
        axis=model.joint_axis.numpy()[env.vi]
        for bodies,frames,sign in ((model.joint_parent,model.joint_X_p,-1.),(model.joint_child,model.joint_X_c,1.)):
            ids=bodies.numpy()[joints]
            valid=ids>=0
            axes=Rotation.from_quat(frames.numpy()[joints,3:]).apply(axis)
            jac[np.flatnonzero(valid),ids[valid]]=sign*axes[valid]
        W=np.einsum('ibk,bkl,jbl->ij',jac,model.body_inv_inertia.numpy()[:env.nb],jac)
        mats=np.stack([damping_map(W,d,env.dt) for d in damping])
        self.transfer=wp.array(mats.astype(np.float32))
        self.coefficients=wp.array(damping.astype(np.float32))
        self.dofs=wp.array(dofs.astype(np.int32))
        self.tendon=wp.empty_like(env.control.joint_f)
        self.passive=wp.zeros((env.n,n))

    def apply(self,state,control):
        wp.copy(self.tendon,control.joint_f)
        wp.launch(damp_hinges,dim=self.passive.shape,inputs=[self.dofs,self.coefficients,self.transfer,
                  state.joint_qd,self.tendon,control.joint_f,self.passive])


@wp.kernel
def damp_grounded_rotors(dofs: wp.array2d[int], gain: wp.array2d[float], velocity: wp.array[float],
                         forces: wp.array[float], passive: wp.array2d[float]):
    w,j=wp.tid()
    rotor=dofs[w,j]
    drag=-gain[w,j]*velocity[rotor]
    forces[rotor]=drag
    passive[w,j]=drag


class RotorBearings:
    """Damp the auxiliary rotor about its own axis. XPBD transmits the reaction via the mimic."""
    def __init__(self,env,scale):
        model=env.model
        self.scale=np.broadcast_to(np.asarray(scale,dtype=float),(env.n,)).copy()
        if not np.isfinite(self.scale).all() or np.any(self.scale<0):
            raise ValueError('Rotor damping scales must be finite and nonnegative')
        stride=model.joint_dof_count//env.n
        worlds=np.arange(env.n)[:,None]*stride
        source=model.joint_damping.numpy()[env.vi]
        self.source=source.tolist()
        coeff=self.scale[:,None]*source
        inertia=np.asarray(env.rotor_inertias)
        if np.any(source<=0):raise ValueError('Missing source hinge damping')
        # Backward Euler for the isolated rotor drag during the force step. The mimic
        # and physical hand joint are solved together by XPBD after this force step.
        self.gain=wp.array((coeff/(1.+env.dt*coeff/inertia)).astype(np.float32))
        self.dofs=wp.array((worlds+env.rotor_vi).astype(np.int32))
        self.passive=wp.zeros(coeff.shape)
        self.tendon=env.control.joint_f  # Original hand DOFs are not written by this adapter.

    def apply(self,state,control):
        wp.launch(damp_grounded_rotors,dim=self.passive.shape,
                  inputs=[self.dofs,self.gain,state.joint_qd,control.joint_f,self.passive])
