"""Experimental dense rigid-contact row allocation for the matched MuJoCo Warp hand."""
from contextlib import contextmanager
from functools import lru_cache

import warp as wp
from mujoco_warp._src import constraint, types
from mujoco_warp._src.constraint import _efc_row, vec5


@wp.func
def precedes(i:int,j:int,geom:wp.array[wp.vec2i],depth:wp.array[float]):
    a,b=geom[i],geom[j]
    if a[0]!=b[0]:return a[0]<b[0]
    if a[1]!=b[1]:return a[1]<b[1]
    if depth[i]!=depth[j]:return depth[i]<depth[j]
    return i<j


@lru_cache(maxsize=4)
def dense_allocator(elliptic,adhesion):
    # The signature matches the stock rigid allocator. Sparse row and block data
    # are written by the native sparse implementation, which this experiment excludes.
    @wp.kernel(module="unique",enable_backward=False)
    def allocate(body_weldid:wp.array[int],body_dofnum:wp.array[int],body_dofadr:wp.array[int],
                 dof_parentid:wp.array[int],geom_bodyid:wp.array[int],capacity:int,nnz_capacity:int,
                 count:wp.array[int],depth:wp.array[float],condim:wp.array[int],margin:wp.array[float],
                 adhesion_force:wp.array[float],world:wp.array[int],geom:wp.array[wp.vec2i],kind:wp.array[int],
                 rows:wp.array[int],address:wp.array2d[int],identity:wp.array2d[int],block_adr:wp.array2d[int],
                 block_nrow:wp.array2d[int],blocks:wp.array[int],rownnz:wp.array2d[int],rowadr:wp.array2d[int],
                 jqvel:wp.array2d[float],nnz:wp.array[int]):
        w=wp.tid()
        if w>=rows.shape[0]:return
        next_row=rows[w]
        last=int(-1)
        n=wp.min(count[0],depth.shape[0])
        while True:
            selected=int(-1)
            for i in range(n):
                if world[i]!=w or (kind[i]&1)==0:continue
                active=depth[i]<margin[i]
                if wp.static(adhesion):
                    active=active or adhesion_force[i]!=0.
                if not active:continue
                if last>=0:
                    if not precedes(last,i,geom,depth):continue
                if selected<0:
                    selected=i
                elif precedes(i,selected,geom,depth):
                    selected=i
            if selected<0:break
            k=condim[selected]
            if wp.static(not elliptic):
                if k!=1:k=2*(k-1)
            for j in range(k):
                slot=next_row+j
                if slot<capacity:
                    address[selected,j]=slot
                    identity[w,slot]=selected
                else:
                    address[selected,j]=-1
            next_row+=k
            last=selected
        rows[w]=next_row
    return allocate


@lru_cache(maxsize=2)
def ordered_hinge_limits(is_discrete):
    """Build the native dense joint-limit rows, visiting the model's limited joints in order."""
    @wp.kernel(module="unique",enable_backward=False)
    def build(nv:int,dt:wp.array[float],disable:int,qposadr:wp.array[int],dofadr:wp.array[int],
              solref:wp.array2d[wp.vec2],solimp:wp.array2d[vec5],limits:wp.array2d[wp.vec2],
              margin:wp.array2d[float],invweight:wp.array2d[float],limited:wp.array[int],
              qpos:wp.array2d[float],qvel:wp.array2d[float],capacity:int,nnz_capacity:int,
              nl:wp.array[int],nefc:wp.array[int],kind:wp.array2d[int],identity:wp.array2d[int],
              blockadr:wp.array2d[int],blockrows:wp.array2d[int],blocks:wp.array[int],
              rownnz:wp.array2d[int],rowadr:wp.array2d[int],cols:wp.array3d[int],
              jac:wp.array3d[float],pos:wp.array2d[float],outmargin:wp.array2d[float],
              diag:wp.array2d[float],vel:wp.array2d[float],aref:wp.array2d[float],
              frictionloss:wp.array2d[float],nnz:wp.array[int]):
        w,thread=wp.tid()
        if thread!=0:return
        row=nefc[w]
        initial=row
        for i in range(limited.shape[0]):
            joint=limited[i]
            q=qpos[w,qposadr[joint]]
            bounds=limits[w%limits.shape[0],joint]
            inset=margin[w%margin.shape[0],joint]
            lower,upper=q-bounds[0],bounds[1]-q
            gap=wp.min(lower,upper)-inset
            if gap<0.:
                if row<capacity:
                    dof=dofadr[joint]
                    direction=float(lower<upper)*2.-1.
                    for k in range(nv):
                        jac[w,row,k]=0.
                    jac[w,row,dof]=direction
                    _efc_row(disable,w,dt[w%dt.shape[0]],row,gap,gap,invweight[w%invweight.shape[0],dof],
                             solref[w%solref.shape[0],joint],solimp[w%solimp.shape[0],joint],inset,
                             direction*qvel[w,dof],0.,types.ConstraintType.LIMIT_JOINT,joint,is_discrete,0.,
                             kind,identity,pos,outmargin,diag,vel,aref,frictionloss)
                row+=1
        nefc[w]=row
        nl[w]+=row-initial
    return build


@contextmanager
def ordered_rows(enabled, *, order_limits=False):
    """Change only graph construction in this process, restoring the upstream factory on exit."""
    if not enabled:
        yield
        return
    original=constraint._efc_contact_init
    original_limits=constraint._limit_slide_hinge
    calls=[]
    limit_calls=[]
    def factory(cone_type,is_sparse,newton,flg_adhesion):
        if is_sparse:raise ValueError('Ordered contact rows require a dense rigid-body Jacobian')
        calls.append(1)
        return dense_allocator(cone_type==types.ConeType.ELLIPTIC,bool(flg_adhesion))
    constraint._efc_contact_init=factory
    def limit_factory(is_sparse,newton,is_discrete=False):
        if is_sparse:raise ValueError('Ordered joint limits require a dense Jacobian')
        limit_calls.append(1)
        return ordered_hinge_limits(is_discrete)
    if order_limits:constraint._limit_slide_hinge=limit_factory
    try:
        yield
        if not calls:raise RuntimeError('The native rigid contact allocator was never invoked')
        if order_limits and not limit_calls:raise RuntimeError('No joint limit rows were built during graph capture')
    finally:
        constraint._efc_contact_init=original
        if order_limits:constraint._limit_slide_hinge=original_limits
