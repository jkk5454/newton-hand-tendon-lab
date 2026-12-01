"""Velocity feedback through antagonist motor positions, before the Bowden transmission."""
import numpy as np
import warp as wp


@wp.kernel
def damp_reels(velocity: wp.array[float], dofs: wp.array3d[int], radii: wp.array[float],
               times: wp.array2d[float], target: wp.array2d[float], dt: float, travel_limit: float,
               memory: wp.array2d[float], motor: wp.array2d[float], tick: wp.array[int], trace: wp.array3d[float]):
    w,pair = wp.tid()
    a,b = dofs[w,pair,0],dofs[w,pair,1]
    speed = velocity[a]
    if b >= 0:
        speed += velocity[b]
    desired = wp.clamp(-times[w,pair]*radii[pair]*speed,-.012,.012)
    change = (desired-memory[w,pair])*dt/(.004+dt)
    offset = memory[w,pair]+wp.clamp(change,-.45*dt,.45*dt)
    memory[w,pair] = offset
    for side in range(2):
        channel = 2*pair+side
        stroke = wp.clamp(target[w,channel]+(1.-2.*float(side))*offset,-travel_limit,travel_limit)
        motor[w,channel] = stroke
        trace[tick[0],w,channel] = stroke


class ReelDamping:
    def __init__(self,e,settings):
        values=np.broadcast_to(np.asarray(settings,float),(e.n,2))
        if not np.all(np.isfinite(values)) or np.any(values<0):
            raise ValueError('Finger and wrist reel damping times must be finite and nonnegative')
        wrist=np.array([a.startswith('WR') for a,_ in e.drive.pairs])
        self.settings=values.copy()
        self.times=wp.array(np.where(wrist,values[:,1:2],values[:,:1]).astype(np.float32))
        self.offset=wp.zeros((e.n,len(wrist)))
        self.motor=wp.empty_like(e.drive.strokes)
        self.trace=wp.empty((e.substeps,e.n,2*len(wrist)),dtype=float)

    def apply(self,e,velocity,command):
        wp.launch(damp_reels,dim=self.offset.shape,inputs=[velocity,e.drive.dofs,e.drive.rad,self.times,command,
                  e.dt,e.drive.params.max_travel,self.offset,self.motor,e.audit.tick,self.trace])
        return self.motor
