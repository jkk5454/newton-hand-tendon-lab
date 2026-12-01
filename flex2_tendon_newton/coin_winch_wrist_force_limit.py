"""Unload the winding WR1 cable during launch, using its measured Bowden memory."""
import numpy as np
import warp as wp

from coin_winch_tension_tracking import inverse_stroke
from transmission import delivered


@wp.kernel
def limit_wrist_flexor(inputs: wp.array[wp.vec4], channel: int, radius: float,
                      history: wp.array3d[float], params: wp.array[float], result: wp.array[wp.vec4]):
    w=wp.tid()
    x=inputs[w]
    q,limit,flex,ext=x[0],x[1],x[2],x[3]
    fx,fy,fz=history[w,channel,0],history[w,channel,1],history[w,channel,2]
    flex_load=delivered(flex,-radius*q,wp.abs(q),params,fx,fy,fz)[3]
    ext_load=delivered(ext,radius*q,wp.abs(q),params,history[w,channel+1,0],
                       history[w,channel+1,1],history[w,channel+1,2])[3]
    target=ext_load+limit
    stroke=flex
    if limit>0.0 and flex_load>target:
        stroke=wp.min(flex,inverse_stroke(target,flex,-radius*q,wp.abs(q),2.0*params[10],
                                          fx,fy,fz,params))
    achieved=delivered(stroke,-radius*q,wp.abs(q),params,fx,fy,fz)[3]
    result[w]=wp.vec4(stroke,flex_load,ext_load,achieved)


class WristForceLimit:
    def __init__(self, task, limits, after_grip):
        drive=task.env.drive
        pair=drive.pairs.index(('WR1',None))
        self.channel=2*pair
        self.axis=task.names.index('WR1')
        self.radius=float(drive.radii[pair])
        self.limits=np.asarray(limits)
        self.after_grip=np.asarray(after_grip)
        self.inputs=wp.empty(task.env.n,dtype=wp.vec4,device=drive.history.device)
        self.result=wp.empty_like(self.inputs)
        self.status=[None]*task.env.n

    def apply(self,task,progress,command,alive):
        active=alive & (self.limits>0) & (((progress.stage==0) & ~self.after_grip) |
               ((progress.stage==1) & (task.frame-progress.last<5)))
        self.status=[None]*len(active)
        if not active.any():
            return command
        d=task.env.drive
        c=self.channel
        values=np.column_stack((task.live_q[:,self.axis],np.where(active,self.limits,0.),
                                command[:,c:c+2])).astype(np.float32)
        self.inputs.assign(values)
        wp.launch(limit_wrist_flexor,len(active),inputs=[self.inputs,c,self.radius,d.history,d.config,self.result],
                  device=d.history.device)
        sample=self.result.numpy()
        changed=active & (sample[:,0]<values[:,2])
        out=command.copy()
        out[changed,c]=sample[changed,0]
        for w in np.flatnonzero(active):
            self.status[w]=dict(input_flex_ext_N=sample[w,1:3].tolist(),estimated_flex_N=float(sample[w,3]),
                                flex_payout_mm=float(1000.*(command[w,c]-out[w,c])))
        return out
