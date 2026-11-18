"""GPU contact-stop controller: close fingers, pause on load, resume if unloaded."""
import numpy as np
import warp as wp


@wp.kernel
def force_stop(clock:wp.array[wp.float64],dt:float,duration:float,threshold:float,
               bodies:wp.array2d[int],joints:wp.array2d[int],amplitude:wp.array2d[float],
               wrench:wp.array[wp.spatial_vector],manual:wp.array[float],
               frozen:wp.array[float],unloaded:wp.array[float],strength:wp.array[float],target:wp.array[float]):
    group=wp.tid()
    if manual[23]>0.0:return
    phase=float(clock[0]%wp.float64(duration))
    if phase<dt*.5:
        frozen[group]=-1.0;unloaded[group]=0.0;strength[group]=0.0
    load=float(0)
    for k in range(3):
        body=bodies[group,k]
        if body>=0:
            w=wrench[body]
            load=wp.max(load,wp.length(wp.vec3(w[0],w[1],w[2])))
    if frozen[group]>=0.0:
        if load<threshold*.5:unloaded[group]+=dt
        else:unloaded[group]=0.0
        if unloaded[group]>.1:frozen[group]=-1.0
    elif load>=threshold:
        frozen[group]=strength[group]
    desired=.55*wp.min(1.0,phase)
    if frozen[group]>=0.0:desired=frozen[group]
    strength[group]+=wp.clamp(desired-strength[group],-.55*dt,.55*dt)
    for k in range(4):
        j=joints[group,k]
        if j>=0:target[j]=strength[group]*amplitude[group,k]


class GraspController:
    def __init__(self,model,joints,pad_bodies,pad_labels,dt,duration,threshold=.01):
        self.dt,self.duration,self.threshold=dt,duration,threshold
        body_ids=np.full((5,3),-1,np.int32)
        for g,prefix in enumerate(('TT','FT','MT','RT','LT')):
            ids=[b for b,n in zip(pad_bodies,pad_labels) if n.startswith(prefix)]
            body_ids[g,:len(ids)]=ids
        names=(('TH4','TH3','TH2','TH1'),('FF3','FF2','FF1'),('MF3','MF2','MF1'),
               ('RF3','RF2','RF1'),('LF5','LF3','LF2','LF1'))
        indices=np.full((5,4),-1,np.int32);amplitude=np.zeros((5,4),np.float32)
        upper=model.joint_limit_upper.numpy()
        for group,row in enumerate(names):
            for k,name in enumerate(row):
                i=joints[name];indices[group,k]=i
                scale=1.05 if name in ('TH4','TH3') else 1.12 if name in ('TH2','TH1') else 1.
                amplitude[group,k]=upper[i]*.8*scale
        self.bodies=wp.array(body_ids,dtype=int);self.joints=wp.array(indices,dtype=int)
        self.amplitude=wp.array(amplitude);self.frozen=wp.full(5,-1.);self.unloaded=wp.zeros(5);self.strength=wp.zeros(5)

    def apply(self,clock,wrenches,manual,target):
        wp.launch(force_stop,dim=5,inputs=[clock,self.dt,self.duration,self.threshold,self.bodies,
            self.joints,self.amplitude,wrenches,manual,self.frozen,self.unloaded,self.strength,target])
