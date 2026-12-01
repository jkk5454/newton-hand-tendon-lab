"""Correct early FF4/MF4 reel travel from measured errors in opposing-face contact impulse."""
import numpy as np
import warp as wp


@wp.kernel
def apply_jaws(base: wp.array2d[float], offset: wp.array2d[float], ff: int, mf: int,
               limit: float, motor: wp.array2d[float]):
    w,c = wp.tid()
    delta = float(0.)
    if c//2 == ff:
        delta = -offset[w,0]
    elif c//2 == mf:
        delta = offset[w,1]
    if c%2 == 1:
        delta = -delta
    motor[w,c] = wp.clamp(base[w,c]+delta,-limit,limit)


@wp.kernel
def integrate_jaws(tick: wp.array[int], step: wp.array2d[int], ref: wp.array2d[float],
                   loads: wp.array4d[float], dt: float, gain: wp.array[float],
                   error: wp.array2d[float], offset: wp.array2d[float]):
    w,j = wp.tid()
    k = step[w,j]
    target = float(0.)
    if k < ref.shape[0]:
        # The audit has completed this physical step and advanced its ring index.
        s = (tick[0]+loads.shape[0]-1)%loads.shape[0]
        error[w,j] = wp.clamp(error[w,j]+(ref[k,j]-loads[s,w,j,1+j])*dt,-.010,.010)
        target = wp.clamp(gain[w]*error[w,j],-.002,.002)
    offset[w,j] += wp.clamp(target-offset[w,j],-.08*dt,.08*dt)
    step[w,j] = wp.min(k+1,ref.shape[0])


class OpeningImpulse:
    def __init__(self, env, reference_N, gain):
        f = np.asarray(reference_N,dtype=np.float32)
        k = np.broadcast_to(np.asarray(gain,dtype=np.float32),(env.n,)).copy()
        if f.ndim!=2 or f.shape[1]!=2 or not len(f) or not np.isfinite(f).all() or np.min(f)<0:
            raise ValueError('Expected two finite, nonnegative opposing-face loads at every physical step')
        if not np.isfinite(k).all():
            raise ValueError('Invalid jaw impulse gain')
        self.reference = wp.array(f)
        self.gain = wp.array(k)
        self.offset = wp.zeros((env.n,2))
        self.error = wp.zeros_like(self.offset)
        self.step = wp.zeros((env.n,2),dtype=int)
        self.output = wp.empty_like(env.drive.strokes)
        self.ff = env.drive.pairs.index(('FF4',None))
        self.mf = env.drive.pairs.index(('MF4',None))

    def reset(self):
        self.offset.zero_()
        self.error.zero_()
        self.step.zero_()

    def apply(self, env, target):
        wp.launch(apply_jaws,dim=self.output.shape,inputs=[target,self.offset,self.ff,self.mf,
                  env.drive.params.max_travel,self.output])
        return self.output

    def observe(self, env):
        wp.launch(integrate_jaws,dim=self.offset.shape,inputs=[env.audit.tick,self.step,self.reference,
                  env.audit.signals,env.dt,self.gain,self.error,self.offset])
