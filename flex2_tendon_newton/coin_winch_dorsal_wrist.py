"""Adjust the wrist winches when the finger shafts overtake a free dorsal coin."""
import numpy as np
from scipy.spatial.transform import Rotation

from coin_roll_loop_verify import anatomy


def wrist_depth_jacobian(pose, ids, pivots, axes):
    """Millimetres per radian at fixed world coin position and fixed finger angles."""
    coin = ids['training_coin']
    center = pose[coin,:3]
    probe = pose.astype(float,copy=True)
    slope = np.empty(len(axes))
    angle = .001
    for j,(pivot,axis) in enumerate(zip(pivots,axes,strict=True)):
        # Rotating the entire downstream hand is equivalent to rotating the coin inversely.
        rot = Rotation.from_rotvec(angle*axis)
        probe[coin,:3] = pivot + rot.inv().apply(center-pivot)
        positive = anatomy(probe,ids)['palmar_depth_mm']
        probe[coin,:3] = pivot + rot.apply(center-pivot)
        negative = anatomy(probe,ids)['palmar_depth_mm']
        slope[j] = (positive-negative)/(2.*angle)
    return slope


class DorsalWrist:
    def __init__(self, task, gain):
        env = task.env
        names = ['WR1','WR2']
        joints = [env.joints[n] for n in names]
        model = env.model
        self.children = model.joint_child.numpy()[joints]
        child = model.joint_X_c.numpy()[joints]
        self.origins = child[:,:3]
        self.axes = Rotation.from_quat(child[:,3:]).apply(model.joint_axis.numpy()[model.joint_qd_start.numpy()[joints]])
        self.pairs = np.array([env.drive.pairs.index((n,None)) for n in names])
        self.radius = task.radius[self.pairs]
        self.gain = np.asarray(gain)
        self.previous_depth = np.empty(env.n)
        self.offset = np.empty((env.n,len(names)))
        self.reset()

    def reset(self):
        self.previous_depth.fill(np.nan)
        self.offset.fill(0.)
        self.status = [None]*len(self.gain)

    def apply(self, task, progress, nominal, alive, *, eligible_worlds=None, clearance_mm=10.):
        result = nominal.copy()
        clearance = np.broadcast_to(clearance_mm, self.gain.shape)
        for w in np.flatnonzero(alive & (self.gain>0.)):
            self.status[w] = None
            eligible = ((progress.stage[w]==0 or (progress.stage[w]==1 and task.frame-progress.last[w]<8))
                        if eligible_worlds is None else eligible_worlds[w])
            delta = np.zeros(2)
            if eligible:
                pose = task.env.q[w]
                depth = anatomy(pose,task.ids)['palmar_depth_mm']
                previous = self.previous_depth[w]
                trend = np.clip(depth-previous,-8.,8.) if np.isfinite(previous) else 0.
                predicted = depth + trend
                error = min(0.,-clearance[w]-predicted)
                shafts = pose[self.children]
                orientation = Rotation.from_quat(shafts[:,3:])
                jac = wrist_depth_jacobian(pose,task.ids,shafts[:,:3]+orientation.apply(self.origins),
                                           orientation.apply(self.axes))
                angles = jac * error / (jac @ jac + 20.**2)
                delta = np.clip(self.gain[w]*self.radius*angles,-.012,.012)
                self.previous_depth[w] = depth
                self.status[w] = dict(depth_mm=depth,predicted_depth_mm=predicted,
                                      depth_derivative_mm_rad=jac.tolist())
            else:
                self.previous_depth[w] = np.nan
            self.offset[w] += np.clip(delta-self.offset[w],-.004,.004)
            if self.status[w] is not None:
                self.status[w]['differential_wrist_stroke_mm'] = (1000*self.offset[w]).tolist()
            result[w,2*self.pairs] += self.offset[w]
            result[w,2*self.pairs+1] -= self.offset[w]
        return result
