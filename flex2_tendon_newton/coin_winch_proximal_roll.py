"""Reproduce the measured relative motion of the proximal finger links using MCP winches."""
import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_gpu_path_ppo import LoadedSurfaces


DIGITS = ('FF', 'MF', 'RF')


def palm_markers(poses, palm, proximal, distal, fractions):
    """Material points on the proximal link centrelines, expressed in the wrist frame (m)."""
    begin = poses[proximal, :3]
    markers = begin + fractions[:, None] * (poses[distal, :3] - begin)
    return Rotation.from_quat(poses[palm, 3:]).inv().apply(markers - poses[palm, :3])


def source_path(folder, before_release, caught):
    with np.load(folder/'rollout.npz') as archive:
        labels = [s.rsplit('/', 1)[-1] for s in archive['body_labels']]
        poses = archive['body_q'][before_release:caught + 1]
    proximal = [labels.index(d+'3_Link') for d in DIGITS]
    distal = [labels.index(d+'2_Link') for d in DIGITS]
    palm = labels.index('WR2_Link')
    first = poses[0]
    shaft = first[distal, :3] - first[proximal, :3]
    offset = first[labels.index('training_coin'), :3] - first[proximal, :3]
    fractions = np.clip(np.sum(offset*shaft, axis=1)/np.sum(shaft**2, axis=1), 0., 1.)
    path = np.stack([palm_markers(q, palm, proximal, distal, fractions) for q in poses])
    return fractions, path


def centered_preparation(current, reference):
    """Preserve the pinch midpoint while preparing the source arrangement of all three shafts."""
    return reference + (current[:2] - reference[:2]).mean(axis=0)


class ProximalRoll:
    def __init__(self, t, folder, release, caught, modes):
        e = t.env
        self.modes = modes
        self.fractions, self.path = source_path(folder, release-1, caught)
        self.proximal = [e.ids[d+'3_Link'] for d in DIGITS]
        self.distal = [e.ids[d+'2_Link'] for d in DIGITS]
        self.geometry = LoadedSurfaces(t, DIGITS)
        self.pairs = np.array([[e.drive.pairs.index((d+i, None)) for i in ('4','3')] for d in DIGITS])
        self.radius = t.radius[self.pairs]
        self.count = np.full(e.n, -1)
        self.prepared = np.zeros((e.n, 3, 3))
        self.entry = np.zeros_like(self.prepared)
        self.offset = np.zeros((e.n, 3, 2))
        self.previous = np.zeros_like(t.env.drive.strokes.numpy())
        self.start_age = np.zeros(e.n)
        self.ready = np.zeros(e.n, int)
        self.released = np.zeros(e.n, bool)
        self.status = [None]*e.n

    def reset(self):
        self.count.fill(-1)
        self.status = [None]*len(self.count)

    def apply(self,t,p,age,nominal,alive):
        out = nominal.copy()
        e = t.env
        for w in np.flatnonzero(alive & (p.stage==1)):
            mode = self.modes[w]
            if mode is None:continue
            body = e.q[w]
            markers = palm_markers(body, e.palm, self.proximal, self.distal, self.fractions)
            if self.count[w] != p.count[w]:
                self.entry[w] = markers
                self.prepared[w] = centered_preparation(markers,self.path[0]) if mode!='immediate' else markers
                self.offset[w] = 0.
                self.previous[w] = t.prev[w]
                self.count[w] = p.count[w]
                self.ready[w] = 0
                self.released[w] = mode=='immediate'
                self.start_age[w] = age[w]
            elapsed = t.frame-p.last[w]
            pair_error = (self.prepared[w,0]-self.prepared[w,1]) - (markers[0]-markers[1])
            if not self.released[w]:
                # Seat the two supporting links before trying the relative shear measured at release.
                ready = min(e.load[w,:2])>=.012 and np.linalg.norm(pair_error[1:])<=.0025
                self.ready[w] = self.ready[w]+1 if ready else 0
                if self.ready[w]>=2:
                    self.released[w] = True
                    self.start_age[w] = age[w]
            position = np.clip(age[w]-self.start_age[w]+1.,0.,len(self.path)-1) if self.released[w] else 0.
            i = int(position)
            relative = self.path[i] + (position-i)*(self.path[min(i+1,len(self.path)-1)]-self.path[i])-self.path[0]
            seat = min((elapsed+1)/3.,1.)
            target = self.entry[w]+seat*(self.prepared[w]-self.entry[w])+relative
            palm = Rotation.from_quat(body[e.palm,3:])
            for j,digit in enumerate(DIGITS):
                children,local_origin,local_axis,_,_ = self.geometry.digits[digit]
                shafts = body[children[:2]]
                orient = Rotation.from_quat(shafts[:,3:])
                pivots = shafts[:,:3]+orient.apply(local_origin[:2])
                axes = orient.apply(local_axis[:2])
                point = body[e.palm,:3]+palm.apply(markers[j])
                jac = palm.inv().apply(np.cross(axes,point-pivots)).T[1:,:]
                error = (target[j]-markers[j])[1:]
                dq = np.linalg.solve(jac.T@jac+np.eye(2)*.004**2,jac.T@error)
                demand = np.clip(4.*self.radius[j]*dq,-.014,.014)
                self.offset[w,j] += np.clip(demand-self.offset[w,j],-.003,.003)
                pairs = self.pairs[j]
                for side,sign in ((0,1.),(1,-1.)):
                    channels = 2*pairs+side
                    if mode=='anchored':
                        out[w,channels] += seat*(self.previous[w,channels]-out[w,channels])
                    out[w,channels] += sign*self.offset[w,j]
            self.status[w] = dict(released=bool(self.released[w]), path_frame=float(position),
                                  pair_error_yz_mm=(1000*pair_error[1:]).tolist(),
                                  marker_yz_mm=(1000*markers[:,1:]).tolist(),
                                  target_yz_mm=(1000*target[:,1:]).tolist(),
                                  max_mcp_delta_mm=float(1000*np.abs(self.offset[w]).max()))
        return out
