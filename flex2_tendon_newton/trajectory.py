"""Commands recorded from vendor code, with explicit mimic intent for the port."""
import numpy as np
from common import ROOT, FINGERS


def reference_path(name):
    recorded = ROOT / 'outputs' / 'official' / f'{name}.npz'
    return recorded if recorded.is_file() else ROOT / 'references' / recorded.name


class Reference:
    def __init__(self, name, names):
        self.path = reference_path(name)
        data=np.load(self.path)
        order=[data['names'].tolist().index(n) for n in names]
        self.t=data['t'];self.dt=float(self.t[0]);self.duration=float(self.t[-1])
        self.q=data['q'][:,order]
        self.target=data['target'][:,order].astype(np.float32)
        self.phase=data['phase']
        # The vendor skips commanding mimic slaves. Its q-target array is not
        # the slave's intended trajectory; the master angle defines that.
        for f in FINGERS:self.target[:,names.index(f+'1')]=self.target[:,names.index(f+'2')]

    def sample(self,t):
        i=min(len(self.t)-1,max(0,int(t/self.dt)))
        return self.target[i],self.q[i],str(self.phase[i])
