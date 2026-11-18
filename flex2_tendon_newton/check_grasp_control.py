"""Check contact stop, independent fingers, unloading recovery, manual override."""
import json
import numpy as np
import warp as wp
from common import ROOT
from grasp_control import force_stop


def main():
    wp.config.kernel_cache_dir=str(ROOT/'.runtime/warp_cache')
    with wp.ScopedDevice('cpu'):
        clock=wp.array([.2],dtype=wp.float64)
        body_ids=np.full((5,3),-1,np.int32);body_ids[:,0]=np.arange(5)
        bodies=wp.array(body_ids,dtype=int)
        joints=wp.array(np.arange(20,dtype=np.int32).reshape(5,4),dtype=int)
        amplitude=wp.ones((5,4));force=np.zeros((5,6),np.float32)
        force[0,0]=.02;force[1,3]=1.  # Pure torque must not trigger a force threshold.
        wrench=wp.array(force,dtype=wp.spatial_vector)
        manual=wp.zeros(24);frozen=wp.full(5,-1.);unloaded=wp.zeros(5)
        strength=wp.full(5,.1);target=wp.zeros(23)
        args=[clock,.001,3.5,.01,bodies,joints,amplitude,wrench,manual,frozen,unloaded,strength,target]
        def step():wp.launch(force_stop,dim=5,inputs=args)
        step()
        assert frozen.numpy()[0]>=0 and np.all(frozen.numpy()[1:]<0)
        held=float(strength.numpy()[0])
        for _ in range(30):step()
        assert abs(float(strength.numpy()[0])-held)<1e-6
        assert np.all(strength.numpy()[1:]>held)
        wrench.zero_()
        for _ in range(150):step()
        assert frozen.numpy()[0]<0 and float(strength.numpy()[0])>held+.005
        manual.assign(np.r_[np.zeros(23),1.].astype(np.float32));target.fill_(.42)
        step();assert np.allclose(target.numpy(),.42)
        manual.zero_();clock.zero_();step()
        assert np.all(frozen.numpy()<0) and np.all(strength.numpy()==0)
    report={'contact_stop':True,'independent_fingers':True,'torque_not_force':True,
            'resume_after_unload':True,'manual_override':True,'cycle_reset':True,'pass':True}
    (ROOT/'outputs/grasp_control_check.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':main()
