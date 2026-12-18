"""Physical invariants and GPU throughput of the Flex2 transmission port."""
import json
import numpy as np
import warp as wp
from pathlib import Path
from transmission import BowdenDrive

ROOT=Path(__file__).resolve().parent
wp.config.kernel_cache_dir=str(ROOT/'.runtime/warp_cache')
wp.config.enable_backward=False
GEOMETRY=np.array([[.016502088,.0135,.015]]*3+[[.01561042,.012500007,.020]],np.float32)


def main():
    with wp.ScopedDevice('cuda:0'):
        indices=np.arange(8).reshape(1,8)
        q=wp.array(np.array([.6,.4]*4,np.float32));qd=wp.zeros(8)
        target=wp.array(np.array([.9,.9]*4,np.float32));force=wp.zeros(8)
        d=BowdenDrive(indices,8,GEOMETRY,compensation=True)
        d.apply(q,qd,target,force)
        def length(angle,a,b,r=.006):
            return np.sqrt(a*a+b*b+2*a*b*np.cos(angle)+2*r*r*(1-np.cos(angle))-2*r*(a+b)*np.sin(angle))
        jac=d.routing.numpy()[0]
        for finger in range(4):
            a,b,c=GEOMETRY[finger].astype(float)
            numeric=[-(length(x+1e-5,u,v)-length(x-1e-5,u,v))/2e-5 for x,u,v in ((.6,a,b),(.4,b,c))]
            np.testing.assert_allclose(jac[2*finger],numeric,rtol=1e-5)
        tension=d.tension.numpy()[0];coupled=d.coupling_tension.numpy()[0]
        for finger in range(4):
            tau=jac[2*finger]*tension[2*finger]+jac[2*finger+1]*tension[2*finger+1]
            delta=.006*(coupled[2*finger]-coupled[2*finger+1])
            np.testing.assert_allclose(force.numpy()[2*finger:2*finger+2],tau+[-delta,delta],atol=1e-7)
        np.testing.assert_allclose(coupled[::2],800*.006*.2,rtol=1e-5)
        assert np.all(coupled[1::2]==0)
        assert np.all(tension>=0) and np.all(tension<=8)
        q.zero_();target.fill_(-.2);d.memory.zero_();d.apply(q,qd,target,force)
        assert np.all(d.tension.numpy()[0,::2]==0),'Slack cable must not push'
        two=BowdenDrive(np.arange(16).reshape(2,8),16,GEOMETRY,compensation=True)
        q2=wp.zeros(16);v2=wp.zeros(16);f2=wp.zeros(16);targets=wp.full(16,.5)
        two.apply(q2,v2,targets,f2);before=two.memory.numpy().copy()
        # A held, equilibrated drive should not drift. Move only the neighbor.
        two.apply(q2,v2,targets,f2)
        np.testing.assert_allclose(two.memory.numpy(),before,atol=1e-7)
        targets.assign(np.array([.5]*8+[.8]*8,np.float32))
        two.reset.assign([1,0]);two.apply(q2,v2,targets,f2)
        np.testing.assert_allclose(two.memory.numpy()[0],before[0],atol=1e-7)
        assert not np.array_equal(two.memory.numpy()[1],before[1]),'Neighbor history should advance normally'
        worlds=10000
        batch=BowdenDrive(np.arange(worlds*8).reshape(worlds,8),worlds*8,GEOMETRY,compensation=True)
        qb,vb,fb=wp.zeros(worlds*8),wp.zeros(worlds*8),wp.zeros(worlds*8);tb=wp.full(worlds*8,.7)
        batch.apply(qb,vb,tb,fb);wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(100):batch.apply(qb,vb,tb,fb)
        wp.capture_launch(cap.graph);wp.synchronize();samples=[]
        for _ in range(7):
            start,end=wp.Event(enable_timing=True),wp.Event(enable_timing=True)
            wp.record_event(start);wp.capture_launch(cap.graph);wp.record_event(end)
            samples.append(wp.get_event_elapsed_time(start,end)/100)
        result={'finite_difference_R':True,'virtual_work_mapping':True,'unilateral_slack':True,
            'elastic_coupling':True,'independent_environment_reset':True,
            'benchmark':{'environments':worlds,'driven_bowden_cables':worlds*8,'passive_coupling_cables':worlds*8,
                'median_kernel_ms':float(np.median(samples)),'samples_ms':samples,
                'device':wp.get_device().name,'scope':'transmission kernel only, excludes full physics and rendering'},'pass':True}
        (ROOT/'outputs').mkdir(exist_ok=True)
        (ROOT/'outputs/transmission_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
