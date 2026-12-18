"""Numerical checks: pressure-patch twist, Bowden nonlinearity, GPU throughput."""
import argparse
import json
from pathlib import Path
import numpy as np
import warp as wp
import newton
from bowden import BowdenDrive, Parameters
from hydro import HydroContact, material

ROOT = Path(__file__).resolve().parent
wp.config.enable_backward = False
wp.config.kernel_cache_dir = str(ROOT / ".runtime/warp_cache")


def check_hydro():
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    fixed = builder.add_link(is_kinematic=True, label="pad")
    ball = builder.add_body(xform=wp.transform(wp.vec3(0, 0, .015), wp.quat_identity()),
        mass=.1, inertia=wp.mat33(np.eye(3)*(.4*.1*.012**2)), lock_inertia=True, label="twist_probe")
    cfg = material(kh=2e7, mu=.7)
    a = builder.add_shape_box(fixed, hx=.018, hy=.018, hz=.005, cfg=cfg)
    b = builder.add_shape_sphere(ball, radius=.012, cfg=cfg)
    builder.color()
    model = builder.finalize(); state = model.state()
    velocity = state.body_qd.numpy(); velocity[ball, 5] = 2
    state.body_qd.assign(velocity)
    contact = HydroContact(model, [(a,b)])
    contact.apply(state, 1/960)
    force = contact.wrenches.numpy()
    baseline = force[ball].copy()
    assert contact.sample()["contact_count"] > 3
    assert baseline[2] > 0 and baseline[5] < -1e-5, baseline
    np.testing.assert_allclose(force[:, :3].sum(axis=0), 0, atol=1e-5)
    model.shape_material_mu.zero_()
    contact.apply(state, 1/960)
    frictionless = contact.wrenches.numpy()[ball]
    assert abs(frictionless[5]) < abs(baseline[5])*.01
    model.shape_material_kh.assign(model.shape_material_kh.numpy()*2)
    contact.apply(state, 1/960)
    doubled = contact.wrenches.numpy()[ball, 2]
    np.testing.assert_allclose(doubled, 2*baseline[2], rtol=.02)
    return {"contacts":contact.sample()["contact_count"], "normal_force_N":float(baseline[2]),
            "twist_resistance_Nm":float(baseline[5]), "frictionless_twist_Nm":float(frictionless[5]),
            "double_kh_normal_force_N":float(doubled), "point_torsion_coefficient":0, "pass":True}


def check_bowden():
    index = np.arange(8).reshape(1,8)
    q, qd, f = wp.zeros(8), wp.zeros(8), wp.zeros(8)
    drive = BowdenDrive(index, 8)
    drive.command.assign([.5]); drive.apply(q, qd, f)
    # Exact Capstan ratio when all other losses are disabled.
    p = Parameters(slack=0, backlash=0, dahl_force=0)
    drive.actual_gpu.assign(p.array()); drive.memory.zero_(); drive.apply(q, qd, f)
    ratio = np.exp(-p.mu*p.wrap)
    expected = 2*(p.stiffness*.012+p.preload)*ratio/(1+ratio)
    np.testing.assert_allclose(drive.tension_in.numpy()[0,::2], expected/ratio, rtol=1e-5)
    np.testing.assert_allclose(drive.tension.numpy()[0,::2], expected, rtol=1e-5)
    # R(q) matches numerical derivative of cable length at nonzero angles.
    angles = np.array([.6,1.0]*4,dtype=np.float32);q.assign(angles);drive.apply(q,qd,f)
    def length(q,a,b,r=.008):
        return np.sqrt(a*a+b*b+2*a*b*np.cos(q)+2*r*r*(1-np.cos(q))-2*r*(a+b)*np.sin(q))
    numeric = [-(length(x+1e-5,a,b)-length(x-1e-5,a,b))/2e-5 for x,a,b in [(.6,.015,.0125),(1.,.0125,.018)]]
    np.testing.assert_allclose(drive.routing.numpy()[0,0], numeric, rtol=1e-5)
    route, tension = drive.routing.numpy()[0], drive.tension.numpy()[0]
    np.testing.assert_allclose(f.numpy()[:2], route[0]*tension[0]+route[1]*tension[1], atol=1e-7)
    drive.command.assign([-1]);drive.memory.zero_();drive.apply(q,qd,f)
    assert np.all(drive.tension.numpy()[0,::2]==0), "Slack cable must not push"
    # Independent plant and compensation states; displacement-controlled ramp.
    q.zero_(); commands=np.r_[np.linspace(0,1,180),np.linspace(1,0,180)]
    traces={};errors={}
    for enabled in (False,True):
        d=BowdenDrive(index,8,compensation=enabled);history=[]
        for u in commands:
            d.command.assign([u]);d.apply(q,qd,f)
            history.append([float(u),float(d.requested.numpy()[0,0]),float(d.tension.numpy()[0,0]),float(d.motor.numpy()[0,0])])
        h=np.asarray(history); traces[str(enabled)]=h.tolist()
        errors[str(enabled)]=float(np.sqrt(np.mean((h[:,1]-h[:,2])**2)))
    assert errors["True"]<errors["False"]*.3,errors
    h=np.array(traces["False"])
    hysteresis_gap=abs(h[90,2]-h[-91,2])
    assert hysteresis_gap>.05,hysteresis_gap
    mismatch_errors = {}
    mismatch = Parameters(mu=.16, slack=.0007, backlash=.0006, stiffness=190, dahl_force=.2)
    for enabled in (False, True):
        d=BowdenDrive(index,8,compensation=enabled);d.actual_gpu.assign(mismatch.array());err=[]
        for u in commands:
            d.command.assign([u]);d.apply(q,qd,f)
            err.append(float(d.requested.numpy()[0,0]-d.tension.numpy()[0,0]))
        mismatch_errors[str(enabled)] = float(np.sqrt(np.mean(np.square(err))))
    assert mismatch_errors['True'] < mismatch_errors['False']
    # Selective reset must reproduce a fresh environment without touching neighbors.
    d=BowdenDrive(np.arange(16).reshape(2,8),16);q2=wp.zeros(16);v2=wp.zeros(16);f2=wp.zeros(16)
    d.command.assign([.8,.4]);d.apply(q2,v2,f2);before=d.memory.numpy().copy()
    d.reset.assign([1,0]);d.command.assign([0,.4]);d.apply(q2,v2,f2)
    fresh=BowdenDrive(index,8);fresh.apply(q,qd,f)
    np.testing.assert_allclose(d.memory.numpy()[0],fresh.memory.numpy()[0],atol=1e-8)
    np.testing.assert_allclose(d.memory.numpy()[1],before[1],atol=1e-8)
    return {"capstan_expected_N":float(expected),"hysteresis_gap_N":float(hysteresis_gap),
            "uncompensated_rmse_N":errors["False"],"compensated_rmse_N":errors["True"],
            "mismatched_parameters_rmse_N":mismatch_errors,"pass":True},traces


def benchmark():
    worlds=10000
    d=BowdenDrive(np.arange(worlds*8).reshape(worlds,8),worlds*8,compensation=True)
    q,qd,f=wp.zeros(worlds*8),wp.zeros(worlds*8),wp.zeros(worlds*8)
    d.command.fill_(.6); d.apply(q,qd,f);wp.synchronize()
    with wp.ScopedCapture() as capture:
        for _ in range(100):d.apply(q,qd,f)
    wp.capture_launch(capture.graph);wp.synchronize()
    times=[]
    for _ in range(7):
        start,end=wp.Event(enable_timing=True),wp.Event(enable_timing=True)
        wp.record_event(start);wp.capture_launch(capture.graph);wp.record_event(end)
        times.append(wp.get_event_elapsed_time(start,end)/100)
    return {"environments":worlds,"cables":worlds*8,"dofs":worlds*8,
            "median_kernel_ms":float(np.median(times)),"samples_ms":times,
            "scope":"transmission kernel only; excludes collision, rigid solver, IK, rendering and transfers",
            "device":wp.get_device().name}


def main():
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['hydro','bowden','all'],default='all');a=p.parse_args()
    out=ROOT/'outputs/hydro_bowden';out.mkdir(parents=True,exist_ok=True)
    with wp.ScopedDevice('cuda:0'):
        results={}
        if a.part in ('hydro','all'):results['hydro']=check_hydro()
        if a.part in ('bowden','all'):
            results['bowden'],trace=check_bowden();results['benchmark']=benchmark()
            (out/'bowden_traces.json').write_text(json.dumps(trace))
        (out/f'checks_{a.part}.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
