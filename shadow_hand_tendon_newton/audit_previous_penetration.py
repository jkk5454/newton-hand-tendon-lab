"""Audit the previous video trajectory using FK and original display surfaces."""
import json
from pathlib import Path
import numpy as np
from pxr import Usd
import warp as wp
import newton
from penetration import surface_samples,PenetrationMonitor

ROOT=Path(__file__).resolve().parent
wp.config.kernel_cache_dir=str(ROOT/'.runtime/warp_cache')


def main():
    data=json.loads((ROOT/'outputs/surface_alignment/vbd_bowden_on_hydro_ovrtx.json').read_text())
    stage=Usd.Stage.Open(str(ROOT/'assets/right_hand.usda'));root=stage.GetDefaultPrim()
    root.GetVariantSet('Physics').SetVariantSelection('physics')
    root.GetVariantSet('Colliders').SetVariantSelection('simplified')
    with wp.ScopedDevice('cuda:0'):
        b=newton.ModelBuilder();b.add_usd(stage,floating=False,load_visual_shapes=True,
            enable_self_collisions=False,parse_mujoco_options=False)
        samples=surface_samples(b)
        target=b.add_link(is_kinematic=True,xform=wp.transform(wp.vec3(.365,0,.052),wp.quat_identity()))
        m=b.finalize();state=m.state();q=wp.clone(m.joint_q)
        monitor=PenetrationMonitor(m,samples,target);rows=[]
        for row in data['history']:
            q.assign(np.asarray(row['q'],np.float32));newton.eval_fk(m,q,m.joint_qd,state)
            rows.append({'t':row['t'],**monitor.sample(state)})
    names=rows[0]['by_body_mm']
    report={'source':'outputs/surface_alignment/vbd_bowden_on_hydro_ovrtx.json',
        'pose_source':'FK reconstructed from recorded joint angles; ignores small solver joint gaps',
        'max_mm':max(r['max_mm'] for r in rows),'by_body_max_mm':{
            n:max(r['by_body_mm'][n] for r in rows) for n in names},'history':rows}
    out=ROOT/'outputs/penetration_fix';out.mkdir(exist_ok=True)
    (out/'previous_penetration.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2))


if __name__=='__main__':main()
