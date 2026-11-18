"""Catch frame/mapping regressions against the vendor's original MuJoCo model."""
import json
from types import SimpleNamespace
import numpy as np
import warp as wp
import newton
import mujoco
from common import ROOT,ASSETS
from model import build


def main():
    wp.config.kernel_cache_dir=str(ROOT/'.runtime/warp_cache')
    with wp.ScopedDevice('cpu'):
        model,names,*_=build(SimpleNamespace(gravity=0,drive='bowden',scene='gestures'))
        state=model.state();q=wp.clone(model.joint_q);qd=wp.clone(model.joint_qd)
        newton.eval_ik(model,state,q,qd)
        np.testing.assert_allclose(q.numpy(),0,atol=1e-6)
        mj=mujoco.MjModel.from_xml_path(str(ASSETS/'xml/xynova_flex2_right.xml'));data=mujoco.MjData(mj)
        desired=np.linspace(.01,.3,23).astype(np.float32)
        for i,name in enumerate(names):data.qpos[mj.joint(name).qposadr[0]]=desired[i]
        mujoco.mj_forward(mj,data)
        q.assign(desired);newton.eval_fk(model,q,model.joint_qd,state);newton.eval_ik(model,state,q,qd)
        np.testing.assert_allclose(q.numpy(),desired,atol=2e-6)
        errors=[]
        for i,name in enumerate(model.body_label):
            mj_id=mj.body(name.split('/')[-1]).id
            errors.append(float(np.linalg.norm(state.body_q.numpy()[i,:3]-data.xpos[mj_id])))
        assert max(errors)<1e-5,errors
        result={'joint_count':23,'mimic_removed':4,'initial_rest_frame_error_rad':0,
            'fk_max_body_position_difference_mujoco_mm':max(errors)*1000,'pass':True}
        (ROOT/'outputs/model_check.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
