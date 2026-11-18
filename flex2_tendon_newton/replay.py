"""OVRTX replay of recorded physics, using common release-v1.0.0 geometry.

This renders measured q, not controller targets. It does not run a new physical
simulation and is explicitly labelled as a replay in its sidecar metadata.
"""
import argparse
import json
import os
from types import SimpleNamespace
import numpy as np
import warp as wp
import newton
import imageio.v2 as imageio
from common import ROOT
from model import build
from rtx_backend import create_viewer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('--video',required=True)
    p.add_argument('--scene',choices=('gestures','grasp'),default='gestures')
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float,default=None)
    a=p.parse_args()
    os.environ.setdefault('PYGLET_HEADLESS','true');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
    wp.config.kernel_cache_dir=str(ROOT/'.runtime/warp_cache')
    path=ROOT/a.source
    if path.suffix=='.npz':
        data=np.load(path);q=data['q'];t=data['t'];names=data['names'].tolist()
    else:
        data=json.loads(path.read_text());q=np.array([r['q'] for r in data['history']]);t=np.array([r['t'] for r in data['history']]);names=data['names']
    config=SimpleNamespace(gravity=0,drive='direct',scene=a.scene,kh=2e7,mu=.7,object='fixed',contact_geometry='tacta',
        width=1120,height=800,viewer=False,fps=30,rtx_environment='studio')
    video=ROOT/a.video;video.parent.mkdir(parents=True,exist_ok=True)
    with wp.ScopedDevice('cuda:0'):
        model,model_names,*_=build(config);state=model.state();coordinates=wp.clone(model.joint_q)
        order=[names.index(n) for n in model_names]
        viewer,info=create_viewer(config);viewer.set_model(model);viewer.set_camera(wp.vec3(.43,.36,.4))
        viewer.camera.look_at(wp.vec3(0,0,.235));viewer.show_joints=False
        duration=min(float(t[-1])-a.start,a.duration) if a.duration is not None else float(t[-1])-a.start
        frames=round(duration*30)
        if frames<=0:raise ValueError('Replay time range is empty')
        try:
            with imageio.get_writer(str(video),fps=30,codec='libx264',quality=8) as writer:
                for frame in range(frames):
                    timestamp=a.start+(frame+1)/30
                    idx=min(len(t)-1,int(np.searchsorted(t,timestamp-1e-8)))
                    value=model.joint_q.numpy();value[:23]=q[idx,order];coordinates.assign(value)
                    newton.eval_fk(model,coordinates,model.joint_qd,state)
                    for _ in range(5 if frame==0 else 1):
                        viewer.begin_frame(timestamp);viewer.log_state(state);viewer.end_frame()
                    pixels=viewer.get_frame().numpy();writer.append_data(pixels)
                    if frame in (0,119,239,frames-1):imageio.imwrite(video.with_name(video.stem+f'_{frame:04d}.png'),pixels)
        finally:viewer.close()
    video.with_suffix('.render.json').write_text(json.dumps({'source':str(path),'measured_q_replay':True,
        'physics_resimulation':False,'display_asset':'sim-assets-v1.0.0','frames':frames,
        'start_seconds':a.start,'duration_seconds':duration,'rendering':info},indent=2))
    print('REPLAY SAVED',video)


if __name__=='__main__':main()
