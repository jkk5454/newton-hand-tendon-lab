"""Record release tactile_grasp states; preserve its joint/object state rewrites."""
import json
import numpy as np
from common import ROOT, DEMO, load_module


def main():
    vendor = load_module('vendor_grasp', DEMO / 'demo/isaaclab/tactile/tactile_grasp/demo.py')
    step, write_pose, tactile = vendor.sim_step, vendor.write_object_pose, vendor.summarize_tactile
    saved = {'object_pose_writes':0}
    q, target, position, force = [], [], [], []

    def save():
        if not q:return
        out = ROOT/'outputs/official'
        np.savez_compressed(out/'grasp.npz', t=np.arange(1,len(q)+1)*saved['dt'],
            q=q, target=target, names=saved['names'], object_position=position, group_force=force,
            phase=np.full(len(q),'grasp'))
        saved.update(steps=len(q), duration=len(q)*saved['dt'], finite=bool(np.isfinite(q).all()),
                     per_step_joint_state_rewrite=True, per_step_object_pose_rewrite=True)
        (out/'grasp.json').write_text(json.dumps(saved,indent=2))

    def pose(env, pos):
        saved['object_pose_writes'] += 1
        return write_pose(env, pos)

    def record(env, render=False):
        result = step(env, render)
        if saved['object_pose_writes']:
            saved['dt'] = float(env.physics_dt)
            saved['names'] = list(env.hand.joint_names)
            q.append(env.hand.data.joint_pos.torch[0].detach().cpu().numpy().copy())
            target.append(env.cur_targets[0].detach().cpu().numpy().copy())
            position.append(env.object.data.root_pos_w.torch[0].detach().cpu().numpy().copy())
        return result

    def summarize(data):
        result = tactile(data)
        force.append([result[2][name] for name in ('thumb','index','middle','ring','little')])
        # Kit's close may exit the process without unwinding Python finally.
        if len(force)%120==0:save()
        return result

    vendor.sim_step, vendor.write_object_pose, vendor.summarize_tactile = record, pose, summarize
    try:
        vendor.main()
    finally:
        save()


if __name__ == '__main__':
    main()
