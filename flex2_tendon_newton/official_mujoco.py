"""Execute the unmodified vendor motion functions, recording commands and states.

The adapter skips only wall-clock sleeps; no simulation steps or control writes
are changed. Vendor's post-step qpos mimic overwrite is deliberately preserved.
"""
import argparse
import json
import numpy as np
import mujoco
from common import ROOT, ASSETS, DEMO, DEMO_ASSETS, load_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', choices=('v1', 'demo'), default='v1')
    p.add_argument('--viewer', action='store_true')
    a = p.parse_args()
    vendor = load_module('vendor_control', DEMO / 'demo/mujoco/control_hand.py')
    model_path = (ASSETS if a.assets == 'v1' else DEMO_ASSETS) / 'xml/xynova_flex2_right.xml'
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    rows, targets, times = [], [], []
    phase, phases = ['individual'], []
    live = None
    if a.viewer:
        live = mujoco.viewer.launch_passive(model, data)

    class Recorder:
        def is_running(self):
            return live is None or live.is_running()

        def sync(self):
            rows.append(data.qpos.copy())
            targets.append(data.ctrl.copy())
            times.append(data.time)
            phases.append(phase[0])
            if live:
                live.sync()

    vendor.pause_if_running = lambda *args, **kwargs: True
    recorder = Recorder()
    try:
        assert vendor.test_individual_fingers(model, data, viewer=recorder)
        phase[0] = 'grasp'
        assert vendor.grasp_motion(model, data, viewer=recorder)
        phase[0] = 'wave'
        assert vendor.wave_hand(model, data, viewer=recorder)
    finally:
        if live:
            live.close()
    names = [model.joint(i).name for i in range(model.njnt)]
    actuator_names = [model.joint(int(model.actuator_trnid[i, 0])).name for i in range(model.nu)]
    target_q = np.zeros((len(rows), model.nq))
    for i, name in enumerate(actuator_names):
        target_q[:, names.index(name)] = np.asarray(targets)[:, i]
    for finger in ('FF','MF','RF','LF'):
        target_q[:, names.index(finger+'1')] = target_q[:, names.index(finger+'2')]
    out = ROOT / 'outputs/official'; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'mujoco_{a.assets}.npz', t=times, q=rows, target=target_q,
                        names=names, phase=phases)
    report = {'engine':'MuJoCo', 'version':mujoco.__version__, 'source':str(model_path),
              'steps':len(rows), 'duration':data.time, 'joints':names, 'actuators':model.nu,
              'gravity':model.opt.gravity.tolist(), 'vendor_mimic_qpos_overwrite':True,
              'finite':bool(np.isfinite(rows).all()), 'max_abs_q_rad':float(np.max(np.abs(rows)))}
    assert report['finite']
    (out / f'mujoco_{a.assets}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
