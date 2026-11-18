"""Instrument the release's control demo without changing its controller/model."""
import sys
import json
from types import SimpleNamespace
import numpy as np
from common import ROOT, DEMO, load_module


def main():
    vendor = load_module('vendor_isaac_control', DEMO / 'demo/isaacsim/control_demo/control_hand.py')
    args = SimpleNamespace(headless=True, hand='right', usd_dir=None, gesture='all',
                           steps=120, wait=1.0, hold=.5, loop=False)
    app = vendor.launch_simulation_app(True)
    try:
        from isaacsim.core.api import SimulationContext
        sim = SimulationContext(stage_units_in_meters=1.0)
        vendor.setup_scene(sim, headless=True)
        hand = vendor.load_hand(vendor.resolve_usd_path(args), 'xynova_flex2_right', sim, render=False)
        rows, targets, phases = [], [], []
        current = {'target':hand.get_joint_positions().copy(), 'phase':'reset'}
        original_action = hand._articulation.apply_action
        original_step = sim.step
        original_gesture = hand.apply_gesture

        def action(value):
            if value.joint_positions is not None:
                current['target'] = np.asarray(value.joint_positions).copy()
            return original_action(value)

        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            rows.append(hand.get_joint_positions().copy())
            targets.append(current['target'].copy()); phases.append(current['phase'])
            return result

        def gesture(name, *args, **kwargs):
            current['phase'] = name
            return original_gesture(name, *args, **kwargs)

        hand._articulation.apply_action = action
        hand.apply_gesture = gesture
        sim.step = step
        vendor.run_demo(hand, sim, args)
        dt = sim.get_physics_dt()
        out = ROOT / 'outputs/official'; out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'isaacsim.npz', t=np.arange(1, len(rows)+1)*dt,
                            q=rows, target=targets, names=hand.dof_names, phase=phases)
        report = {'engine':'Isaac Sim 6.1 / PhysX', 'steps':len(rows), 'dt':dt,
                  'duration':len(rows)*dt, 'joints':hand.dof_names,
                  'finite':bool(np.isfinite(rows).all()), 'max_abs_q_rad':float(np.max(np.abs(rows)))}
        assert report['finite']
        (out / 'isaacsim.json').write_text(json.dumps(report, indent=2))
        print('RECORDED', json.dumps(report), flush=True)
        hand.cleanup()
    finally:
        app.close()


if __name__ == '__main__':
    main()
