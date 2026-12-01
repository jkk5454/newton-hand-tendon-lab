"""Audit an offline tendon demonstration by replaying raw motor commands from reset, and measure motion."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from coin_first_handoff_ppo import load_torch
from coin_roll_loop_verify import anatomy, evaluate
from coin_winch_cpu import CPUTask
from coin_winch_task import REFERENCE_PACK, ROOT, measurements
from coin_winch_ppo import write


def motion_metrics(velocity, motors, names):
    """30 Hz measurements. Discard wrist axes and count speed changes only above the deadband."""
    finger = [i for i, name in enumerate(names) if not name.startswith("WR")]
    velocity = np.asarray(velocity)[:, finger]
    speed_change = np.diff(velocity, axis=0)
    reversals = (velocity[1:] * velocity[:-1] < 0) & (
        np.minimum(abs(velocity[1:]), abs(velocity[:-1])) > 0.15
    )
    return dict(
        seconds=len(velocity) / 30,
        finger_accel_rms_rad_s2=float(np.sqrt(np.mean((speed_change * 30) ** 2))),
        finger_jerk_rms_rad_s3=float(np.sqrt(np.mean((np.diff(speed_change, axis=0) * 900) ** 2))),
        finger_reversals_per_axis_s=float(reversals.sum() / (len(finger) * (len(velocity) - 1) / 30)),
        mean_spool_change_mm=float(np.mean(abs(np.diff(motors, axis=0))) * 1000),
    )


def certified_stage_motion(velocity, motors, names, events):
    """Measure only completed stages in a full episode initialized at rest, including its first interval."""
    v=np.asarray(velocity)
    m=np.asarray(motors)
    v=np.concatenate((np.zeros_like(v[:1]),v))
    m=np.concatenate((np.zeros_like(m[:1]),m))
    start=0
    prior='reset'
    stages=[]
    for event in events:
        end=event['frame']
        if not start<end<len(v):raise ValueError('Event must end inside the measured episode')
        duration=(end-start)/30.
        # Jerk requires at least three velocity samples across two physics output intervals.
        metric=motion_metrics(v[start:end+1],m[start:end+1],names) if end-start>=2 else {}
        metric.update(seconds=duration,start_frame=start,end_frame=end,from_event=prior,to_event=event['event'])
        stages.append(metric)
        prior=event['event']
        start=end
    return stages


def summarize(velocity, motors, names, events):
    complete = [e["frame"] for e in events if e["event"] == "return_FF_MF"]
    ends = [0] + complete
    return [motion_metrics(velocity[a:b], motors[a:b], names) for a, b in zip(ends, ends[1:])]


def drive_frame(t, w, action, index):
    e = t.env
    tension, tau = t.forces()
    return (
        e.q[w].copy(),
        t.prev[w].copy(),
        tension[w].copy(),
        tau[w].copy(),
        *t.recorded_drive(w),
        e.load[w].copy(),
        t.live_q[w].copy(),
        t.velocity[w].copy(),
        action.copy(),
        index.copy(),
    )


def write_drive_rollout(directory, t, w, states, report, rows, *, policy_inputs=None):
    e = t.env
    directory.mkdir(parents=True, exist_ok=True)
    pose, motor, T, tau, passive, moment, load, q, qd, action, posture = map(np.stack, zip(*states))
    telemetry = {}
    spool_targets = motor
    if hasattr(t, 'reel_intervals'):
        actual = np.stack([interval[:, w] for interval in t.reel_intervals[:len(rows)]])
        telemetry = dict(controller_target_m=motor, motor_m_by_interval=actual, motor_interval_s=4*e.dt)
        if getattr(e,'contact_yield',None) is not None:
            telemetry['contact_yield_N']=e.contact_yield.thresholds[w]
        motor = actual[:,-1]
    if hasattr(t, 'measured_spools'):
        actual = np.stack([substeps[:,w] for substeps in t.measured_spools[:len(rows)]])
        telemetry.update(controller_target_m=spool_targets, motor_m_by_substep=actual, physics_dt_s=e.dt)
        motor = actual[:,-1]
    if getattr(e,'bearings',None) is not None and hasattr(t,'bearing_loads'):
        bearing=np.stack([f[w] for f in t.bearing_loads[:len(rows)]])
        if getattr(e,'rotor_drag',False):
            telemetry.update(rotor_drag_Nm=bearing)
        else:
            telemetry.update(passive_hinge_Nm=bearing,net_joint_Nm=tau+bearing)
    if policy_inputs is not None:
        observed=np.asarray(policy_inputs,dtype=np.float32)
        if observed.ndim!=2 or len(observed)!=len(rows) or not np.isfinite(observed).all():
            raise ValueError('Each action needs its finite pre-action policy observation')
        telemetry['policy_observation']=observed
    np.savez_compressed(
        directory / "rollout.npz",
        initial_body_q=t.initial_poses[w],
        body_q=pose,
        body_labels=e.labels,
        hand_joints=t.names,
        q_rad=q,
        qd_rad_s=qd,
        ppo_action=action,
        posture=posture,
        motor_m=motor,
        tendon_N=T,
        passive_N=passive,
        moment_arms_m=moment,
        joint_Nm=tau,
        contact_N=load,
        cable_labels=e.drive.labels,
        dof_indices=e.drive.dof_map[0],
        radius_m=e.drive.radii,
        **telemetry,
    )
    write(directory / "audit.json", report)
    write(directory / "frames.json", rows)


def audit_guide(file, save=None, record=None, planner_protocol=None):
    torch = load_torch(ROOT.parents[1] / "newton_f/.venv/lib/python3.12/site-packages")
    with np.load(file, allow_pickle=False) as z:
        logits = z["logits"].copy()
        posture = z["posture"].astype(np.int32) if "posture" in z else None
        commands = (
            z["actions"].astype(np.float32)
            if posture is not None
            else torch.from_numpy(logits).tanh().numpy()
        )
        if commands.shape != logits.shape or (posture is not None and len(posture) != len(commands)):
            raise ValueError("Each physical command needs a matching posture and raw action")
        seed, jitter, offset = (
            int(z.get("reset_seed", 0)),
            float(z.get("start_jitter_mm", 0)),
            int(z.get("sample_offset", 0)),
        )
        cfg = {k: z[k].item() for k in ("wrist_purchase", "action_mm", "gravity")}
        alpha = float(z.get("stroke_alpha", 1.0))
    with wp.ScopedDevice("cpu"):
        t = CPUTask(
            SimpleNamespace(
                worlds=1,
                substeps=32,
                trace_substeps=True,
                reference=REFERENCE_PACK,
                wrist_purchase=cfg["wrist_purchase"],
            )
        )
        e = t.env
        e.set_gravity_m_s2(cfg["gravity"])
        t.action_mm = cfg["action_mm"]
        t.stroke_alpha = alpha
        t.reset(seed, jitter, sample_offset=offset)
        if posture is not None:
            t.repeat_end = len(t.ref)
        c, a = measurements(e)
        c0 = c[0] * 1000
        a0 = a[0]
        initial = anatomy(e.q[0], t.ids)
        centers = [c[0].copy()]
        axes = [a[0].copy()]
        loads = [e.load[0].copy()]
        rows = []
        velocity = []
        motor = []
        angles = []
        states = []
        for k, command in enumerate(commands):
            old = e.q[:, e.coin].copy()
            last = c * 1000
            if posture is not None:
                t.policy_frame = posture[k : k + 1]
            t.step(command[None])
            if record:
                index = posture[k] if posture is not None else min(k, len(t.ref) - 1)
                states.append(drive_frame(t, 0, command, np.int32(index)))
            c, a = measurements(e)
            rows.append(e.rows(k + 1, t.ids, old, last)[0])
            centers.append(c[0].copy())
            axes.append(a[0].copy())
            loads.append(e.load[0].copy())
            velocity.append(t.velocity[0].copy())
            motor.append(t.prev[0].copy())
            angles.append(t.live_q[0].copy())
        r = evaluate(rows, c0, a0, 32, requested_loops=3, initial_anatomy=initial)
        events = r["events"]
        metrics = summarize(velocity, motor, t.names, events)
        result = dict(
            file=str(file),
            reset_seed=seed,
            start_jitter_mm=jitter,
            sample_offset=offset,
            peak_direct_servo_force=e.servo_force_peak,
            peak_applied_coin_force=e.coin_input_peak,
            events=[(ev["event"], ev["frame"]) for ev in events],
            failure=r["failure"],
            laps=r["certified_loops"],
            lap_motion=metrics,
        )
        if record:
            write_drive_rollout(record, t, 0, states, r, rows)
            write(
                record / "evaluation.json",
                dict(
                    backend="cpu",
                    controller="planned_tendon_replay" if planner_protocol else "training_demonstration",
                    **({"planner_protocol":str(planner_protocol)} if planner_protocol else {}),
                    gravity=cfg["gravity"],
                    servo_ke_max=t.gains()[0],
                    servo_kd_max=t.gains()[1],
                    max_direct_servo_force=e.servo_force_peak,
                    max_applied_force_on_free_coin=e.coin_input_peak,
                    **result,
                ),
            )
        if save:
            if r["failure"] or not r["substep_telemetry_complete"] or not events:
                raise ValueError("Cannot package an uncertified trajectory")
            np.savez_compressed(
                save,
                **cfg,
                stroke_alpha=alpha,
                logits=logits,
                actions=commands,
                reset_seed=seed,
                start_jitter_mm=jitter,
                sample_offset=offset,
                **({"posture": posture} if posture is not None else {}),
                event_names=[ev["event"] for ev in events],
                event_frames=[ev["frame"] for ev in events],
                reward_centers=centers,
                reward_axes=axes,
                reward_loads=loads,
                q_rad=angles,
            )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("guides", type=Path, nargs="+")
    p.add_argument("--save-guide", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--planner-protocol",type=Path,
                   help="Identify a recorded command sequence produced by a frozen physical planner")
    p.add_argument(
        "--record",
        type=Path,
        help="Record measured poses, cable loads and substep contact for one training demonstration",
    )
    args = p.parse_args()
    if args.planner_protocol and (not args.record or not args.planner_protocol.is_file()):
        p.error("A planned replay requires a recording directory and the actual planner protocol")
    if (args.save_guide or args.record) and len(args.guides) != 1:
        p.error("Select one guide to package")
    reports = []
    for guide in args.guides:
        report = audit_guide(guide, args.save_guide, args.record,args.planner_protocol)
        reports.append(report)
        print(guide, report["laps"], report["events"][-2:], report["lap_motion"], flush=True)
        write(args.output, reports)
