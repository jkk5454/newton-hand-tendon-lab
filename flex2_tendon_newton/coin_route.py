"""Reintegrate the learned coin routes with a single reset per episode."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from coin_cycle import ROUTE, assess_cycle
from coin_rl import CoinPhysics, FLAT_NORMAL, HOLD_FRAMES, perturbations, write_json
from coin_transfer import AdjacentTransfer, parameter_names
from coin_validation import FPS, GRAPH_STEPS, GROUPS, OUT, ROOT, smooth, update_pinch_targets


def pinch_controls(record, physics):
    frames = record["frames"]
    times = np.asarray([row["t"] for row in frames])
    if len(times)<2 or not np.allclose(times,np.arange(len(times))/FPS,atol=1e-6,rtol=0.):
        raise ValueError("Use a recorded vertical-pinch run with all control targets from time zero")
    target = np.asarray([row["joint_target_q"] for row in frames],np.float32)
    if target.shape!=(len(frames),physics.target_width) or not np.isfinite(target).all():
        raise ValueError("Invalid control targets for this Flex2 model")
    if record["settings"].get("start_on")!="vertical-pinch" or frames[0]["phase"]!="pinch":
        raise ValueError("The reference must start in the vertical clamp")
    return target


def clamp_direction(physics, poses, inverse, pair):
    first,second = (physics.bodies[f"{digit}3_Link"] for digit in pair)
    span = poses[:,second,:3]-poses[:,first,:3]
    return np.sign(inverse.apply(span)[:,1])


def open_initial_clamp(physics, poses, direction, opening_deg, pair):
    """Move the two jaw angles in the initial configuration using exact FK."""
    model = physics.model
    scratch = model.state()
    scratch.body_q.assign(poses.reshape(-1,7))
    q,qd = wp.clone(model.joint_q),wp.clone(model.joint_qd)
    newton.eval_ik(model,scratch,q,qd)
    local = q.numpy().reshape(physics.n,-1)
    joints = [physics.joints[f"{digit}4"] for digit in pair]
    local[:,joints] += np.radians(opening_deg)*direction[:,None]*np.array((-1.,1.))
    lower = model.joint_limit_lower.numpy().reshape(physics.n,-1)[:,joints]
    upper = model.joint_limit_upper.numpy().reshape(physics.n,-1)[:,joints]
    local[:,joints] = np.clip(local[:,joints],lower,upper)
    q.assign(local.ravel())
    newton.eval_fk(model,q,qd,scratch)
    moved = [i for name,i in physics.bodies.items() if name.startswith(pair)]
    poses[:,moved] = scratch.body_q.numpy().reshape(physics.n,physics.nb,7)[:,moved]


def place_coin(physics, frame, offsets, opening_deg=0., pair=("FF","MF")):
    poses = np.broadcast_to(np.asarray(frame["body_q"],np.float32),
                           (physics.n,physics.nb,7)).copy()
    velocities = np.asarray(frame["body_qd"],np.float32)
    palm_orientation = Rotation.from_quat(poses[:,physics.palm,3:])
    direction = clamp_direction(physics,poses,palm_orientation.inv(),pair)
    if opening_deg:
        open_initial_clamp(physics,poses,direction,opening_deg,pair)
    x,y,tilt = np.asarray(offsets).T
    displacement = palm_orientation.apply(np.column_stack((x,y,np.zeros(physics.n))))
    forward = palm_orientation.apply(np.tile([1.,0.,0.],(physics.n,1)))
    poses[:,physics.coin,:3] += displacement
    orientations = Rotation.from_quat(poses[:,physics.coin,3:])
    poses[:,physics.coin,3:] = (Rotation.from_rotvec(tilt[:,None]*forward)*orientations).as_quat()
    physics.reset_physics(poses,velocities,np.ones(physics.n,dtype=bool))
    return direction


def capture(physics, t, targets, initial_xyz, start_y, direction, phases):
    palm = physics.q[:,physics.palm]
    coin = physics.q[:,physics.coin]
    inverse = Rotation.from_quat(palm[:,3:]).inv()
    axis = inverse.apply(Rotation.from_quat(coin[:,3:]).apply((0.,0.,1.)))
    y = inverse.apply(coin[:,:3]-palm[:,:3])[:,1]
    lateral_mm = 1000.*direction*(y-start_y)
    return [dict(t=t,phase=phases[i],body_q=physics.q[i].tolist(),body_qd=physics.qd[i].tolist(),
                 joint_target_q=targets[i].tolist(),coin_pose=coin[i].tolist(),face_normal_z=float(axis[i,2]),
                 support_N=dict(zip(GROUPS,physics.up[i].tolist(),strict=True)),
                 group_load_N=dict(zip(GROUPS,physics.load[i].tolist(),strict=True)),
                 lateral_mm=float(lateral_mm[i]),
                 drop_mm=float((initial_xyz[i,2]-coin[i,2])*1000.)) for i in range(physics.n)]


class ClampController:
    """Hold an independent instance of the bench controller per world."""

    def __init__(self, physics, settings, target, direction):
        self.args = settings
        self.joints = physics.joints
        self.pair = ("FF","MF")
        self.rest = target.copy()
        self.goal = self.rest.copy()
        self.lateral_sign = float(direction)
        self.roll_phase = "pinch"
        self.pinch_start = self.pinch_held_since = self.pinch_receiving = self.pinch_landing = None
        self.pinch_clearance_started = None
        self.pinch_yaw_relief = 0.
        self.clamp_balance = np.zeros(2)

    def update(self, t, sample):
        self.goal[:] = self.rest
        update_pinch_targets(self,t,sample)
        if self.pinch_start is None:
            load = np.array([sample["group_load_N"][digit] for digit in self.pair])
            correction = np.clip((.090-load)*3.,-.24,.20)
            self.clamp_balance = np.clip(self.clamp_balance+correction,-2.,2.5)
            fade = 1.
        else:
            fade = 1.-smooth((t-self.pinch_start)/.14)
        dofs = [self.joints["FF4"],self.joints["MF4"]]
        self.goal[dofs] += np.radians(self.clamp_balance)*self.lateral_sign*np.array((1.,-1.))*fade
        return self.goal


def pinch_settings(record, profile=None):
    settings = dict(record["settings"])
    if profile is not None:
        settings.update(pinch_squeeze_deg=profile["squeeze_deg"],pinch_tip_load_target_n=profile["load_target_n"],
                        pinch_release_lean_deg=profile["release_lean_deg"],pinch_landing_deg=profile["landing_deg"],
                        pinch_tip_motion=tuple(profile[key] for key in ("tip_s","donor_yaw_deg",
                                                                         "receiver_yaw_deg","receiver_flex_deg")))
    return SimpleNamespace(**settings)


def replay_pinch(physics, record, offsets, *, opening_deg=0., feedback=False, profiles=None):
    targets = pinch_controls(record,physics)
    direction = place_coin(physics,record["frames"][0],offsets,opening_deg)
    initial_xyz = physics.q[:,physics.coin,:3].copy()
    palm = physics.q[:,physics.palm]
    start_y = Rotation.from_quat(palm[:,3:]).inv().apply(initial_xyz-palm[:,:3])[:,1]
    histories = [[] for _ in range(physics.n)]
    feedback = feedback or profiles is not None
    if feedback:
        if profiles is None:
            profiles = [None]*physics.n
        controllers = [ClampController(physics,pinch_settings(record,profile),targets[0],sign)
                       for profile,sign in zip(profiles,direction,strict=True)]
    for step, target in enumerate(targets):
        t = step/FPS
        if feedback and step:
            target = np.stack([control.update(t,history[-1]) for control,history in zip(controllers,histories,strict=True)])
            phases = [control.roll_phase for control in controllers]
        else:
            target = np.broadcast_to(target,(physics.n,physics.target_width))
            phases = [record["frames"][step]["phase"]]*physics.n
        if step:
            physics.advance(target)
        measured = capture(physics,t,target,initial_xyz,start_y,direction,phases)
        for history, sample in zip(histories,measured,strict=True):
            history.append(sample)
    return histories,initial_xyz


def audit(physics, record, histories):
    base = {k:record[k] for k in ("body_labels","support_centers","coin_mass_g","coin_radius_mm","coin_bevel_mm")}
    base["settings"] = record["settings"] | {"substeps":physics.substeps,"pinch_average_load":True}
    base["fps"] = FPS
    summaries = []
    for rows in histories:
        for row, overlap in zip(rows,physics.shell_overlap_series(rows),strict=True):
            row["shell_overlap_mm"] = {"maximum":float(overlap)}
        summaries.append(assess_cycle(base|{"frames":rows}))
    return summaries,base


def advance_route(physics, record, histories, initial_xyz, plans):
    rows,replay = audit(physics,record,histories)
    first_passes = sum(row["completed_legs"]>0 and row["first_failure_s"] is None for row in rows)
    print(json.dumps({"pair":"FF-MF","worlds":physics.n,"passed":first_passes}),flush=True)
    stages = []
    for index, (path,plan) in enumerate(plans,1):
        pair = ROUTE[index:index+2]
        donor = GROUPS.index(pair[0])
        other = [i for i in range(len(GROUPS)) if i!=donor]
        good_prefix = np.asarray([row["completed_legs"]==index and row["first_failure_s"] is None
                                  for row in rows])
        current = np.array([frames[-1]["face_normal_z"] for frames in histories])
        ready = (good_prefix & (np.abs(current)>=FLAT_NORMAL) & (physics.up[:,donor]>.012)
                 & (np.max(physics.load[:,other],axis=1)<.004))
        result = dict(pair=plan["pair"],source=str(path),eligible=int(ready.sum()),passed=0)
        if not ready.any():
            stages.append(result)
            break
        seed = histories[int(np.flatnonzero(ready)[0])][-1]
        pivot = plan.get("pivot_roll",False)
        bank = plan.get("wrist_bank",False)
        support = plan.get("support_release",False) or pivot or bank
        phase = AdjacentTransfer(physics,pair,seed,rim_triggered=plan.get("rim_triggered",False) or support,
                                 support_release=support,pivot_roll=pivot,wrist_bank=bank)
        names = parameter_names(pivot_roll=pivot,wrist_bank=bank)
        parameters = np.asarray([plan["parameters"][key] for key in names],dtype=float)
        if not np.isfinite(parameters).all():
            raise ValueError(f"Nonfinite handoff parameters in {path}")
        targets = np.broadcast_to(parameters,(physics.n,len(parameters)))
        print(json.dumps({"pair":plan["pair"],"eligible":int(ready.sum()),"stage":"advancing"}),flush=True)
        scores,captures = phase.continue_from_physics(targets,ready,capture=np.flatnonzero(ready))
        for world,capture_rows in captures.items():
            for sample in capture_rows[1:]:
                sample["t"] = len(histories[world])/FPS
                sample["drop_mm"] = float((initial_xyz[world,2]-sample["coin_pose"][2])*1000.)
                sample["route_pair"] = list(pair)
                histories[world].append(sample)
        rows,replay = audit(physics,record,histories)
        result["passed"] = sum(row["completed_legs"]>=index+1 and row["first_failure_s"] is None
                               for row in rows)
        result["trials"] = scores
        stages.append(result)
        print(json.dumps({key:result[key] for key in ("pair","eligible","passed")}),flush=True)
    if stages:
        replay["settings"]["continuous_route"] = True
    return rows,replay,stages,first_passes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True,help="Recorded vertical-clamp targets")
    p.add_argument("--worlds",type=int,default=16)
    p.add_argument("--substeps",type=int,default=128)
    p.add_argument("--seed",type=int,default=94009)
    p.add_argument("--jitter-mm",type=float,default=.5)
    p.add_argument("--jitter-deg",type=float,default=1.)
    p.add_argument("--initial-open-deg",type=float,help="Initial jaw clearance per finger, in degrees")
    p.add_argument("--pinch-feedback",action="store_true",help="Balance the initial clamp using live contact loads")
    p.add_argument("--pinch-parameters",type=Path,help="Use a trained vertical-clamp feedback profile")
    p.add_argument("--handoff-parameters",type=Path,action="append",default=[],
                   help="Append a handoff controller in the fixed route order")
    p.add_argument("--stage-horizon",type=int,default=54)
    p.add_argument("--output",type=Path,default=OUT/"curriculum_route_prefix")
    args = p.parse_args()
    if args.worlds<1 or args.substeps<GRAPH_STEPS or args.substeps%GRAPH_STEPS or args.stage_horizon<HOLD_FRAMES:
        p.error("Use a positive world count and substeps divisible by 16")
    args.horizon = args.stage_horizon
    args.windowed_load = True
    record = json.loads(args.source.read_text())
    trained = json.loads(args.pinch_parameters.read_text()) if args.pinch_parameters else None
    profile = trained["parameters"] if trained else None
    if args.initial_open_deg is None:
        args.initial_open_deg = trained.get("opening_deg",0.) if trained else 0.
    if not np.isfinite(args.initial_open_deg) or args.initial_open_deg<0.:
        p.error("Use finite, nonnegative jaw clearance")
    args.pinch_feedback |= profile is not None
    if len(args.handoff_parameters)>len(ROUTE)-2:
        p.error("Too many controllers for the fixed route")
    plans = [(path,json.loads(path.read_text())) for path in args.handoff_parameters]
    for i, (path,plan) in enumerate(plans,1):
        if plan["pair"]!="-".join(ROUTE[i:i+2]):
            p.error(f"Controller {path} does not match route stage {i+1}")
    offsets = perturbations(np.random.default_rng(args.seed),args.worlds,args.jitter_mm,args.jitter_deg)
    args.output.mkdir(parents=True,exist_ok=True)
    wp.config.kernel_cache_dir = str(ROOT/".runtime"/"warp_cache")
    wp.config.enable_backward = False
    with wp.ScopedDevice("cuda:0"):
        physics = CoinPhysics(args,record)
        histories,initial_xyz = replay_pinch(physics,record,offsets,opening_deg=args.initial_open_deg,
                                             feedback=args.pinch_feedback,
                                             profiles=[profile]*physics.n if profile is not None else None)
        rows,replay,stages,reached = advance_route(physics,record,histories,initial_xyz,plans)
        report=dict(worlds=args.worlds,substeps=args.substeps,source=str(args.source),
                    seed=args.seed,offsets=offsets.tolist(),initial_resets_per_world=1,
                    initial_open_deg=args.initial_open_deg,pinch_feedback=args.pinch_feedback,
                    pinch_profile=str(args.pinch_parameters) if args.pinch_parameters else None,
                    first_handoff_passes=reached,full_route_passes=sum(row["passed"] for row in rows),
                    stages=stages,trials=rows)
        write_json(args.output/"evaluation.json",report)
        shown=max(range(args.worlds),key=lambda i:(rows[i]["completed_legs"],len(histories[i]),
                                                  rows[i]["first_failure_s"] is None))
        replay["settings"] |= vars(pinch_settings(record,profile))
        replay["settings"] |= {"substeps":args.substeps,"pinch_average_load":True,
                               "initial_open_deg":args.initial_open_deg,"pinch_feedback":args.pinch_feedback}
        write_json(args.output/"trajectory.json",replay|{"frames":histories[shown],"summary":rows[shown],
                   "example_world":shown})
        print(json.dumps({key:report[key] for key in ("worlds","first_handoff_passes","full_route_passes")}),flush=True)


if __name__ == "__main__":
    main()
