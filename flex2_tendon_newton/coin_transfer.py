"""Search measured-state handoff trajectories for the Flex2 coin curriculum."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from coin_rl import CoinPhysics, HOLD_FRAMES, perturbations, write_json
from coin_validation import FPS, FINGERS, GRAPH_STEPS, GROUPS, OUT, ROOT


# Units are seconds, degrees and millimetres. The values specify joint
# targets and winch travel, so Newton still integrates every coin movement.
PARAMETERS = {
    "prepare_s": (.12, .40, .23),
    "lift_s": (.15, .46, .27),
    "finish_s": (.18, .41, .25),
    "donor_prepare_deg": (4., 28., 17.),
    "receiver_prepare_deg": (9., 36., 21.),
    "receiver_lift_deg": (0., 24., 7.),
    "donor_feed_deg": (0., 19., 9.),
    "receiver_reach_deg": (4., 19., 12.),
    "donor_clear_deg": (15., 40., 24.),
    "receiver_hold_deg": (0., 13., 4.),
    "wrist_pitch_deg": (-8., 12., 2.),
    "donor_winch_mm": (0., 3., .6),
    "receiver_winch_mm": (0., 4., 1.2),
}
BOUNDS = np.asarray(list(PARAMETERS.values()))
PIVOT_PARAMETERS = {
    "pivot_receiver_deg": (24.,54.,39.),
    "pivot_s": (.12,.38,.23),
    "release_turn_deg": (62.,100.,82.),
    "receiver_yaw_fraction": (.45,1.,.72),
}
BANK_PARAMETERS = {
    "bank_pitch_deg": (12.,35.,23.),
    "bank_yaw_deg": (16.,38.,28.),
    "bank_ramp_s": (.68,1.12,.86),
}


def parameter_names(*, pivot_roll=False, wrist_bank=False):
    return [*PARAMETERS, *(PIVOT_PARAMETERS if pivot_roll else ()), *(BANK_PARAMETERS if wrist_bank else ())]


def blend(t):
    x = np.clip(t, 0., 1.)
    return x*x*(3.-2.*x)


def select_seed(record, donor, frame_time):
    eligible = [row for row in record["frames"] if row["support_N"][donor] > .012
                and max(row["group_load_N"][g] for g in GROUPS if g != donor) < .004
                and abs(row["face_normal_z"]) >= .94
                and "body_qd" in row and "joint_target_q" in row]
    if not eligible:
        raise ValueError(f"No flat, independently supported measured frame on {donor}")
    if frame_time is None:
        return eligible[-1]
    return min(eligible,key=lambda row:abs(row["t"]-frame_time))


class AdjacentTransfer:
    """Probe one adjacent link from a measured, physically settled start."""

    def __init__(self, physics, pair, seed, *, rim_triggered=False, support_release=False,
                 pivot_roll=False, wrist_bank=False):
        self.physics = physics
        self.rim_triggered = rim_triggered
        self.support_release = support_release
        self.pivot_roll = pivot_roll
        self.wrist_bank = wrist_bank
        self.donor, self.receiver = (GROUPS.index(digit) for digit in pair)
        self.q = np.asarray(seed["body_q"],np.float32)
        self.qd = np.asarray(seed["body_qd"],np.float32)
        self.rest = np.asarray(seed["joint_target_q"],np.float32)
        self.indices = [[physics.joints[f"{digit}{axis}"] for axis in (3,4,1,2)] for digit in pair]
        self.wrist = physics.joints["WR1"]
        if self.wrist_bank:
            self.wrist_joints = [self.wrist,physics.joints["WR2"]]
            self.wrist_rate = physics.model.joint_velocity_limit.numpy()[self.wrist_joints]/FPS
        palm = self.q[physics.palm]
        self.rotation = Rotation.from_quat(palm[3:])
        d,r = (self.q[physics.bodies[f"{digit}3_Link"],:3] for digit in pair)
        self.support_centers = np.array((d,r))
        self.direction = float(np.sign(self.rotation.inv().apply(r-d)[1]))
        if not self.direction:
            raise ValueError("The two finger roots have the same lateral position")
        self.external = [GROUPS.index(key) for key in ("thumb","palm","base")]
        self.other = [i for i in range(len(GROUPS)) if i != self.receiver]
        self.scope = [i for i in range(len(GROUPS)) if i not in (self.donor,self.receiver)]

    def targets(self, params, t, lift_at, finish_at, pivot_at=None, rest=None, bank_at=None):
        time1,time2,time3,d0,r0,r1,d_yaw,r_yaw,d_out,r_end,wr,spool_d,spool_r = params[:,:len(PARAMETERS)].T
        e = self.physics
        start = np.broadcast_to(self.rest if rest is None else rest,(e.n,e.target_width))
        prepare = start.copy()
        lift = start.copy()
        finish = start.copy()
        d3,d4,d1,d2 = self.indices[0]
        r3,r4,r1_joint,r2 = self.indices[1]
        sign = self.direction
        prepare[:,d3] = np.radians(d0)
        prepare[:,r3] = np.radians(r0)
        prepare[:,r4] = np.radians(-sign*.5*r_yaw)
        if self.rim_triggered:
            prepare[:,d4] = np.radians(sign*.30*d_yaw)
            prepare[:,r4] = np.radians(-sign*.85*r_yaw)
        lift[:,d3] = 0.
        lift[:,r3] = np.radians(r1)
        lift[:,d4] = np.radians(sign*d_yaw)
        lift[:,r4] = np.radians(-sign*r_yaw)
        lift[:,[d1,d2]] = (spool_d/12.)[:,None]
        lift[:,[r1_joint,r2]] = (spool_r/12.)[:,None]
        finish[:,d3] = np.radians(d_out)
        finish[:,d4] = np.radians(-sign*5.)
        finish[:,r3] = np.radians(r_end)
        finish[:,r4] = np.radians(-sign*.3*r_yaw)
        if self.support_release:
            finish[:,r4] = lift[:,r4]
        prepare[:,self.wrist] = lift[:,self.wrist] = finish[:,self.wrist] = -np.radians(wr)
        first = blend(t/time1)[:,None]
        second = blend((t-lift_at)/time2)[:,None]
        third = blend((t-finish_at)/time3)[:,None]
        offset = len(PARAMETERS)
        if self.pivot_roll:
            receiver_down,pivot_time,_,yaw_fraction = params[:,offset:offset+len(PIVOT_PARAMETERS)].T
            offset += len(PIVOT_PARAMETERS)
            finish[:,r4] = lift[:,r4]*yaw_fraction
        target = start+(prepare-start)*first+(lift-prepare)*second+(finish-lift)*third
        if self.pivot_roll:
            # Lower the receiver along the rim before bringing it back up.
            pivot = blend((t-pivot_at)/pivot_time)*(1.-third[:,0])
            target[:,r3] += np.radians(receiver_down-r1)*pivot
        if self.wrist_bank:
            pitch,yaw,ramp_time = params[:,offset:].T
            bank = blend((t-bank_at)/ramp_time)*(1.-.75*third[:,0])
            target[:,self.wrist] += np.radians(pitch)*bank
            target[:,self.wrist_joints[1]] += sign*np.radians(yaw)*bank
        return target

    def run(self, params, perturb, capture=()):
        e = self.physics
        poses = np.broadcast_to(self.q,(e.n,e.nb,7)).copy()
        initial_coin = poses[:,e.coin]
        x,y,angle = np.asarray(perturb).T
        initial_coin[:,:3] += self.rotation.apply(np.column_stack((x,y,np.zeros(e.n))))
        initial_coin[:,2] += .0001 + .013*np.abs(np.sin(angle)) + .30*np.abs(y)
        forward = self.rotation.apply((1.,0.,0.))
        initial_coin[:,3:] = (Rotation.from_rotvec(angle[:,None]*forward)
                             * Rotation.from_quat(initial_coin[:,3:])).as_quat()
        e.reset_physics(poses,self.qd,np.ones(e.n,dtype=bool))
        rest = np.broadcast_to(self.rest,(e.n,e.target_width))
        return self._advance_phase(params,rest,np.ones(e.n,dtype=bool),capture)

    def continue_from_physics(self, params, eligible, capture=()):
        """Run the next handoff from the actual state and solver history."""
        return self._advance_phase(params,self.physics.applied_target.copy(),eligible,capture)

    def _advance_phase(self, params, rest, eligible, capture):
        e = self.physics
        poses = e.q
        inverse = Rotation.from_quat(poses[:,e.palm,3:]).inv()
        initial = poses[:,e.coin,:3].copy()
        init_local = inverse.apply(initial-poses[:,e.palm,:3])
        start_axis = inverse.apply(Rotation.from_quat(poses[:,e.coin,3:]).apply((0.,0.,1.)))
        live = eligible.copy()
        dropped = np.zeros(e.n,dtype=bool)
        external = np.zeros(e.n,dtype=bool)
        edge = np.zeros(e.n,dtype=bool)
        best_turn = np.zeros(e.n)
        toward_turn = np.zeros(e.n)
        displacement = np.zeros(e.n)
        streak = np.zeros(e.n,dtype=int)
        best = np.zeros(e.n,dtype=int)
        contacts = np.zeros(e.n,dtype=int)
        if self.rim_triggered:
            lift_at = np.full(e.n,np.inf)
            finish_at = np.full(e.n,np.inf)
        else:
            lift_at = params[:,0].copy()
            finish_at = lift_at+params[:,1]
        rim_seen = np.zeros(e.n,dtype=bool)
        rim_streak = np.zeros(e.n,dtype=int)
        catch_streak = np.zeros(e.n,dtype=int)
        pivot_at = np.full(e.n,np.inf)
        bank_at = np.full(e.n,np.inf)
        previous_wrist = rest[:,self.wrist_joints].copy() if self.wrist_bank else None
        samples = {int(i):[dict(t=0.,body_q=poses[i].tolist(),body_qd=e.qd[i].tolist(),
                               joint_target_q=rest[i].tolist(),coin_pose=poses[i,e.coin].tolist(),
                               drop_mm=0.,lateral_mm=0.,support_N=dict(zip(GROUPS,e.up[i].tolist(),strict=True)),
                               group_load_N=dict(zip(GROUPS,e.load[i].tolist(),strict=True)),
                               face_normal_z=float(start_axis[i,2]),turn_deg=0.,phase="transfer")]
                   for i in capture if eligible[i]}
        for step in range(1,e.horizon+1):
            t = step/FPS
            target = self.targets(params,t,lift_at,finish_at,pivot_at,rest,bank_at)
            if self.wrist_bank:
                wanted = target[:,self.wrist_joints]
                previous_wrist += np.clip(wanted-previous_wrist,-self.wrist_rate,self.wrist_rate)
                target[:,self.wrist_joints] = previous_wrist
            e.advance(target)
            coin = e.q[:,e.coin]
            palm = e.q[:,e.palm]
            local = Rotation.from_quat(palm[:,3:]).inv()
            axis = local.apply(Rotation.from_quat(coin[:,3:]).apply((0.,0.,1.)))
            normal = np.clip(np.einsum("ij,ij->i",axis,start_axis),-1.,1.)
            turn = np.degrees(np.arccos(normal))
            lateral = self.direction*(local.apply(coin[:,:3]-palm[:,:3])[:,1]-init_local[:,1])*1000.
            pair_support = np.maximum(e.up[:,self.donor], e.up[:,self.receiver])>.008
            eligible = live & (np.max(e.load[:,self.scope],axis=1)<.004)
            rim = eligible & (e.rim[:,self.receiver]>.006) & (e.up[:,self.donor]>.008)
            rim_seen |= rim
            rim_streak = np.where(rim,rim_streak+1,0)
            if self.wrist_bank:
                bank_ready = eligible & (rim_streak>=2) & (t>=params[:,0]*.5) & np.isinf(bank_at)
                bank_at[bank_ready] = t
            if self.rim_triggered:
                contact = (rim_streak>=2) & (t>=params[:,0]*.65)
                lift_now = live & np.isinf(lift_at) & (contact | (t>=params[:,0]+.25))
                lift_at[lift_now] = t
                lifting = t-lift_at
                leaning = pair_support & (turn>=115.) & (lateral>=3.) & (lifting>=.45*params[:,1])
                if self.pivot_roll:
                    pivot_ready = (turn>=27.) & (lateral>=5.) & (e.up[:,self.donor]>.008)
                    pivot_now = eligible & pivot_ready & np.isinf(pivot_at) & (lifting>=.70*params[:,1])
                    pivot_at[pivot_now] = t
                    pivot_elapsed = t-pivot_at
                    angle_ready = (turn>=params[:,len(PARAMETERS)+2]) & (lateral>=7.)
                    catching = angle_ready & pair_support & (e.load[:,self.receiver]>.006)
                    catch_streak = np.where(eligible & catching,catch_streak+1,0)
                    release = (catch_streak>=2) & (pivot_elapsed>=.30*params[:,len(PARAMETERS)+1])
                elif self.support_release:
                    catching = (e.up[:,self.receiver]>.012) & (turn>=120.) & (lateral>=4.)
                    catch_streak = np.where(eligible & catching,catch_streak+1,0)
                    release = (catch_streak>=2) & (lifting>=.45*params[:,1])
                else:
                    release = leaning | (lifting>=1.20*params[:,1])
                release_now = live & np.isinf(finish_at) & release
                finish_at[release_now] = t
            edge |= eligible & pair_support & (np.abs(axis[:,2])<=.42)
            best_turn = np.where(eligible & pair_support,np.maximum(best_turn,turn),best_turn)
            directed = turn*np.clip((lateral+1.)/6.,0.,1.)
            toward_turn = np.where(eligible & pair_support,np.maximum(toward_turn,directed),toward_turn)
            displacement = np.where(eligible & pair_support,np.maximum(displacement,lateral),displacement)
            receiver = eligible & (e.up[:,self.receiver]>.012) & (np.max(e.load[:,self.other],axis=1)<.006)
            contacts += receiver
            flat = receiver & edge & (turn>=150.) & (np.abs(axis[:,2])>=.94) & (lateral>=5.)
            streak = np.where(live,np.where(flat,streak+1,0),streak)
            best = np.maximum(best,streak)
            dropped |= live & ((coin[:,2]-initial[:,2]<-.035)
                           | (np.linalg.norm(coin[:,:2]-initial[:,:2],axis=1)>.055))
            external |= live & np.any(e.load[:,self.external]>=.004,axis=1)
            for i, rows in samples.items():
                if live[i]:
                    rows.append(dict(t=t,body_q=e.q[i].tolist(),body_qd=e.qd[i].tolist(),
                        joint_target_q=target[i].tolist(),coin_pose=coin[i].tolist(),
                        drop_mm=float((initial[i,2]-coin[i,2])*1000.),lateral_mm=float(lateral[i]),
                        support_N=dict(zip(GROUPS,e.up[i].tolist(),strict=True)),
                        group_load_N=dict(zip(GROUPS,e.load[i].tolist(),strict=True)),
                        face_normal_z=float(axis[i,2]),turn_deg=float(turn[i]),
                        phase="finish" if t>=finish_at[i] else "lift" if t>=lift_at[i] else "prepare"))
            live &= ~(dropped|external)
            if not live.any():
                break
        success = live & edge & (streak>=HOLD_FRAMES)
        search_turn = toward_turn if self.support_release else best_turn
        score = (search_turn/90.+np.clip(displacement,0.,25.)*.04+contacts/e.horizon
                 +.24*best + 2.*success - .4*dropped - 2.*external + .20*rim_seen)
        rows = [dict(score=float(score[i]),passed_contact_gate=bool(success[i]),dropped=bool(dropped[i]),
                     prohibited_support=bool(external[i]),edge_up=bool(edge[i]),
                     receiver_rim_contact=bool(rim_seen[i]),
                     lift_s=float(lift_at[i]) if np.isfinite(lift_at[i]) else None,
                     pivot_s=float(pivot_at[i]) if np.isfinite(pivot_at[i]) else None,
                     bank_s=float(bank_at[i]) if np.isfinite(bank_at[i]) else None,
                     finish_s=float(finish_at[i]) if np.isfinite(finish_at[i]) else None,
                     supported_turn_deg=float(best_turn[i]),supported_lateral_mm=float(displacement[i]),
                     best_flat_seconds=max(0,int(best[i])-1)/FPS,
                     terminal_flat_seconds=max(0,int(streak[i])-1)/FPS) for i in range(e.n)]
        for i, frames in samples.items():
            rows[i]["max_shell_overlap_mm"] = e.max_shell_overlap(frames)
            rows[i]["passed"] = rows[i]["passed_contact_gate"] and rows[i]["max_shell_overlap_mm"]<.25
        return rows,samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--source-time",type=float)
    p.add_argument("--pair",default="MF-RF")
    p.add_argument("--worlds",type=int,default=24)
    p.add_argument("--substeps",type=int,default=64)
    p.add_argument("--horizon",type=int,default=50)
    p.add_argument("--iterations",type=int,default=3)
    p.add_argument("--seed",type=int,default=74)
    p.add_argument("--jitter-mm",type=float,default=0.)
    p.add_argument("--jitter-deg",type=float,default=0.)
    load = p.add_mutually_exclusive_group()
    load.add_argument("--parameters",type=Path,help="Replay a saved search result")
    load.add_argument("--initial-parameters",type=Path,help="Start a new search around a saved trajectory")
    p.add_argument("--rim-triggered",action="store_true",help="Use receiver rim contact to trigger the lift")
    p.add_argument("--support-release",action="store_true",help="Keep donor support until the receiver catches the tilted coin")
    p.add_argument("--pivot-roll",action="store_true",help="Lower the receiver during the rim pivot before the catch")
    p.add_argument("--wrist-bank",action="store_true",help="Combine the wrist axes to bias gravity toward the receiving finger")
    p.add_argument("--eval-seed",type=int)
    p.add_argument("--eval-jitter-mm",type=float)
    p.add_argument("--eval-jitter-deg",type=float)
    p.add_argument("--output",type=Path,default=OUT/"curriculum_mf_rf")
    args = p.parse_args()
    pair = args.pair.split("-")
    if len(pair)!=2 or any(digit not in FINGERS for digit in pair) or abs(FINGERS.index(pair[0])-FINGERS.index(pair[1]))!=1:
        p.error("Choose two adjacent non-thumb fingers, e.g. MF-RF")
    if args.worlds<2 or args.horizon<HOLD_FRAMES or args.iterations<1 or args.substeps<GRAPH_STEPS or args.substeps%GRAPH_STEPS:
        p.error("Use multiple worlds, a positive horizon and iterations, and substeps divisible by 16")
    record=json.loads(args.source.read_text())
    seed=select_seed(record,pair[0],args.source_time)
    rng=np.random.default_rng(args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    wp.config.kernel_cache_dir=str(ROOT/".runtime"/"warp_cache")
    wp.config.enable_backward=False
    args.windowed_load=True
    best_score=-np.inf
    parameter_path = args.parameters or args.initial_parameters
    if parameter_path:
        saved = json.loads(parameter_path.read_text())
        if saved["pair"] != args.pair:
            p.error("Saved trajectory uses a different finger pair")
        if args.parameters:
            args.rim_triggered = saved.get("rim_triggered",args.rim_triggered)
            args.support_release = saved.get("support_release",args.support_release)
            args.pivot_roll = saved.get("pivot_roll",args.pivot_roll)
            args.wrist_bank = saved.get("wrist_bank",args.wrist_bank)
    args.support_release |= args.pivot_roll or args.wrist_bank
    args.rim_triggered |= args.support_release
    ranges = BOUNDS.copy()
    names = parameter_names(pivot_roll=args.pivot_roll,wrist_bank=args.wrist_bank)
    if args.rim_triggered:
        # At the measured landing pose, the receiver must extend to reach the
        # rim. Keep the supporting finger near its settled flexion meanwhile.
        ranges[names.index("donor_prepare_deg")] = (3.,12.,5.5)
        ranges[names.index("receiver_prepare_deg")] = (0.,7.,1.5)
        ranges[names.index("receiver_lift_deg")] = (0.,14.,5.)
        if args.support_release:
            ranges[names.index("donor_prepare_deg")] = (6.,24.,14.)
    if args.pivot_roll:
        ranges = np.vstack((ranges,list(PIVOT_PARAMETERS.values())))
    if args.wrist_bank:
        ranges = np.vstack((ranges,list(BANK_PARAMETERS.values())))
    lo,hi,center = ranges.T.copy()
    sigma = (hi-lo)*.26
    if parameter_path:
        fitted = np.asarray([saved["parameters"].get(name,center[i]) for i,name in enumerate(names)])
        if args.initial_parameters:
            within_bounds = (fitted>=lo) & (fitted<=hi)
            fitted = np.where(within_bounds,fitted,center)
        center = fitted
    with wp.ScopedDevice("cuda:0"):
        trial=AdjacentTransfer(CoinPhysics(args,record),pair,seed,rim_triggered=args.rim_triggered,
                               support_release=args.support_release,pivot_roll=args.pivot_roll,wrist_bank=args.wrist_bank)
        best_vector = center.copy()
        for iteration in range(1,1 if args.parameters else args.iterations+1):
            start=perf_counter()
            vectors = np.clip(rng.normal(center,sigma,(args.worlds,len(center))),lo,hi)
            vectors[0]=center
            if iteration>1:
                vectors[1]=best_vector
            offsets=perturbations(rng,args.worlds,args.jitter_mm,args.jitter_deg)
            rows,_=trial.run(vectors,offsets)
            scores=np.array([row["score"] for row in rows])
            order=np.argsort(scores)[::-1]
            elite=vectors[order[:max(2,args.worlds//5)]]
            center=.25*center+.75*np.mean(elite,axis=0)
            sigma=np.maximum((hi-lo)*.04,.4*sigma+.6*np.std(elite,axis=0))
            if scores[order[0]]>best_score:
                best_score=float(scores[order[0]])
                best_vector=vectors[order[0]].copy()
                write_json(args.output/"parameters.json",dict(pair=args.pair,source=str(args.source),source_frame_s=seed["t"],
                    rim_triggered=args.rim_triggered,support_release=args.support_release,pivot_roll=args.pivot_roll,
                    wrist_bank=args.wrist_bank,
                    parameters=dict(zip(names,best_vector.tolist(),strict=True)),probe=rows[order[0]]))
            summary=dict(iteration=iteration,pair=args.pair,substeps=args.substeps,source_frame_s=seed["t"],
                         wall_s=perf_counter()-start,worlds=args.worlds,best_score=best_score,
                         rim_triggered=args.rim_triggered,support_release=args.support_release,
                         pivot_roll=args.pivot_roll,pivot_starts=sum(row["pivot_s"] is not None for row in rows),
                         wrist_bank=args.wrist_bank,bank_starts=sum(row["bank_s"] is not None for row in rows),
                         passed_contact_gates=sum(row["passed_contact_gate"] for row in rows),
                         drops=sum(row["dropped"] for row in rows),
                         other_support=sum(row["prohibited_support"] for row in rows),
                         receiver_rim_contacts=sum(row["receiver_rim_contact"] for row in rows),
                         max_supported_turn_deg=max(row["supported_turn_deg"] for row in rows))
            write_json(args.output/f"probe_{iteration:03}.json",dict(summary=summary,trials=rows,
                parameters=vectors.tolist(),perturbations=offsets.tolist()))
            print(json.dumps(summary),flush=True)
        if not args.parameters:
            print("Re-evaluating the selected trajectory with geometric checks",flush=True)
        vectors=np.tile(best_vector,(args.worlds,1))
        eval_seed = args.seed+1000 if args.eval_seed is None else args.eval_seed
        eval_mm = args.jitter_mm if args.eval_jitter_mm is None else args.eval_jitter_mm
        eval_deg = args.jitter_deg if args.eval_jitter_deg is None else args.eval_jitter_deg
        offsets=perturbations(np.random.default_rng(eval_seed),args.worlds,eval_mm,eval_deg)
        rows,captures=trial.run(vectors,offsets,capture=range(args.worlds))
        write_json(args.output/"evaluation.json",dict(pair=args.pair,substeps=args.substeps,horizon=args.horizon,
            source_frame_s=seed["t"],eval_seed=eval_seed,rim_triggered=args.rim_triggered,
            support_release=args.support_release,
            pivot_roll=args.pivot_roll,
            wrist_bank=args.wrist_bank,
            passes=sum(row["passed"] for row in rows),trials=rows,perturbations=offsets.tolist()))
        chosen=max(range(args.worlds),key=lambda i:(rows[i]["passed"],rows[i]["score"]))
        replay={key:record[key] for key in ("body_labels","coin_mass_g","coin_radius_mm","coin_bevel_mm")}
        replay.update(frames=captures[chosen],settings=record["settings"]|{"pair":args.pair,"start_on":"fingers",
            "handoff":True,"adjacent_transfer":True,"pinch_average_load":False,"reverse":False,
            "stabilization":None,"lift_trigger_label":"双轴腕部倾斜" if args.wrist_bank else
            "跟随币缘下探" if args.pivot_roll else
            "接收承载后撤指" if args.support_release else
            "币缘触发抬指" if args.rim_triggered else "定时抬指"},
            support_centers=trial.support_centers.tolist(),fps=FPS,summary=rows[chosen])
        write_json(args.output/"trajectory.json",replay)


if __name__ == "__main__":
    main()
