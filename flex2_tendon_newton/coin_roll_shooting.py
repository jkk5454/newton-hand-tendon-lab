"""CPU MuJoCo trajectory search for a free coin using the Flex2 release hand."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import mujoco.rollout as mr
import numpy as np
from common import ASSETS, ROOT
from scipy.spatial.transform import Rotation

RESULTS = ROOT / "outputs/coin_validation"
FIRST = RESULTS / "pinch_bridge_grip_feedback_paired/trajectory.json"
SECOND = RESULTS / "four_finger_track_probe/trajectory.json"
GRAVITY = 9.81
FPS = 30


def native_quat(rotation):
    return np.roll(rotation.as_quat(), 1, axis=-1)


def pose_rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1, axis=-1))


def vec(values):
    return " ".join(str(x) for x in values)


def hand_scene(dt, stiffness, contact_time):
    path = ASSETS / "xml/xynova_flex2_right.xml"
    doc = ET.parse(path).getroot()
    for mesh in doc.findall("asset/mesh"):
        mesh.set("file", str((path.parent / mesh.get("file")).resolve()))
    base = doc.find("worldbody/body")
    rot = Rotation.from_euler("x", np.pi) * Rotation.from_euler("y", -np.pi / 2)
    base.set("quat", vec(native_quat(rot)))
    base.set("pos", "0 0 .18")
    option = doc.find("option")
    option.set("timestep", str(dt))
    option.set("cone", "elliptic")
    for joint in doc.findall(".//worldbody//joint"):
        joint.set("armature", ".0001")
        joint.set("damping", ".015")
    for geom in doc.findall(".//worldbody//geom"):
        geom.set("friction", ".7 .00015 .00002")
    coin = ET.SubElement(doc.find("worldbody"), "body", name="training_coin")
    ET.SubElement(coin, "freejoint", name="coin")
    ET.SubElement(
        coin,
        "geom",
        name="coin",
        type="cylinder",
        size=".013 .001",
        mass=".0055",
        friction=".7 .00015 .00002",
        condim="3",
        priority="1",
        solref=".003 1",
        solimp=".95 .99 .001",
        rgba=".8 .55 .12 1",
    )
    if contact_time is not None:
        coin.find("geom").set("solref", f"{contact_time} 1")
        coin.find("geom").set("solimp", ".995 .999 .001")
    sensors = ET.SubElement(doc, "sensor")
    ET.SubElement(sensors, "contact", name="overlap", geom1="coin", data="dist", reduce="mindist")
    for finger in ("FF", "MF", "RF", "LF"):
        ET.SubElement(
            sensors,
            "contact",
            name=finger,
            subtree1=finger + "4_Link",
            geom2="coin",
            data="force",
            reduce="netforce",
        )
    ET.SubElement(sensors, "framezaxis", objtype="xbody", objname="training_coin", name="normal")
    ET.SubElement(
        sensors,
        "framezaxis",
        objtype="xbody",
        objname="training_coin",
        reftype="xbody",
        refname="WR2_Link",
        name="normal_palm",
    )
    for finger in ("RF", "LF"):
        ET.SubElement(
            sensors,
            "contact",
            name=finger + "_point",
            subtree1=finger + "4_Link",
            geom2="coin",
            data="found pos",
            reduce="maxforce",
        )
    ET.SubElement(sensors, "framepos", objtype="xbody", objname="training_coin", name="coin_pos")
    for actuator in doc.find("actuator"):
        kp = float(actuator.get("kp")) * stiffness
        actuator.set("kp", str(kp))
        # Track the measured motion with the actuator's existing physical effort cap.
        actuator.set(
            "kv", str((0.095 if actuator.get("joint").startswith("WR") else 0.035) * np.sqrt(stiffness))
        )
    model = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_WARMSTART)
    return model


class Shooting:
    def __init__(self, substeps=24, stiffness=2, threads=4, contact_time=None):
        self.stiffness, self.contact_time = stiffness, contact_time
        self.substeps = substeps
        self.model = m = hand_scene(1 / (FPS * substeps), stiffness, contact_time)
        self.data = [mj.MjData(m) for _ in range(threads)]
        self.names = [m.actuator(i).name for i in range(m.nu)]
        self.frames = []
        self.read_reference(FIRST, reset=True)
        self.seam = len(self.frames) - 1
        self.read_reference(SECOND, reset=False)
        self.reference_q = np.asarray(self.frames)
        self.nq = m.nq
        self.coin_adr = m.joint("coin").qposadr.item()
        self.moving = [m.joint(j).qposadr.item() for j in self.names]
        self.act = {j: i for i, j in enumerate(self.names)}
        self.coin_body = m.body("training_coin").id
        self.palm = m.body("WR2_Link").id

    def read_reference(self, filename, reset):
        m = self.model
        data = json.loads(filename.read_bytes())
        labels = [s.rsplit("/", 1)[-1] for s in data["body_labels"]]
        pose = np.array([r["body_q"] for r in data["frames"]])
        angles = np.empty((len(pose), m.nu))
        for i, name in enumerate(self.names):
            body = m.body(name + "_Link").id
            parent = int(m.body_parentid[body])
            parent_name = m.body(parent).name
            world = Rotation.from_quat(pose[:, labels.index(name + "_Link"), 3:])
            prot = (
                Rotation.from_quat(pose[:, labels.index(parent_name), 3:])
                if parent_name in labels
                else pose_rotation(m.body_quat[parent])
            )
            relative = (prot * pose_rotation(m.body_quat[body])).inv() * world
            xyzw = relative.as_quat()
            a = 2 * np.arctan2(xyzw[:, 2], xyzw[:, 3])
            angles[:, i] = (a + np.pi) % (2 * np.pi) - np.pi
        coin = pose[:, labels.index("training_coin")]
        q = np.tile(m.qpos0, (len(pose), 1))
        for i, j in enumerate(self.names):
            q[:, m.joint(j).qposadr.item()] = angles[:, i]
        adr = m.joint("coin").qposadr.item()
        q[:, adr : adr + 3] = coin[:, :3]
        q[:, adr + 3 :] = np.roll(coin[:, 3:], 1, axis=1)
        if reset:
            self.source = data
            self.ref_labels = labels
        self.frames.extend(q if reset else q[1:])

    def initial(self, xyz=(0, 0, 0), tilt=0):
        m, d = self.model, self.data[0]
        mj.mj_resetData(m, d)
        d.qpos[:] = self.reference_q[0]
        a = self.coin_adr
        d.qpos[a : a + 3] += xyz
        d.qpos[a + 3 :] = native_quat(Rotation.from_euler("x", tilt) * pose_rotation(d.qpos[a + 3 :]))
        v = np.array(self.source["frames"][0]["body_qd"])
        coin_v = v[self.ref_labels.index("training_coin")]
        d.qvel[-6:-3] = coin_v[:3]
        d.qvel[-3:] = pose_rotation(d.qpos[-4:]).inv().apply(coin_v[3:])
        for name in self.names:
            body = m.body(name + "_Link").id
            parent = m.body(int(m.body_parentid[body])).name
            index = self.ref_labels.index(name + "_Link")
            omega = v[index, 3:].copy()
            if parent in self.ref_labels:
                omega -= v[self.ref_labels.index(parent), 3:]
            omega = Rotation.from_quat(self.source["frames"][0]["body_q"][index][3:]).inv().apply(omega)
            d.qvel[m.joint(name).dofadr.item()] = omega[2]
        mj.mj_forward(m, d)
        state = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS))
        mj.mj_getState(m, d, state, mj.mjtState.mjSTATE_FULLPHYSICS)
        return state

    def controls(self):
        hand = self.reference_q[:, self.moving]
        time = np.arange((len(hand) - 1) * self.substeps) / self.substeps
        lower = time.astype(int)
        blend = (time - lower)[:, None]
        return hand[lower] * (1 - blend) + hand[lower + 1] * blend

    def simulate(self, ctrl, state):
        states, _ = mr.rollout(self.model, self.data, state, ctrl, persistent_pool=True)
        return states

    def errors(self, states, start=0):
        a = 1 + self.coin_adr
        end = states.shape[1] // self.substeps
        frames = states[:, self.substeps - 1 :: self.substeps]
        ref = self.reference_q[start + 1 : start + end + 1, self.coin_adr :]
        pos = np.linalg.norm(frames[:, :, a : a + 3] - ref[None, :, :3], axis=2) * 1000
        face = (
            pose_rotation(frames[:, :, a + 3 : a + 7].reshape(-1, 4))
            .apply([0, 0, 1])
            .reshape(len(frames), -1, 3)
        )
        target = pose_rotation(ref[:, 3:]).apply([0, 0, 1])
        deg = np.degrees(np.arccos(np.clip((face * target).sum(2), -1, 1)))
        return pos, deg


def optimize(
    trial,
    out,
    population,
    seed,
    budget,
    length,
    lookahead,
    contact_cost,
    prefix=None,
    restart_frame=0,
    target_contacts=False,
):
    """Receding-horizon shooting. Only hand actuator commands enter the forward rollout."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    m = trial.model
    step = trial.substeps
    if target_contacts:
        # Extend the desired secured pose; only hand control targets enter the physics solver.
        stable = trial.seam + 15
        trial.reference_q[stable + 1 :] = trial.reference_q[stable]
    nominal = trial.controls()
    start_state = trial.initial()
    state = start_state.copy()
    actual = []
    bound = m.actuator_ctrlrange
    previous = nominal[0].copy()
    stop = min(budget, len(nominal) // step)
    logs = []
    if prefix is not None:
        saved = np.load(prefix / "shooting.npz")
        head = saved["ctrl"][: restart_frame * step]
        if len(head) != restart_frame * step or not 0 < restart_frame < stop:
            raise ValueError("Requested prefix extends outside the shooting horizon")
        if not np.array_equal(saved["initial"], start_state):
            raise ValueError("The CPU hand and coin initialization must match the prefix")
        state = trial.simulate(head[None], start_state[None])[0, -1].copy()
        if not np.allclose(saved["state"][restart_frame - 1], state, rtol=0, atol=1e-9):
            raise ValueError("Reintegrated prefix differs from the saved dynamics")
        actual.append(head)
        previous = head[-1]
    for frame in range(restart_frame, stop, length):
        count = min(lookahead, len(nominal) // step - frame)
        keep = min(length, stop - frame)
        times = np.arange(count * step) + 1
        ref = nominal[frame * step : (frame + count) * step]
        inds = np.array(
            [i for i, j in enumerate(trial.names) if j.startswith(("FF", "MF", "RF", "LF", "WR"))]
        )
        active = np.array(
            [
                0.07 if j.startswith("WR") else 0.13 if j.endswith("4") else 0.20
                for j in np.array(trial.names)[inds]
            ]
        )
        center = np.zeros((2, len(inds)))
        scale = np.broadcast_to(active, center.shape).copy()
        best_cost = np.inf
        best = None
        for _ in range(4):
            noise = rng.normal(size=(population, 2, len(inds)))
            knots = center[None] + noise * scale
            knots[0] = center
            h1 = np.clip(times / (count * step * 0.45), 0, 1)
            h2 = np.clip((times - count * step * 0.45) / (count * step * 0.55), 0, 1)
            ctrl = np.broadcast_to(ref, (population, *ref.shape)).copy()
            before = previous[inds] - ref[0, inds]
            ctrl[:, :, inds] += (
                (1 - h1)[None, :, None] * before[None, None, :]
                + (h1 - h2)[None, :, None] * knots[:, 0, None, :]
                + h2[None, :, None] * knots[:, 1, None, :]
            )
            np.clip(ctrl, bound[:, 0], bound[:, 1], out=ctrl)
            states, signals = mr.rollout(
                m, trial.data, np.tile(state, (population, 1)), ctrl, persistent_pool=True
            )
            pos, angle = trial.errors(states, start=frame)
            # Decrease axial spin and finger drift near the measured hand pose.
            # An absolute normal (with sign) distinguishes the two faces of the coin.
            err = pos + angle * 0.115
            hand_error = np.abs(
                states[:, step - 1 :: step, 1 + np.array(trial.moving)]
                - trial.reference_q[None, frame + 1 : frame + count + 1, trial.moving]
            )
            cost = (
                err.mean(1)
                + 0.5 * err[:, -1]
                + hand_error.mean((1, 2)) * 10
                + 0.50 * np.mean(np.abs(knots / active), axis=(1, 2))
            )
            if contact_cost:
                depth = -signals[:, :, 0] * 1000
                force = np.linalg.norm(signals[:, :, 1:13].reshape(population, count * step, 4, 3), axis=3)
                cost += contact_cost * (
                    np.maximum(depth[:, : keep * step].max(1) - 0.20, 0)
                    + 0.45 * np.maximum(depth.max(1) - 0.23, 0)
                )
                cost += 1.5 * np.maximum(force.max(axis=(1, 2)) - 1.5, 0)
                for k in range(count):
                    target = frame + k + 1
                    pair = (
                        (0, 1)
                        if target <= 12
                        else (1, 2)
                        if 31 <= target <= 58
                        else (2, 3)
                        if target >= 69
                        else None
                    )
                    if pair is not None:
                        clamp = force[:, k * step : (k + 1) * step].mean(1)[:, list(pair)].min(1)
                        cost += 1.4 * np.exp(-clamp / 0.07) / count
            if target_contacts:
                forces = signals[:, :, 1:13].reshape(population, count, step, 4, 3)
                signed = (forces * signals[:, :, 13:16].reshape(population, count, step, 1, 3)).sum(-1)
                n_palm = signals[:, :, 16:19].reshape(population, count, step, 3)[:, :, -1, :]
                for k, target in enumerate(range(frame + 1, frame + count + 1)):
                    if target >= trial.seam + 12:
                        pair = (2, 3)
                        wanted = -1
                    elif 29 <= target <= trial.seam + 2:
                        pair = (1, 2)
                        wanted = 1
                    elif target <= 11:
                        pair = (0, 1)
                        wanted = -1
                    else:
                        pair = None
                    if pair is not None:
                        donor, receiver = pair
                        correct = np.minimum(
                            np.maximum(-wanted * signed[:, k, :, donor], 0).mean(1),
                            np.maximum(wanted * signed[:, k, :, receiver], 0).mean(1),
                        )
                        alignment = np.maximum(np.abs(n_palm[:, k, 2]) - 0.18, 0) + np.maximum(
                            0.82 - wanted * n_palm[:, k, 1], 0
                        )
                        cost += (20 * alignment + 9 * np.exp(-correct / 0.055)) / count
                    if trial.seam + 5 <= target <= trial.seam + 8:
                        up = forces[:, k, :, 2, 2].mean(1)
                        cost += (
                            12 * np.maximum(0.80 - n_palm[:, k, 2], 0)
                            + 3 * np.exp(-np.maximum(up, 0) / 0.018)
                        ) / count
                # Penalize crossing the rigid hull even for a brief impact on the adopted prefix.
                depth = -signals[:, : keep * step, 0].min(1) * 1000
                cost += 1000 * np.maximum(depth - 0.238, 0)
            order = np.argsort(cost)
            elite = knots[order[: max(4, population // 6)]]
            center = 0.15 * center + 0.85 * elite.mean(0)
            scale = np.maximum(0.14 * active, 0.25 * scale + 0.75 * elite.std(0))
            j = order[0]
            if cost[j] < best_cost:
                best_cost = cost[j]
                best = (
                    ctrl[j, : keep * step].copy(),
                    states[j, keep * step - 1].copy(),
                    float(pos[j, keep - 1]),
                    float(angle[j, keep - 1]),
                )
        commands, state, mm, deg = best
        previous = commands[-1]
        actual.append(commands)
        logs.append([frame + keep, mm, deg])
        print(frame + keep, round(mm, 2), round(deg, 1), flush=True)
        if mm > 40:
            break
    commands = np.concatenate(actual)
    uninterrupted = trial.simulate(commands[None], start_state[None])
    pos, ang = trial.errors(uninterrupted)
    np.savez_compressed(
        out / "shooting.npz",
        initial=start_state,
        ctrl=commands,
        state=uninterrupted[0, step - 1 :: step],
        error_mm=pos[0],
        error_deg=ang[0],
    )
    (out / "report.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "frames": len(pos[0]),
                "population": population,
                "end_error_mm": float(pos[0, -1]),
                "max_error_mm": float(pos.max()),
                "end_error_deg": float(ang[0, -1]),
                "planned": logs,
                "starting_pose_writes": 1,
                "coin_applied_force": False,
                "substeps_per_frame": step,
                "backend": "MuJoCo Flex2 joint servos",
                "normal_gravity": GRAVITY,
                "contact_time": trial.contact_time,
                "stiffness": trial.stiffness,
                "contact_cost": contact_cost,
                "prefix": str(prefix) if prefix else None,
                "restart_frame": restart_frame,
                "target_contacts": target_contacts,
            },
            indent=2,
        )
    )
    return pos, ang


def integrate_roll(m, initial, controls, substeps, on_frame=None):
    """Reintegrate every command from the single initial state and score measured contacts."""
    from coin_cycle_ppo import Route
    from coin_validation import GROUPS

    d = mj.MjData(m)
    palm_body = m.body("WR2_Link").id
    coin_body = m.body("training_coin").id
    mj.mj_setState(m, d, initial, mj.mjtState.mjSTATE_FULLPHYSICS)
    mj.mj_forward(m, d)
    coin = m.geom("coin").id
    group = []
    for geom in range(m.ngeom):
        body = m.body(m.geom_bodyid[geom]).name
        digit = next((x for x in GROUPS[:4] if body.startswith(x)), None)
        group.append(
            GROUPS.index(digit)
            if digit
            else (4 if body.startswith("TH") else 5 if body.startswith("WR2") else 6)
        )

    def palm_measurement():
        palm = d.xmat[palm_body].reshape(3, 3)
        return ((d.xpos[coin_body] - d.xpos[palm_body]) @ palm)[None], (
            d.xmat[coin_body].reshape(3, 3)[:, 2] @ palm
        )[None]

    center, axis = palm_measurement()
    route = Route(center.copy(), axis.copy())
    rows = []
    force = np.empty(6)
    trajectories = controls.reshape(-1, substeps, m.nu)
    if on_frame is not None:
        on_frame(d)
    for i, cmds in enumerate(trajectories, 1):
        sample = []
        depth = 0.0
        low = float(center[0, 2])
        for ctrl in cmds:
            d.ctrl[:] = ctrl
            mj.mj_step(m, d)
            forces = np.zeros((4, len(GROUPS)))
            caxis = d.xmat[coin_body].reshape(3, 3)[:, 2]
            for k, c in enumerate(d.contact):
                a, b = c.geom
                if coin not in (a, b):
                    continue
                other = b if a == coin else a
                g = group[other]
                mj.mj_contactForce(m, d, k, force)
                f = (force[:3] @ c.frame.reshape(3, 3)) * (-1 if a == coin else 1)
                depth = max(depth, -c.dist * 1000)
                # MuJoCo stores the midpoint between its two contacting surfaces.
                normal = c.frame[:3] * (1 if a == coin else -1)
                point = c.pos - normal * c.dist * 0.5
                height = (point - d.xpos[coin_body]) @ caxis
                pressure = f @ caxis
                forces[0, g] += np.linalg.norm(f)
                forces[1, g] += f[2]
                if height < -0.0006:
                    forces[2, g] += max(pressure, 0)
                if height > 0.0006:
                    forces[3, g] += max(-pressure, 0)
            sample.append(forces)
            mj.mj_kinematics(m, d)
            center, axis = palm_measurement()
            low = min(low, center[0, 2])
        sample = np.asarray(sample)
        load, up, minus, plus = sample.mean(0)[:, None, :]
        peak = np.array_split(sample, 4)
        peak = np.stack([s[:, 0].mean(0) for s in peak]).max(0)[None, :]
        stage = int(route.stage[0])
        route.update(
            i, center, axis, d.qvel[None, -6:], load, minus, plus, peak, np.array([low]), np.array([depth])
        )
        rows.append(
            {
                "i": i,
                "center_mm": (center[0] * 1000).tolist(),
                "axis": axis[0].tolist(),
                "load_N": load[0].tolist(),
                "up_N": up[0].tolist(),
                "minus_N": minus[0].tolist(),
                "plus_N": plus[0].tolist(),
                "max_overlap_mm": depth,
                "stage": stage,
            }
        )
        if on_frame is not None:
            on_frame(d)
    score = {
        "milestones": route.milestones[0].tolist(),
        "peak_hold": route.peak_hold[0].tolist(),
        "failure": str(route.failure[0]),
    }
    return {"score": score, "groups": GROUPS, "frames": rows}, d.qpos.copy()


def audit(trial, out):
    with np.load(out / "shooting.npz") as archive:
        report, final_qpos = integrate_roll(trial.model, archive["initial"], archive["ctrl"], trial.substeps)
        error = np.max(np.abs(final_qpos - archive["state"][-1, 1 : 1 + trial.model.nq]))
    report["score"]["end_replay_max_qpos_difference"] = float(error)
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    print(report["score"], flush=True)
    return report["score"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--substeps", type=int, default=24)
    ap.add_argument("--stiffness", type=float, default=2)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--seed", type=int, default=3729)
    ap.add_argument("--population", type=int, default=42)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--length", type=int, default=3)
    ap.add_argument("--lookahead", type=int, default=6)
    ap.add_argument("--contact-cost", type=float, default=0)
    ap.add_argument("--contact-time", type=float)
    ap.add_argument("--prefix", type=Path)
    ap.add_argument("--restart-frame", type=int, default=0)
    ap.add_argument("--target-contacts", action="store_true")
    ap.add_argument("--audit", type=Path)
    args = ap.parse_args()
    if args.audit:
        report = json.loads((args.audit / "report.json").read_bytes())
        audit(
            Shooting(
                report["substeps_per_frame"],
                report.get("stiffness", 2),
                contact_time=report.get("contact_time"),
            ),
            args.audit,
        )
        return
    trial = Shooting(args.substeps, args.stiffness, contact_time=args.contact_time)
    if args.output:
        optimize(
            trial,
            args.output,
            args.population,
            args.seed,
            args.frames,
            args.length,
            args.lookahead,
            args.contact_cost,
            args.prefix,
            args.restart_frame,
            args.target_contacts,
        )
        audit(trial, args.output)
        return
    state = trial.initial()
    trial.reference_q[0]
    d, m = trial.data[0], trial.model
    original = np.array(trial.source["frames"][0]["body_q"])
    errors = []
    for name in trial.names:
        i = trial.ref_labels.index(name + "_Link")
        errors.append(np.linalg.norm(d.xpos[m.body(name + "_Link").id] - original[i, :3]) * 1000)
    print("FK median/max mm", np.median(errors), max(errors), "contacts", d.ncon)
    for c in d.contact[: d.ncon]:
        print([m.body(m.geom_bodyid[g]).name for g in c.geom], round(c.dist * 1000, 2))
    states = trial.simulate(trial.controls()[None], state[None])
    pos, angle = trial.errors(states)
    for i in range(0, min(100, pos.shape[1]), 5):
        print(i + 1, round(pos[0, i], 2), round(angle[0, i], 1), flush=True)


if __name__ == "__main__":
    main()
