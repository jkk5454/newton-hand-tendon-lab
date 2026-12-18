"""Isaac Lab Shadow Hand with native tendons or a Bowden force transmission.

Experimental hybrid transmission: 16 direct joints, 8 passive finger joints,
and 8 antagonistic cables. Optional SDF hydroelastic contact and OVRTX display.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import warp as wp
from pxr import Usd
import newton
from newton.examples.tendon.utils import get_tendon_cable_lines

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from wrist_tendon_lab.self_collision import HandRigidContacts, imported_colliders

wp.config.enable_backward = False
wp.config.kernel_cache_dir = str(ROOT / ".runtime/warp_cache")


@wp.func
def closure(t: float):
    phase = t % 7.0
    u = float(0.0)
    if phase >= 0.5 and phase < 2.5:
        u = (1.0 - wp.cos((phase - 0.5) * wp.pi / 2.0)) * 0.5
    elif phase >= 2.5 and phase < 3.5:
        u = 1.0
    elif phase >= 3.5 and phase < 5.5:
        u = (1.0 + wp.cos((phase - 3.5) * wp.pi / 2.0)) * 0.5
    return u


@wp.kernel
def drive(clock: wp.array[wp.float64], targets: wp.array[float],
          opened: wp.array[float], closed: wp.array[float],
          poses: wp.array[wp.transform], motors: wp.array[int], parents: wp.array[int],
          stroke: float, manual: wp.array[float]):
    i = wp.tid()
    u = closure(float(clock[0] % wp.float64(7.0)))
    if manual[0] >= 0.0:
        u = manual[0]
    if i < targets.shape[0]:
        targets[i] = opened[i] + closed[i] * u
    if i < motors.shape[0]:
        side = float(-1.0)
        if i % 2 == 1:
            side = 1.0
        p = poses[parents[i]]
        # Negative-Y flexor retracts; the antagonist pays out the same travel.
        poses[motors[i]] = p * wp.transform(wp.vec3(0.0, 0.0, side * stroke * u), wp.quat_identity())


@wp.kernel
def tick(clock: wp.array[wp.float64], dt: float):
    clock[0] = clock[0] + wp.float64(dt)


@wp.kernel
def closure_command(clock: wp.array[wp.float64], manual: wp.array[float], command: wp.array[float]):
    u = closure(float(clock[0] % wp.float64(7.0)))
    if manual[0] >= 0.0:
        u = manual[0]
    command[0] = u


def build(args):
    stage = Usd.Stage.Open(str(ROOT / "assets/right_hand.usda"))
    root = stage.GetDefaultPrim()
    root.GetVariantSet("Physics").SetVariantSelection("physics")
    root.GetVariantSet("Colliders").SetVariantSelection("simplified")
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b.add_usd(stage, floating=False, load_visual_shapes=True,
              enable_self_collisions=args.self_collision, parse_mujoco_options=False)
    args.hand_colliders = imported_colliders(b) if args.self_collision else ()
    bodies = {label.split("/")[-1]: i for i, label in enumerate(b.body_label)}
    # A bench-mounted forearm. Wrist and finger links remain dynamic; the
    # two wrist drives hold zero. Kinematic bodies must be articulation roots.
    b.body_flags[bodies["rh_forearm"]] = int(newton.BodyFlags.KINEMATIC)
    joints = {}
    closed = np.zeros(len(b.joint_q), np.float32)
    passive = []
    for j, label in enumerate(b.joint_label):
        name = label.split("/")[-1]
        if sum(b.joint_dof_dim[j]) != 1:
            continue
        d, q = b.joint_qd_start[j], b.joint_q_start[j]
        joints[name] = q
        is_passive = any(name == f"rh_{f}J{k}" for f in ("FF", "MF", "RF", "LF") for k in (1, 2))
        b.joint_target_ke[d] = 0.0 if is_passive else (2.0 if "WRJ" in name else 0.04 if "THJ" in name else 0.15)
        b.joint_target_kd[d] = 0.00015 if is_passive else (0.03 if "WRJ" in name else 0.001 if "THJ" in name else 0.003)
        b.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
        if is_passive:
            passive.append(q)
        elif any(name == f"rh_{f}J3" for f in ("FF", "MF", "RF", "LF")):
            closed[q] = 1.15
        elif name == "rh_LFJ5":
            closed[q] = 0.15
        elif name.startswith("rh_TH"):
            closed[q] = {"rh_THJ5": 0.14, "rh_THJ4": 1.18, "rh_THJ3": 0.15,
                         "rh_THJ2": 0.65, "rh_THJ1": 1.50}[name]
    motors, parents, routes = [], [], []
    args.wrist_winches = []
    if args.wrist_routing == "pinhole":
        from wrist_tendon_lab.routing import add_wrist_cable, finger_guides, finger_root_guide
        neutral_poses = [wp.transform(*pose) for pose in b.body_q]
        joint_indices = {label.split("/")[-1]: i for i, label in enumerate(b.joint_label)}
    for finger in ("ff", "mf", "rf", "lf"):
        prox, middle, distal = [bodies[f"rh_{finger}{s}"] for s in ("proximal", "middle", "distal")]
        for side in (-1, 1):
            if args.wrist_routing == "pinhole":
                if args.disable_tendons:
                    continue
                rollers = (((0, 0, .045), (1, 0, 0), args.radius),
                           ((0, 0, .025), (1, 0, 0), args.radius)) if side > 0 else ()
                tail = finger_guides(prox, middle, distal, forward=(0, 0, 1),
                                     side=(0, side * args.radius, 0),
                                     spans=(.030, .0125, .018), rollers=rollers)
                tail.insert(0, finger_root_guide(b, joint_indices[f"rh_{finger.upper()}J3"], side < 0))
                args.wrist_winches.append(add_wrist_cable(
                    b, neutral_poses, name=f"{finger}_{'flexor' if side < 0 else 'extensor'}",
                    wrist=bodies["rh_wrist"], palm=bodies["rh_palm"], proximal=prox,
                    forward=(1, 0, 0), flexion_side=(0, -1, 0), flexor=side < 0,
                    finger_guides=tail, passive_dofs=tuple(joints[f"rh_{finger.upper()}J{i}"] for i in (2, 1)),
                    friction=args.wrist_friction, compliance=args.wrist_tendon_compliance,
                    preload=args.wrist_preload,
                ))
                continue
            motor = b.add_link(xform=b.body_q[prox], mass=0.0, is_kinematic=True,
                               label=f"{finger}_{'flexor' if side < 0 else 'extensor'}_winch")
            motors.append(motor)
            parents.append(prox)
            route = [(motor, (0, side * args.radius, 0.000)),
                     (prox, (0, side * args.radius, 0.030)),
                     (middle, (0, side * args.radius, 0.0125)),
                     (distal, (0, side * args.radius, 0.018))]
            if side > 0:
                # The outer cable must wrap around the hinges. A straight span
                # flips its moment arm at large flexion and cannot reopen a fist.
                route = [route[0], route[1], (prox, (0, 0, 0.045)),
                         (middle, (0, args.radius, 0.0125)),
                         (middle, (0, 0, 0.025)), route[-1]]
            routes.append(route)
            if not args.disable_tendons and args.transmission == "native":
                guides, previous = [], None
                for k, (body, offset) in enumerate(route):
                    point = np.asarray(wp.transform_point(b.body_q[body], wp.vec3(*offset)))
                    roller = side > 0 and k in (2, 4)
                    kw = {} if k == 0 else dict(compliance=args.compliance, damping=0.1,
                        rest_length=-1.0 if side > 0 else max(1e-5, float(np.linalg.norm(point - previous)) - 0.00005))
                    if roller:
                        kw.update(radius=args.radius, axis=(1, 0, 0), orientation=1, dynamic=True)
                    guides.append(newton.TendonGuide(body=body, offset=offset,
                        guide_type=(newton.TendonGuideType.ROLLER if roller else
                            newton.TendonGuideType.PINHOLE if 0 < k < len(route)-1 else newton.TendonGuideType.ANCHOR),
                        mu=0.0, **kw))
                    previous = point
                b.add_tendon(guides, label=f"{finger}_{'flexor' if side < 0 else 'extensor'}")
    hydro_pairs = None
    if args.contact == "hydro":
        from penetration import surface_samples
        args.surface_samples=surface_samples(b)
        from hydro import add_hand_contacts
        hydro_pairs = add_hand_contacts(b, bodies, args)
    b.color()
    assert all(j < 0 for j in b.joint_mimic_joint) and not b.constraint_mimic_joint0
    model = b.finalize()
    return model, bodies, joints, passive, closed, motors, parents, routes, hydro_pairs


class Demo:
    def __init__(self, args):
        self.args = args
        (self.model, self.bodies, self.joints, self.passive, closed, motors, parents, self.routes, hydro_pairs) = build(args)
        m = self.model
        self.s, self.t = m.state(), m.state()
        newton.eval_fk(m, m.joint_q, m.joint_qd, self.s)
        opened = np.zeros_like(closed)
        self.open_hand_placement = None
        self.hydro = self.penetration = self.thumb = None
        self.last_thumb_sample = None
        if args.contact == "hydro":
            from hydro import HydroContact
            from penetration import PenetrationMonitor
            self.penetration = PenetrationMonitor(m,args.surface_samples,args.contact_object_body)
            wrist_joint = next(i for i, name in enumerate(m.joint_label) if name.endswith("/rh_WRJ1"))
            wrist_coord = self.joints["rh_WRJ1"]
            wrist_dof = int(m.joint_qd_start.numpy()[wrist_joint])
            angle, neutral_gap, start_gap = self.penetration.place_open_hand(
                m, self.s, wrist_coord, wrist_dof)
            opened[wrist_dof] = angle
            self.open_hand_placement = {"wrist_pitch_rad": angle, "neutral_gap_mm": neutral_gap,
                                        "initial_gap_mm": start_gap}
            if neutral_gap < 0.0:
                print(f"Open pose: WRJ1 {np.degrees(angle):.2f} deg, initial clearance "
                      f"{start_gap:.2f} mm (neutral overlap {-neutral_gap:.2f} mm).", flush=True)
            self.hydro = HydroContact(m, hydro_pairs)
        backing_pairs = getattr(args, 'rigid_contact_pairs', ())
        self.rigid_backing = bool(backing_pairs)
        self.rigid_contacts = (HandRigidContacts(m, args.hand_colliders, backing_pairs)
                               if args.hand_colliders or backing_pairs else None)
        common = dict(iterations=args.iterations, tendon_max_sweeps=32)
        if args.solver == "xpbd":
            self.solver = newton.solvers.SolverXPBD(m, joint_linear_relaxation=0.5,
                                                  joint_angular_relaxation=0.3, **common)
        else:
            self.solver = newton.solvers.SolverVBD(m, rigid_joint_linear_ke=1e5,
                rigid_joint_angular_ke=1e3, rigid_avbd_gamma=0.0,
                rigid_joint_linear_kd=0.05, rigid_joint_angular_kd=0.001,
                rigid_body_contact_buffer_size=256, **common)
        self.control = m.control()
        self.control.joint_target_q.assign(opened)
        self.q_measured = wp.clone(m.joint_q)
        self.qd_measured = wp.clone(m.joint_qd)
        self.clock = wp.zeros(1, dtype=wp.float64)
        self.auto = args.closure < 0 and not args.wrist_sweep
        self.ui_closure = 0.0 if args.wrist_sweep else max(0.0, args.closure)
        self.manual_value = 0.0
        self.manual = wp.array([-1.0 if self.auto else 0.0], dtype=float)
        if self.rigid_backing and args.contact_geometry == "surface":
            from thumb_control import ThumbControl
            self.thumb = ThumbControl(m, self.joints, self.bodies["rh_thdistal"],
                                      args.contact_object_body, args.skin_compression)
        self.was_auto, self.transition = self.auto, False
        self.opened = wp.array(opened, dtype=float)
        self.closed = wp.array(closed, dtype=float)
        self.motors, self.parents = wp.array(motors, dtype=int), wp.array(parents, dtype=int)
        self.dt = 1.0 / (args.fps * args.substeps)
        self.jp = m.joint_parent.numpy()
        self.jc = m.joint_child.numpy()
        self.xp, self.xc = m.joint_X_p.numpy(), m.joint_X_c.numpy()
        self.bowden = None
        if args.transmission == "bowden" and not args.disable_tendons:
            from bowden import BowdenDrive
            self.bowden = BowdenDrive(self.passive, m.joint_dof_count, radius=args.radius,
                stroke=args.stroke, compensation=args.bowden_compensation == "on", config=args.bowden_config)
        self.closure_command = self.bowden.command if self.bowden else wp.zeros(1)
        self.wrist_drive = None
        self.wrist_ids = (self.joints["rh_WRJ1"], self.joints["rh_WRJ2"])
        self.wrist_amplitude = (.30, .13)
        if args.wrist_routing == "pinhole":
            from wrist_tendon_lab.routing import WristDrive, wrist_sweep_targets
            self.wrist_sweep_kernel = wrist_sweep_targets
            if args.wrist_winches:
                self.wrist_drive = WristDrive(args.wrist_winches, m, args.stroke, args.radius, use_closure=True)
        self.observables = (self.solver.observables(["contact_f"], contacts=self.rigid_contacts.contacts)
                            if self.thumb else None)
        self.graph = None
        if m.device.is_cuda and not args.no_graph:
            # Capture an even, short block: hydro's periodic host diagnostics
            # cannot run inside capture. GPU overflow checks remain captured.
            with wp.ScopedCapture() as capture:
                self.advance(2)
            self.graph = capture.graph

    def advance(self, substeps=None):
        for _ in range(self.args.substeps if substeps is None else substeps):
            self.s.clear_forces()
            wp.launch(drive, dim=len(self.closed),
                      inputs=[self.clock, self.control.joint_target_q, self.opened, self.closed,
                              self.s.body_q, self.motors, self.parents, self.args.stroke, self.manual])
            if self.bowden or self.wrist_drive or (self.thumb and self.args.thumb_control == "contact"):
                wp.launch(closure_command, dim=1, inputs=[self.clock, self.manual, self.closure_command])
            if self.args.wrist_sweep:
                wp.launch(self.wrist_sweep_kernel, dim=1, inputs=[
                    self.clock, wp.vec2i(*self.wrist_ids), wp.vec2(*self.wrist_amplitude),
                    self.control.joint_target_q])
            if self.wrist_drive:
                self.wrist_drive.apply(self.s, self.control, self.closure_command, self.dt)
            if self.thumb and self.args.thumb_control == "contact":
                self.thumb.apply(self.closure_command, self.s.body_q, self.control.joint_target_q)
            if self.bowden:
                newton.eval_ik(self.model, self.s, self.q_measured, self.qd_measured)
                self.control.joint_f.zero_()
                self.bowden.apply(self.q_measured, self.qd_measured, self.control.joint_f)
            if self.hydro:
                self.hydro.apply(self.s, self.dt)
            contacts=None
            if self.rigid_contacts:
                self.rigid_contacts.collide(self.s, self.dt)
                contacts = self.rigid_contacts.contacts
            self.solver.step(self.s, self.t, self.control, contacts, self.dt,
                             observables=self.observables)
            self.s, self.t = self.t, self.s
            wp.launch(tick, dim=1, inputs=[self.clock, self.dt])

    def step(self):
        goal = self.ui_closure
        if self.auto != self.was_auto or self.transition:
            phase = float(self.clock.numpy()[0] % 7)
            automatic = (0.5-0.5*np.cos((phase-0.5)*np.pi/2) if 0.5 <= phase < 2.5 else
                         1.0 if 2.5 <= phase < 3.5 else
                         0.5+0.5*np.cos((phase-3.5)*np.pi/2) if 3.5 <= phase < 5.5 else 0.0)
            if self.was_auto and not self.auto and not self.transition:
                self.manual_value = automatic
            self.transition = self.auto
            if self.auto:
                goal = automatic
            self.was_auto = self.auto
        if not self.auto or self.transition:
            self.manual_value += float(np.clip(goal-self.manual_value, -0.8/self.args.fps, 0.8/self.args.fps))
            self.manual.assign([self.manual_value])
            if self.auto and abs(goal-self.manual_value) < 1e-5:
                self.transition = False
        else:
            self.manual.assign([-1.0])
        if self.graph:
            for _ in range(self.args.substeps // 2):
                wp.capture_launch(self.graph)
        else:
            self.advance()

    def sample(self, t):
        poses = self.s.body_q.numpy()
        velocities = self.s.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocities).all():
            raise RuntimeError(f"Non-finite simulation at {t:.3f}s")
        newton.eval_ik(self.model, self.s, self.q_measured, self.qd_measured)
        q = self.q_measured.numpy()
        tension = np.empty(0)
        if self.bowden:
            tension = self.bowden.tension.numpy().ravel()
            if not np.isfinite(tension).all():
                raise RuntimeError(f"Non-finite Bowden tension at {t:.3f}s")
        elif not self.args.disable_tendons:
            tension = np.maximum(self.solver.tendon_segment_material_tension.numpy() +
                                 self.solver.tendon_segment_damping_tension.numpy(), 0)
            if not np.isfinite(tension).all():
                raise RuntimeError(f"Non-finite tendon tension at {t:.3f}s")
        gap, gap_joint = 0.0, 0
        for j in range(self.model.joint_count):
            parent = wp.transform(*self.xp[j])
            if self.jp[j] >= 0:
                parent = wp.transform(*poses[self.jp[j]]) * parent
            child = wp.transform(*poses[self.jc[j]]) * wp.transform(*self.xc[j])
            distance = float(np.linalg.norm(np.array(wp.transform_get_translation(parent)) -
                                           np.array(wp.transform_get_translation(child))))
            if distance > gap:
                gap, gap_joint = distance, j
        if gap > 0.001:
            raise RuntimeError(f"Joint separation {gap*1000:.3f} mm at {t:.3f}s: {self.model.joint_label[gap_joint]}")
        record = {"t": t, "q": q.tolist(), "tension": tension.tolist(), "joint_gap_m": gap,
                  "passive": q[self.passive].tolist()}
        if self.wrist_drive:
            record["wrist_tendons"] = self.wrist_drive.sample(self.model, self.solver, self.s)
        if self.hydro:
            record["hydro"] = self.hydro.sample()
        if self.rigid_contacts:
            self_contacts, backing_rows, contact_bodies = self.rigid_contacts.sample()
            if self.args.self_collision:
                record['self_contacts'] = self_contacts
            if self.rigid_backing:
                record['rigid_backing'] = {'contact_count': len(backing_rows),
                                           'contact_capacity': self.rigid_contacts.contacts.rigid_contact_max}
        if self.penetration:
            record['penetration']=self.penetration.sample(self.s)
            self.last_penetration=record['penetration']['max_mm']
            if self.args.max_penetration_mm>0 and record['penetration']['max_mm']>self.args.max_penetration_mm:
                culprit=max(record['penetration']['by_body_mm'],key=record['penetration']['by_body_mm'].get)
                raise RuntimeError(f"Surface penetration {record['penetration']['max_mm']:.3f} mm at {t:.3f}s: {culprit}")
        if self.thumb:
            rows = backing_rows[np.any(contact_bodies[backing_rows] == self.thumb.thumb, axis=1)]
            forces = self.observables.contact_f.numpy()[rows, :3]
            normals = self.rigid_contacts.contacts.rigid_contact_normal.numpy()[rows]
            normal_forces = np.maximum(-np.einsum("ij,ij->i", forces, normals), 0.0)
            record["thumb"] = self.thumb.sample(poses, velocities, self.hydro.wrenches.numpy())
            record["thumb"].update(
                surface_gap_mm=float(self.penetration.gap_mm[self.thumb.thumb]),
                support_normal_load_N=float(normal_forces.sum()))
            self.last_thumb_sample = record["thumb"]
        if self.bowden:
            record["bowden"] = {**self.bowden.sample_ports(), "desired_N": self.bowden.requested.numpy()[0].tolist(),
                "motor_m": self.bowden.motor.numpy()[0].tolist(), "joint_f_Nm": self.control.joint_f.numpy().tolist()}
        return record

    def render_ui(self, imgui):
        imgui.text(f"Shadow Hand / {self.args.solver.upper()} / {self.args.transmission}")
        if self.args.wrist_sweep:
            imgui.text("Wrist sweep / fixed winches")
        else:
            _, self.auto = imgui.checkbox("Periodic close / open", self.auto)
            _, self.ui_closure = imgui.slider_float("Closure", self.ui_closure, 0.0, 1.0)
            imgui.text("Uncheck periodic mode to use the slider.")
        if self.bowden:
            imgui.text("Bowden generalized forces; native tendons disabled")
        else:
            imgui.text("Orange: native tendons, including roller wraps")
        if self.hydro:
            stats = self.hydro.sample()
            imgui.text(f"Hydro contacts: {stats['contact_count']}; max force {stats['max_body_force_N']:.2f} N")
        if self.rigid_contacts:
            self_contacts, backing_rows, _ = self.rigid_contacts.sample()
            if self.args.self_collision:
                imgui.text(f"Self contacts: {self_contacts['contact_count']}")
            if self.rigid_backing:
                imgui.text(f"Rigid support contacts: {len(backing_rows)}")
        if self.penetration:
            imgui.text(f"Visual-surface penetration: {getattr(self,'last_penetration',0.):.3f} mm")
        if self.thumb:
            imgui.text(f"Thumb control: {self.args.thumb_control}")
            if self.last_thumb_sample is not None:
                gap = self.last_thumb_sample["surface_gap_mm"]
                load = self.last_thumb_sample["support_normal_load_N"]
                imgui.text(f"Thumb gap: {gap:.3f} mm | support: {load:.3f} N")

    def draw(self, viewer, t):
        viewer.begin_frame(t)
        viewer.log_state(self.s)
        if not self.args.hide_tendons and not self.args.disable_tendons and self.args.transmission == "native":
            starts, ends = get_tendon_cable_lines(self.solver, self.model, self.s)
            viewer.log_lines("native_tendons", starts, ends, (1.0, 0.48, 0.08), width=0.00045)
        if self.hydro and self.args.show_contact_surface:
            self.hydro.draw(viewer)
        viewer.end_frame()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver", choices=("xpbd", "vbd"), default="xpbd")
    p.add_argument("--contact", choices=("none", "hydro"), default="none")
    p.add_argument("--self-collision", action=argparse.BooleanOptionalAction, default=True,
                   help="Enable rigid self-contact between the hand's imported colliders")
    p.add_argument("--cylinder-palm-offset-mm", type=float, default=5.0,
                   help="Slide the cylinder horizontally toward the wrist (-X), in mm from its original center")
    p.add_argument('--contact-response',choices=('backed','hydro-only'),default='backed',
                   help='Full hand rigid collision plus distal hydro layer; hydro-only is the previous incomplete baseline')
    p.add_argument('--skin-compression',type=float,default=.00025,help='Distal compliant allowance before rigid support [m]')
    p.add_argument('--backing-ke',type=float,default=2e6,help='Implicit rigid contact stiffness [N/m]')
    p.add_argument('--max-penetration-mm',type=float,default=.6,help='Fail if original visual-surface penetration exceeds this; 0 logs without aborting')
    p.add_argument("--hydro-kh", type=float, default=2e7, help="Pressure gradient N/m^3")
    p.add_argument("--contact-mu", type=float, default=0.7)
    p.add_argument("--thumb-backing-mu", type=float, default=None,
                   help="Thumb support friction coefficient; defaults to contact-mu")
    p.add_argument("--thumb-control", choices=("contact", "pose"), default="contact",
                   help="Contact-guided thumb for backed surface contact, or original pose targets")
    p.add_argument("--sdf-resolution", type=int, default=64)
    p.add_argument("--contact-geometry", choices=("surface", "legacy-capsules"), default="surface",
                   help="Original distal mesh SDF (default), or the old offset capsule proxies")
    p.add_argument("--show-contact-shapes", action="store_true",
                   help="Color the actual contact meshes blue, replacing the coincident distal visuals")
    p.add_argument("--show-contact-surface", action="store_true")
    p.add_argument("--transmission", choices=("native", "bowden"), default="native")
    p.add_argument("--wrist-routing", choices=("finger", "pinhole"), default="finger")
    p.add_argument("--wrist-sweep", action="store_true", help="Sweep both wrist axes with fixed winches and open proximal joints")
    p.add_argument("--wrist-friction", type=float, default=.12, help="Capstan coefficient at wrist and palm eyelets")
    p.add_argument("--wrist-tendon-compliance", type=float, default=.006, help="Series compliance per wrist cable [m/N]")
    p.add_argument("--wrist-preload", type=float, default=.25, help="Neutral wrist cable preload estimate [N]")
    p.add_argument("--bowden-compensation", choices=("off", "on"), default="off")
    p.add_argument("--bowden-config", type=Path)
    p.add_argument("--seconds", type=float, default=14, help="0: run until viewer closes")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--renderer", choices=("gl", "ovrtx"), default="gl")
    p.add_argument("--width", type=int, default=1120)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--rtx-environment", choices=("default", "studio", "none"), default="studio")
    p.add_argument("--rtx-warmup", type=int, default=4, help="RTX-only warmup frames; physics does not advance")
    p.add_argument("--video", type=Path)
    p.add_argument("--usd", type=Path, help="Export Newton motion for Isaac Sim USD playback")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--substeps", type=int, default=None,
                   help="Default: 16 for wrist sweep, 256 for surface hydro + native, 128 for other hydro, otherwise 32")
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--stroke", type=float, default=0.024, help="Antagonistic endpoint travel [m]")
    p.add_argument("--radius", type=float, default=0.008, help="Routing offset from finger centerline [m]")
    p.add_argument("--compliance", type=float, default=2e-5, help="Each span compliance [m/N]")
    p.add_argument("--closure", type=float, default=-1, help="-1: periodic; 0..1: fixed command")
    p.add_argument("--disable-tendons", action="store_true", help="Ablation: remove all eight cables")
    p.add_argument("--hide-tendons", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    args = p.parse_args()
    if args.wrist_routing == "pinhole" and args.transmission != "native":
        p.error("pinhole wrist routing requires --transmission native")
    if args.wrist_sweep and (args.wrist_routing != "pinhole" or args.contact != "none"):
        p.error("wrist-sweep requires --wrist-routing pinhole and free space")
    wrist_params = (args.wrist_friction, args.wrist_tendon_compliance, args.wrist_preload)
    if (not all(np.isfinite(wrist_params)) or min(args.wrist_friction, args.wrist_preload) < 0
            or args.wrist_tendon_compliance <= 0 or args.wrist_preload * args.wrist_tendon_compliance >= .03):
        p.error("wrist friction/preload must be nonnegative and compliance positive, with preload shortening under 30 mm")
    if not np.isfinite(args.cylinder_palm_offset_mm):
        p.error("cylinder-palm-offset-mm must be finite")
    if args.substeps is None:
        surface_native = (args.contact == "hydro" and args.contact_geometry == "surface"
                          and args.transmission == "native" and not args.disable_tendons)
        args.substeps = 16 if args.wrist_sweep else 256 if surface_native else 128 if args.contact == "hydro" else 32
    if args.hydro_kh <= 0 or args.contact_mu < 0 or args.sdf_resolution < 8 or args.sdf_resolution % 8:
        p.error("kh must be positive, mu nonnegative, SDF resolution a positive multiple of 8")
    if not 0<=args.skin_compression<=.001 or not np.isfinite(args.backing_ke) or args.backing_ke<=0 or not np.isfinite(args.max_penetration_mm) or args.max_penetration_mm<0:
        p.error('skin-compression must be 0..0.001 m; backing-ke positive and finite; max-penetration-mm nonnegative and finite')
    if not np.isfinite(args.contact_mu) or (args.thumb_backing_mu is not None and
            (not np.isfinite(args.thumb_backing_mu) or args.thumb_backing_mu < 0)):
        p.error("friction coefficients must be finite and nonnegative")
    if args.substeps <= 0 or args.substeps % 2 or args.fps <= 0:
        p.error("--substeps must be positive and even; --fps must be positive")
    if min(args.width, args.height) < 64 or args.rtx_warmup < 0:
        p.error("width/height must be >=64; RTX warmup must be nonnegative")
    if args.renderer == "ovrtx" and not (args.viewer or args.video):
        p.error("--renderer ovrtx requires --viewer or --video so that rendering is enabled")
    if args.seconds < 0 or (args.seconds == 0 and not args.viewer):
        p.error("--seconds 0 requires --viewer; negative durations are invalid")
    if args.compliance <= 0 or not 0 <= args.stroke < 0.030 or args.radius <= 0 or not (args.closure == -1 or 0 <= args.closure <= 1):
        p.error("compliance/radius must be positive, stroke 0..<0.030 m, closure -1..1")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.viewer:
        os.environ.setdefault("PYGLET_HEADLESS", "true")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    with wp.ScopedDevice(args.device):
        demo = Demo(args)
        viewer, writer, usd = None, None, None
        render_info = {"renderer": "none"}
        tag = args.solver + ("_no_tendons" if args.disable_tendons else "")
        if args.transmission == "bowden":
            tag += "_bowden_" + args.bowden_compensation
        if args.wrist_routing == "pinhole":
            tag += "_wrist_sweep" if args.wrist_sweep else "_wrist_pinhole"
        if args.contact == "hydro":
            tag += "_hydro"
        if args.renderer == "ovrtx":
            tag += "_ovrtx"
        history = deque(maxlen=6000)
        try:
            if args.viewer or args.video:
                if args.renderer == "ovrtx":
                    from rtx_backend import create_viewer
                    viewer, render_info = create_viewer(args)
                else:
                    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=not args.viewer)
                    render_info = {"renderer": "OpenGL", "viewer": "Newton ViewerGL"}
                viewer.set_model(demo.model)
                viewer.set_camera(wp.vec3(0.54, -0.32, 0.32))
                viewer.camera.look_at(wp.vec3(0.32, 0, 0))
                viewer.show_joints = False
                viewer.register_ui_callback(demo.render_ui, position="side")
            if args.usd:
                args.usd.parent.mkdir(parents=True, exist_ok=True)
                usd = newton.viewer.ViewerUSD(str(args.usd), fps=args.fps, num_frames=None)
                usd.set_model(demo.model)
            if args.video:
                import imageio.v2 as iio
                args.video.parent.mkdir(parents=True, exist_ok=True)
                writer = iio.get_writer(str(args.video), fps=args.fps, codec="libx264", quality=8)
            frame, start = 0, time.perf_counter()
            limit = round(args.seconds * args.fps) if args.seconds else None
            while limit is None or frame < limit:
                if viewer and not viewer.is_running():
                    break
                if viewer and args.viewer and viewer.is_paused():
                    demo.draw(viewer, frame / args.fps)
                    time.sleep(0.01)
                    continue
                demo.step()
                frame += 1
                t = frame / args.fps
                history.append(demo.sample(t))
                if usd:
                    demo.draw(usd, t)
                if viewer:
                    demo.draw(viewer, t)
                    if args.renderer == "ovrtx" and frame == 1:
                        for _ in range(args.rtx_warmup):
                            demo.draw(viewer, t)
                    if writer:
                        pixels = viewer.get_frame().numpy()
                        writer.append_data(pixels)
                        if args.renderer == "ovrtx":
                            for name, target in (("open", 1), ("closed", 3 * args.fps),
                                                 ("reopened", round(6.5 * args.fps))):
                                if frame == target:
                                    iio.imwrite(args.output / f"{tag}_{name}.png", pixels)
                if frame % args.fps == 0:
                    extra = ""
                    if demo.hydro:
                        stats = history[-1]["hydro"]
                        extra = f" contacts={stats['contact_count']} max_force={stats['max_body_force_N']:.2f} N"
                    if demo.penetration:extra += f" penetration={history[-1]['penetration']['max_mm']:.3f} mm"
                    print(f"{args.solver} t={t:.1f}s passive_deg=" +
                          str(np.round(np.degrees(history[-1]['passive']), 1).tolist()) + extra, flush=True)
                if args.viewer:
                    delay = frame / args.fps - (time.perf_counter() - start)
                    if delay > 0:
                        time.sleep(min(delay, 1 / args.fps))
        finally:
            if writer:
                writer.close()
            if viewer:
                viewer.close()
            if usd:
                usd.close()
                from usd_preview import prepare_usd
                prepare_usd(args.usd)
        result = {"solver": args.solver, "native_tendon_count": demo.model.tendon_count,
                  "passive_joint_names": [name for name, q in demo.joints.items() if q in demo.passive],
                  "joint_names": list(demo.joints), "dt": demo.dt,
                  "stroke_m": args.stroke, "compliance_m_per_N": args.compliance,
                  "finite": True, "self_collision": args.self_collision, "gravity": [0, 0, 0],
                  "self_collision_pair_count": demo.rigid_contacts.self_pair_count if demo.rigid_contacts else 0,
                  "synthetic_routing": True, "frames": frame, "history": list(history),
                  "rendering": render_info}
        result["transmission"] = args.transmission
        if args.wrist_routing == "pinhole":
            result["wrist_routing"] = {"joint_names": ["rh_WRJ1", "rh_WRJ2"],
                "sweep": args.wrist_sweep, "friction": args.wrist_friction,
                "series_compliance_m_per_N": args.wrist_tendon_compliance, "preload_N": args.wrist_preload,
                "tendon_labels": list(demo.model.tendon_label)}
            if demo.wrist_drive and args.wrist_sweep:
                result["wrist_routing"]["geometry_scan"] = demo.wrist_drive.scan(
                    demo.model, demo.wrist_ids, demo.wrist_amplitude)
        result["contact"] = {"mode": args.contact, "kh_N_per_m3": args.hydro_kh,
            "cylinder_center_m": getattr(args, "contact_object_center", None),
            "cylinder_palm_offset_mm": args.cylinder_palm_offset_mm if demo.hydro else None,
            "cylinder_palm_offset_axis": "-X" if demo.hydro else None,
            "open_hand_placement": demo.open_hand_placement,
            "response":args.contact_response,"skin_compression_m":args.skin_compression,
            "backing_ke_N_per_m":args.backing_ke,"max_penetration_mm":args.max_penetration_mm,
            "rigid_contact_bodies":getattr(args,'rigid_contact_labels',[]),
            "thumb_control": args.thumb_control if demo.thumb else "pose",
            "thumb_backing_mu": (args.contact_mu if args.thumb_backing_mu is None
                                  else args.thumb_backing_mu) if demo.rigid_backing else None,
            "mu": args.contact_mu, "sdf_resolution": args.sdf_resolution,
            "geometry": args.contact_geometry, "show_contact_shapes": args.show_contact_shapes,
            "surface_meshes": getattr(args, "contact_geometry_metadata", []),
            "rigid_contact_capacity": demo.hydro.contacts.rigid_contact_max if demo.hydro else None,
            "force_adapter": "Newton explicit distributed patch forces" if demo.hydro else None}
        if demo.bowden:
            result["bowden"] = demo.bowden.metadata()
        all_ke = demo.model.joint_target_ke.numpy()
        result["passive_joint_position_stiffness"] = all_ke[demo.passive].tolist()
        result["direct_joint_drive_count"] = int(np.count_nonzero(all_ke))
        path = args.output / f"{tag}.json"
        path.write_text(json.dumps(result))
        print(f"Saved {path} ({frame} frames, {time.perf_counter()-start:.1f}s wall time)")


if __name__ == "__main__":
    main()
