"""Headless PPO and paired script evaluation for the Flex2 coin receiving stage."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from coin_validation import FPS, GRAPH_STEPS, GROUPS, OUT, coin_vertex_overlap_mm, configuration, make_coin, make_coin_solver
from common import ROOT
from model import build
from wrist_tendon_lab.routing import WristDrive
from wrist_tendon_lab.self_collision import HandRigidContacts

RECEIVER = GROUPS.index("MF")
FLAT_NORMAL = .94
HOLD_FRAMES = round(.20 * FPS) + 1
ACTION_SCALE_DEG = (3., 4.)
OUTPUT = OUT / "rl_stabilization"

@wp.kernel
def record_solver_overflow(bits: wp.array[int], accumulated: wp.array[int]):
    world = wp.tid()
    accumulated[world] = accumulated[world] | bits[world]


@wp.kernel
def coin_forces(
    count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    world: wp.array[int],
    group: wp.array[int],
    f: wp.array[wp.spatial_vector],
    point_a: wp.array[wp.vec3],
    point_b: wp.array[wp.vec3],
    fraction: float,
    upward: wp.array2d[float],
    load: wp.array2d[float],
    rim: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape_a[i], shape_b[i]
    if a < 0 or b < 0:
        return
    g = group[a]
    force = -wp.spatial_top(f[i])
    env = world[b]
    coin_point = point_b[i]
    if group[a] == -2:
        g = group[b]
        force = -force
        env = world[a]
        coin_point = point_a[i]
    elif group[b] != -2:
        return
    if g >= 0 and env >= 0:
        wp.atomic_add(upward, env, g, fraction*force[2])
        wp.atomic_add(load, env, g, fraction*wp.length(force))
        if coin_point[0]*coin_point[0]+coin_point[1]*coin_point[1]>.0118*.0118:
            wp.atomic_add(rim, env, g, fraction*wp.length(force))


@wp.kernel
def coin_face_forces(
    count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    world: wp.array[int],
    group: wp.array[int],
    forces: wp.array[wp.spatial_vector],
    point_a: wp.array[wp.vec3],
    point_b: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    bodies_per_world: int,
    coin_body: int,
    face_height: float,
    fraction: float,
    negative: wp.array2d[float],
    positive: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape_a[i], shape_b[i]
    if a < 0 or b < 0:
        return
    g = group[a]
    force = -wp.spatial_top(forces[i])
    env = world[b]
    point = point_b[i]
    if group[a] == -2:
        g = group[b]
        force = -force
        env = world[a]
        point = point_a[i]
    elif group[b] != -2:
        return
    if g < 0 or env < 0 or wp.abs(point[2]) < face_height:
        return
    pose = poses[env*bodies_per_world+coin_body]
    axis = wp.transform_vector(pose,wp.vec3(0.,0.,1.))
    compression = wp.dot(force,axis)*fraction
    if point[2] < 0. and compression > 0.:
        wp.atomic_add(negative,env,g,compression)
    elif point[2] > 0. and compression < 0.:
        wp.atomic_add(positive,env,g,-compression)


def reference_state(record, frame_time):
    rows = record["frames"]
    eligible = [row for row in rows if (frame_time is not None or row["t"] >= 1.2) and row["support_N"]["MF"] > .012
                and max(row["group_load_N"][g] for g in GROUPS if g != "MF") < .004]
    if not eligible:
        raise ValueError("The source has no eligible frame with independent middle-finger support")
    frame = min(eligible, key=lambda row: abs(row["t"] - frame_time)) if frame_time is not None else eligible[-1]
    q = np.asarray(frame["body_q"], dtype=np.float32)
    qd = np.asarray(frame.get("body_qd", np.zeros((len(q), 6))), dtype=np.float32)
    # The original replay stores settled poses only. For newer records use the
    # measured velocities and targets when they are available.
    return frame, q, qd


@wp.kernel
def record_contact_capacity(triangles: wp.array[int], insert_failures: wp.array[int],
                            buffer_overflows: wp.array[int], peak: wp.array[int]):
    wp.atomic_max(peak,0,triangles[0])
    wp.atomic_max(peak,1,insert_failures[0])
    wp.atomic_max(peak,2,buffer_overflows[0])


class CoinPhysics:
    """Replicated free-coin dynamics shared by the training tasks."""
    def __init__(self, args, record):
        self.n = args.worlds
        self.horizon = args.horizon
        self.substeps = args.substeps
        self.dt = 1 / (FPS * self.substeps)
        self.windowed_load = getattr(args,"windowed_load",False)
        self.measure_faces = getattr(args,"measure_faces",False)
        deterministic = getattr(args,"deterministic",False)
        self.record = record
        original = dict(record["settings"])
        scene = SimpleNamespace(**original)
        if scene.side != "dorsal" or scene.contact_model != "backed":
            raise ValueError("Use a dorsal recording with rigid-backed coin contacts")
        cfg = configuration(scene)
        use_winch = getattr(args, "all_winch", False)
        self.winch_mode = use_winch
        if use_winch:
            cfg.drive = "winch"
        self.model, _, joints, bodies, _, geometry, _, _, coin, _ = build(
            cfg, replicas=self.n, add_grasp_object=lambda b, m: make_coin(
                b, m, scene.thickness_mm / 1000., scene.resolution, True, True,
                getattr(scene, "coin_contact_ke", 200000.)))
        model = self.model
        self.nb = len(record["body_labels"])
        self.joints = joints
        self.bodies = bodies
        self.ns = model.shape_count // self.n
        self.palm, self.coin = bodies["WR2_Link"], coin
        self.state, self.other = model.state(), model.state()
        self.control = model.control()
        self.target_width = len(self.control.joint_target_q) // self.n
        if model.body_count != self.n * self.nb or model.world_count != self.n:
            raise RuntimeError("Replicated world size does not match the recorded body layout")
        expected = record["body_labels"] * self.n
        if list(model.body_label) != expected:
            raise RuntimeError("The recorded body layout has changed")
        self.labels = record["body_labels"]
        worlds = np.repeat(np.arange(self.n,dtype=np.int32),self.ns)
        if self.n > 1:
            if not np.array_equal(model.shape_world.numpy(), worlds):
                raise RuntimeError("Contacts do not have a contiguous isolated-world layout")
            body_world = np.repeat(np.arange(self.n),self.nb)
            if not np.array_equal(model.body_world.numpy(),body_world):
                raise RuntimeError("Body offsets do not match the replica layout")
        pairs = model.shape_contact_pairs.numpy()
        if np.any(worlds[pairs[:,0]] != worlds[pairs[:,1]]):
            raise RuntimeError("Collision pairs cross training worlds")
        backing = model.shape_label.index("coin_backing")
        hand = tuple(shape+i*self.ns for i in range(self.n) for shape in cfg.hand_colliders)
        per_world = getattr(args,'triangle_capacity_per_world',32768)
        triangle_capacity = per_world*self.n
        if deterministic:
            # Newton's deterministic mesh-contact reducer reserves one 20-bit ID.
            triangle_capacity = min(triangle_capacity,(1<<20)-1)
        self.hand_contacts = HandRigidContacts(
            model,hand,[(shape,backing+worlds[shape]*self.ns) for shape in hand],
            rigid_contact_max=max(2048,256*self.n),max_triangle_pairs=triangle_capacity,
            deterministic=deterministic)
        self.triangle_capacity = triangle_capacity
        self.capacity_peak = wp.zeros(3,dtype=int) if per_world!=32768 else None
        self.mujoco_warp = getattr(args, 'backend', 'vbd') == 'mujoco-warp'
        self.mujoco_contacts = self.mujoco_warp and getattr(args, 'mujoco_contacts', False)
        determinism = wp.DeterministicMode.RUN_TO_RUN if deterministic else None
        if self.mujoco_warp:
            self.solver = newton.solvers.SolverMuJoCo(
                model, use_mujoco_cpu=False, use_mujoco_contacts=self.mujoco_contacts, deterministic=determinism,
                nconmax=256, njmax=1024)
            self.articulation_worlds = model.articulation_world.numpy()
            self.solver_overflow = wp.zeros(self.n, dtype=int)
        else:
            self.solver = make_coin_solver(model,deterministic=determinism)
        data = self.hand_contacts.contacts
        requested = ["contact_f", "overflow"] if self.mujoco_warp else ["contact_f"]
        self.observables = self.solver.observables(requested, contacts=data)
        if use_winch:
            from coin_winch_drive import WinchDrive
            self.drive = WinchDrive(model, joints, geometry, self.n, getattr(args,"wrist_purchase",1))
        else:
            winches = [replace(w,body=w.body+i*self.nb,
                               passive_dofs=tuple(k+i*self.target_width for k in w.passive_dofs))
                       for i in range(self.n) for w in cfg.wrist_winches]
            self.drive = WristDrive(winches,model,.024,cfg.radius,use_closure=False)
        self.command = wp.zeros(1,dtype=float)
        shape_body = model.shape_body.numpy()
        shape_transform = model.shape_transform.numpy()
        shape_scale = model.shape_scale.numpy()
        self.shell = []
        for s in cfg.hand_colliders:
            p = shape_transform[s]
            vertices = np.asarray(model.shape_source[s].vertices)*shape_scale[s]
            self.shell.append((shape_body[s],Rotation.from_quat(p[3:]).apply(vertices)+p[:3]))
        self.half = scene.thickness_mm/2000.
        self.bevel = record["coin_bevel_mm"]/1000.
        groups = np.full(model.shape_count,-1,np.int32)
        for s in hand:
            label = model.body_label[shape_body[s]].rsplit("/",1)[-1] if shape_body[s]>=0 else "base"
            key = (label[:2] if label[:2] in GROUPS else
                   "thumb" if label.startswith("TH") else "palm" if label.startswith("WR") else "base")
            groups[s] = GROUPS.index(key)
        groups[backing::self.ns] = -2
        self.world_ids = wp.array(worlds, dtype=int)
        self.groups = wp.array(groups, dtype=int)
        self.force_up = wp.zeros((self.n,len(GROUPS)), dtype=float)
        self.force_load = wp.zeros_like(self.force_up)
        self.force_rim = wp.zeros_like(self.force_up)
        if self.measure_faces:
            self.force_negative = wp.zeros_like(self.force_up)
            self.force_positive = wp.zeros_like(self.force_up)
            self.negative = np.zeros((self.n,len(GROUPS)),dtype=np.float32)
            self.positive = np.zeros_like(self.negative)
        self.mask = wp.zeros(self.n+1,dtype=bool)
        self.force_inputs = [data.rigid_contact_count,data.rigid_contact_shape0,data.rigid_contact_shape1,
                             self.world_ids,self.groups,self.observables.contact_f,
                             data.rigid_contact_point0,data.rigid_contact_point1]
        self.winch_samples = None
        if use_winch and getattr(args,"trace_substeps",False):
            from coin_winch_audit import Samples
            self.winch_samples=Samples(self)
        with wp.ScopedCapture() as capture:
            current,other = self.state,self.other
            for _ in range(GRAPH_STEPS):
                current.clear_forces()
                self.drive.apply(current,self.control,self.command,self.dt)
                if not self.mujoco_contacts:
                    self.hand_contacts.collide(current,self.dt)
                if self.capacity_peak is not None and not self.mujoco_contacts:
                    narrow = self.hand_contacts.pipeline.narrow_phase
                    reducer = narrow.global_contact_reducer
                    wp.launch(record_contact_capacity,dim=1,inputs=[narrow.triangle_pairs_count,
                              reducer.ht_insert_failures,reducer.buffer_overflows,self.capacity_peak])
                if self.winch_samples is not None:
                    wp.copy(self.winch_samples.pre_pose,current.body_q)
                self.solver.step(current,other,self.control,data,self.dt,observables=self.observables)
                if self.mujoco_warp:
                    wp.launch(record_solver_overflow, dim=self.n, inputs=[self.observables.overflow, self.solver_overflow])
                if self.winch_samples is not None:
                    self.winch_samples.capture(current,other)
                if self.windowed_load:
                    wp.launch(coin_forces,dim=data.rigid_contact_max,inputs=[
                        *self.force_inputs,1/self.substeps,self.force_up,self.force_load,self.force_rim])
                if self.measure_faces:
                    wp.launch(coin_face_forces,dim=data.rigid_contact_max,inputs=[
                        *self.force_inputs,other.body_q,self.nb,self.coin,.75*self.half,1/self.substeps,
                        self.force_negative,self.force_positive])
                current,other = other,current
        self.graph = capture.graph

        self.q = self.state.body_q.numpy().reshape(self.n,self.nb,7)
        self.qd = self.state.body_qd.numpy().reshape(self.n,self.nb,6)
        self.up = np.zeros((self.n,len(GROUPS)),dtype=np.float32)
        self.load = np.zeros_like(self.up)
        self.rim = np.zeros_like(self.up)

    def set_gravity_m_s2(self, magnitude):
        """Update world -Z gravity between episodes, including the captured VBD graph."""
        if not np.isfinite(magnitude) or magnitude < 0:
            raise ValueError("Expected a finite nonnegative gravity magnitude in m/s²")
        self.model.set_gravity((0.0, 0.0, -float(magnitude)))
        self.solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        self.gravity_m_s2 = float(magnitude)

    def reset_physics(self, poses, velocities, selected):
        if getattr(self,"winch_mode",False):
            self.drive.reset(selected)
        self.q[selected] = poses
        self.qd[selected] = velocities
        self.state.body_q.assign(self.q.reshape(-1,7))
        self.state.body_qd.assign(self.qd.reshape(-1,6))
        if self.mujoco_warp:
            # SolverMuJoCo reads generalized state. Rebuild it only for the reset worlds.
            mask = None if selected.all() else wp.array(selected[self.articulation_worlds], dtype=bool)
            newton.eval_ik(self.model, self.state, self.state.joint_q, self.state.joint_qd, mask=mask)
        if selected.all():
            self.solver.reset(self.state,flags=0)
        else:
            self.mask.assign(np.r_[selected,False])
            self.solver.reset(self.state,world_mask=self.mask,flags=0)
        self.up[selected] = self.load[selected] = self.rim[selected] = 0.
        if self.measure_faces:
            self.negative[selected] = self.positive[selected] = 0.

    def advance(self, target, *, control_divisions=1):
        if control_divisions < 1 or self.substeps % (GRAPH_STEPS * control_divisions):
            raise ValueError("Each control window must contain whole captured physics blocks")
        self.applied_target = np.asarray(target,dtype=np.float32)
        if self.winch_mode:
            self.drive.set_strokes(self.applied_target)
        else:
            self.control.joint_target_q.assign(self.applied_target.ravel())
        d = self.hand_contacts.contacts
        if self.winch_samples is not None:
            self.winch_samples.start_frame()
        if self.mujoco_warp:
            self.solver_overflow.zero_()
        self.force_up.zero_()
        self.force_load.zero_()
        self.force_rim.zero_()
        if self.measure_faces:
            self.force_negative.zero_()
            self.force_positive.zero_()
        for _ in range(self.substeps//(GRAPH_STEPS*control_divisions)):
            wp.capture_launch(self.graph)
        if self.mujoco_warp and self.solver_overflow.numpy().any():
            raise RuntimeError(f'MuJoCo Warp solver capacity exceeded: {self.solver_overflow.numpy().tolist()}')
        if not self.windowed_load:
            wp.launch(coin_forces,dim=d.rigid_contact_max,inputs=[
                *self.force_inputs,1.,self.force_up,self.force_load,self.force_rim])
        counters = d.contact_counters.numpy()
        if self.capacity_peak is not None:
            peak = self.capacity_peak.numpy()
            if peak[0]>=self.triangle_capacity or peak[1:].any():
                raise RuntimeError(f'Contact candidate capacity exceeded: {peak.tolist()} / {self.triangle_capacity}')
        if counters[0]>=d.rigid_contact_max or counters[2]:
            raise RuntimeError(f"Training contact buffer exhausted: {counters.tolist()}")
        self.q = self.state.body_q.numpy().reshape(self.n,self.nb,7)
        self.qd = self.state.body_qd.numpy().reshape(self.n,self.nb,6)
        self.up, self.load = self.force_up.numpy(),self.force_load.numpy()
        self.rim = self.force_rim.numpy()
        if self.measure_faces:
            self.negative = self.force_negative.numpy()
            self.positive = self.force_positive.numpy()
        # The captured graph integrates loads with a per-video-frame weight.
        if control_divisions > 1:
            if self.windowed_load:
                for forces in (self.up,self.load,self.rim):
                    forces *= control_divisions
            if self.measure_faces:
                self.negative *= control_divisions
                self.positive *= control_divisions
        if not all(np.isfinite(x).all() for x in (self.q,self.qd,self.up,self.load,self.rim)):
            raise RuntimeError("Nonfinite simulator state during training")

    def max_shell_overlap(self, frames):
        return float(self.shell_overlap_series(frames).max())

    def shell_overlap_series(self, frames):
        poses = np.asarray([frame["body_q"] for frame in frames])
        coin = poses[:,self.coin]
        unrotate = Rotation.from_quat(coin[:,3:]).inv().as_matrix()
        maximum = np.zeros(len(frames))
        for body,vertices in self.shell:
            world = vertices
            if body >= 0:
                link = poses[:,body]
                basis = Rotation.from_quat(link[:,3:]).as_matrix()
                world = np.einsum("tij,nj->tni",basis,vertices)+link[:,None,:3]
            points = np.einsum("tij,tnj->tni",unrotate,world-coin[:,None,:3])
            maximum = np.maximum(maximum,coin_vertex_overlap_mm(points,self.half,self.bevel))
        return maximum


class CoinStabilization(CoinPhysics):
    def __init__(self, args, record):
        scene = SimpleNamespace(**record["settings"])
        if scene.pair != "FF-MF" or scene.reverse:
            raise ValueError("The stabilization task expects an index-to-middle transfer")
        self.seed_frame, self.reference, self.reference_velocity = reference_state(record, args.frame_time)
        super().__init__(args,record)
        self.middle = self.bodies["MF3_Link"]
        self.acts = np.asarray([self.joints["MF3"], self.joints["MF4"]])
        self.scale = np.radians(args.action_scale_deg)
        self.hold_reward = args.hold_reward
        self.targets = np.zeros(self.target_width, dtype=np.float32)
        if "joint_target_q" in self.seed_frame:
            self.targets[:] = self.seed_frame["joint_target_q"]
        else:
            angles = {"FF3": 19., "FF4": 6., "MF3": scene.pinch_landing_deg,
                      "MF4": scene.pinch_inward_deg-7.+scene.pinch_squeeze_deg,
                      "RF3": 18. if scene.pinch_clear_neighbors else 0.,
                      "LF3": 18. if scene.pinch_clear_neighbors else 0.}
            for name, deg in angles.items():
                self.targets[self.joints[name]] = np.radians(deg)
        self.control.joint_target_q.assign(np.tile(self.targets, self.n))

        p = self.reference[self.palm]
        c = self.reference[self.coin]
        r = Rotation.from_quat(p[3:])
        self.nominal = r.inv().apply(c[:3]-p[:3])
        self.forward = r.apply((1.,0.,0.))
        self.side = r.apply((0.,1.,0.))
        self.upright_sign = np.sign(r.inv().apply(Rotation.from_quat(c[3:]).apply((0.,0.,1.)))[2])
        self.last_action = np.zeros((self.n,2),dtype=np.float32)
        self.steps = np.zeros(self.n,dtype=np.int32)
        self.streak = np.zeros(self.n,dtype=np.int32)
        self.best = self.streak.copy()
        self.start_xyz = self.q[:,self.coin,:3].copy()

    def reset(self, perturb, selected=None):
        selected = np.ones(self.n,dtype=bool) if selected is None else selected
        if not selected.any():
            return self.observation()
        x, y, angle = np.asarray(perturb)[selected].T
        q = np.tile(self.reference,(len(x),1,1))
        rotated = Rotation.from_rotvec(angle[:,None]*self.forward) * Rotation.from_quat(q[:,self.coin,3:])
        # A small vertical clearance keeps jittered angles from starting inside the shell.
        clearance = .00015 + .013*np.abs(np.sin(angle)) + .35*np.abs(y)
        q[:,self.coin,:3] += x[:,None]*self.forward + y[:,None]*self.side
        q[:,self.coin,2] += clearance
        q[:,self.coin,3:] = rotated.as_quat()
        self.reset_physics(q,self.reference_velocity,selected)
        self.steps[selected] = self.streak[selected] = self.best[selected] = 0
        self.last_action[selected] = 0.
        self.start_xyz[selected] = q[:,self.coin,:3]
        return self.observation()

    def pose_features(self):
        palm = self.q[:,self.palm]
        coin = self.q[:,self.coin]
        inv = Rotation.from_quat(palm[:,3:]).inv()
        local = inv.apply(coin[:,:3]-palm[:,:3])
        axis = self.upright_sign*inv.apply(Rotation.from_quat(coin[:,3:]).apply((0.,0.,1.)))
        return local,axis,inv

    def observation(self):
        local,axis,inv = self.pose_features()
        middle = (inv*Rotation.from_quat(self.q[:,self.middle,3:])).apply((1.,0.,0.))
        vel = self.qd[:,self.coin]
        other = np.max(np.delete(self.load,RECEIVER,axis=1),axis=1)
        values = np.column_stack(((local-self.nominal)*100.,axis, inv.apply(vel[:,:3])*.6,
            inv.apply(vel[:,3:])*.12,middle, self.last_action,
            self.up[:,RECEIVER]*12., other*12.))
        return np.clip(values,-5.,5.).astype(np.float32)

    def step(self, action):
        action = np.clip(action,-1.,1.)
        target = np.tile(self.targets,(self.n,1))
        target[:,self.acts] += action*self.scale
        target[:,self.acts[0]] = np.clip(target[:,self.acts[0]],0.,np.pi/2)
        self.advance(target)
        self.steps += 1
        local,axis,_ = self.pose_features()
        upright = np.clip(np.abs(axis[:,2]),0.,1.)
        tilt = np.degrees(np.arccos(upright))
        other = np.max(np.delete(self.load,RECEIVER,axis=1),axis=1)
        support = (self.up[:,RECEIVER]>.012) & (other<.004)
        flat = support & (upright>=FLAT_NORMAL)
        self.streak = np.where(flat,self.streak+1,0)
        self.best = np.maximum(self.streak,self.best)
        moved = self.q[:,self.coin,:3]-self.start_xyz
        dropped = (moved[:,2]<-.035) | (np.linalg.norm(moved[:,:2],axis=1)>.045)
        done = dropped | (self.steps>=self.horizon)
        speed = np.linalg.norm(self.qd[:,self.coin,:3],axis=1)
        spin = np.linalg.norm(self.qd[:,self.coin,3:],axis=1)
        # Forces determine whether the pose earns reward; their magnitude does not.
        reward = np.where(support, .4 + 2.4*(upright-.8) + .32*flat, -.28)
        reward -= .02*np.linalg.norm(local[:,:2]-self.nominal[:2],axis=1)*100.
        reward -= np.minimum(speed*.55,.5) + np.minimum(spin*.014,.35)
        reward -= .025*np.square(action-self.last_action).sum(axis=1)
        reward -= np.minimum(other*2.5,.6) + 2.5*dropped
        if self.hold_reward:
            # Reward entering the flat window early enough to hold through
            # the end of the episode, including recoveries from tilted starts.
            reward += self.hold_reward*np.minimum(self.streak/HOLD_FRAMES,1.)
            reward += 2.*self.hold_reward*(done & ~dropped & (self.streak>=HOLD_FRAMES))
        self.last_action[:] = action
        info = dict(tilt=tilt, other=other, support=support, flat=flat, dropped=dropped,
                    success=done & ~dropped & (self.streak>=HOLD_FRAMES),
                    streak=self.streak.copy(), best=self.best.copy())
        return self.observation(), reward.astype(np.float32), done, info


def perturbations(rng,n,jitter_mm,tilt_deg):
    return rng.uniform(-1.,1.,(n,3)) * [jitter_mm/1000.,jitter_mm/1000.,np.radians(tilt_deg)]


def evaluate(env, starts, policy):
    obs = env.reset(starts)
    live = np.ones(env.n,dtype=bool)
    totals = np.zeros(env.n)
    records = [[] for _ in live]
    last = {}
    start_time = perf_counter()
    for step in range(env.horizon):
        obs, reward, done, info = env.step(policy(obs))
        totals[live] += reward[live]
        _,axis,_ = env.pose_features()
        for i in np.flatnonzero(live):
            group = dict(zip(GROUPS,env.load[i].astype(float),strict=True))
            upward = dict(zip(GROUPS,env.up[i].astype(float),strict=True))
            coin = env.q[i,env.coin]
            drift = (coin[:3]-env.start_xyz[i])*1000.
            records[i].append(dict(t=(step+1)/FPS,body_q=env.q[i].tolist(),body_qd=env.qd[i].tolist(),
                                   joint_target_q=env.applied_target[i].tolist(),coin_pose=coin.tolist(),
                                   support_N=upward,group_load_N=group,drop_mm=float(-drift[2]),
                                   face_normal_z=float(axis[i,2]*env.upright_sign),phase="receive"))
            if done[i]:
                last[i] = dict(success=bool(info["success"][i]),dropped=bool(info["dropped"][i]),
                               tilt_deg=float(info["tilt"][i]), valid_support=bool(info["support"][i]),
                               flat_seconds=max(0,int(info["streak"][i])-1)/FPS,
                               best_flat_seconds=max(0,int(info["best"][i])-1)/FPS,
                               reward=float(totals[i]))
        live &= ~done
        if not live.any():
            break
    rows = [last[i] for i in range(env.n)]
    rollout_wall = perf_counter()-start_time
    for row,frames in zip(rows,records,strict=True):
        row["max_shell_overlap_mm"] = env.max_shell_overlap(frames)
        row["geometry_pass"] = row["max_shell_overlap_mm"] < .25
        row["success"] &= row["geometry_pass"]
    return dict(trials=rows,successes=sum(row["success"] for row in rows),drops=sum(row["dropped"] for row in rows),
                final_receiver_supports=sum(row["valid_support"] for row in rows),
                mean_tilt_deg=float(np.mean([row["tilt_deg"] for row in rows])),
                mean_reward=float(np.mean(totals)),rollout_wall_s=rollout_wall,wall_s=perf_counter()-start_time),records


def make_policy(torch, width, action_count=2):
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.Tanh(),
                                             torch.nn.Linear(64,64),torch.nn.Tanh())
            self.actor = torch.nn.Linear(64,action_count)
            self.critic = torch.nn.Linear(64,1)
            self.log_std = torch.nn.Parameter(torch.full((action_count,),-.9))
            torch.nn.init.zeros_(self.actor.weight)
            torch.nn.init.zeros_(self.actor.bias)

        def forward(self,x):
            h = self.core(x)
            return torch.distributions.Normal(self.actor(h),self.log_std.clamp(-4.,.3).exp()),self.critic(h).squeeze(-1)

    return Policy()


def ppo(env,args,starts,policy,torch,rng):
    opt = torch.optim.Adam(policy.parameters(),lr=args.lr)
    obs = env.reset(starts)
    updates = []
    for k in range(args.updates):
        begin = perf_counter()
        x,a,logp,value,rewards,finished = [],[],[],[],[],[]
        for _ in range(args.steps):
            tensor = torch.from_numpy(obs)
            with torch.no_grad():
                dist,v = policy(tensor)
                raw = dist.sample()
                lp = dist.log_prob(raw).sum(-1)
            obs,r,done,_ = env.step(torch.tanh(raw).numpy())
            x.append(tensor)
            a.append(raw)
            logp.append(lp)
            value.append(v)
            rewards.append(torch.from_numpy(r))
            finished.append(torch.from_numpy(done))
            if done.any():
                obs = env.reset(perturbations(rng,env.n,args.train_jitter_mm,args.train_tilt_deg),selected=done)
        with torch.no_grad():
            _,next_value = policy(torch.from_numpy(obs))
            carry = torch.zeros_like(next_value)
            advantages = []
            for r,v,done in reversed(list(zip(rewards,value,finished,strict=True))):
                mask = (~done).float()
                carry = r + .98*next_value*mask - v + .98*.94*mask*carry
                advantages.append(carry)
                next_value = v
            advantage = torch.stack(list(reversed(advantages))).reshape(-1)
            returns = advantage + torch.cat(value)
            advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-6)
        xx,aa,old_logp = torch.cat(x),torch.cat(a),torch.cat(logp)
        for _ in range(4):
            for split in torch.randperm(len(xx)).split(256):
                dist,v = policy(xx[split])
                ratio = (dist.log_prob(aa[split]).sum(-1)-old_logp[split]).exp()
                ga = advantage[split]
                objective = torch.minimum(ratio*ga,ratio.clamp(.8,1.2)*ga)
                loss = -objective.mean() + .5*(v-returns[split]).square().mean() - .004*dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),.5)
                opt.step()
        record = dict(update=k+1,mean_step_reward=float(torch.cat(rewards).mean()),wall_s=perf_counter()-begin)
        updates.append(record)
        print(json.dumps(record),flush=True)
        staged = args.output/"policy.partial.pt"
        torch.save(policy.state_dict(),staged)
        staged.replace(args.output/"policy.pt")
        write_json(args.output/"training_progress.json",updates)
    return updates


def write_json(path,value):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def export_replay(path,env,frames,caption):
    keys = ("body_labels","support_centers","coin_mass_g","coin_radius_mm","coin_bevel_mm")
    payload = {key:env.record[key] for key in keys}
    payload.update(settings=env.record["settings"]|dict(stabilization=caption,pinch_average_load=env.windowed_load),
                   frames=frames,fps=FPS)
    write_json(path,payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=OUT/"vertical_pinch_seeded.json")
    parser.add_argument("--torch-site",type=Path,help="Optional site-packages directory containing PyTorch")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--worlds",type=int,default=16)
    parser.add_argument("--substeps",type=int,default=64)
    parser.add_argument("--horizon",type=int,default=30)
    parser.add_argument("--steps",type=int,default=24)
    parser.add_argument("--updates",type=int,default=4)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--frame-time",type=float)
    parser.add_argument("--train-jitter-mm",type=float,default=.75)
    parser.add_argument("--train-tilt-deg",type=float,default=2.)
    parser.add_argument("--eval-jitter-mm",type=float,default=.5)
    parser.add_argument("--eval-tilt-deg",type=float,default=1.)
    parser.add_argument("--eval-seed",type=int,help="Random seed for the evaluation disturbances")
    parser.add_argument("--windowed-load",action="store_true",help="Average contact forces across each control interval")
    parser.add_argument("--action-scale-deg",type=float,nargs=2,default=ACTION_SCALE_DEG,
                        metavar=("FLEXION","SIDE"),help="Physical bounds of the two policy actions")
    parser.add_argument("--hold-reward",type=float,default=0.,help="Reward weight for consecutive flat support")
    parser.add_argument("--load-policy",type=Path)
    args = parser.parse_args()
    if args.worlds<1 or args.substeps<GRAPH_STEPS or args.substeps%GRAPH_STEPS \
       or min(args.horizon,args.steps)<1 or args.updates<0:
        parser.error("Use positive worlds, horizon and steps, and substeps divisible by 16")
    if (not np.all(np.isfinite(args.action_scale_deg)) or min(args.action_scale_deg)<=0.
            or not np.isfinite(args.hold_reward) or args.hold_reward<0.):
        parser.error("Use positive finite action bounds and a nonnegative hold reward")
    if args.torch_site is not None:
        sys.path.append(str(args.torch_site))
    torch = None
    if args.updates or args.load_policy:
        import torch
        torch.manual_seed(args.seed)
        torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=True)
    record = json.loads(args.source.read_text())
    rng = np.random.default_rng(args.seed)
    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed+1000
    eval_starts = perturbations(np.random.default_rng(eval_seed),args.worlds,args.eval_jitter_mm,args.eval_tilt_deg)
    wp.config.kernel_cache_dir = str(ROOT/".runtime"/"warp_cache")
    wp.config.enable_backward = False
    with wp.ScopedDevice("cuda:0"):
        env = CoinStabilization(args,record)
        print(json.dumps(dict(worlds=env.n,substeps=env.substeps,dt=env.dt,start_frame_s=env.seed_frame["t"],
                              recorded_velocity="body_qd" in env.seed_frame)),flush=True)
        baseline, baseline_frames = evaluate(env,eval_starts,lambda obs:np.zeros((len(obs),2),np.float32))
        print("baseline",json.dumps({k:v for k,v in baseline.items() if k!="trials"}),flush=True)
        metadata = dict(worlds=env.n,substeps=env.substeps,dt_s=env.dt,control_hz=FPS, horizon=args.horizon,seed=args.seed,
                        eval_seed=eval_seed,load_sampling="control_interval_mean" if args.windowed_load else "last_substep",
                        source=str(args.source),source_frame_s=env.seed_frame["t"],source_velocities="body_qd" in env.seed_frame,
                        action_scale_deg=args.action_scale_deg,hold_reward=args.hold_reward,
                        eval_reset_offsets_x_y_m_and_tilt_rad=eval_starts.tolist(),
                        tilt_reference="dorsal_palm_plane",
                        baseline=baseline)
        write_json(args.output/"metrics.json",metadata)
        if torch is None:
            return
        network = make_policy(torch,env.observation().shape[1])
        if args.load_policy:
            network.load_state_dict(torch.load(args.load_policy,map_location="cpu",weights_only=True))
        updates = ppo(env,args,perturbations(rng,env.n,args.train_jitter_mm,args.train_tilt_deg),network,torch,rng)

        def actor(obs):
            with torch.no_grad():
                dist,_ = network(torch.from_numpy(obs))
                return torch.tanh(dist.mean).numpy()

        learned, learned_frames = evaluate(env,eval_starts,actor)
        print("policy",json.dumps({k:v for k,v in learned.items() if k!="trials"}),flush=True)
        tilt_delta = [after["tilt_deg"]-before["tilt_deg"]
                      for before,after in zip(baseline["trials"],learned["trials"],strict=True)]
        improved = [i for i,(before,after) in enumerate(zip(baseline["trials"],learned["trials"],strict=True))
                    if after["success"] and not before["success"]]
        shown = improved or list(range(env.n))
        median_delta = np.median(tilt_delta)
        trial = min(shown,key=lambda i:abs(tilt_delta[i]-median_delta))
        export_replay(args.output/"baseline_replay.json",env,baseline_frames[trial],"脚本基线")
        export_replay(args.output/"policy_replay.json",env,learned_frames[trial],"PPO策略")
        policy_path = args.output/"policy.pt" if args.updates else args.load_policy
        metadata.update(policy=learned,policy_path=str(policy_path),updates=updates,
                        training_transitions=args.worlds*args.steps*args.updates,
                        representative_reset_index=trial,replay_shows_policy_only_pass=bool(improved))
        write_json(args.output/"metrics.json",metadata)


if __name__=="__main__":
    main()
