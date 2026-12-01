"""Validate a free training coin on neighboring fingers of the native-tendon Flex2."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from common import ROOT
from hydro import HydroContact
from model import build
from newton._src.solvers.semi_implicit.kernels_contact import eval_body_contact_forces
from wrist_tendon_lab.routing import WristDrive
from wrist_tendon_lab.self_collision import HandRigidContacts


FINGERS = ('FF', 'MF', 'RF', 'LF')
PAIRS = ('FF-MF', 'MF-RF', 'RF-LF')
PADS = {'FT': 'FF', 'MT': 'MF', 'RT': 'RF', 'LT': 'LF', 'TT': 'thumb', 'PT': 'palm'}
GROUPS = (*FINGERS,'thumb','palm','base')
RADIUS, MASS, BEVEL, GRAVITY = .013, .0055, .00030, 9.81
BACKING_ALLOWANCE = .00015
DORSAL_BEVEL, DORSAL_ALLOWANCE = .00015, .00005
FPS, GRAPH_STEPS = 30, 16
ROLL_START = .40
PINCH_RELEASE_EARLIEST = 4/FPS
PINCH_HOLD_SECONDS = 2/FPS
OUT = ROOT / 'outputs' / 'coin_validation'


@wp.kernel
def accumulate_pinch_load(
    count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    shape_group: wp.array[int],
    coin_shape: int,
    contact_force: wp.array[wp.spatial_vector],
    fraction: float,
    average: wp.array[wp.vec2],
):
    group = wp.tid()
    upward = float(0.)
    load = float(0.)
    for i in range(wp.min(count[0], contact_force.shape[0])):
        a = shape_a[i]
        b = shape_b[i]
        if a >= 0 and b >= 0:
            if a == coin_shape and shape_group[b] == group:
                force = wp.spatial_top(contact_force[i])
                upward += force[2]
                load += wp.length(force)
            elif b == coin_shape and shape_group[a] == group:
                force = wp.spatial_top(contact_force[i])
                upward -= force[2]
                load += wp.length(force)
    average[group] += fraction * wp.vec2(upward, load)


def make_coin(builder, config, thickness, resolution, backed, dorsal=False, contact_ke=2e6):
    half = thickness / 2
    bevel = DORSAL_BEVEL if dorsal else BEVEL
    allowance = DORSAL_ALLOWANCE if dorsal else BACKING_ALLOWANCE
    sides = 48
    phi = np.arange(sides) * (2*np.pi/sides)
    vertices = []
    for z, radius in ((-half, RADIUS-bevel), (-half+bevel, RADIUS),
                      (half-bevel, RADIUS), (half, RADIUS-bevel)):
        vertices.extend(np.column_stack((radius*np.cos(phi), radius*np.sin(phi), np.full(sides,z))))
    bottom_center, top_center = 4*sides, 4*sides+1
    vertices.extend(((0,0,-half), (0,0,half)))
    faces = []
    for j in range(sides):
        k = (j+1) % sides
        faces.extend(((bottom_center,k,j), (top_center,3*sides+j,3*sides+k)))
        for ring in range(3):
            a, b = ring*sides+j, ring*sides+k
            faces.extend(((a,b,b+sides), (a,b+sides,a+sides)))
    mesh = newton.Mesh(np.asarray(vertices,np.float32), np.asarray(faces,np.int32).ravel())
    if dorsal:
        skin = newton.ModelBuilder.ShapeConfig(density=0,has_shape_collision=False,has_particle_collision=False)
    else:
        mesh.build_sdf(max_resolution=resolution, narrow_band_range=(-.005,.005), margin=.0005,
                       cache_dir=str(ROOT/'.runtime'/'sdf_cache'))
        config.sdf_max_resolution = None
        config.sdf_narrow_band_range = (-.1,.1)
        skin = config
    inertia_in_plane = MASS * (3*RADIUS**2 + thickness**2) / 12
    inertia_axis = MASS * RADIUS**2 / 2
    body = builder.add_body(xform=wp.transform(wp.vec3(0,0,1),wp.quat_identity()),
        mass=MASS, inertia=wp.mat33(np.diag([inertia_in_plane,inertia_in_plane,inertia_axis])),
        lock_inertia=True, label='training_coin')
    shape = builder.add_shape_mesh(body,mesh=mesh,cfg=skin,color=(.83,.55,.16),label='coin_contact')
    if backed:
        support = newton.ModelBuilder.ShapeConfig(density=0,ke=contact_ke,kd=1.,mu=config.mu,
            gap=.0005,is_visible=False)
        builder.add_shape_cylinder(body,radius=RADIUS-bevel,half_height=half-allowance,
                                   cfg=support,label='coin_backing')
    if dorsal:
        for sign,color,name in ((1,(.94,.65,.23),'gold'),(-1,(.30,.53,.70),'blue')):
            builder.add_shape_cylinder(body,radius=RADIUS-.0007,half_height=.000025,
                xform=wp.transform(wp.vec3(0,0,sign*half),wp.quat_identity()),cfg=skin,
                color=color,label=f'coin_face_{name}')
    return body, shape


def configuration(args):
    # The asset's open-palm normal is approximately +X. Rotate it to world +Z.
    dorsal = getattr(args,'side','palm')=='dorsal'
    orientation = wp.quat_from_axis_angle(wp.vec3(0,1,0),-wp.pi/2)
    if dorsal:
        orientation = wp.quat_from_axis_angle(wp.vec3(1,0,0),wp.pi) * orientation
    hand_xform = wp.transform(wp.vec3(0,0,.18),orientation)
    return SimpleNamespace(gravity=-GRAVITY, drive='native', scene='grasp', hand_xform=hand_xform,
        self_collision=True, contact_geometry='shell' if dorsal else 'tacta', contact_sdf_resolution=args.resolution,
        kh=args.kh, mu=args.mu, radius=.006, wrist_friction=.12,
        wrist_tendon_compliance=.006, wrist_preload=.25)


def smooth(value):
    x = float(np.clip(value,0,1))
    return x*x*(3-2*x)


def make_coin_solver(model, *, deterministic=None):
    settings = {} if deterministic is None else {'deterministic': deterministic}
    return newton.solvers.SolverVBD(model,iterations=28,rigid_joint_linear_ke=1e5,
        rigid_joint_angular_ke=1e3,rigid_avbd_gamma=0.,rigid_joint_linear_kd=.05,
        rigid_joint_angular_kd=.001,rigid_body_contact_buffer_size=512,tendon_max_sweeps=32,
        **settings)


def coin_vertex_overlap_mm(local_points, half, bevel):
    radial = np.linalg.norm(local_points[...,:2],axis=-1)
    depth = np.abs(local_points[...,2])
    plane = np.maximum.reduce((radial-RADIUS,depth-half,(radial+depth-RADIUS-half+bevel)/np.sqrt(2)))
    return np.maximum(0.,-plane.min(axis=-1)*1000.)


def fit_dorsal_pose(surfaces, shell, center, lateral, along, offset, half, clearance):
    """Fit the lower face to two convex dorsal supports with a small initial tilt."""
    best = None
    for dl in np.arange(-4.,4.1,.5)*.001:
        for da in np.arange(-13.,13.1,.5)*.001:
            xy = center+(dl+offset)*lateral+da*along
            supports = [v[np.linalg.norm(v[:,:2]-xy,axis=1)<RADIUS-.00055] for v in surfaces]
            if min(map(len,supports)) < 3:
                continue
            slope = 0.
            for _ in range(5):
                values = [v[:,2]-slope*((v[:,:2]-xy)@lateral) for v in supports]
                top = np.array([v[h>=h.max()-.00015].mean(0) for v,h in zip(supports,values,strict=True)])
                height = np.array([h.max() for h in values])
                run = (top[1,:2]-top[0,:2])@lateral
                slope = np.clip(slope+(height[1]-height[0])/max(run,.004),-.32,.32)
            values = [v[:,2]-slope*((v[:,:2]-xy)@lateral) for v in supports]
            height = np.array([h.max() for h in values])
            contact = np.array([v[h>=h.max()-.00015,:2].mean(0) for v,h in zip(supports,values,strict=True)])
            chord = contact[1]-contact[0]
            fraction = np.clip(np.dot(xy-contact[0],chord)/max(np.dot(chord,chord),1e-9),.18,.82)
            balance = np.linalg.norm(xy-contact[0]-fraction*chord)
            nearby = shell[np.linalg.norm(shell[:,:2]-xy,axis=1)<RADIUS+.00045]
            hull_height = np.max(nearby[:,2]-slope*((nearby[:,:2]-xy)@lateral))
            clearance_error = max(0.,hull_height-height.min())
            score = 8000*balance+6000*clearance_error+8*abs(slope)+120*np.linalg.norm(xy-center)
            if best is None or score<best[0]:
                angle = np.arctan(slope)
                quat = Rotation.from_rotvec(np.r_[lateral[1],-lateral[0],0.]*angle).as_quat()
                z = hull_height+(half-DORSAL_ALLOWANCE)/np.cos(angle)+clearance
                best = score,np.r_[xy,z],quat,height
    if best is None:
        raise RuntimeError('No coin footprint overlapping both selected dorsal finger surfaces')
    return best[1:]


def fit_knuckle_start(source, shell, center, lateral, along, offset, half, clearance):
    """Seed the lower coin face on the sender's proximal dorsal shell."""
    best = None
    for dl in np.arange(-3.,3.1,.5)*.001:
        for da in np.arange(-8.,8.1,.5)*.001:
            xy = center+(offset+dl)*lateral+da*along
            near = source[np.linalg.norm(source[:,:2]-xy,axis=1)<RADIUS-.0005]
            if len(near)<3:
                continue
            for slope in (0.,.10,-.10,.20,-.20):
                h = near[:,2]-slope*((near[:,:2]-xy)@along)
                top = near[h>=h.max()-.00045,:2]
                obstacle = shell[np.linalg.norm(shell[:,:2]-xy,axis=1)<RADIUS+.0004]
                roof = max(h.max(),np.max(obstacle[:,2]-slope*((obstacle[:,:2]-xy)@along)))
                residual = np.linalg.norm(top.mean(0)-xy)
                score = residual+4*(roof-h.max())+.25*np.hypot(dl,da)+.001*abs(slope)
                if best is None or score<best[0]:
                    angle = np.arctan(slope)
                    quat = Rotation.from_rotvec(np.r_[along[1],-along[0],0.]*angle).as_quat()
                    z = roof+(half-DORSAL_ALLOWANCE)/np.cos(angle)+clearance
                    best = score,np.r_[xy,z],quat,np.array([h.max(),roof])
    if best is None:
        raise RuntimeError('No initial coin pose on the sender proximal shell')
    return best[1:]


def fit_vertical_coin(surfaces, obstacles, center, forward, lateral, half, forward_offset, seed_offset):
    """Find an upright disk footprint against both inward-facing shell surfaces."""
    up = np.array((0.,0.,1.))
    axes = np.column_stack((np.r_[forward,0.],up,np.r_[lateral,0.]))
    box = [points@axes for points in surfaces]
    obstacle_box = obstacles@axes
    nominal_x = center@axes[:,0]+forward_offset
    top = min(points[:,1].max() for points in box)
    radius = RADIUS-DORSAL_BEVEL
    thickness = 2*(half-DORSAL_ALLOWANCE)
    candidates = []
    for dx in np.arange(-.009,.0131,.001):
        for height in np.arange(-.010,.0071,.0005):
            profile = np.array((nominal_x+dx,top+height))
            if seed_offset is not None:
                actual_offset = np.array((forward_offset+dx,profile[1]-center[2]))
                if np.any(np.abs(actual_offset-seed_offset)>.00065):
                    continue
            sides = [v[np.linalg.norm(v[:,:2]-profile,axis=1)<radius] for v in box]
            if min(map(len,sides))<3:
                continue
            limits = np.array([sides[0][:,2].max(),sides[1][:,2].min()])
            gap = limits[1]-limits[0]
            if gap<thickness-.00015 or gap>thickness+.003:
                continue
            center_side = limits.mean()
            intrusion = (np.linalg.norm(obstacle_box[:,:2]-profile,axis=1)<radius+.0025) \
                & (np.abs(obstacle_box[:,2]-center_side)<half+.0010)
            if np.any(intrusion):
                continue
            tangent = [s[np.abs(s[:,2]-bound)<.00045,:2].mean(0)
                       for s,bound in zip(sides,limits,strict=True)]
            # Aligned forces keep the disk upright until the release starts.
            balance = np.linalg.norm(tangent[0]-tangent[1])
            score = 4*abs(gap-thickness+.00004)+.35*balance+.21*abs(dx)+.32*abs(height-.001)
            candidates.append((score,axes@np.r_[profile,center_side],gap))
    if not candidates:
        raise RuntimeError('No upright coin fits these finger angles; adjust the pinch closure or starting offset')
    # Use a right-handed coin basis, with its cylinder axis horizontal.
    forward3 = np.r_[forward,0.]
    axis = np.r_[lateral,0.]
    rotation = Rotation.from_matrix(np.column_stack((forward3,np.cross(axis,forward3),axis)))
    return sorted(candidates,key=lambda a:a[0]),rotation.as_quat()


def update_pinch_targets(control, t, last):
    """Advance the vertical-clamp controller from measured loads and pose."""
    donor,receiver = control.pair
    d3,d4 = (control.joints[f'{donor}{k}'] for k in (3,4))
    r3,r4 = (control.joints[f'{receiver}{k}'] for k in (3,4))
    direction = control.lateral_sign
    if t<=0.:
        control.roll_phase = 'pinch'
        return
    pinch = min(last['group_load_N'][d] for d in control.pair)>.012 \
        and abs(last['face_normal_z'])<.26 and excluded_load(last,control.pair)<.004
    if control.pinch_start is None:
        if pinch and control.pinch_held_since is None:
            control.pinch_held_since = last['t']
        elif not pinch:
            control.pinch_held_since = None
        if (not control.args.pinch_hold_only and t>=PINCH_RELEASE_EARLIEST and control.pinch_held_since is not None
                and last['t']-control.pinch_held_since>=PINCH_HOLD_SECONDS-1e-9):
            control.pinch_start = t
        close = smooth(t/.045)
        control.goal[d4] += direction*np.radians(control.args.pinch_squeeze_deg)*close
        control.goal[r4] -= direction*np.radians(control.args.pinch_squeeze_deg)*close
    if control.pinch_start is None:
        return
    control.roll_phase = 'tip'
    duration, donor_yaw, receiver_yaw, receiver_flex = getattr(
        control.args,'pinch_tip_motion',(.20,8.,7.,5.))
    tip = smooth((t-control.pinch_start)/duration)
    control.goal[d3] = control.rest[d3]*(1-tip)
    control.goal[d4] = control.rest[d4]+direction*np.radians(control.args.pinch_squeeze_deg+donor_yaw*tip)
    control.goal[r4] = control.rest[r4]+direction*np.radians(receiver_yaw*tip-control.args.pinch_squeeze_deg)
    control.goal[r3] = control.rest[r3]+np.radians(receiver_flex)*tip
    release_lean = getattr(control.args,'pinch_release_lean_deg',None)
    normal_z = last['face_normal_z']
    tapped = (abs(normal_z) if release_lean is None else -normal_z)>.69 and last['support_N'][receiver]>.010
    # The donor can make room once the disk leans over the receiving finger.
    # Raising the receiving finger waits for actual upward support.
    leaned = (release_lean is not None and tip>=.5 and last['lateral_mm']>=3.
              and normal_z<=-np.sin(np.radians(release_lean)))
    if control.pinch_receiving is None and (tapped or leaned):
        control.pinch_receiving = t
    if control.pinch_landing is None and tapped:
        control.pinch_landing = t
    unload = 0.
    if control.pinch_receiving is not None:
        control.roll_phase = 'receive'
        unload = smooth((t-control.pinch_receiving)/.18)
        control.goal[d4] = (1-unload)*control.goal[d4]-direction*np.radians(6.)*unload
        control.goal[d3] += np.radians(19.)*unload
        if control.pinch_landing is not None:
            level = smooth((t-control.pinch_landing)/.18)
            control.goal[r3] = (1-level)*control.goal[r3]+np.radians(control.args.pinch_landing_deg)*level
    force_target = getattr(control.args,'pinch_tip_load_target_n',None)
    if force_target is not None:
        if control.pinch_receiving is None:
            # The weaker side measures the bilateral clamp. Limit the change
            # in donor opening per control tick so brief impacts cannot release it.
            clamp = min(last['group_load_N'][digit] for digit in control.pair)
            increment = np.clip(4.*(clamp-force_target),-.35,.85)
            control.pinch_yaw_relief = np.clip(control.pinch_yaw_relief+increment,0.,7.)
        control.goal[d4] -= direction*np.radians(control.pinch_yaw_relief)*(1-unload)
    if control.args.pinch_clear_neighbors:
        if getattr(control.args,'pinch_clear_neighbors_early',False):
            control.pinch_clearance_started = control.pinch_start
        elif (control.pinch_receiving is not None and control.pinch_clearance_started is None
              and abs(normal_z)>=.94 and last['support_N'][receiver]>.012):
            control.pinch_clearance_started = t
        if control.pinch_clearance_started is not None:
            clear = smooth((t-control.pinch_clearance_started)/.20)
            neighbors = [control.joints[f'{digit}3'] for digit in FINGERS if digit not in control.pair]
            control.goal[neighbors] = np.radians(18.)*clear



class CoinBench:
    def __init__(self,args):
        self.args = args
        self.dorsal = args.side=='dorsal'
        self.vertical_pinch = args.start_on=='vertical-pinch'
        self.bevel = DORSAL_BEVEL if self.dorsal else BEVEL
        self.pair = tuple(args.pair.split('-'))
        if args.reverse:
            self.pair = self.pair[::-1]
        self.half = args.thickness_mm / 2000
        cfg = configuration(args)
        (model,_,self.joints,bodies,_,_,pairs,pad_bodies,self.coin,pad_labels) = build(cfg,
            add_grasp_object=lambda b,m:make_coin(b,m,2*self.half,args.resolution,
                args.contact_model=='backed',self.dorsal,args.coin_contact_ke))
        self.model = model
        self.palm = bodies['WR2_Link']
        self.state, self.next = model.state(), model.state()
        newton.eval_fk(model,model.joint_q,model.joint_qd,self.state)
        self.control = model.control()
        self.dt = 1/(FPS*args.substeps)
        self.hydro = HydroContact(model,pairs) if pairs else None
        backing = []
        if args.contact_model=='backed':
            coin_backing = model.shape_label.index('coin_backing')
            backing = [(i,coin_backing) for i in cfg.hand_colliders]
        self.hand_contacts = HandRigidContacts(model,cfg.hand_colliders,backing)
        self.group_bodies = {key:[] for key in GROUPS}
        self.support_shapes = {}
        for (shape,_),body,label in zip(pairs,pad_bodies,pad_labels,strict=True):
            group = PADS[label[:2]]
            self.group_bodies[group].append(body)
            if label[2:] == str(args.support_segment) and group in FINGERS:
                self.support_shapes[group] = shape
        self.shape_body = model.shape_body.numpy()
        self.shape_pose = model.shape_transform.numpy()
        self.shape_scale = model.shape_scale.numpy()
        self.collider_ids = cfg.hand_colliders
        self.collider_labels = [model.body_label[body].rsplit('/',1)[-1] if body>=0 else 'fixed_base'
                                for body in self.shape_body[list(self.collider_ids)]]
        self.collider_groups = {shape:(label[:2] if label[:2] in FINGERS else 'thumb' if label.startswith('TH')
                                        else 'palm' if label.startswith('WR') else 'base')
                                for shape,label in zip(self.collider_ids,self.collider_labels,strict=True)}
        self.solver = make_coin_solver(model)
        self.observables = self.solver.observables(['contact_f'],contacts=self.hand_contacts.contacts) if backing else None
        self.pinch_load = None
        if self.vertical_pinch and getattr(args,'pinch_average_load',False):
            data = self.hand_contacts.contacts
            shape_groups = np.full(model.shape_count,-1,np.int32)
            for shape,group in self.collider_groups.items():
                shape_groups[shape] = GROUPS.index(group)
            self.pinch_load = wp.zeros(len(GROUPS),dtype=wp.vec2,device=model.device)
            pinch_load_inputs = [data.rigid_contact_count,data.rigid_contact_shape0,data.rigid_contact_shape1,
                wp.array(shape_groups,dtype=int,device=model.device),coin_backing,self.observables.contact_f,
                1./args.substeps,self.pinch_load]
        self.wrist_drive = WristDrive(cfg.wrist_winches,model,.024,cfg.radius,use_closure=False)
        self.command = wp.zeros(1,dtype=float)
        self.goal = self.control.joint_target_q.numpy()
        self.rest = self.goal.copy()
        self.roll_phase = 'hold'
        self.roll_started = self.roll_landing = None
        self.roll_level = None
        self.pinch_start = None
        self.pinch_held_since = None
        self.pinch_receiving = None
        self.pinch_landing = None
        self.pinch_clearance_started = None
        self.pinch_yaw_relief = 0.
        if self.dorsal:
            self.rest[[self.joints[f'{digit}3'] for digit in self.pair]] = np.radians(args.preflex_deg)
            if self.vertical_pinch:
                donor, receiver = self.pair
                self.lateral_sign = -1. if not args.reverse else 1.
                self.rest[[self.joints[f'{digit}3'] for digit in self.pair]] = np.radians(
                    (args.pinch_donor_deg,args.pinch_receiver_deg))
                self.rest[[self.joints[f'{digit}4'] for digit in self.pair]] = np.radians(
                    self.lateral_sign*np.array((args.pinch_inward_deg,-args.pinch_inward_deg)))
            self.targets(0.)
        with wp.ScopedCapture() as capture:
            for _ in range(GRAPH_STEPS):
                self.state.clear_forces()
                self.wrist_drive.apply(self.state,self.control,self.command,self.dt)
                if self.hydro is not None:
                    self.hydro.apply(self.state,self.dt)
                self.hand_contacts.collide(self.state,self.dt)
                self.solver.step(self.state,self.next,self.control,self.hand_contacts.contacts,self.dt,
                                 observables=self.observables)
                if self.pinch_load is not None:
                    wp.launch(accumulate_pinch_load,dim=len(GROUPS),inputs=pinch_load_inputs,device=model.device)
                self.state,self.next = self.next,self.state
        self.graph = capture.graph

    def vertices(self,shape,poses):
        v = np.asarray(self.model.shape_source[shape].vertices) * self.shape_scale[shape]
        frame = self.shape_pose[shape]
        local = Rotation.from_quat(frame[3:]).apply(v)+frame[:3]
        body = self.shape_body[shape]
        if body < 0:
            return local
        p = poses[body]
        return Rotation.from_quat(p[3:]).apply(local)+p[:3]

    def advance(self):
        if self.pinch_load is not None:
            self.pinch_load.zero_()
        for _ in range(self.args.substeps//GRAPH_STEPS):
            wp.capture_launch(self.graph)

    def targets(self,t,last=None):
        self.goal[:23] = self.rest[:23]
        if self.args.wrist_pitch_deg:
            self.goal[self.joints['WR1']] = -np.radians(self.args.wrist_pitch_deg)*smooth((t-.65)/.55)
        if self.vertical_pinch:
            self.pinch_targets(t,last)
        elif self.args.knuckle_roll:
            self.knuckle_targets(t,last)
        elif self.args.handoff and t>.65:
            slide = smooth((t-.65)/.36) if self.args.slide_deg else 0.
            turn_start = 1.01 if self.args.slide_deg else .65
            amount = smooth((t-turn_start)/.55)
            donor,receiver = self.pair
            unload = smooth((t-(turn_start+.63))/.30) if self.args.release_donor else 0.
            donor_drive = amount*(1-unload)
            side = self.lateral_sign*np.radians(self.args.slide_deg)*slide
            catch = smooth((t-(turn_start+.43))/.30)
            donor_joint = self.joints[f'{donor}3']
            receive_joint = self.joints[f'{receiver}3']
            if self.dorsal:
                self.goal[donor_joint] = max(0.,self.rest[donor_joint]-np.radians(self.args.lift_deg)*donor_drive)
                self.goal[receive_joint] = self.rest[receive_joint]+np.radians(self.args.catch_deg)*amount
            else:
                self.goal[donor_joint] = np.radians(self.args.lift_deg)*donor_drive
                self.goal[receive_joint] = np.radians(self.args.catch_deg)*catch
            self.goal[self.joints[f'{donor}4']] = side*(1-unload)-self.lateral_sign*np.radians(5.)*unload
            self.goal[self.joints[f'{receiver}4']] = side+np.radians(self.args.receive_deg)*amount
            # The passive target coordinates are only used by the existing
            # virtual winch mapping; their position gains remain zero.
            q_equivalent = (self.args.spool_mm*.001)/(.006*2)*donor_drive
            self.goal[[self.joints[f'{donor}{k}'] for k in (1,2)]] = q_equivalent
            q_catch = (self.args.catch_spool_mm*.001)/(.006*2)*catch
            self.goal[[self.joints[f'{receiver}{k}'] for k in (1,2)]] = q_catch
        self.control.joint_target_q.assign(self.goal)

    def pinch_targets(self,t,last):
        update_pinch_targets(self,t,last)

    def knuckle_targets(self,t,last):
        if t<=ROLL_START:
            return
        donor,receiver = self.pair
        self.roll_phase = 'seek'
        approach = smooth((t-ROLL_START)/.36)
        sender_supports = (last['support_N'][donor]>.008 and excluded_load(last,self.pair)<.004)
        if self.roll_started is None and last['rim_load_N'][receiver]>.006 and sender_supports:
            self.roll_started = t
            self.rim_approach = smooth((last['t']-ROLL_START)/.36)
        r3,r4 = (self.joints[f'{receiver}{i}'] for i in (3,4))
        d3,d4 = (self.joints[f'{donor}{i}'] for i in (3,4))
        self.goal[r3] = max(0.,self.rest[r3]+np.radians(self.args.catch_deg)*approach)
        self.goal[r4] = -self.lateral_sign*np.radians(self.args.receive_deg)*approach
        self.goal[d4] = self.lateral_sign*np.radians(self.args.feed_deg)*approach
        takeup = self.args.catch_spool_mm*.001/(.006*2)*approach
        self.goal[[self.joints[f'{receiver}{i}'] for i in (1,2)]] = takeup
        if self.roll_started is None:
            return
        self.roll_phase = 'lift'
        lift = smooth((t-self.roll_started)/self.args.knuckle_lift_time)
        self.goal[d3] = max(0.,self.rest[d3]-np.radians(self.args.lift_deg)*lift)
        self.goal[d4] += self.lateral_sign*np.radians(self.args.slide_deg)*lift
        if self.args.yield_rim:
            self.goal[r4] = -self.lateral_sign*np.radians(self.args.receive_deg)*self.rim_approach*(1-.65*lift)
            flexion = np.radians(self.args.catch_deg*self.rim_approach+7.*lift)
            self.goal[r3] = max(0.,self.rest[r3]+flexion)
        if self.roll_landing is None and last['face_normal_z']<-.50:
            self.roll_landing = t
        if self.roll_landing is not None:
            self.roll_phase = 'land'
            retreat = smooth((t-self.roll_landing)/.18)
            self.goal[r4] *= 1-retreat
            self.goal[d4] = (1-retreat)*self.goal[d4]-self.lateral_sign*np.radians(5.)*retreat
            self.goal[d3] = (1-retreat)*self.goal[d3]+self.rest[d3]*retreat
            if self.args.catch_level_deg is not None:
                received = (last['face_normal_z']<-.65 and last['support_N'][receiver]>.016
                            and last['group_load_N'][donor]<.006 and excluded_load(last,self.pair)<.004)
                if self.roll_level is None and received:
                    self.roll_level = t
                if self.roll_level is not None:
                    self.roll_phase = 'stabilize'
                    level = smooth((t-self.roll_level)/.23)
                    self.goal[r3] = (1-level)*self.goal[r3]+level*np.radians(self.args.catch_level_deg)

    def pinch_reset_frame(self):
        source = getattr(self.args,'pinch_reset_from',None)
        if source is None:
            return None
        record = json.loads(Path(source).read_text())
        settings = record['settings']
        keys = ('side','start_on','pair','reverse','thickness_mm','pinch_inward_deg',
                'pinch_donor_deg','pinch_receiver_deg')
        frame = record['frames'][0]
        if (record['body_labels'] != list(self.model.body_label)
                or any(settings[k] != getattr(self.args,k) for k in keys)
                or frame['t'] != 0. or frame['phase'] != 'pinch'):
            raise ValueError('Use a time-zero vertical-pinch recording with matching geometry and hand setup')
        poses = np.asarray(frame['body_q'],dtype=np.float32)
        if (poses.shape != (self.model.body_count,7) or not np.isfinite(poses).all()
                or not np.allclose(np.linalg.norm(poses[:,3:],axis=1),1.,atol=1e-4)):
            raise ValueError('Invalid rigid poses in the pinch reset recording')
        gap_mm = record['summary']['vertical_pinch']['initial_fitted_gap_mm']
        return poses,gap_mm/1000.

    def place(self):
        reset = self.pinch_reset_frame()
        if reset is None:
            for _ in range(9):
                self.advance()
            poses = self.state.body_q.numpy()
        else:
            poses,gap = reset
        shell_surfaces = [[self.vertices(shape,poses) for shape,label in
            zip(self.collider_ids,self.collider_labels,strict=True) if label==f'{digit}{self.args.support_segment}_Link']
            for digit in self.pair]
        if self.dorsal:
            pads = [np.vstack(surfaces) for surfaces in shell_surfaces]
        else:
            pads = [self.vertices(self.support_shapes[k],poses) for k in self.pair]
            supporting_surfaces = pads
            if self.observables is not None:
                supporting_surfaces = [np.vstack([pad]+[surface-[0,0,BACKING_ALLOWANCE] for surface in surfaces])
                    for pad,surfaces in zip(pads,shell_surfaces,strict=True)]
        centers = np.array([v.mean(0) for v in pads])
        lateral = centers[1,:2]-centers[0,:2]
        lateral /= np.linalg.norm(lateral)
        along = np.array([lateral[1],-lateral[0]])
        mid = centers[:,:2].mean(0)
        palm = poses[self.palm]
        palm_orientation = Rotation.from_quat(palm[3:])
        if self.dorsal:
            if self.vertical_pinch:
                forward = palm_orientation.apply((1,0,0))[:2]
                forward /= np.linalg.norm(forward)
                lateral = np.array((-forward[1],forward[0]))
                lateral *= np.sign(lateral@(centers[1,:2]-centers[0,:2]))
                if reset is not None:
                    point,quat = poses[self.coin,:3].copy(),poses[self.coin,3:].copy()
                else:
                    surfaces = [np.vstack([self.vertices(shape,poses) for shape in self.collider_ids
                                          if self.collider_groups[shape]==digit]) for digit in self.pair]
                    obstacles = np.vstack([self.vertices(shape,poses) for shape in self.collider_ids
                                          if self.collider_groups[shape] not in self.pair])
                    offset = self.args.pinch_seed_offset_mm
                    seed = None if offset is None else np.asarray(offset)/1000
                    candidates,quat = fit_vertical_coin(surfaces,obstacles,centers.mean(axis=0),forward,lateral,
                                                       self.half,self.args.pinch_forward_mm/1000,seed)
                    angle = np.radians(self.args.pinch_reset_tilt_deg)
                    coin_rotation = Rotation.from_rotvec(np.r_[forward,0.]*angle)*Rotation.from_quat(quat)
                    quat = coin_rotation.as_quat()
                    # Refit at the perturbed angle to keep the rim clear at reset.
                    point,gap = self.choose_vertical_contact_pose(poses,candidates[:72 if angle else 24],quat,
                                                                   coin_rotation.apply((0.,0.,1.)))
                point += np.r_[forward,0.] * self.args.pinch_reset_forward_mm/1000
                heights = np.array((point[2],gap))
            else:
                point,quat,heights = self.place_dorsal(poses,pads,centers,mid,lateral,along,palm,palm_orientation)
        else:
            point,heights = self.fit_palm_pose(supporting_surfaces,mid,lateral,along)
            quat = [0,0,0,1]
        poses[self.coin] = np.r_[point,quat]
        self.state.body_q.assign(poses)
        self.state.body_qd.zero_()
        # VBD derives velocities from its previous poses. Rebaseline to the
        # reset pose so the placement does not become a fictitious impulse.
        self.solver.reset(self.state,flags=0)
        self.initial = point
        world_to_palm = palm_orientation.inv()
        self.lateral_sign = float(np.sign(world_to_palm.apply(centers[1]-centers[0])[1]))
        self.initial_in_palm = world_to_palm.apply(point-palm[:3])
        self.support_centers = centers
        return heights

    def choose_vertical_contact_pose(self,poses,candidates,quat,axis):
        """Check actual signed narrow-phase separations before starting the rollout."""
        data = self.hand_contacts.contacts
        best = None
        for geometric,center,gap in candidates:
            for shift in (0.,-.00018,.00018):
                point = center+shift*axis
                poses[self.coin] = np.r_[point,quat]
                self.state.body_q.assign(poses)
                self.hand_contacts.collide(self.state,self.dt)
                count = int(data.rigid_contact_count.numpy()[0])
                sa = data.rigid_contact_shape0.numpy()[:count]
                sb = data.rigid_contact_shape1.numpy()[:count]
                body_a,body_b = self.shape_body[sa],self.shape_body[sb]
                coin_a = body_a==self.coin
                use = np.flatnonzero((sa>=0) & (sb>=0) & (coin_a | (body_b==self.coin)))
                if not len(use):
                    continue
                normal = data.rigid_contact_normal.numpy()[use]
                a = data.rigid_contact_point0.numpy()[use]
                b = data.rigid_contact_point1.numpy()[use]
                pa,pb = poses[body_a[use]],poses[body_b[use]]
                aw = Rotation.from_quat(pa[:,3:]).apply(a)+pa[:,:3]
                bw = Rotation.from_quat(pb[:,3:]).apply(b)+pb[:,:3]
                # Static shapes store their points in world coordinates.
                aw[body_a[use]<0] = a[body_a[use]<0]
                bw[body_b[use]<0] = b[body_b[use]<0]
                separation = np.einsum('ij,ij->i',bw-aw,normal) \
                    - data.rigid_contact_margin0.numpy()[use] - data.rigid_contact_margin1.numpy()[use]
                group = np.array([self.collider_groups[s] for s in np.where(coin_a,sb,sa)[use]])
                if np.any((~np.isin(group,self.pair)) & (separation<0.)):
                    continue
                side = np.abs(normal@axis)>.65
                eligible = [(group==digit)&side for digit in self.pair]
                if not all(np.any(mask) for mask in eligible):
                    continue
                indices = [np.flatnonzero(mask)[np.argmin(separation[mask])] for mask in eligible]
                depth = separation[indices]
                if min(depth)<-.00022:
                    continue
                anchors = np.where(coin_a[use,None],aw,bw)[indices]
                delta = anchors[1]-anchors[0]
                lever = np.linalg.norm(delta-(delta@axis)*axis)
                score = geometric*.10+np.abs(depth+.00004).sum()+.75*abs(depth[0]-depth[1])+.20*lever
                if best is None or score<best[0]:
                    best = score,point,gap
        if best is None:
            raise RuntimeError('Could not establish opposing coin contacts at reset; adjust pinch geometry')
        return best[1],best[2]

    def place_dorsal(self,poses,pads,centers,mid,lateral,along,palm,palm_orientation):
        if self.args.start_on=='hand-back':
            mid = (palm[:3]+palm_orientation.apply((.082,.010,0)))[:2]
            back = np.vstack([self.vertices(shape,poses) for shape,label in
                zip(self.collider_ids,self.collider_labels,strict=True) if label=='WR2_Link'])
            side = (back[:,:2]-mid)@lateral
            pads = [back[side<0],back[side>=0]]
        all_shell = np.vstack([self.vertices(shape,poses) for shape in self.collider_ids])
        nearby = all_shell[np.linalg.norm(all_shell[:,:2]-mid,axis=1)<.055]
        if self.args.knuckle_roll:
            forward = palm_orientation.apply((1,0,0))[:2]
            center = centers[0,:2]+forward*self.args.knuckle_forward_mm/1000
            return fit_knuckle_start(pads[0],nearby,center,lateral,along,
                self.args.lateral_mm/1000,self.half,self.args.clearance_mm/1000)
        return fit_dorsal_pose(pads,nearby,mid,lateral,along,
            self.args.lateral_mm/1000,self.half,self.args.clearance_mm/1000)

    def fit_palm_pose(self,supporting_surfaces,mid,lateral,along):
        # Balance the projected coin COM over the near-top points of its two supports.
        best = None
        for dl in np.arange(-3.,3.1,.5)*.001:
            for da in np.arange(-12.,12.1,.5)*.001:
                xy = mid+dl*lateral+da*along
                surfaces = [v[np.linalg.norm(v[:,:2]-xy,axis=1)<RADIUS-self.bevel-.0004]
                            for v in supporting_surfaces]
                if min(map(len,surfaces)) < 3:
                    continue
                heights = np.array([v[:,2].max() for v in surfaces])
                contact = np.array([v[v[:,2]>=z-.00025,:2].mean(0) for v,z in zip(surfaces,heights,strict=True)])
                chord = contact[1]-contact[0]
                fraction = np.clip(np.dot(xy-contact[0],chord)/max(np.dot(chord,chord),1e-9),.15,.85)
                balance = np.linalg.norm(xy-contact[0]-fraction*chord)
                score = 4000 * abs(heights[1]-heights[0]) + 8000*balance + 80*np.linalg.norm(xy-mid)
                if best is None or score < best[0]:
                    best = score,xy,heights
        if best is None:
            raise RuntimeError(f'No flat coin footprint overlapping both selected finger surfaces of {self.pair}')
        _,xy,heights = best
        point = np.r_[xy+lateral*self.args.lateral_mm/1000,heights.max()+self.half+self.args.clearance_mm/1000]
        return point,heights

    def sample(self,t):
        poses = self.state.body_q.numpy()
        hydro_vertical = dict.fromkeys(GROUPS,0.)
        group_load = dict.fromkeys(GROUPS,0.)
        contacts = 0
        if self.hydro is not None:
            self.hydro.pipeline.collide(self.state,self.hydro.contacts,dt=self.dt)
            self.hydro.wrenches.zero_()
            eval_body_contact_forces(self.model,self.state,self.hydro.contacts,body_f_out=self.hydro.wrenches)
            forces = self.hydro.wrenches.numpy()
            contacts = int(self.hydro.contacts.rigid_contact_count.numpy()[0])
            if contacts >= self.hydro.contacts.rigid_contact_max:
                raise RuntimeError('Coin contact buffer reached capacity')
            if not np.isfinite(forces).all():
                raise RuntimeError(f'Nonfinite Hydroelastic forces at {t:.3f} s')
            hydro_vertical = {group:float(-forces[ids,2].sum()) for group,ids in self.group_bodies.items()}
            group_load = {g:float(np.linalg.norm(forces[ids,:3],axis=1).sum()) for g,ids in self.group_bodies.items()}
        if not np.isfinite(poses).all():
            raise RuntimeError(f'Nonfinite coin state at {t:.3f} s')
        cop = poses[self.coin]
        rotation = Rotation.from_quat(cop[3:])
        axis = rotation.apply((0,0,1))
        palm = poses[self.palm]
        world_to_palm = Rotation.from_quat(palm[3:]).inv()
        coin_in_palm = world_to_palm.apply(cop[:3]-palm[:3])
        axis_in_palm = world_to_palm.apply(axis)
        overlaps = {}
        inverse = rotation.inv()
        for shape,label in zip(self.collider_ids,self.collider_labels,strict=True):
            v = inverse.apply(self.vertices(shape,poses)-cop[:3])
            overlaps[label] = max(overlaps.get(label,0.),float(coin_vertex_overlap_mm(v,self.half,self.bevel)))
        rigid_vertical = dict.fromkeys(GROUPS,0.)
        rim_load = dict.fromkeys(GROUPS,0.)
        link_load = {}
        if self.observables is not None and t>0:
            data = self.hand_contacts.contacts
            count = int(data.rigid_contact_count.numpy()[0])
            if count>=data.rigid_contact_max:
                raise RuntimeError('Rigid coin contact buffer reached capacity')
            sa = data.rigid_contact_shape0.numpy()[:count]
            sb = data.rigid_contact_shape1.numpy()[:count]
            coin_is_a = self.shape_body[sa]==self.coin
            coin_rows = (sa>=0) & (sb>=0) & (coin_is_a | (self.shape_body[sb]==self.coin))
            contacts += int(coin_rows.sum())
            force_on_coin = self.observables.contact_f.numpy()[:count,:3] * np.where(coin_is_a,1.,-1.)[:,None]
            hand_shapes = np.where(coin_is_a,sb,sa)[coin_rows]
            if self.args.knuckle_roll or self.vertical_pinch:
                coin_points = np.where(coin_is_a[:,None],data.rigid_contact_point0.numpy()[:count],
                                       data.rigid_contact_point1.numpy()[:count])[coin_rows]
                normals = data.rigid_contact_normal.numpy()[:count][coin_rows]
                rim = (np.linalg.norm(coin_points[:,:2],axis=1)>RADIUS-.0012) & (np.abs(normals@axis)<.90)
            else:
                rim = np.zeros(len(hand_shapes),dtype=bool)
            for shape,force,is_rim in zip(hand_shapes,force_on_coin[coin_rows],rim,strict=True):
                group = self.collider_groups[shape]
                rigid_vertical[group] += float(force[2])
                magnitude = float(np.linalg.norm(force))
                group_load[group] += magnitude
                if is_rim:
                    rim_load[group] += magnitude
                if self.args.knuckle_roll or self.vertical_pinch:
                    label = self.model.body_label[self.shape_body[shape]].rsplit('/',1)[-1] if self.shape_body[shape]>=0 else 'fixed_base'
                    link_load[label] = link_load.get(label,0.)+magnitude
        if self.pinch_load is not None and t>0:
            averages = self.pinch_load.numpy()
            if not np.isfinite(averages).all():
                raise RuntimeError(f'Nonfinite integrated contact load at {t:.3f} s')
            rigid_vertical = dict(zip(GROUPS,averages[:,0].tolist(),strict=True))
            group_load = dict(zip(GROUPS,averages[:,1].tolist(),strict=True))
        vertical = {group:hydro_vertical[group]+rigid_vertical[group] for group in GROUPS}
        row = dict(t=t, body_q=poses.tolist(), coin_pose=cop.tolist(), contact_rows=contacts,
            support_N=vertical, hydro_support_N=hydro_vertical, rigid_support_N=rigid_vertical,
            group_load_N=group_load,
            lateral_mm=float(self.lateral_sign*(coin_in_palm[1]-self.initial_in_palm[1])*1000),
            forward_mm=float((coin_in_palm[0]-self.initial_in_palm[0])*1000),
            normal_drop_mm=float((self.initial_in_palm[2]-coin_in_palm[2])*1000),
            drift_mm=float(np.linalg.norm(cop[:2]-self.initial[:2])*1000),
            drop_mm=float((self.initial[2]-cop[2])*1000),
            roll_deg=float(np.degrees(np.arctan2(self.lateral_sign*axis_in_palm[1],
                axis_in_palm[2] if self.dorsal else -axis_in_palm[2]))),
            coin_tilt_deg=float(np.degrees(np.arccos(np.clip(axis[2],-1,1)))),
            shell_overlap_mm=overlaps)
        if self.args.knuckle_roll or self.vertical_pinch:
            row.update(rim_load_N=rim_load,link_load_N=link_load,phase=self.roll_phase,face_normal_z=float(axis_in_palm[2]))
        return row


def excluded_load(row,pair):
    return max(row['group_load_N'][k] for k in GROUPS if k not in pair)


def assess(rows,pair,handoff,dorsal=False):
    vertical = np.array([[row['support_N'][k] for k in pair] for row in rows])
    checks = [i for i,r in enumerate(rows) if r['t']>=.30]
    verified_hold = 0.
    streak = 0
    for i in checks:
        row = rows[i]
        near = row['drift_mm']<5 and row['drop_mm']<8
        excluded = excluded_load(row,pair)
        shell_ok = max(row['shell_overlap_mm'].values()) <= .60
        if near and min(vertical[i])>.004 and excluded<.004 and shell_ok:
            streak += 1
            verified_hold = max(verified_hold,(streak-1)/FPS)
        else:
            streak = 0
    shell = max((value, label, row['t']) for row in rows for label,value in row['shell_overlap_mm'].items())
    loaded = [row for row,v in zip(rows,vertical,strict=True) if min(v)>.004]
    summary = dict(hold_seconds=verified_hold, hold_pass=verified_hold>=2.,
        frame_count=len(rows), first_two_finger_load=loaded[0]['t'] if loaded else None,
        peak_support_N=dict(zip(pair,vertical.max(axis=0).tolist(),strict=True)),
        max_drift_mm=max(row['drift_mm'] for row in rows), max_drop_mm=max(row['drop_mm'] for row in rows),
        max_shell_overlap_mm=shell[0], shell_overlap_link=shell[1],
        max_roll_deg=max(abs(row['roll_deg']) for row in rows),
        max_coin_tilt_deg=max(row['coin_tilt_deg'] for row in rows),
        thumb_peak_N=max(row['group_load_N']['thumb'] for row in rows),
        palm_peak_N=max(row['group_load_N']['palm'] for row in rows))
    if handoff:
        donor, receiver = pair
        start = next((row for row in reversed(rows) if row['t']<=.65),rows[0])
        achieved_turn, consecutive, duration, advance = False, 0, 0., 0.
        supported_roll = 0.
        supported_face_turn = 0.
        move_and_turn = False
        initial_normal = Rotation.from_quat(start['coin_pose'][3:]).apply((0,0,1)) if dorsal else None
        for row in rows:
            if row['t']<=start['t']:
                continue
            advance_mm = row['lateral_mm']-start['lateral_mm']
            turn_deg = row['roll_deg']-start['roll_deg']
            if dorsal:
                turn_deg = (turn_deg+180.)%360.-180.
            good = (row['drop_mm']-start['drop_mm']<8 and excluded_load(row,pair)<.004
                    and max(row['shell_overlap_mm'].values())<=.60)
            supported = good and row['support_N'][receiver]>.008
            if supported:
                advance = max(advance,advance_mm)
                supported_roll = max(supported_roll,turn_deg)
                achieved_turn |= turn_deg>=30
            if dorsal and good and max(row['support_N'][digit] for digit in pair)>.008:
                normal = Rotation.from_quat(row['coin_pose'][3:]).apply((0,0,1))
                face_turn = float(np.degrees(np.arccos(np.clip(normal@initial_normal,-1.,1.))))
                supported_face_turn = max(supported_face_turn,face_turn)
                move_and_turn |= advance_mm>=5 and face_turn>=30
            if achieved_turn and supported and advance_mm>=5 and row['group_load_N'][donor]<.004:
                consecutive += 1
                duration = max(duration,(consecutive-1)/FPS)
            else:
                consecutive = 0
        summary.update(handoff_pass=achieved_turn and duration>=.10, supported_advance_mm=advance,
                       supported_roll_deg=supported_roll, receiver_only_seconds=duration)
        if dorsal:
            summary.update(supported_face_turn_deg=supported_face_turn,
                           supported_face_reversal=supported_face_turn>=150,
                           supported_move_and_turn=move_and_turn)
    return summary


def assess_knuckle(rows,pair,palm_index):
    donor,receiver = pair
    start = next(row for row in reversed(rows) if row['t']<=ROLL_START)
    def palm_axis(row):
        palm = Rotation.from_quat(row['body_q'][palm_index][3:])
        coin = Rotation.from_quat(row['coin_pose'][3:])
        return (palm.inv()*coin).apply((0,0,1))

    initial = palm_axis(start)
    result = dict(rim_contact_s=None,lift_s=None,edge_up_s=None,face_reversal_s=None,
                  supported_face_turn_deg=0.,max_supported_advance_mm=0.,receiver_only_seconds=0.,
                  flipped_receiver_only_seconds=0.,final_flipped_hold_seconds=0.,passed=False)
    previous = flipped_previous = None
    for row in rows:
        t = row['t']
        if t<ROLL_START:
            continue
        others_ok = excluded_load(row,pair)<.004
        valid = others_ok and row['normal_drop_mm']-start['normal_drop_mm']<10 \
            and max(row['shell_overlap_mm'].values())<.25
        if (valid and row['rim_load_N'][receiver]>.006 and row['support_N'][donor]>.008
                and result['rim_contact_s'] is None):
            result['rim_contact_s'] = t
        if row['phase']=='lift' and result['lift_s'] is None:
            result['lift_s'] = t
        axis = palm_axis(row)
        angle = float(np.degrees(np.arccos(np.clip(axis@initial,-1,1))))
        supported = valid and max(row['support_N'][digit] for digit in pair)>.008
        if supported:
            result['supported_face_turn_deg'] = max(result['supported_face_turn_deg'],angle)
            result['max_supported_advance_mm'] = max(result['max_supported_advance_mm'],row['lateral_mm']-start['lateral_mm'])
            if abs(axis[2])<=.42 and result['edge_up_s'] is None:
                result['edge_up_s'] = t
            if angle>=150 and axis[2]<-.65 and result['face_reversal_s'] is None:
                result['face_reversal_s'] = t
        receiving = valid and row['support_N'][receiver]>.012 and row['group_load_N'][donor]<.006
        if receiving:
            previous = t if previous is None else previous
            result['receiver_only_seconds'] = max(result['receiver_only_seconds'],t-previous)
        else:
            previous = None
        if receiving and angle>=150 and axis[2]<-.65:
            flipped_previous = t if flipped_previous is None else flipped_previous
            result['flipped_receiver_only_seconds'] = max(result['flipped_receiver_only_seconds'],t-flipped_previous)
        else:
            flipped_previous = None
    if flipped_previous is not None:
        result['final_flipped_hold_seconds'] = rows[-1]['t']-flipped_previous
    rim, lift, edge, face = (result[key] for key in ('rim_contact_s','lift_s','edge_up_s','face_reversal_s'))
    result['passed'] = (all(t is not None for t in (rim,lift,edge,face))
                        and rim<=min(lift,edge) and max(lift,edge)<=face
                        and result['final_flipped_hold_seconds']>=.10-1e-9)
    return result


def assess_vertical_pinch(rows,pair):
    donor,receiver = pair
    result = dict(initial_world_tilt_deg=rows[0]['coin_tilt_deg'], held_upright_seconds=0.,
                  release_s=None, donor_withdraw_s=None, first_receiver_only_s=None, first_flat_receiving_s=None,
                  receiver_flat_seconds=0., longest_receiver_only_seconds=0.,
                  final_receiver_flat_seconds=0., final_receiver_only_seconds=0.,
                  final_tilt_from_horizontal_deg=float(np.degrees(np.arccos(np.clip(abs(rows[-1]['face_normal_z']),0.,1.)))),
                  max_receiver_loaded_roll_deg=0., passed=False)
    held = flat = alone = None
    for row in rows:
        t = row['t']
        eligible = excluded_load(row,pair)<.004 and max(row['shell_overlap_mm'].values())<.25
        if row['phase']=='pinch' and eligible and abs(row['face_normal_z'])<.26 \
                and min(row['group_load_N'][d] for d in pair)>.012:
            held = t if held is None else held
            result['held_upright_seconds'] = max(result['held_upright_seconds'],t-held)
        else:
            held = None
        if row['phase'] in ('tip','receive') and result['release_s'] is None:
            result['release_s'] = t
        if row['phase']=='receive' and result['donor_withdraw_s'] is None:
            result['donor_withdraw_s'] = t
        receiving = (result['release_s'] is not None and eligible and row['support_N'][receiver]>.012
                     and row['group_load_N'][donor]<.006)
        if receiving:
            if result['first_receiver_only_s'] is None:
                result['first_receiver_only_s'] = t
            alone = t if alone is None else alone
            result['longest_receiver_only_seconds'] = max(result['longest_receiver_only_seconds'],t-alone)
            roll = float(np.degrees(np.arcsin(np.clip(abs(row['face_normal_z']),0.,1.))))
            result['max_receiver_loaded_roll_deg'] = max(result['max_receiver_loaded_roll_deg'],roll)
        else:
            alone = None
        if receiving and abs(row['face_normal_z'])>=.94:
            if result['first_flat_receiving_s'] is None:
                result['first_flat_receiving_s'] = t
            flat = t if flat is None else flat
            result['receiver_flat_seconds'] = max(result['receiver_flat_seconds'],t-flat)
        else:
            flat = None
    if flat is not None:
        result['final_receiver_flat_seconds'] = rows[-1]['t']-flat
    if alone is not None:
        result['final_receiver_only_seconds'] = rows[-1]['t']-alone
    result['passed'] = (result['held_upright_seconds']>=PINCH_HOLD_SECONDS-1e-9
                        and result['final_receiver_flat_seconds']>=.20-1e-9)
    return result


def simulate(args):
    bench = CoinBench(args)
    heights = bench.place()
    detail = f'initial fitted side gap {heights[1]*1000:.3f} mm' if bench.vertical_pinch else f'pad heights {heights*1000}'
    print(f'{args.pair} initial {np.round(bench.initial*1000,2)} mm, {detail}',flush=True)
    rows = []
    termination = 'duration'
    for i in range(round(args.seconds*FPS)+1):
        t = i/FPS
        if i:
            bench.targets(t,rows[-1])
            bench.advance()
        row = bench.sample(t)
        if args.record_reset_state:
            row['body_qd'] = bench.state.body_qd.numpy().tolist()
            row['joint_target_q'] = bench.control.joint_target_q.numpy().tolist()
        rows.append(row)
        if i%15 == 0:
            print(f'{t:.2f} s / support {[round(row["support_N"][k],4) for k in bench.pair]} N / '\
                  f'drift {row["drift_mm"]:.2f} mm / drop {row["drop_mm"]:.2f} mm / '\
                  f'overlap {max(row["shell_overlap_mm"].values()):.2f} mm',flush=True)
        if (args.knuckle_roll or bench.vertical_pinch) and (i%15==0 or (i and row['phase']!=rows[-2]['phase'])):
            print(f'  {t:.2f} {row["phase"]} / loads {[round(row["group_load_N"][k],4) for k in bench.pair]} N / '
                  f'face {row["face_normal_z"]:+.3f} / loaded shells {list(row["link_load_N"])}',flush=True)
        drop = row['normal_drop_mm'] if args.start_on=='hand-back' else row['drop_mm']
        if drop>45:
            termination = 'drop'
            break
        if bench.dorsal and (row['drift_mm']>120 or row['drop_mm'] < -100):
            termination = 'outside_workspace'
            break
    summary = assess(rows,bench.pair,args.handoff,dorsal=bench.dorsal)
    summary['termination'] = termination
    if args.knuckle_roll:
        summary['knuckle_roll'] = assess_knuckle(rows,bench.pair,bench.palm)
    if bench.vertical_pinch:
        summary['vertical_pinch'] = assess_vertical_pinch(rows,bench.pair)
        summary['vertical_pinch']['initial_fitted_gap_mm'] = float(heights[1]*1000)
        summary['vertical_pinch']['passed'] &= termination=='duration'
    if args.start_on=='hand-back':
        valid = [row for row in rows if row['group_load_N']['thumb']<.004 and row['group_load_N']['base']<.004]
        back_frames = [row for row in valid if row['support_N']['palm']>.008]
        allowed = ('palm',*FINGERS)
        supported = [row for row in valid if max(row['support_N'][digit] for digit in allowed)>.008]
        first_finger = next((row for row in valid if max(row['support_N'][digit] for digit in FINGERS)>.008),None)
        summary.update(back_contact_frames=len(back_frames),
                       max_supported_forward_mm=max((row['forward_mm'] for row in supported),default=0.),
                       max_forward_on_back_mm=max((row['forward_mm'] for row in back_frames),default=0.),
                       back_last_contact_s=back_frames[-1]['t'] if back_frames else None)
        if first_finger is not None:
            digit = max(FINGERS,key=first_finger['support_N'].get)
            summary['first_finger_load'] = dict(finger=digit,t=first_finger['t'],forward_mm=first_finger['forward_mm'])
    payload = dict(summary=summary, frames=rows, settings=vars(args), fps=FPS, solver='VBD',
        gravity_m_s2=GRAVITY, coin_radius_mm=RADIUS*1000, coin_mass_g=MASS*1000,
        coin_bevel_mm=bench.bevel*1000, body_labels=list(bench.model.body_label),
        support_centers=bench.support_centers.tolist())
    OUT.mkdir(parents=True,exist_ok=True)
    output = OUT/f'{args.tag}.json'
    temp = output.with_suffix('.partial.json')
    temp.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n')
    temp.replace(output)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--side',choices=('palm','dorsal'),default='palm')
    p.add_argument('--start-on',choices=('fingers','hand-back','vertical-pinch'),default='fingers')
    p.add_argument('--pair',choices=PAIRS,default='FF-MF')
    p.add_argument('--support-segment',type=int,choices=(1,2,3),default=1,
                   help='1: distal, 2: middle, 3: proximal')
    p.add_argument('--contact-model',choices=('tacta','backed'),default='backed')
    p.add_argument('--coin-contact-ke',type=float,help='Rigid coin-shell contact stiffness')
    p.add_argument('--thickness-mm',type=float,help='Default: 5 mm for palm, 2 mm for dorsal')
    p.add_argument('--preflex-deg',type=float,default=0.,help='Initial proximal flexion of the two dorsal support fingers')
    p.add_argument('--wrist-pitch-deg',type=float,default=0.,help='Ramp the dorsal wrist toward fingers down after 0.65 s')
    p.add_argument('--pinch-inward-deg',type=float,default=8.,help='Initial inward yaw of each pinching finger')
    p.add_argument('--pinch-donor-deg',type=float,default=8.,help='Initial donor proximal flexion')
    p.add_argument('--pinch-receiver-deg',type=float,default=23.,help='Initial receiver proximal flexion')
    p.add_argument('--pinch-forward-mm',type=float,default=8.,help='Coin placement offset toward fingertips')
    p.add_argument('--pinch-seed-offset-mm',type=float,nargs=2,metavar=('FORWARD','UP'),
                   help='Refit near a known coin placement, measured from the two proximal mesh centers')
    p.add_argument('--pinch-reset-from',help='Start from frame zero of a saved vertical-pinch run')
    p.add_argument('--pinch-reset-forward-mm',type=float,default=0.,help='Offset the fitted coin toward the fingertip at reset')
    p.add_argument('--pinch-reset-tilt-deg',type=float,default=0.,help='Tilt the fitted coin about the palm forward axis at reset')
    p.add_argument('--pinch-squeeze-deg',type=float,default=.65,help='Inward yaw added after placement')
    p.add_argument('--pinch-tip-motion',type=float,nargs=4,default=(.20,8.,7.,5.),
                   metavar=('SECONDS','DONOR_YAW_DEG','RECEIVER_YAW_DEG','RECEIVER_FLEX_DEG'),
                   help='Tipping ramp duration and final joint-angle changes')
    p.add_argument('--pinch-average-load',action='store_true',
                   help='Use contact impulses across each control interval for pinch feedback and acceptance')
    p.add_argument('--pinch-tip-load-target-n',type=float,
                   help='Target bilateral clamp load during tipping, in newtons, using donor yaw feedback')
    p.add_argument('--pinch-release-lean-deg',type=float,
                   help='Withdraw the donor once the coin leans toward the receiver and advances laterally')
    p.add_argument('--pinch-landing-deg',type=float,default=4.,help='Receiver proximal flexion target after taking load')
    p.add_argument('--pinch-hold-only',action='store_true',help='Keep holding the vertical coin')
    p.add_argument('--pinch-clear-neighbors',action='store_true',help='Move adjacent fingers below the settled coin')
    p.add_argument('--pinch-clear-neighbors-early',action='store_true',
                   help='Move adjacent fingers out of the coin path at the start of tipping')
    p.add_argument('--resolution',type=int,default=64)
    p.add_argument('--substeps',type=int,default=128)
    p.add_argument('--seconds',type=float,default=2.40)
    p.add_argument('--clearance-mm',type=float,help='Default: 0.03 mm for palm, 0.20 mm for dorsal')
    p.add_argument('--lateral-mm',type=float,default=0.)
    p.add_argument('--kh',type=float,default=2e7)
    p.add_argument('--mu',type=float,default=.7)
    p.add_argument('--handoff',action='store_true')
    p.add_argument('--knuckle-roll',action='store_true',help='Proximal finger-back roll triggered by receiver rim contact')
    p.add_argument('--feed-deg',type=float,default=0.,help='Donor lateral feed before the knuckle roll lifts')
    p.add_argument('--knuckle-lift-time',type=float,default=.23,help='Seconds for the donor proximal lift ramp')
    p.add_argument('--knuckle-forward-mm',type=float,default=0.,help='Initial placement offset toward the interphalangeal joint')
    p.add_argument('--yield-rim',action='store_true',help='Ease the receiver away from the rim during the sender lift')
    p.add_argument('--catch-level-deg',type=float,help='Receiver proximal flexion target once the flipped coin loads it')
    p.add_argument('--slide-deg',type=float,default=0.,help='Lead with a coordinated lateral motion of the two fingers')
    p.add_argument('--release-donor',action='store_true',help='Open the donor after the transfer ramp')
    p.add_argument('--reverse',action='store_true',help='Use the reverse source and destination for the same finger pair')
    p.add_argument('--lift-deg',type=float,default=10.)
    p.add_argument('--receive-deg',type=float,default=4.)
    p.add_argument('--spool-mm',type=float,default=0.,help='Donor flexor winch travel during the handoff')
    p.add_argument('--catch-deg',type=float,default=0.,help='Receiver proximal flexion before the donor opens')
    p.add_argument('--catch-spool-mm',type=float,default=0.,help='Receiver flexor winch travel before donor release')
    p.add_argument('--tag',default='hold')
    p.add_argument('--record-reset-state',action='store_true',help='Record body velocities and actuator targets alongside poses')
    args = p.parse_args()
    dorsal = args.side=='dorsal'
    if args.thickness_mm is None:
        args.thickness_mm = 2. if dorsal else 5.
    if args.clearance_mm is None:
        args.clearance_mm = .20 if dorsal else .03
    if args.coin_contact_ke is None:
        args.coin_contact_ke = 200000 if args.start_on=='vertical-pinch' else 2e6
    if args.knuckle_roll:
        if not dorsal or args.handoff or args.start_on!='fingers' or args.wrist_pitch_deg:
            p.error('Knuckle roll uses dorsal finger placement with a neutral wrist')
        args.support_segment = 3
        if args.knuckle_lift_time<=0:
            p.error('Knuckle lift time must be positive')
        if args.catch_level_deg is not None and not 0<=args.catch_level_deg<=90:
            p.error('Catch leveling target must be between 0 and 90 degrees')
    if args.start_on=='vertical-pinch':
        if not dorsal or args.handoff or args.wrist_pitch_deg:
            p.error('Vertical pinch uses dorsal mode, a neutral wrist and its own release sequence')
        if not np.all(np.isfinite(args.pinch_tip_motion)) or args.pinch_tip_motion[0]<=0:
            p.error('Use a positive tipping ramp duration and finite joint-angle changes')
        if args.pinch_release_lean_deg is not None and not 0<args.pinch_release_lean_deg<90:
            p.error('Use a release lean angle between 0 and 90 degrees')
        if args.pinch_tip_load_target_n is not None:
            if not np.isfinite(args.pinch_tip_load_target_n) or args.pinch_tip_load_target_n<=0:
                p.error('Use a positive finite tipping load target')
            args.pinch_average_load = True
        if args.pinch_clear_neighbors_early:
            args.pinch_clear_neighbors = True
        args.support_segment = 3
    if args.pinch_reset_from and (args.start_on!='vertical-pinch' or args.pinch_reset_tilt_deg
                                  or args.pinch_seed_offset_mm is not None):
        p.error('Use a saved reset for vertical pinch without refitting or tilt')
    if args.start_on!='vertical-pinch' and (args.pinch_average_load or args.pinch_release_lean_deg is not None
                                            or args.pinch_clear_neighbors_early or args.pinch_tip_load_target_n is not None):
        p.error('Use pinch feedback and early neighbor clearance with vertical-pinch placement')
    if dorsal and args.contact_model!='backed':
        p.error('Dorsal trials use the imported dorsal shell colliders')
    if not dorsal and (args.start_on!='fingers' or args.wrist_pitch_deg):
        p.error('Hand-back placement and wrist pitch are available for dorsal trials')
    if args.thickness_mm <= 2*(DORSAL_BEVEL if dorsal else BEVEL)*1000 or args.substeps < GRAPH_STEPS or args.substeps%GRAPH_STEPS:
        p.error('Coin thickness must exceed both bevels; substeps must be a positive multiple of 16')
    if args.seconds<=0 or args.kh<=0 or args.coin_contact_ke<=0 or args.mu<0 or args.resolution<8 or args.resolution%8:
        p.error('Use positive duration and stiffness, nonnegative friction, and a resolution divisible by 8')
    wp.config.kernel_cache_dir = str(ROOT/'.runtime'/'warp_cache')
    wp.config.enable_backward = False
    with wp.ScopedDevice('cuda:0'):
        simulate(args)


if __name__=='__main__':
    main()
