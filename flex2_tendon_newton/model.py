"""Release v1.0.0 geometry/inertia with explicit, documented drive changes."""
import sys

import numpy as np
import warp as wp
import newton
from common import ROOT, PASSIVE, FINGERS

sys.path.append(str(ROOT.parent))
from wrist_tendon_lab.self_collision import imported_colliders


def build(args, *, add_grasp_object=None, replicas=1):
    """Build the hand and an optional object factory returning (body, contact shape)."""
    b = newton.ModelBuilder(gravity=(0,0,args.gravity))
    self_collision = getattr(args, 'self_collision', True)
    b.add_urdf(str(ROOT/'assets/flex2_right_no_mimic.urdf'), xform=getattr(args,'hand_xform',None), floating=False,
               enable_self_collisions=self_collision, collapse_fixed_joints=True)
    args.hand_colliders = imported_colliders(b) if self_collision else ()
    for shape in args.hand_colliders:
        b.shape_gap[shape] = .0005  # 0.5 mm self-contact search distance per collider
    bodies = {label.split('/')[-1]:i for i,label in enumerate(b.body_label)}
    joints = {label.split('/')[-1]:i for i,label in enumerate(b.joint_label)}
    names = list(joints)
    assert len(b.joint_q) == 23 and all(b.joint_q_start[i] == i for i in range(23))
    for name, i in joints.items():
        passive = name in PASSIVE and args.drive != 'direct'
        b.joint_target_ke[i] = 0 if passive else (5.0 if name.startswith('WR') else .15)
        b.joint_target_kd[i] = .0005 if passive else (.05 if name.startswith('WR') else .003)
        b.joint_target_mode[i] = int(newton.JointTargetMode.POSITION)
    if args.drive == 'winch':
        # All active generalized forces come from the cable law.
        for i in joints.values():
            b.joint_target_ke[i] = b.joint_target_kd[i] = 0.
    if args.drive == 'native':
        args.wrist_winches = add_native_wrist_drive(b, bodies, joints, args)
    pairs, pad_bodies, object_id, pad_labels = [], [], None, []
    if args.scene == 'grasp':
        from hydro import material
        if not self_collision:
            for i in range(len(b.shape_flags)):
                b.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        cfg = material(kh=args.kh, mu=args.mu, resolution=getattr(args, 'contact_sdf_resolution', None) or 32)
        pads = []
        if args.contact_geometry=='tacta':
            from tacta_geometry import add_tacta_contacts
            pads,pad_bodies,pad_labels=add_tacta_contacts(b,bodies,args)
        elif args.contact_geometry!='shell':
            for finger in ('TH', *FINGERS):
                body = bodies[f'{finger}1_Link']; pad_bodies.append(body);pad_labels.append(finger)
                center = (.017,-.010,0) if finger == 'TH' else (.015,-.003,0)
                if finger == 'LF':center=(.020,-.003,0)
                pads.append(b.add_shape_capsule(body, radius=.006, half_height=.004,
                    xform=wp.transform(wp.vec3(*center),wp.quat_from_axis_angle(wp.vec3(0,1,0),wp.pi/2)),
                    cfg=cfg, color=(.18,.45,.55), label=f'{finger}_contact_pad'))
        if add_grasp_object is not None:
            object_id, shape = add_grasp_object(b, cfg)
        else:
            center=getattr(args,'object_center_m',(.045,.025,.315))
            pose=wp.transform(wp.vec3(*center),wp.quat_identity())
            if args.object == 'free':
                object_id=b.add_body(xform=pose,mass=.03,inertia=wp.mat33(np.eye(3)*(.4*.03*.04**2)),lock_inertia=True,label='sphere')
            else:
                object_id=b.add_link(xform=pose,is_kinematic=True,mass=0,label='sphere')
            shape=b.add_shape_sphere(object_id,radius=.04,cfg=cfg,color=(.85,.12,.08),label='sphere_contact')
        pairs=[(pad,shape) for pad in pads]
    b.color()
    assert all(j < 0 for j in b.joint_mimic_joint)
    if replicas == 1:
        model=b.finalize()
    else:
        batch = newton.ModelBuilder(gravity=(0,0,args.gravity))
        batch.replicate(b,copy_count=replicas,separate_worlds=True)
        batch.color()
        model=batch.finalize()
    # URDF import leaves model.body_q at placeholder poses in this revision.
    # VBD builds rest frames from model.body_q, so seed those from the actual
    # zero-angle FK before constructing a solver. Initial state FK alone is
    # insufficient: it leaves VBD's rest angles inconsistent with the URDF.
    rest=model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,rest)
    wp.copy(model.body_q,rest.body_q)
    passive=np.array([joints[n] for n in PASSIVE],dtype=np.int32)
    # Virtual guide spans derived from URDF link lengths and release tip sites.
    geometry=[]
    for finger in FINGERS:
        middle=joints[finger+'2'];distal=joints[finger+'1']
        a=np.linalg.norm(np.asarray(wp.transform_get_translation(b.joint_X_p[middle])))*.5
        bb=np.linalg.norm(np.asarray(wp.transform_get_translation(b.joint_X_p[distal])))*.5
        geometry.append([a,bb,.020 if finger=='LF' else .015])
    return model,names,joints,bodies,passive,geometry,pairs,pad_bodies,object_id,pad_labels


def add_native_wrist_drive(builder, bodies, joints, args):
    from wrist_tendon_lab.routing import (
        add_wrist_cable, direction, finger_guides, finger_root_guide, zero_hinge_poses,
    )

    poses = zero_hinge_poses(builder)
    wrist, palm = bodies['WR1_Link'], bodies['WR2_Link']
    forward = direction(poses[palm], (1, 0, 0))
    winches = []
    for finger in FINGERS:
        prox, middle, distal = (bodies[f'{finger}{i}_Link'] for i in (3, 2, 1))
        passive = tuple(joints[f'{finger}{i}'] for i in (2, 1))
        joint_frames = [builder.joint_X_p[i] for i in passive]
        centers = [tuple(wp.transform_get_translation(frame)) for frame in joint_frames]
        axes = [tuple(direction(frame, builder.joint_axis[i])) for i, frame in zip(passive, joint_frames, strict=True)]
        spans = (centers[0][0] * .65, centers[1][0] * .5, .020 if finger == 'LF' else .015)
        for flexor in (True, False):
            rollers = () if flexor else tuple(
                (center, axis, args.radius) for center, axis in zip(centers, axes, strict=True))
            tail = finger_guides(prox, middle, distal, forward=(1, 0, 0),
                                 side=(0, args.radius if flexor else -args.radius, 0),
                                 spans=spans, rollers=rollers)
            tail.insert(0, finger_root_guide(builder, joints[f'{finger}3'], flexor))
            winches.append(add_wrist_cable(
                builder, poses, name=f"{finger}_{'flexor' if flexor else 'extensor'}",
                wrist=wrist, palm=palm, proximal=prox, forward=forward, flexion_side=(0, 1, 0),
                flexor=flexor, finger_guides=tail, passive_dofs=passive, friction=args.wrist_friction,
                compliance=args.wrist_tendon_compliance, preload=args.wrist_preload,
            ))
    return winches
