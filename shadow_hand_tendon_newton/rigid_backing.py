"""Implicit rigid support behind hydro tips; full hand/object collision coverage."""
import warp as wp
import newton


def add_backing(builder, original_shapes, target_body, args):
    # Hidden cylinder contact surfaces on the same fixed body. Structural
    # links meet the exterior; distal hydro contacts can compress only the
    # specified skin allowance before reaching the stiff interior support.
    cfg=newton.ModelBuilder.ShapeConfig(density=0,ke=args.backing_ke,kd=1.,mu=args.contact_mu,
        mu_torsional=0.,mu_rolling=0.,gap=.001,is_visible=False)
    axis=wp.transform(wp.vec3(0),wp.quat_from_axis_angle(wp.vec3(1,0,0),wp.pi/2))
    outer=builder.add_shape_cylinder(target_body,radius=.022,half_height=.046,xform=axis,
        cfg=cfg,label='rigid_cylinder_surface')
    cfg.mu = 0.0
    core=builder.add_shape_cylinder(target_body,radius=.022-args.skin_compression,
        half_height=.046-args.skin_compression,xform=axis,cfg=cfg,label='rigid_cylinder_core')
    thumb_mu = args.contact_mu if args.thumb_backing_mu is None else args.thumb_backing_mu
    thumb_core = core
    if thumb_mu > 0.0:
        cfg.mu = thumb_mu
        thumb_core = builder.add_shape_cylinder(
            target_body, radius=.022-args.skin_compression, half_height=.046-args.skin_compression,
            xform=axis, cfg=cfg, label="rigid_thumb_cylinder_core")
    pairs=[];labels=[]
    for shape in original_shapes:
        body=builder.shape_body[shape]
        label=builder.body_label[body].split('/')[-1]
        # The original visible triangle geometry is used for native mesh
        # contacts. It need not be turned into a convex hull or a closed SDF.
        builder.shape_flags[shape] |= int(newton.ShapeFlags.COLLIDE_SHAPES)
        builder.shape_material_ke[shape]=args.backing_ke
        builder.shape_material_kd[shape]=1.
        if label == "rh_thdistal":
            builder.shape_material_mu[shape] = thumb_mu
            target = thumb_core
        elif label.endswith("distal"):
            builder.shape_material_mu[shape] = 0.0
            target = core
        else:
            builder.shape_material_mu[shape] = args.contact_mu
            target = outer
        builder.shape_material_mu_torsional[shape]=0.
        builder.shape_material_mu_rolling[shape]=0.
        builder.shape_gap[shape]=.001
        pairs.append((shape, target))
        labels.append(label)
    args.rigid_contact_pairs=pairs
    args.rigid_contact_labels=labels
