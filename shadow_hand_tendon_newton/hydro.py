"""Newton SDF pressure patches with an explicit force adapter for XPBD/VBD.

These solvers do not consume Contacts.rigid_contact_stiffness in the pinned
Newton revision. Use Newton's own per-contact spring/friction force evaluator,
then integrate those wrenches once. Do not pass the hydro contact rows into
the rigid solver again; separate rigid backing rows may be passed instead.
"""
import numpy as np
import warp as wp
import newton
from newton.geometry import HydroelasticSDF
from newton._src.solvers.semi_implicit.kernels_contact import eval_body_contact_forces


def material(kh=2e7, mu=0.7, resolution=32):
    return newton.ModelBuilder.ShapeConfig(
        density=0, kh=kh, mu=mu, ke=1000, kd=0.002, kf=10,
        mu_torsional=0, mu_rolling=0, gap=0.0005,
        is_hydroelastic=True, sdf_max_resolution=resolution,
        sdf_narrow_band_range=(-0.005, 0.005),
    )


def add_hand_contacts(builder, bodies, args):
    # Stock colliders can serve hand-internal pairs. The object pairs below
    # use separate distal contact volumes and optional rigid backing.
    original_shapes=[i for i,flags in enumerate(builder.shape_flags) if flags & int(newton.ShapeFlags.VISIBLE)]
    hand_colliders = set(getattr(args, 'hand_colliders', ()))
    for i in range(len(builder.shape_flags)):
        if i not in hand_colliders:
            builder.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    cfg = material(args.hydro_kh, args.contact_mu, args.sdf_resolution)
    if args.contact_geometry == "surface":
        from contact_geometry import add_surface_contacts
        pads, metadata = add_surface_contacts(builder, bodies, args, material)
    else:
        # Retain the old protruding capsules only as an explicit A/B baseline.
        pads, metadata = [], []
        for finger in ("ff", "mf", "rf", "lf", "th"):
            pads.append(builder.add_shape_capsule(
                bodies[f"rh_{finger}distal"], radius=0.007, half_height=0.007,
                xform=wp.transform(wp.vec3(0, -0.006, 0.013), wp.quat_identity()),
                cfg=cfg, color=(0.18, 0.42, 0.55), label=f"{finger}_hydro_pad"))
    args.contact_geometry_metadata = metadata
    palm_offset_m = getattr(args, "cylinder_palm_offset_mm", 5.0) * 0.001
    args.contact_object_center = (0.365 - palm_offset_m, 0.0, 0.052)
    target = builder.add_link(xform=wp.transform(wp.vec3(*args.contact_object_center), wp.quat_identity()),
                              is_kinematic=True, mass=0, label="hydro_test_object")
    shape = builder.add_shape_cylinder(target, radius=0.022, half_height=0.046,
        xform=wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), wp.pi/2)),
        cfg=cfg, color=(0.12, 0.4, 0.8), label="hydro_test_cylinder")
    args.contact_object_body=target
    if getattr(args,'contact_response','hydro-only')=='backed':
        from rigid_backing import add_backing
        add_backing(builder,original_shapes,target,args)
    # Only these pairs enter the distributed hydro force adapter. Other
    # hand/object contact and interior support go to the rigid solver.
    return [(pad, shape) for pad in pads]


class HydroContact:
    def __init__(self, model, pairs=None):
        self.model = model
        # Keep all patch samples to retain distributed friction moments.
        config = HydroelasticSDF.Config(reduce_contacts=False, output_contact_surface=True)
        self.pipeline = newton.CollisionPipeline(model, broad_phase="explicit",
            shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i) if pairs is not None else None,
            # Detailed distal surfaces at resolution 64 can generate >18k
            # simultaneous faces with native tendon drives. Keep all samples.
            reduce_contacts=False, rigid_contact_max=65536, max_triangle_pairs=32768,
            sdf_hydroelastic_config=config)
        if self.pipeline.hydroelastic_sdf is None:
            raise RuntimeError("HydroelasticSDF has no active shape pairs")
        self.contacts = self.pipeline.contacts()
        assert self.contacts.rigid_contact_stiffness is not None
        self.wrenches = wp.zeros(model.body_count, dtype=wp.spatial_vector)

    def apply(self, state, dt):
        self.pipeline.collide(state, self.contacts, dt=dt)
        self.wrenches.zero_()
        eval_body_contact_forces(self.model, state, self.contacts, body_f_out=self.wrenches)
        wp.launch(add_wrenches, dim=self.model.body_count, inputs=[self.wrenches, state.body_f])

    def sample(self):
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if count > self.contacts.rigid_contact_max:
            raise RuntimeError("Hydroelastic contact buffer overflow")
        f = self.wrenches.numpy()
        if not np.isfinite(f).all():
            raise RuntimeError("Non-finite hydroelastic wrench")
        return {"contact_count": count, "contact_capacity": self.contacts.rigid_contact_max,
                "max_body_force_N": float(np.linalg.norm(f[:, :3], axis=1).max()),
                "max_body_torque_Nm": float(np.linalg.norm(f[:, 3:], axis=1).max())}

    def draw(self, viewer):
        surface = self.pipeline.hydroelastic_sdf.get_contact_surface()
        n = int(surface.face_contact_count.numpy()[0])
        triangles = surface.contact_surface_point.numpy()[:3*n].reshape(n,3,3)
        triangles = triangles[surface.contact_surface_depth.numpy()[:n] < 0]
        # A single dynamic mesh avoids thousands of RTX debug-cylinder prims.
        points = triangles.reshape(-1,3)
        if len(points) == 0:
            points = np.zeros((3,3), dtype=np.float32)
        viewer.log_mesh("hydro_surface", wp.array(points, dtype=wp.vec3),
            wp.array(np.arange(len(points), dtype=np.int32), dtype=int),
            color=(0.1,0.9,0.85), dynamic=True, backface_culling=False)


@wp.kernel
def add_wrenches(source: wp.array[wp.spatial_vector], target: wp.array[wp.spatial_vector]):
    i = wp.tid()
    target[i] = target[i] + source[i]
