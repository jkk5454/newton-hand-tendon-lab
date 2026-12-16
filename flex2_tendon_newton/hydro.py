"""Newton SDF pressure patches with an explicit force adapter for XPBD/VBD.

These solvers do not consume Contacts.rigid_contact_stiffness in the pinned
Newton revision. Use Newton's own per-contact spring/friction force evaluator,
then integrate those wrenches once (pass contacts=None to the rigid solver).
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



class HydroContact:
    def __init__(self, model, pairs=None, *, rigid_contact_max=16384):
        self.model = model
        # Keep all patch samples to retain distributed friction moments.
        config = HydroelasticSDF.Config(reduce_contacts=False, output_contact_surface=True)
        self.pipeline = newton.CollisionPipeline(model, broad_phase="explicit",
            shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i) if pairs is not None else None,
            reduce_contacts=False, rigid_contact_max=rigid_contact_max, max_triangle_pairs=32768,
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
        return {"contact_count": count, "max_body_force_N": float(np.linalg.norm(f[:, :3], axis=1).max()),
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
