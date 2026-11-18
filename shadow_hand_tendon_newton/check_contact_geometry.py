"""Verify mesh alignment, SDF zero surface, and separated/penetrating probes."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
from pxr import Usd
import trimesh
import warp as wp
import newton
from newton._src.geometry.sdf_texture import TextureSDFData, texture_sample_sdf
from contact_geometry import ROOT
from hydro import HydroContact, add_hand_contacts, material

wp.config.kernel_cache_dir = str(ROOT / '.runtime/warp_cache')


@wp.kernel
def sample_surface(data: wp.array[TextureSDFData], index: int,
                   points: wp.array[wp.vec3], distances: wp.array[float]):
    i = wp.tid()
    distances[i] = texture_sample_sdf(data[index], points[i])


def main():
    out = ROOT / 'outputs/surface_alignment';out.mkdir(exist_ok=True)
    stage = Usd.Stage.Open(str(ROOT / 'assets/right_hand.usda'))
    root = stage.GetDefaultPrim()
    root.GetVariantSet('Physics').SetVariantSelection('physics')
    root.GetVariantSet('Colliders').SetVariantSelection('simplified')
    with wp.ScopedDevice('cuda:0'):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        builder.add_usd(stage, floating=False, load_visual_shapes=True,
                        enable_self_collisions=False, parse_mujoco_options=False)
        bodies = {n.split('/')[-1]:i for i,n in enumerate(builder.body_label)}
        args = SimpleNamespace(hydro_kh=2e7, contact_mu=.7, sdf_resolution=64,
                               contact_geometry='surface', show_contact_shapes=False)
        pairs = add_hand_contacts(builder, bodies, args)
        model = builder.finalize()
        report = {'geometry': 'original_distal_mesh', 'fingers': {}}
        for finger, info in zip(('ff','mf','rf','lf','th'), args.contact_geometry_metadata):
            source, pad = info['source_shape_id'], info['shape_id']
            source_mesh = builder.shape_source[source]
            expected = np.asarray(source_mesh.vertices)*np.asarray(builder.shape_scale[source])
            actual = builder.shape_source[pad]
            from scipy.spatial import cKDTree
            distance = cKDTree(actual.vertices).query(expected)[0]
            assert distance.max() < 1e-8
            np.testing.assert_array_equal(builder.shape_transform[source], builder.shape_transform[pad])
            assert builder.shape_body[source] == builder.shape_body[pad]
            assert not builder.shape_flags[pad] & int(newton.ShapeFlags.VISIBLE)
            assert builder.shape_flags[source] & int(newton.ShapeFlags.VISIBLE)
            surface = trimesh.Trimesh(vertices=actual.vertices, faces=actual.indices.reshape(-1,3), process=False)
            assert surface.is_watertight and surface.is_winding_consistent and surface.volume > 0
            original = trimesh.Trimesh(vertices=expected, faces=source_mesh.indices.reshape(-1,3), process=False)
            # Exclude the rear internal cavity: its reversed shell also has
            # -Y normals but is not the exterior palmar contact surface.
            palm = ((original.face_normals[:,1] < -.7) & (original.triangles_center[:,2] > .012)
                    & (original.triangles_center[:,1] < -.002))
            points = original.triangles_center[palm]
            normals = original.face_normals[palm]
            assert len(points) > 10
            samples = np.vstack([points, points+normals*.0015, points-normals*.0015]).astype(np.float32)
            sdf_id = int(model._shape_sdf_index.numpy()[pad])
            values = wp.empty(len(samples), dtype=float)
            wp.launch(sample_surface, dim=len(samples), inputs=[model._texture_sdf_data, sdf_id,
                      wp.array(samples,dtype=wp.vec3), values])
            zero, outside, inside = np.split(values.numpy(),3)
            voxel = float(np.max(model._texture_sdf_data.numpy()['voxel_size'][sdf_id]))
            assert np.max(np.abs(zero)) < voxel, (finger, zero.min(), zero.max(), voxel)
            assert outside.min() > 0 and inside.max() < 0, (finger, outside.min(), inside.max())
            report['fingers'][finger] = {**info, 'source_vertex_max_error_mm':float(distance.max()*1000),
                'palm_sdf_max_abs_error_mm':float(np.abs(zero).max()*1000),
                'palm_sdf_p99_abs_error_mm':float(np.quantile(np.abs(zero),.99)*1000),
                'voxel_size_mm':voxel*1000, 'palm_samples':len(points),
                'old_capsule_palmar_extent_error_mm':float(13+expected[:,1].min()*1000)}

        # Independent spherical probes must respond to the real mesh surface,
        # not to the old capsule hidden by renderer settings.
        probe_builder = newton.ModelBuilder(gravity=(0,0,0))
        centers, directions, probe_bodies, probe_pairs = [], [], [], []
        cfg = material(resolution=32)
        for i, info in enumerate(args.contact_geometry_metadata):
            mesh = builder.shape_source[info['shape_id']]
            surface = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.indices.reshape(-1,3),process=False)
            candidates = np.flatnonzero((surface.face_normals[:,1]<-.9) & (surface.triangles_center[:,1]<-.002) &
                (abs(surface.triangles_center[:,0])<.003) &
                (abs(surface.triangles_center[:,2]-.021)<.004))
            assert len(candidates)
            face = candidates[np.argmax(surface.area_faces[candidates])]
            shift = np.array([i*.06,0,0]);point = surface.triangles_center[face]+shift
            normal = surface.face_normals[face]
            body = probe_builder.add_link(is_kinematic=True, xform=wp.transform(wp.vec3(*shift),wp.quat_identity()))
            mesh_cfg=material(resolution=64);mesh_cfg.sdf_max_resolution=None;mesh_cfg.sdf_narrow_band_range=(-.1,.1)
            a=probe_builder.add_shape_mesh(body,mesh=mesh,cfg=mesh_cfg)
            probe=probe_builder.add_body(mass=.01,inertia=wp.mat33(np.eye(3)*3.6e-8),lock_inertia=True,
                xform=wp.transform(wp.vec3(*(point+normal*.0045)),wp.quat_identity()))
            b=probe_builder.add_shape_sphere(probe,radius=.003,cfg=cfg)
            probe_bodies.append(probe);probe_pairs.append((a,b));centers.append(point);directions.append(normal)
        probe_model=probe_builder.finalize();state=probe_model.state();hydro=HydroContact(probe_model,probe_pairs)
        hydro.apply(state,1/3840)
        separated=hydro.wrenches.numpy()[probe_bodies,:3]
        assert np.max(np.abs(separated))<1e-8
        poses=state.body_q.numpy()
        for body,point,normal in zip(probe_bodies,centers,directions):poses[body,:3]=point+normal*.002
        state.body_q.assign(poses);hydro.apply(state,1/3840)
        response=hydro.wrenches.numpy()[probe_bodies,:3]
        normal_force=np.sum(response*np.asarray(directions),axis=1)
        assert np.all(normal_force>.001),normal_force
        report['sphere_probes']={'separation_mm':1.5,'penetration_mm':1.,
            'separated_max_force_N':float(np.abs(separated).max()),
            'penetrating_normal_force_N':normal_force.tolist(), 'contacts':hydro.sample()['contact_count']}
    provenance=json.loads((ROOT/'provenance.json').read_text())
    for name,digest in provenance['asset_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    report['original_assets_unchanged']=True;report['pass']=True
    (out/'geometry_check.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
