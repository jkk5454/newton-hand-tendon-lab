"""Matched-pose SDF contact patch measurements on the two original index pads."""

import newton
import numpy as np
import warp as wp
from newton.geometry import HydroelasticSDF
from newton._src.solvers.semi_implicit.kernels_contact import eval_body_contact_forces

from wrist_tendon_lab.tendon_experiments import build, states


class ContactBench:
    def __init__(self, hand, resolution):
        self.model, bodies, _, _, pairs, self.object = build(hand, native=False, contact_resolution=resolution)
        self.state, _ = states(self.model)
        self.poses = self.state.body_q.numpy()
        self.radius = .022 if hand == 'shadow' else .04
        self.finger = bodies['rh_ffdistal' if hand == 'shadow' else 'FF1_Link']
        shape_body = self.model.shape_body.numpy()
        selected = [(a, b) for a, b in pairs if shape_body[a] == self.finger]
        if len(selected) != 1:
            raise ValueError(f'Expected one distal index pad, got {selected}')
        self.pair = wp.array(selected, dtype=wp.vec2i)
        assert all(shape_body[b] == self.object for _, b in selected)
        pad = selected[0][0]
        pose = wp.transform(*self.poses[self.finger]) * wp.transform(*self.model.shape_transform.numpy()[pad])
        mesh = self.model.shape_source[pad]
        vertices = np.asarray(mesh.vertices) * self.model.shape_scale.numpy()[pad]
        self.vertices = np.array([wp.transform_point(pose, wp.vec3(*p)) for p in vertices])
        self.pipelines = {}
        self.force = wp.zeros(self.model.body_count, dtype=wp.spatial_vector)

    def pipeline(self, reduce):
        if reduce not in self.pipelines:
            config = HydroelasticSDF.Config(reduce_contacts=reduce, output_contact_surface=True)
            p = newton.CollisionPipeline(self.model, broad_phase='explicit', shape_pairs_filtered=self.pair,
                reduce_contacts=reduce, rigid_contact_max=65536, max_triangle_pairs=65536,
                sdf_hydroelastic_config=config)
            self.pipelines[reduce] = p, p.contacts()
        return self.pipelines[reduce]

    def evaluate(self, origin, normal, depth_mm, reduce=False, keep=False):
        poses = self.poses.copy()
        poses[self.object, :3] = origin + normal * (self.radius-depth_mm/1000)
        self.state.body_q.assign(poses)
        pipeline, contacts = self.pipeline(reduce)
        pipeline.collide(self.state, contacts, dt=.001)
        surface = pipeline.hydroelastic_sdf.get_contact_surface()
        n = int(surface.face_contact_count.numpy()[0])
        count = int(contacts.rigid_contact_count.numpy()[0])
        if n >= surface.max_num_face_contacts or count >= contacts.rigid_contact_max:
            raise RuntimeError(f'Contact output reached buffer limit: {n} faces, {count} rows')
        vertices = surface.contact_surface_point.numpy()[:3*n].reshape(n,3,3)
        depth = surface.contact_surface_depth.numpy()[:n]
        mask = depth < 0
        patch = vertices[mask]
        area = np.linalg.norm(np.cross(patch[:,1]-patch[:,0], patch[:,2]-patch[:,0]),axis=1).sum()/2
        self.force.zero_()
        eval_body_contact_forces(self.model, self.state, contacts, body_f_out=self.force)
        wrench = self.force.numpy()[self.finger]
        result = dict(depth_mm=depth_mm, reduced=reduce, patch_faces=int(mask.sum()),
                      generated_faces=n, solver_rows=count, area_mm2=float(area*1e6),
                      force_N=float(np.linalg.norm(wrench[:3])), moment_mNm=float(np.linalg.norm(wrench[3:])*1000),
                      object_center_m=poses[self.object,:3].tolist())
        if keep:
            result.update(triangles=patch.tolist(), separation_mm=(depth[mask]*1000).tolist(), body_q=poses.tolist())
        return result


def select_normal(bench, hand):
    # The Shadow cylinder keeps its Y axis. Only radial approach directions are tried.
    if hand == 'shadow':
        directions = [[np.cos(a),0,np.sin(a)] for a in np.arange(24)*np.pi/12]
    else:
        centered = bench.vertices - bench.vertices.mean(axis=0)
        plane_normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
        z = (np.arange(24)+.5)/12-1
        a = np.arange(24)*np.pi*(3-np.sqrt(5))
        radial = np.sqrt(1-z*z)
        directions = np.r_[np.eye(3), -np.eye(3), [plane_normal, -plane_normal],
                           np.c_[radial*np.cos(a),radial*np.sin(a),z]]
    best, position, normal = -1., None, None
    for vector in directions:
        v = np.asarray(vector)
        dp = bench.vertices @ v
        surface = bench.vertices[dp > dp.max()-.00055].mean(axis=0)
        r = bench.evaluate(surface, v, 1.35)
        if r['area_mm2'] > best:
            best, position, normal = r['area_mm2'], surface, v
    if best < .05:
        raise RuntimeError(f'No bearing patch on {hand}: {best:.3g} mm²')
    return position, normal


def probe(hand):
    fine = 64 if hand == 'shadow' else 96
    benches = {res: ContactBench(hand, res) for res in (24,fine)}
    position, normal = select_normal(benches[fine], hand)
    result = {'normal':normal.tolist(), 'surface_point_m':position.tolist(), 'resolutions':{}}
    for res, bench in benches.items():
        rows = [bench.evaluate(position, normal, d, keep=True) for d in (.22, .78, 1.35)]
        rows.append(bench.evaluate(position, normal, 1.35, reduce=True))
        result['resolutions'][str(res)] = rows
        print(f'{hand} SDF {res} · area {rows[2]["area_mm2"]:.2f} mm² · rows {rows[2]["solver_rows"]}', flush=True)
    return result
