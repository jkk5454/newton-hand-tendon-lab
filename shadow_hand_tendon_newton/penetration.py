"""Independent visual-surface penetration audit against the analytic cylinder.

Uses actual simulated body poses and samples the original display triangles
with <=2 mm edges, independently of the active collision proxies/contact rows.
"""
import numpy as np
import trimesh
import warp as wp
import newton


def surface_samples(builder):
    points, owners, labels = [], [], list(builder.body_label)
    for i, source in enumerate(builder.shape_source):
        if source is None or builder.shape_type[i] != newton.GeoType.MESH:
            continue
        if not builder.shape_flags[i] & int(newton.ShapeFlags.VISIBLE):
            continue
        vertices = np.asarray(source.vertices, dtype=float)*np.asarray(builder.shape_scale[i])
        vertices, faces = trimesh.remesh.subdivide_to_size(vertices,
            np.asarray(source.indices).reshape(-1,3),max_edge=.002,max_iter=10)
        vertices = np.unique(vertices,axis=0)
        transform = builder.shape_transform[i]
        rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(transform))).reshape(3,3)
        local = vertices@rotation.T + np.asarray(wp.transform_get_translation(transform))
        points.append(local);owners.append(np.full(len(local),builder.shape_body[i],np.int32))
    return np.concatenate(points).astype(np.float32),np.concatenate(owners),labels


@wp.kernel
def scan_cylinder(points:wp.array[wp.vec3],owners:wp.array[int],poses:wp.array[wp.transform],
                  object_body:int,radius:float,half_length:float,gap:wp.array[float]):
    i=wp.tid();body=owners[i]
    p=wp.transform_point(wp.transform_inverse(poses[object_body]),wp.transform_point(poses[body],points[i]))
    radial=wp.length(wp.vec2(p[0],p[2]))-radius
    axial=wp.abs(p[1])-half_length
    distance=wp.length(wp.vec2(wp.max(radial,0.0),wp.max(axial,0.0)))+wp.min(wp.max(radial,axial),0.0)
    wp.atomic_min(gap,body,distance)


class PenetrationMonitor:
    def __init__(self,model,samples,object_body):
        points,owners,self.labels=samples
        self.points=wp.array(points,dtype=wp.vec3);self.owners=wp.array(owners,dtype=int)
        self.gap=wp.empty(model.body_count);self.object_body=object_body

    def sample(self,state):
        self.gap.fill_(float("inf"))
        wp.launch(scan_cylinder,dim=len(self.points),inputs=[self.points,self.owners,state.body_q,
                  self.object_body,.022,.046,self.gap])
        self.gap_mm = self.gap.numpy()[:len(self.labels)] * 1000
        depth=np.maximum(-self.gap_mm,0)
        return {'max_mm':float(depth.max()),'by_body_mm':{
            label.split('/')[-1]:float(value) for label,value in zip(self.labels,depth)},
            'sample_count':len(self.points),'max_surface_sample_edge_mm':2.0}

    def place_open_hand(self, model, state, wrist_coord, wrist_dof):
        """Find a clear starting pose without advancing time or moving the fixture."""
        self.sample(state)
        body = int(np.argmin(self.gap_mm))
        neutral_gap = float(self.gap_mm[body])
        original_q = model.joint_q.numpy()
        wrist_angle = float(original_q[wrist_coord])
        if neutral_gap >= 0.0:
            return wrist_angle, neutral_gap, neutral_gap

        q = wp.clone(model.joint_q)
        candidate = original_q.copy()

        def gap_at(angle):
            candidate[wrist_coord] = angle
            q.assign(candidate)
            newton.eval_fk(model, q, model.joint_qd, state)
            self.sample(state)
            return float(self.gap_mm.min())

        # WRJ1 pitches the palm away from the fixture. Find the nearest
        # clear interval along that motion, staying inside the joint limit.
        clearance_mm = 4.0
        lower = float(model.joint_limit_lower.numpy()[wrist_dof])
        blocked = wrist_angle
        steps = max(1, int(np.ceil((wrist_angle - lower) / .025)))
        for angle in np.linspace(wrist_angle, lower, steps + 1)[1:]:
            if gap_at(angle) >= clearance_mm:
                clear = angle
                for _ in range(8):
                    middle = (clear + blocked) / 2.0
                    if gap_at(middle) >= clearance_mm:
                        clear = middle
                    else:
                        blocked = middle
                return float(clear), neutral_gap, gap_at(clear)
            blocked = angle

        link = self.labels[body].split("/")[-1]
        raise SystemExit(
            f"Cylinder overlaps {link} by {-neutral_gap:.2f} mm at startup, "
            "and wrist pitch cannot clear it within the joint limit. "
            "Reduce --cylinder-palm-offset-mm (for example, 5)."
        )
