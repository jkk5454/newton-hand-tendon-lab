"""Measure FF-to-coin gap closure during the physics ticks that actually load the thumb."""
import warp as wp

from coin_winch_gap_sensor import DorsalGapSensor, phalanx_coin_distance


@wp.kernel
def record_shape_poses(old: wp.array[wp.transform], new: wp.array[wp.transform], pairs: wp.array2d[int],
                       bodies: wp.array[int], local: wp.array[wp.transform], tick: wp.array[int],
                       history: wp.array3d[wp.transform]):
    world, link = wp.tid()
    shape = pairs[world, link]
    body = bodies[shape]
    k = tick[0]
    if k == 0:
        history[0, world, link] = wp.transform_multiply(old[body], local[shape])
    history[k + 1, world, link] = wp.transform_multiply(new[body], local[shape])


@wp.kernel
def trace_distances(history: wp.array3d[wp.transform], pairs: wp.array2d[int], scales: wp.array[wp.vec3],
                    source: wp.array[wp.uint64], distances: wp.array3d[float]):
    k, world, link = wp.tid()
    a, b = pairs[world, link], pairs[world, 3]
    separated, pa, pb, normal, distance = phalanx_coin_distance(
        history[k, world, link], history[k, world, 3], scales[a], scales[b], source[a])
    distances[k, world, link] = 1000.0 * distance if separated else 0.0


class IndexGapTrace:
    def __init__(self, env):
        self.model = env.model
        self.probe = DorsalGapSensor(self.model, env.n, digits=('FF',))
        self.poses = wp.empty((env.substeps+1,env.n,4), dtype=wp.transform, device=self.model.device)
        self.distances = wp.empty((env.substeps+1,env.n,3), dtype=float, device=self.model.device)

    def capture(self, old, new, tick):
        m = self.model
        wp.launch(record_shape_poses, dim=self.probe.pairs.shape, device=m.device,
                  inputs=[old,new,self.probe.pairs,m.shape_body,m.shape_transform,tick,self.poses])

    def gaps_mm(self):
        m = self.model
        wp.launch(trace_distances, dim=self.distances.shape, device=m.device,
                  inputs=[self.poses,self.probe.pairs,m.shape_scale,m.shape_source_ptr,self.distances])
        return self.distances.numpy().min(axis=2).T


def with_index_gap_trace(audit_class):
    def make(env, *options):
        audit = audit_class(env,*options)
        audit.index_gap_trace = IndexGapTrace(env)
        return audit
    return make
