"""Newton rigid contacts for the imported hand colliders and optional backing."""

import newton
import numpy as np
import warp as wp


def imported_colliders(builder):
    return tuple(i for i, flags in enumerate(builder.shape_flags) if flags & newton.ShapeFlags.COLLIDE_SHAPES)


class HandRigidContacts:
    def __init__(self, model, hand_colliders, backing_pairs=(), *,
                 rigid_contact_max=2048, max_triangle_pairs=131072, deterministic=False):
        self.shape_bodies = model.shape_body.numpy()
        self.body_labels = [name.rsplit('/', 1)[-1] for name in model.body_label]
        self.hand_shapes = np.zeros(model.shape_count, dtype=bool)
        self.hand_shapes[list(hand_colliders)] = True
        pairs = []
        if hand_colliders:
            adjacent = set(zip(model.joint_parent.numpy(), model.joint_child.numpy(), strict=True))
            # Preserve importer filters and exclude directly jointed bodies even
            # where an imported joint did not contribute a shape filter.
            for a, b in model.shape_contact_pairs.numpy():
                if self.hand_shapes[a] and self.hand_shapes[b]:
                    p, q = self.shape_bodies[a], self.shape_bodies[b]
                    if p != q and (p, q) not in adjacent and (q, p) not in adjacent:
                        pairs.append((a, b))
            if not pairs:
                raise ValueError('Self-collision is enabled but the hand has no eligible shape pairs')
        self.self_pair_count = len(pairs)
        pairs.extend(backing_pairs)
        settings = {'deterministic': True} if deterministic else {}
        self.pipeline = newton.CollisionPipeline(
            model, broad_phase='explicit', shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i, device=model.device),
            reduce_contacts=True, rigid_contact_max=rigid_contact_max, max_triangle_pairs=max_triangle_pairs,
            **settings,
        )
        self.contacts = self.pipeline.contacts()

    def collide(self, state, dt):
        self.pipeline.collide(state, self.contacts, dt=dt)

    def sample(self):
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if count > self.contacts.rigid_contact_max:
            raise RuntimeError('Hand rigid contact buffer overflow')
        a = self.contacts.rigid_contact_shape0.numpy()[:count]
        b = self.contacts.rigid_contact_shape1.numpy()[:count]
        hand = self.hand_shapes[a] & self.hand_shapes[b]
        bodies = np.column_stack((self.shape_bodies[a], self.shape_bodies[b]))
        active_pairs = {
            tuple(sorted(self.body_labels[i] if i >= 0 else 'fixed_base' for i in pair))
            for pair in bodies[hand]
        }
        return {'contact_count': int(hand.sum()), 'body_pairs': sorted(active_pairs)}, np.flatnonzero(~hand), bodies
