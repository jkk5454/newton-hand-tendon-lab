"""Select the compiled MuJoCo Warp support vertices from the original Flex2 collision meshes."""
import hashlib

import numpy as np
from newton._src.geometry.utils import remesh_convex_hull


def matched_contact_meshes(builder, archive):
    replacements = {}
    with np.load(archive, allow_pickle=False) as data:
        for index, label, expected in zip(data['shape_ids'], data['shape_names'], data['source_hashes'], strict=True):
            index = int(index)
            if not 0 <= index < len(builder.shape_source) or builder.shape_label[index] != label:
                raise ValueError(f'Convex hull shape does not match the current hand: {label}')
            mesh = builder.shape_source[index]
            vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
            if hashlib.sha256(vertices.tobytes()).hexdigest() != expected:
                raise ValueError(f'Convex hull indices belong to a different mesh: {label}')
            selected = data[f'shape_{index}']
            if (selected.ndim != 1 or not np.issubdtype(selected.dtype, np.integer)
                    or len(selected) < 4 or len(np.unique(selected)) != len(selected)
                    or selected.min() < 0 or selected.max() >= len(vertices) or index in replacements):
                raise ValueError(f'Invalid support vertices for {label}')
            points, faces = remesh_convex_hull(vertices[selected], maxhullvert=0)
            replacements[index] = mesh.copy(vertices=points, indices=np.asarray(faces).reshape(-1))
    if not replacements:
        raise ValueError('The contact hull archive contains no mesh indices')
    return replacements
