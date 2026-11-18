"""Hydroelastic volumes made from the original USD distal display meshes.

Bake the importer's millimetre-to-metre scale, retain its body-local transform,
and preserve all exterior vertices/faces. Only tiny open triangle/quad holes
may be capped for the signed volume; no hull, smoothing or outward offset.
"""
from pathlib import Path
import numpy as np
import trimesh
import newton

ROOT = Path(__file__).resolve().parent


def distal_surface(builder, body):
    candidates = [i for i, b in enumerate(builder.shape_body)
                  if b == body and builder.shape_type[i] == newton.GeoType.MESH
                  and builder.shape_flags[i] & int(newton.ShapeFlags.VISIBLE)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one distal display mesh, found {len(candidates)} for {body}")
    source_id = candidates[0]
    source = builder.shape_source[source_id]
    vertices = np.asarray(source.vertices, dtype=np.float64) * np.asarray(builder.shape_scale[source_id])
    faces = np.asarray(source.indices, dtype=np.int32).reshape(-1, 3)
    surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    original_faces = len(surface.faces)
    boundary = surface.edges_unique[np.bincount(surface.edges_unique_inverse) == 1]
    # The stock thumb has tiny side-wall holes; reject unexpectedly large
    # missing surfaces instead of silently replacing them with a convex hull.
    if len(boundary):
        points = surface.vertices[np.unique(boundary)]
        if np.linalg.norm(np.ptp(points, axis=0)) > .002:
            raise ValueError("Distal surface has a hole larger than the permitted 2 mm repair region")
        surface.fill_holes()
    if not surface.is_watertight or not surface.is_winding_consistent or surface.volume <= 0:
        raise ValueError("Distal contact mesh must be a closed, consistently oriented positive volume")
    mesh = newton.Mesh(vertices=np.asarray(surface.vertices, dtype=np.float32),
                       indices=np.asarray(surface.faces, dtype=np.int32).ravel())
    info = {"source_shape": builder.shape_label[source_id],
            "source_scale": list(map(float, builder.shape_scale[source_id])),
            "body_local_transform": list(map(float, builder.shape_transform[source_id])),
            "vertices": len(surface.vertices), "source_faces": original_faces,
            "cap_faces_added": len(surface.faces) - original_faces,
            "watertight": True, "surface_offset_m": 0.0,
            "bounds_m": surface.bounds.tolist()}
    return source_id, mesh, info


def add_surface_contacts(builder, bodies, args, material_factory):
    pads, metadata = [], []
    cfg = material_factory(args.hydro_kh, args.contact_mu, args.sdf_resolution)
    # Mesh SDFs are cooked on Mesh, not through primitive ShapeConfig fields.
    cfg.sdf_max_resolution = None
    cfg.sdf_narrow_band_range = (-.1, .1)
    cfg.is_visible = args.show_contact_shapes
    for finger in ("ff", "mf", "rf", "lf", "th"):
        body = bodies[f"rh_{finger}distal"]
        source_id, mesh, info = distal_surface(builder, body)
        mesh.build_sdf(max_resolution=args.sdf_resolution, narrow_band_range=(-.005, .005),
                       margin=.0005, shape_margin=0.0, cache_dir=str(ROOT / ".runtime/sdf_cache"))
        pad = builder.add_shape_mesh(body, mesh=mesh, xform=builder.shape_transform[source_id],
                                    cfg=cfg, color=(.18, .42, .55), label=f"{finger}_hydro_surface")
        if args.show_contact_shapes:
            # Draw one surface, not two coincident surfaces (z-fighting).
            builder.shape_flags[source_id] &= ~int(newton.ShapeFlags.VISIBLE)
        info.update(finger=finger, shape_id=pad, source_shape_id=source_id)
        pads.append(pad); metadata.append(info)
    return pads, metadata
