"""Closed contact skins derived from the release's 312 taxel positions/normals.

Follows the surface triangulation and 1.5 mm extrusion in the Apache-2.0
vendor _create_tacta_gel_mesh. This transfers geometry, not the Tacta sensor SDK.
"""
import numpy as np
import yaml
import trimesh
from scipy.spatial import Delaunay
import newton
from common import ROOT,DEMO_ASSETS
from hydro import material


def skin(points,normals,thickness=.0015):
    normals=normals/np.linalg.norm(normals,axis=1,keepdims=True)
    normal=normals.mean(0);normal/=np.linalg.norm(normal)
    centered=points-points.mean(0)
    projected=centered-(centered@normal)[:,None]*normal
    tangent=np.linalg.svd(projected,full_matrices=False)[2][0]
    bitangent=np.cross(normal,tangent);bitangent/=np.linalg.norm(bitangent)
    uv=np.column_stack([projected@tangent,projected@bitangent])
    _,keep=np.unique(np.round(uv,9),axis=0,return_index=True);keep=np.sort(keep)
    points,normals,uv=points[keep],normals[keep],uv[keep]
    faces=[]
    for face in Delaunay(uv,qhull_options='QJ').simplices:
        a,b,c=map(int,face)
        cross=np.cross(points[b]-points[a],points[c]-points[a])
        if np.linalg.norm(cross)<1e-14:continue
        if np.dot(cross,normals[[a,b,c]].mean(0))<0:b,c=c,b
        faces.append([a,b,c])
    # Extrude the exact top mesh and close its boundary edges.
    edges={}
    for a,b,c in faces:
        for edge in ((a,b),(b,c),(c,a)):
            key=tuple(sorted(edge));edges.setdefault(key,[]).append(edge)
    count=len(points);surface=list(faces)
    faces += [[c+count,b+count,a+count] for a,b,c in surface]
    for values in edges.values():
        if len(values)==1:
            a,b=values[0];faces.extend([[a,a+count,b+count],[a,b+count,b]])
    mesh=trimesh.Trimesh(vertices=np.vstack([points,points-normals*thickness]),faces=faces,process=True)
    mesh.fix_normals()
    if not mesh.is_watertight or mesh.volume<=0:
        raise ValueError('Taxel-derived contact skin must be a closed positive-volume mesh')
    return np.asarray(mesh.vertices,np.float32),np.asarray(mesh.faces,np.int32)


def add_tacta_contacts(builder,bodies,args):
    root=DEMO_ASSETS/'tactile'
    mapping=yaml.safe_load((root/'module_binding_template.yaml').read_text())
    full_hand = getattr(args, 'tactile_1_9', False)
    resolution=getattr(args,'contact_sdf_resolution',None) or (128 if full_hand else 64)
    if full_hand:
        from tactile_skin import load_full_hand_pads
        full_pads = load_full_hand_pads()
    cfg=material(args.kh,args.mu,resolution=resolution)
    cfg.sdf_max_resolution=None
    cfg.sdf_narrow_band_range=(-.1,.1)
    if full_hand:
        cfg.margin = 0.0
    pads=[];body_ids=[];labels=[]
    for name,spec in mapping['right_hand_default_modules'].items():
        if full_hand:
            pad = full_pads[name]
            vertices, faces = pad.vertices, pad.faces
        else:
            points=np.load(root/spec['points_npy']).astype(float)*mapping['point_scale']
            normals=np.load(root/spec['normals_npy']).astype(float)
            vertices,faces=skin(points,normals)
        body=bodies[spec['parent_link']]
        mesh=newton.Mesh(vertices=vertices,indices=faces.flatten())
        mesh.build_sdf(max_resolution=resolution,narrow_band_range=(-.005,.005),margin=.0005,
                       cache_dir=str(ROOT/'.runtime/sdf_cache'))
        pads.append(builder.add_shape_mesh(body,mesh=mesh,
            cfg=cfg,color=(.3,.48,.55),label=f'Tacta_{name}'))
        body_ids.append(body);labels.append(name)
    return pads,body_ids,labels
