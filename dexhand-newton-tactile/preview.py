"""Render a script-free contact animation directly from the exported Flex2 recording."""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh


def floats(encoded):
    return np.frombuffer(base64.b64decode(encoded), dtype="<f4")


def preview_geometry(meshes):
    vertices, faces, bodies = [], [], []
    offset = 0
    for index, mesh in enumerate(meshes):
        points = floats(mesh["vertices"]).reshape(-1, 3)
        triangles = np.frombuffer(base64.b64decode(mesh["faces"]), dtype="<u2").reshape(-1, 3)
        surface = trimesh.Trimesh(points, triangles, process=False)
        budget = 2000 if mesh["link"] in ("base_link", "WR2_Link") else 950
        if len(triangles) > budget:
            surface = surface.simplify_quadric_decimation(face_count=budget)
        vertices.append(surface.vertices)
        faces.append(surface.faces + offset)
        bodies.extend([index] * len(surface.vertices))
        offset += len(surface.vertices)
    return np.vstack(vertices), np.vstack(faces), np.asarray(bodies)


def render_preview(run, geometry):
    width, height, divider = 780, 400, 445
    camera = np.array([.9, -.38, .22])
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 0, 1], camera)
    right /= np.linalg.norm(right)
    view = np.stack((right, -np.cross(camera, right), camera), axis=1)
    center = np.array([.015, .018, .265])
    scale = 1480

    def project(points):
        result = (points - center) @ view
        result[..., :2] *= scale
        result[..., :2] += [divider * .5, height * .5]
        return result

    vertices, faces, bodies = geometry
    times = np.asarray(run["time"])
    n = len(run["moduleId"])
    pose = floats(run["pose"]).reshape(len(times), -1, 4, 4).swapaxes(-1, -2)
    taxels = floats(run["world"]).reshape(-1, n, 3)
    depth = floats(run["depth"]).reshape(-1, n)
    active = np.frombuffer(base64.b64decode(run["contact"]), dtype="u1").reshape(-1, n)
    sphere = project(floats(run["center"]).reshape(-1, 3))
    radius = scale * run["radius"]

    atlas = np.array(run["atlas"], dtype=float) * [1, -1]
    atlas -= (atlas.max(0) + atlas.min(0)) * .5
    atlas *= min((width-divider-36)/np.ptp(atlas[:, 0]), (height-65)/np.ptp(atlas[:, 1]))
    atlas += [(width+divider)*.5, (height-25)*.5]
    light = np.array([.6, -.4, .7])
    colours = [(int(k*.91), int(k*1.03), int(k*1.06)) for k in range(220)]
    stopping = times[-1] + 1 / run["fps"]
    stride = max(1, round(run["fps"]/15), int(np.ceil(len(times)/90)))
    keys = np.unique(np.r_[np.arange(0, len(times), stride), len(times)-1])
    ticks = np.rint((np.r_[times[keys], stopping] - times[0]) * 100).astype(int)
    durations = 10 * np.maximum(np.diff(ticks), 1)
    images = []
    font = ImageFont.load_default(size=17)
    for f in keys:
        transform = pose[f, bodies]
        world = (transform[:, :3, :3] @ vertices[..., None])[..., 0] + transform[:, :3, 3]
        projected = project(world)
        triangles = world[faces]
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        shades = (83 + 119 * np.maximum(0, normals @ light)).astype(int)
        polygons = projected[faces, :2].round().astype(int).reshape(-1, 6).tolist()
        z = projected[faces, 2].mean(axis=1)
        visible = np.flatnonzero(normals @ camera > 0)
        ordered = visible[np.argsort(z[visible])]
        img = Image.new("RGB", (width, height), "#20383d")
        draw = ImageDraw.Draw(img)
        x, y, ball_z = sphere[f]

        def draw_faces(indices):
            for face in indices:
                draw.polygon(polygons[face], fill=colours[shades[face]])

        cut = np.searchsorted(z[ordered], ball_z)
        draw_faces(ordered[:cut])
        blend = ImageDraw.Draw(img, "RGBA")
        blend.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(41,187,171,100),
                      outline=(152,235,222,240), width=2)
        blend.ellipse((x-radius*.35, y-radius, x+radius*.35, y+radius), outline=(152,235,222,145))
        draw_faces(ordered[cut:])
        draw.rectangle((divider, 0, width, height), fill="#eff5f3")
        pp = project(taxels[f])[:, :2]
        for j, (x, y) in enumerate(atlas):
            draw.ellipse((x-2,y-2,x+2,y+2), fill="#627d82")
        for j in np.flatnonzero(active[f]):
            for x, y in (atlas[j], pp[j]):
                draw.ellipse((x-4,y-4,x+4,y+4), fill="#ff8639", outline="#672f14")
        draw.text((divider+14, height-31),
                  f"{times[f]:.2f} s    {active[f].sum()} / {n}    {depth[f].max():.3f} mm",
                  fill="#153238", font=font)
        images.append(img.quantize(colors=128, dither=Image.Dither.NONE))
    stream = io.BytesIO()
    images[0].save(stream, format="GIF", save_all=True, append_images=images[1:],
                   duration=durations.tolist(), loop=0, optimize=False, disposal=1)
    return stream.getvalue()
