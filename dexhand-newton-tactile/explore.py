"""A live Newton taxel sandbox with a hand-fixed indenter and three motion controls."""
import numpy as np
from scipy.spatial.transform import Rotation


def interact(scene, module=None):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    sites = scene.sites(module, True)
    initial = sites.index(scene.sites(module, False)[0])
    fig = plt.figure(figsize=(8.5, 8))
    ax = fig.add_axes((.08, .36, .82, .55), projection="3d")
    rest = scene.rest * 1000
    dots = ax.scatter(*rest.T, c=np.zeros(len(rest)), s=15, cmap="viridis",
                      vmin=0, vmax=3, depthshade=False)
    fig.colorbar(dots, ax=ax, label="Indentation (mm)", shrink=.7)
    outline, = ax.plot([], [], [], color="#df6330", lw=1.2)
    ax.set(xlabel="World X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
    ax.set_box_aspect(np.maximum(np.ptp(rest, axis=0), 15))
    ax.view_init(elev=14, azim=-15)

    def slider(row, label, low, high, initial_value, step):
        return Slider(fig.add_axes((.23, .24 - row * .056, .58, .026)), label, low, high,
                      valinit=initial_value, valstep=step)

    site = slider(0, "Taxel index in set", 0, len(sites) - 1, initial, 1)
    press = slider(1, "Indent (mm)", -7, 3, -4, .05)
    u = slider(2, "Slide U (mm)", -5, 5, 0, .05)
    v = slider(3, "Slide V (mm)", -5, 5, 0, .05)
    info = fig.text(.5, .33, "", ha="center")
    # Outline consists of three great circles or twelve edges, in probe coordinates.
    if scene.geometry["probe"] == "sphere":
        t = np.linspace(0, 2 * np.pi, 61)
        ring = scene.half_height * np.array([np.cos(t), np.sin(t), np.zeros_like(t)]).T
        curves = [np.roll(ring, k, axis=1) for k in range(3)]
    else:
        from itertools import product
        corners = np.asarray(list(product([-1, 1], repeat=3)))
        half = np.asarray(scene.geometry["extents_m"]) / 2
        curves = [corners[[i, j]] * half for i in range(8) for j in range(i)
                  if np.count_nonzero(corners[i] != corners[j]) == 1]
    wire = np.concatenate([np.vstack((curve, [np.nan] * 3)) for curve in curves])
    last = [None, None]

    def update(_):
        target = sites[int(site.val)]
        axes = scene.axes(target)
        pose = Rotation.from_matrix(axes)
        delta = np.array([u.val / 1000, v.val / 1000, scene.half_height - press.val / 1000])
        center = scene.rest[target] + axes @ delta
        velocity = np.zeros(3)
        if target != last[0]:
            scene.sensor.reset()
        else:
            velocity = (center - last[1]) * 60.0
        last[:] = [target, center]
        sample = scene.sample(center, pose.as_quat(), velocity)
        dots.set_array(sample["depth_m"] * 1000)
        outline.set_data_3d(*((pose.apply(wire) + center) * 1000).T)
        name = scene.layout.modules[scene.layout.modules_by_taxel[target]]
        f = sample["force_local_N"][target]
        info.set_text(f"{name}   taxel {target}    Depth {sample['depth_m'][target]*1000:.2f} mm    "
                      f"F(u,v,n)  {f[0]:.3f}, {f[1]:.3f}, {f[2]:.3f} N    Active {sample['contact'].sum()}")
        fig.canvas.draw_idle()

    for control in (site, press, u, v):
        control.on_changed(update)
    update(None)
    ax.set_title(f"Flex2 tactile sandbox / {scene.geometry['probe']}")
    plt.show()
    return site, press, u, v
