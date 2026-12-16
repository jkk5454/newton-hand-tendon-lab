"""Plot measured spatial coverage and module-wise contact over time."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_recording(path, layout, rest, arrays, mode):
    palm = rest[layout.modules_by_taxel == layout.modules.index("PT1")]
    tips = [rest[layout.modules_by_taxel == layout.modules.index(i)].mean(0) for i in ("FT1", "MT1", "RT1", "LT1")]
    origin = palm.mean(0)
    forward = np.mean(tips, axis=0) - origin
    forward /= np.linalg.norm(forward)
    lateral = tips[3] - tips[0]
    lateral -= np.dot(lateral, forward) * forward
    lateral /= np.linalg.norm(lateral)
    xy = (rest - origin) @ np.column_stack((lateral, forward)) * 1000
    fig, (ax, history) = plt.subplots(1, 2, figsize=(11.5, 5.5), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.35]})
    ax.scatter(*xy.T, s=14, color="#bac7cd")
    peak = arrays["depth_m"].max(axis=0) * 1000
    mask = peak > 0
    pts = ax.scatter(*xy[mask].T, c=peak[mask], s=22, cmap="inferno_r", vmin=0,
                     vmax=max(.01, float(peak.max())), edgecolor="#34343a", linewidth=.2)
    fig.colorbar(pts, ax=ax, label="Peak indentation (mm)", shrink=.75)
    ax.set(aspect="equal", xlabel="Across palm (mm)", ylabel="Toward fingers (mm)",
           title="Taxels in the open-hand pose")
    ax.spines[["top", "right"]].set_visible(False)
    active = arrays["contact"]
    fractions = np.array([active[:, layout.modules_by_taxel == i].mean(axis=1)
                          for i in range(len(layout.modules))])
    times = arrays["t_s"]
    dt = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 1 / 30
    img = history.imshow(fractions, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0,
                         vmax=max(.01, float(fractions.max())),
                         extent=(times[0] - dt / 2, times[-1] + dt / 2, len(layout.modules) - .5, -.5))
    history.set(yticks=np.arange(len(layout.modules)), yticklabels=layout.modules, xlabel="Simulated time (s)",
                title="Press / slide / release trials" if mode == "scan" else "Tendon-driven sphere grasp")
    fig.colorbar(img, ax=history, label="Active fraction of module", shrink=.75)
    fig.savefig(path, dpi=160)
    plt.close(fig)
