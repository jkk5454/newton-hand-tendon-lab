"""Map matched Flex2 contact flags to skin surface area and plot the palm comparison."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from plot_benchmark import BASE, configure, plt

sys.path.insert(0, str(BASE.parents[2]/"flex2_tendon_newton"))
from tacta_geometry import skin

METHODS = (("original", "Newton 零半径探针"), ("newton", "Newton 有限半径探针"), ("genesis", "Genesis 有限半径探针"))


def skin_weights(data):
    weights = np.zeros(len(data["module_id"]))
    for m in range(len(data["module_names"])):
        select = data["module_id"] == m
        points = data["local_m"][select].astype(float)
        vertices, faces = skin(points, data["local_normal"][select].astype(float))
        dist, nearest = cKDTree(points).query(vertices)
        top = faces[np.all(dist[faces] < 1.e-8, axis=1)]
        if len(np.unique(nearest[top])) != len(points):
            raise ValueError("Each taxel must appear in the outer sensing surface")
        triangles = vertices[top].astype(float)
        area = .5e6 * np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]), axis=1)
        weights[select] = np.bincount(nearest[top].ravel(), weights=np.repeat(area/3, 3), minlength=len(points))
    return weights


def projection(data):
    rest, modules = data["rest_world_m"], data["module_id"]
    centers = {name: rest[modules==m].mean(0) for m,name in enumerate(data["module_names"])}
    forward = np.mean([centers[k] for k in ("FT1","MT1","RT1","LT1")], axis=0)-centers["PT1"]
    forward /= np.linalg.norm(forward)
    across = centers["LT1"]-centers["FT1"]
    across -= (across@forward)*forward
    across /= np.linalg.norm(across)
    return 1000*(rest-centers["PT1"])@np.column_stack((across, forward))


def summarize(directory):
    with np.load(BASE/"palm/grasp.npz") as recording:
        weights = skin_weights(recording)
    results = {}
    for tag in ("palm", "fingers"):
        with np.load(directory/f"{tag}.npz") as d:
            results[tag] = {}
            for key,_ in METHODS:
                active = d[key+"_contact"]
                area = active @ weights
                idx = int(active.sum(1).argmax())
                results[tag][key] = dict(max_area_mm2=float(area.max()), area_at_first_peak_count_mm2=float(area[idx]),
                                          first_max_area_s=float(d["t_s"][area.argmax()]))
    (directory/"coverage.json").write_text(json.dumps(
        dict(outer_skin_area_mm2=float(weights.sum()), taxel_weights_mm2=weights.tolist(), scenes=results),
        indent=2)+"\n")
    return weights


def draw(directory, weights):
    with np.load(directory/"palm.npz") as f:
        d = dict(f)
    xy, times = projection(d), d["t_s"]
    idx = int(d["genesis_contact"].sum(1).argmax())
    configure()
    fig = plt.figure(figsize=(12.3, 8.4), layout="constrained")
    fig.suptitle("Flex2 掌面贴球 · 对齐探针后的触觉覆盖与延迟", fontsize=18, weight="bold")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.25, 1))
    panels = []
    for j,(key, name) in enumerate(METHODS):
        ax = fig.add_subplot(grid[0,j])
        panels.append(ax)
        active = d[key+"_contact"][idx]
        ax.scatter(*xy.T, s=11, c="#cbd4d6", linewidths=0)
        dots = ax.scatter(*xy[active].T, s=23, c=1000*d[key+"_depth_m"][idx,active],
                          cmap="inferno_r", vmin=0, vmax=3, edgecolors="#61452c", linewidths=.3)
        ax.set_title(f"{name}\n{active.sum()} 点 · {active @ weights:.1f} mm²", fontsize=12)
        ax.set_aspect("equal")
        ax.set_xlabel("掌宽方向 (mm)")
        if j == 0:
            ax.set_ylabel("朝向指尖 (mm)")
    fig.colorbar(dots, ax=panels, label="探针深度 (mm)", shrink=.7)
    ax = fig.add_subplot(grid[1,:2])
    for (key,name),line,color in zip(METHODS, ("-","-","--"), ("#6b7784","#217a75","#c86318")):
        ax.plot(times, d[key+"_contact"]@weights, line, color=color, lw=2, label=name)
    ax.axvline(times[idx], lw=.9, color="#869095", ls=":")
    ax.set(xlabel="时间 (s)", ylabel="触点覆盖估算 (mm²)", title=f"掌面贴球全程 · 上图取 {times[idx]:.2f} s")
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="center right", fontsize=9)
    ax = fig.add_subplot(grid[1,2])
    x = np.arange(2)
    for j,(key, name, color) in enumerate((("newton","Newton","#217a75"),("genesis","Genesis","#c86318"))):
        med, low, high = [], [], []
        for batch in (1,256):
            raw = json.loads((directory/f"timing-{batch}.json").read_text())["timings"][key+"_detect_read"]["single_ms"]
            p10, p50, p90 = np.percentile(raw, (10,50,90))
            med.append(p50)
            low.append(p50-p10)
            high.append(p90-p50)
        positions = x+(j-.5)*.35
        ax.bar(positions, med, .32, color=color, label=name)
        ax.errorbar(positions, med, yerr=[low,high], fmt="none", ecolor="#32414a", capsize=3)
        for pos, value, upper in zip(positions, med, high):
            ax.annotate(f"{value:.3f}", (pos,value+upper), xytext=(0,4), textcoords="offset points",
                        ha="center", fontsize=8)
    ax.set(xticks=x, xticklabels=["1 只手","256 只手"], ylabel="同步延迟 (ms / 批)", title="模块碰撞检测与触觉读出")
    ax.set_ylim(0, ax.get_ylim()[1]*1.2)
    ax.legend(fontsize=9)
    fig.savefig(directory/"palm-comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=BASE/"aligned-probes")
    directory = parser.parse_args().dir
    draw(directory, summarize(directory))
