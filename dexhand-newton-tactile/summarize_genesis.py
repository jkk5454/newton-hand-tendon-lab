"""Summarize matched native sensor runs. All differences compare readouts, not hardware errors."""
import csv
import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent/"outputs/comparison"
OUT = BASE/"genesis"


def latched(depth, engage, release):
    on = np.zeros(depth.shape[1],dtype=bool)
    masks = []
    for row in depth:
        on[row>=engage] = True
        on[row<=release] = False
        masks.append(on.copy())
    return np.array(masks)


def summarize(tag,directory=OUT):
    with np.load(BASE/tag/"grasp.npz") as n, np.load(directory/f"{tag}.npz") as g:
        depth_n, depth_g = n["depth_m"], g["genesis_depth_m"]
        force_n, force_g = n["force_local_N"], g["genesis_force_local_N"]
        np.testing.assert_array_equal(g["t_s"],n["t_s"])
        info = json.loads((BASE/tag/"grasp.json").read_text())["readout"]
        cm_g = latched(depth_g, info["engage_m"],info["release_m"])
        cm_n = n["contact"]
        union = cm_n | cm_g
        both = cm_n & cm_g
        support = (depth_n>0) | (depth_g>0)
        all_forces = np.linalg.norm(force_g-force_n,axis=-1)
        ring_radii = g["module_radius_m"][n["module_id"]]
        expected = np.maximum(ring_radii-n["gap_m"],0)
        select = depth_g>0
        depths_error = np.abs(depth_g-expected)
        with np.load(BASE/tag/"paired.npz") as paired:
            facing = paired["facing_cos"]>0
        # Diagnostic only. Subtract probe radius where the native sensor reported penetration,
        # then apply the same direction gate as Newton, leaving missed Genesis contacts at zero.
        point_depth = np.where(facing,np.maximum(depth_g-ring_radii,0),0)
        aligned = latched(point_depth,info["engage_m"],info["release_m"])
        aligned_union = aligned | cm_n
        norm_n,norm_g = (np.linalg.norm(f,axis=-1) for f in (force_n,force_g))
        strong = both & (norm_n>.005) & (norm_g>.005)
        cos = np.sum(force_n[strong]*force_g[strong],axis=-1)/(norm_n[strong]*norm_g[strong])
        angles = np.degrees(np.arccos(np.clip(cos,-1,1)))
        # Genesis may exclude the sphere for entire noncontacting links (native contact prefilter).
        return dict(scene=tag,frames=len(depth_n),taxels=depth_n.shape[1],newton_peak_mm=1000*float(depth_n.max()),
                    genesis_peak_mm=1000*float(depth_g.max()),newton_peak_count=int(cm_n.sum(1).max()),
                    genesis_peak_count=int(cm_g.sum(1).max()),newton_taxel_frames=int(cm_n.sum()),
                    genesis_taxel_frames=int(cm_g.sum()),contact_union=int(union.sum()),contact_intersection=int(both.sum()),
                    contact_iou=float(both.sum()/union.sum()),depth_mae_union_mm=1000*float(np.abs(depth_n-depth_g)[support].mean()),
                    union_positive_count=int(support.sum()),force_vector_rmse_union_N=float(np.sqrt(np.mean(all_forces[support]**2))),
                    force_vector_rmse_shared_active_N=float(np.sqrt(np.mean(all_forces[both]**2))) if both.any() else None,
                    median_force_angle_shared_above_5mN_deg=float(np.median(angles)) if angles.size else None,
                    force_angle_sample_count=int(strong.sum()),
                    genesis_sdf_residual_on_positive_mm=1000*float(depths_error[select].max()),
                    aligned_point_depth_max_abs_mm=1000*float(np.max(np.abs(point_depth-depth_n))),
                    aligned_point_contact_iou=float((aligned & cm_n).sum()/aligned_union.sum()),
                    newton_peak_force_N=float(np.linalg.norm(force_n,axis=-1).max()),
                    genesis_peak_force_N=float(np.linalg.norm(force_g,axis=-1).max()))


def draw(scene_rows, timing, directory=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_benchmark import configure
    configure()
    fig,axes = plt.subplots(1,3,figsize=(13.2,5.25))
    fig.subplots_adjust(left=.073,right=.975,top=.70,bottom=.24,wspace=.31)
    fig.text(.055,.94,"Genesis 与 Newton 在同一只 Flex2 上的原生触觉读数",fontsize=20)
    fig.text(.055,.862,"15 个皮肤模块、312 个触点，同一固定球和录制的连杆运动",fontsize=11)
    xs = np.arange(2)
    for i,(key,label,color) in enumerate((("newton","Newton","#24668a"),("genesis","Genesis 1.4.1","#ab5828"))):
        for col,(field,ylabel) in enumerate((("peak_mm","全手峰值深度（mm）"),("peak_count","单帧最多接通点数"))):
            rect = axes[col].bar(xs+(i-.5)*.34,[r[key+"_"+field] for r in scene_rows],.32,label=label,color=color)
            axes[col].bar_label(rect,fmt="%.2f" if col==0 else "%d",fontsize=9)
            axes[col].set_xticks(xs,["指部抓球","掌面贴球"])
            axes[col].set_ylabel(ylabel)
        counts = [t["batch"] for t in timing]
        rect = axes[2].bar(np.arange(len(counts))+(i-.5)*.34,[t[key]["sync_ms"] for t in timing],.32,color=color)
        axes[2].set_xticks(np.arange(len(counts)),[str(b)+" 只手" for b in counts])
        axes[2].bar_label(rect,fmt="%.3f",fontsize=9)
        axes[2].set_ylabel("同步传感器更新（ms / 批）")
    for ax,title in zip(axes,["压入深度","接触区域","单批延迟"]):
        ax.set_title(title,loc="left")
        ax.set_ylim(0,ax.get_ylim()[1]*1.2)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.05,.83),ncol=2)
    fig.text(.055,.105,"两段回放各 105 帧。接触阈值均为 0.20 / 0.10 mm。Genesis 探针半径按各模块点间距设定。",fontsize=10)
    fig.text(.055,.049,"计时使用同一 GPU，含原生传感器更新；姿态写入、碰撞检测、物理步进与渲染在计时之外。",fontsize=10)
    fig.savefig(directory/"comparison.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=OUT)
    directory=parser.parse_args().dir
    rows = [summarize(k,directory) for k in ("fingers","palm")]
    with (directory/"signal_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    time_rows = sorted((json.loads(p.read_text()) for p in directory.glob("timing-*.json")),key=lambda r:r["batch"])
    draw(rows,time_rows,directory)
    print(json.dumps(rows,indent=2))
