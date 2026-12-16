"""Draw the Flex2 sensor benchmark and the matched-contact readout comparison."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

BASE = Path(__file__).resolve().parent / "outputs/comparison"
STYLES = {
    "newton": ("Newton · 解析球", "#24668a", "o", "-"),
    "tacmap": ("TacMap · 网格 CPD", "#b44e18", "s", "-"),
    "tacsl": ("TacSL · 解析球", "#247855", "^", "-"),
    "newton_mesh": ("Newton · 同网格对照", "#656078", "D", "--"),
}
METHODS = ("newton", "tacmap", "tacsl")
SCENES = ("fingers", "palm")


def configure():
    cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if cjk.exists():
        font_manager.fontManager.addfont(str(cjk))
        mpl.rcParams["font.family"] = font_manager.FontProperties(fname=str(cjk)).get_name()
    mpl.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#b6c0c3",
                         "axes.labelcolor":"#34454d","text.color":"#243941","xtick.color":"#465861",
                         "ytick.color":"#465861","font.size":10, "legend.frameon":False,
                         "axes.unicode_minus":False, "pdf.fonttype":42})


def heading(fig, title, subtitle):
    fig.text(.055,.95,title,fontsize=22,va="top",weight="bold")
    fig.text(.056,.882,subtitle,fontsize=11,va="top",color="#4b6169")


def legend(fig, methods, y):
    handles = []
    for key in methods:
        label,color,marker,style = STYLES[key]
        handles.append(Line2D([],[],label=label,color=color,marker=marker,ls=style,linewidth=2,markersize=5))
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.048,y),ncol=len(methods),columnspacing=2)


def save(fig, path):
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext), dpi=175, facecolor="white")
    plt.close(fig)


def performance(directory):
    with (directory/"performance.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = [k for k in STYLES if any(r["method"]==k for r in rows)]
    sizes = sorted({int(r["batch"]) for r in rows})
    fig, axes = plt.subplots(1,3,figsize=(14,5.9))
    fig.subplots_adjust(left=.065,right=.975,top=.68,bottom=.24,wspace=.34)
    heading(fig,"Flex2 全掌触觉的并行开销","同一指部抓球轨迹  /  每只手 15 个模块、312 个触点  /  "+rows[0]["gpu"].removeprefix("NVIDIA "))
    legend(fig,keys,.82)
    for key in keys:
        subset = sorted((r for r in rows if r["method"]==key),key=lambda r:int(r["batch"]))
        b = np.array([int(r["batch"]) for r in subset])
        def series(field):
            return np.array([float(r[field]) for r in subset])
        _,color,marker,style = STYLES[key]
        for ax,field in zip(axes,("hands_per_s","sync_latency_ms","increment_mib")):
            ax.plot(b,series(field),color=color,ls=style,marker=marker,lw=2,ms=5)
        axes[0].fill_between(b,1000*b/series("p90_ms"),1000*b/series("p10_ms"),color=color,alpha=.12)
        axes[1].fill_between(b,series("sync_p10_ms"),series("sync_p90_ms"),color=color,alpha=.12)
    for ax,title,ylabel in zip(axes,("整手观测吞吐量","单批同步延迟","稳态进程显存增量"),
                               ("手次 / 秒","毫秒 / 批","MiB")):
        ax.set_title(title,loc="left",fontsize=13,pad=10)
        ax.set_xscale("log",base=2)
        ax.set_xticks(sizes,labels=[str(b) for b in sizes],rotation=35)
        ax.set_xlabel("并行手数")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y",alpha=.18)
    for ax in axes[:2]:
        ax.set_yscale("log")
    axes[2].set_ylim(bottom=0)
    fig.text(.056,.095,"吞吐量按 9 组连续更新计时，组末同步 GPU。延迟按 15 次单批更新逐次同步。阴影为 P10–P90。",fontsize=10)
    fig.text(.056,.05,"显存扣除同一进程的 CUDA 上下文和共用输入基线，含预热后保留的分配。计时范围为传感器更新，物理步进和渲染另计。",fontsize=10)
    save(fig,directory/"performance")


def signals(directory):
    stats = json.loads((BASE/"metrics.json").read_text())
    fig, axes = plt.subplots(2,2,figsize=(12.6,8))
    fig.subplots_adjust(left=.085,right=.97,top=.73,bottom=.14,hspace=.70,wspace=.27)
    heading(fig,"同一接触在三种方法中怎样变化","指部抓球与掌面贴球各 105 帧  /  固定球半径 40 mm  /  所有方法共享连杆轨迹、触点坐标和法线")
    legend(fig,METHODS,.825)
    def bars(ax,field,title,ylabel,fmt,keys=METHODS):
        x = np.arange(len(SCENES))
        for idx,key in enumerate(keys):
            values = [next(row[field] for row in stats[s]["rows"] if row["method"]==key) for s in SCENES]
            loc = x + (idx-(len(keys)-1)/2)*.215
            rect = ax.bar(loc,values,width=.185,color=STYLES[key][1])
            ax.bar_label(rect,fmt=fmt,padding=2,fontsize=9)
        ax.set_xticks(x,labels=["指部抓球","掌面贴球"])
        ax.set_ylabel(ylabel)
        ax.set_title(title,loc="left",fontsize=12,pad=8)
        ax.set_ylim(0,ax.get_ylim()[1]*1.17)
        ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    bars(axes[0,0],"peak_mm","整手峰值深度","mm","%.2f")
    bars(axes[0,1],"contact_iou","逐触点、逐帧接触集合与 Newton 的交并比","IoU","%.2f")
    bars(axes[1,0],"peak_shear_N","局部 XY 合成剪切分量峰值","N","%.3f",("newton","tacsl"))
    ax = axes[1,1]
    taxel = stats["palm"]["tacmap_peak_taxel"]
    with np.load(BASE/"palm/paired.npz") as z:
        for key in METHODS:
            ax.plot(z["t_s"],1000*z[key+"_depth_m"][:,taxel],color=STYLES[key][1],lw=1.8)
        ix = stats["palm"]["tacmap_peak_frame"]
        ax.scatter(z["t_s"][ix],1000*z["tacmap_depth_m"][ix,taxel],c=STYLES["tacmap"][1],s=22)
    ax.set_title(f"掌面场景 · 拇指 TT1 的同一触点 #{taxel}",loc="left",fontsize=12,pad=8)
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("深度（mm）")
    ax.grid(axis="y",alpha=.16)
    fig.text(.056,.05,"接触开关统一在 0.20 mm 接通、0.10 mm 释放。IoU 衡量方法间一致性。TacMap 输出方向深度，力图仅列有力场的两种读数。",fontsize=10)
    save(fig,directory/"readouts")


def force_field(directory):
    with np.load(BASE/"fingers/paired.npz") as z:
        ids = np.flatnonzero(z["module_names"][z["module_id"]]=="TT1")
        frame = 24
        t = z["t_s"][frame]
        p = 1000*z["local_m"][ids]
        normals = z["local_normal"][ids]
        forces = [z[key+"_force_N"][frame,ids] for key in ("newton","tacsl")]
        depths = [z[key+"_depth_m"][frame,ids] for key in ("newton","tacsl")]
    shared = (depths[0]>0) & (depths[1]>0)
    chosen = int(np.argmax(np.where(shared,np.linalg.norm(forces[0]-forces[1],axis=1),-1)))
    centered = p-p.mean(0)
    _,_,basis = np.linalg.svd(centered,full_matrices=False)
    plane = basis[:2].T.copy()
    plane *= np.sign(plane[np.argmax(abs(plane),axis=0),np.arange(2)])
    xy = centered @ plane
    # The same UV convention as tactile.local_tangent and compare_methods.taxel_quaternions.
    seed = np.zeros_like(normals)
    seed[:,0] = 1
    seed[np.abs(normals[:,0])>.9] = [0,1,0]
    u = seed-normals*np.sum(normals*seed,axis=1,keepdims=True)
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    v = np.cross(normals,u)
    fig,axes = plt.subplots(1,3,figsize=(13.2,6.3),gridspec_kw={"width_ratios":[1,1,1.12]})
    fig.subplots_adjust(left=.065,right=.97,bottom=.30,top=.74,wspace=.42)
    heading(fig,"斜向接触时，力落在哪个轴上",f"指部抓球 {t:.3f} s  /  拇指 TT1 的全部 {len(ids)} 个触点  /  相同位姿、速度和局部坐标轴")
    norm = mpl.colors.Normalize(0,.16)
    for ax,key,f in zip(axes[:2],("newton","tacsl"),forces):
        color = np.maximum(-f[:,2],0)
        shear = (u*f[:,:1]+v*f[:,1:2]) @ plane
        ax.scatter(*xy.T,c=color,cmap="Blues",norm=norm,s=62,edgecolors="#88979e",linewidths=.6)
        ax.scatter(*xy[chosen],s=125,facecolors="none",edgecolors="#252c35",linewidths=1)
        q = ax.quiver(*xy.T,*shear.T,color="#ab491f",angles="xy",scale_units="xy",scale=.025,
                      width=.006,minlength=0)
        ax.quiverkey(q,.46,1.06,.05,"0.05 N",labelpos="E",fontproperties={"size":8})
        ax.set_title(STYLES[key][0].split(" · ")[0]+" 力场",loc="left",fontsize=13,pad=25)
        ax.set_aspect("equal")
        ax.set(xlim=(xy[:,0].min()-4,xy[:,0].max()+4),ylim=(xy[:,1].min()-4,xy[:,1].max()+4),
               xlabel="投影横坐标（mm）")
        ax.grid(alpha=.13)
    axes[0].set_ylabel("投影纵坐标（mm）")
    colorbar_ax = fig.add_axes([.12,.19,.415,.02])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap="Blues"),cax=colorbar_ax,orientation="horizontal")
    bar.set_label("局部压缩分量 max(−Fz, 0)（N）")
    ax = axes[-1]
    x = np.arange(3)
    for i,(key,f) in enumerate(zip(("newton","tacsl"),forces)):
        rect = ax.bar(x+(i-.5)*.34,f[chosen],.32,color=STYLES[key][1],label=STYLES[key][0].split(" · ")[0])
        ax.bar_label(rect,fmt="%.3f",fontsize=8,padding=2)
    ax.axhline(0,color="#66767c",lw=.8)
    ax.set_xticks(x,["Fx","Fy","Fz"])
    ax.set_ylim(-.19,.055)
    ax.set_ylabel("局部力分量（N）")
    ax.set_title(f"圈选触点 #{ids[chosen]} 的三轴力",loc="left",fontsize=13,pad=14)
    ax.legend(loc="upper right",ncol=2,fontsize=8)
    fig.text(.055,.056,"两幅力场共用触点位置的主平面投影。橙色箭头表示局部剪切力在该平面的投影。圈选点取本模块双方均有压入、三轴力差最大的点。",fontsize=10)
    save(fig,directory/"force-field")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=BASE/"benchmark")
    args = parser.parse_args()
    configure()
    performance(args.dir)
    signals(args.dir)
    force_field(args.dir)
