"""Synchronized atlas panels for the paired Flex2 readouts."""
import numpy as np
from PIL import Image, ImageDraw

METHODS = (("newton", "Newton"), ("tacmap", "TacMap"), ("tacsl", "TacSL"))
# One piecewise-linear depth scale for every taxel and both scenes.
MM = np.array([0., .2, 1., 5., 15.])
RGB = np.array([[84, 107, 119], [45, 178, 174], [246, 211, 106], [255, 135, 62], [238, 77, 101]])


def color(mm):
    return tuple(int(np.interp(mm, MM, ramp)) for ramp in RGB.T)


def comparison_frame(rgb, atlas, time, title, fields, index, fonts):
    small, medium, large = fonts
    image = Image.new("RGB", (1168, 640), "#12222b")
    image.paste(Image.fromarray(rgb).crop((172, 0, 596, 640)), (0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((446, 18), f"{title}    {time:.2f} s", font=large, fill="#eef2f0")
    draw.text((447, 70), "Flex2 右手  ·  312 个同位触点  ·  深度（mm）", font=small, fill="#c2d2d4")
    for j, (key, label) in enumerate(METHODS):
        left = 446 + 240*j
        draw.text((left, 126), label, font=medium, fill="#eef2f0")
        depths = fields[key+"_depth_m"][index]*1000
        points = (atlas-[184,285])*.66 + [left+105, 301]
        for (x,y), d in zip(points,depths,strict=True):
            draw.ellipse((x-2,y-2,x+2,y+2),fill=tuple(RGB[0]))
        for point in np.flatnonzero(depths>0)[np.argsort(depths[depths>0])]:
            x,y=points[point]
            draw.ellipse((x-3.5,y-3.5,x+3.5,y+3.5),fill=color(depths[point]))
        draw.text((left, 438), f"最大  {depths.max():.3f} mm", font=small, fill="#eef2f0")
        count=fields[key+"_contact"][index].sum()
        draw.text((left, 478), f"触发  {count} 点", font=small, fill="#eef2f0")
    draw.line((446, 533, 1135, 533),fill="#4a616b")
    for j, mm in enumerate(MM):
        x=446+j*118
        draw.rounded_rectangle((x,562,x+20,575),radius=3,fill=color(mm))
        draw.text((x+26,554),f"{mm:g}",font=small,fill="#ccd7d8")
    draw.text((446,597),"左图橙点为 Newton 触发点；三幅展开图共用上方色标。",font=small,fill="#aebfc2")
    return image


def plot_traces(directory):
    """All curves use identical time and value axes between the two sphere placements."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True, sharey="row", layout="constrained")
    colors = ["#24668a", "#c35421", "#24865f"]
    labels = ["最大几何深度（mm）", "已触发点数", "最大压缩分量（N）", "最大剪切分量（N）"]
    for col, (tag, name) in enumerate((("fingers","指部抓球"), ("palm","掌面贴球"))):
        axes[0,col].set_title(name,fontproperties=font,fontsize=16)
        with np.load(directory/tag/"paired.npz") as z:
            for (key, label), color in zip(METHODS,colors,strict=True):
                values = [1000*z[key+"_depth_m"].max(1), z[key+"_contact"].sum(1)]
                if key != "tacmap":
                    force = z[key+"_force_N"]
                    values.extend([np.maximum(-force[...,2],0).max(1),np.linalg.norm(force[...,:2],axis=-1).max(1)])
                for row, y in enumerate(values):
                    ax=axes[row,col]
                    ax.plot(z["t_s"], y, color=color, label=label, lw=1.7,
                            ls="--" if key=="tacsl" else "-", drawstyle="steps-post" if row==1 else "default")
        for row in range(len(labels)):
            ax=axes[row,col]
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
            if col==0:
                ax.set_ylabel(labels[row],fontproperties=font)
        axes[-1,col].set_xlabel("记录时间（s）",fontproperties=font)
    axes[0,0].legend(loc="upper right",ncols=3,frameon=True,fontsize=8)
    axes[2,0].legend(loc="upper right",ncols=2,frameon=True,fontsize=8)
    fig.suptitle("Flex2 全掌触觉  ·  同帧 312 点的逐帧最大值与接触计数",fontproperties=font,fontsize=18)
    fig.savefig(directory/"time-series.png",dpi=155)
    plt.close(fig)
