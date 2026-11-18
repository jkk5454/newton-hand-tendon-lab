"""Compose synchronized OVRTX replays, readouts and contact plots for the study."""

import argparse
from functools import lru_cache

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from compose_principle import Graphics, locate_font
from report_tendon_study import HANDS, OUT as OUTPUT, load
from render_tendon_study import RAW

FPS = 24
SIZE = (1600, 900)
BG, PANEL, RULE = '#111c25', '#1a2b36', '#3a505b'
INK, MUTED = '#eff5f3', '#adbfca'
TEAL, GOLD = '#65d6ca', '#ffc977'
COLORS = (TEAL, GOLD, '#b9a9f2', '#75a6fc')
TITLES = {'slack':'余绳推迟单向受拉', 'adaptation':'限位后末节如何继续包覆',
          'bowden':'包角衰减与收放线迟滞', 'interface':'位置坐标与力矩通道',
          'hydro':'还原完整受载接触面', 'wrist':'锁住收线端后，摆腕如何牵动手指'}
STAGES = tuple(TITLES)


@lru_cache(maxsize=200)
def photo(path, size):
    with Image.open(path) as src:
        return src.convert('RGB').resize(size, Image.Resampling.LANCZOS)


def contact_projection(hydro, resolution, row_index, graphics):
    """Project the native faces at one scale across the probe sweep."""
    image = Image.new('RGB',(286,268),BG)
    d=ImageDraw.Draw(image)
    n=np.asarray(hydro['normal'])
    center=np.asarray(hydro['surface_point_m'])
    v=np.cross(n,np.eye(3)[np.argmin(np.abs(n))]); v/=np.linalg.norm(v)
    u=np.cross(v,n)
    basis=np.stack([u,v],axis=1)
    def project(raw):
        return (np.asarray(raw).reshape(-1,3,3)-center)@basis*1000
    samples=[project(row['triangles']) for rows in hydro['resolutions'].values()
             for row in rows if 'triangles' in row and row['triangles']]
    outline = None
    if 'pad_vertices_m' in hydro:
        from scipy.spatial import ConvexHull
        vertices=(np.asarray(hydro['pad_vertices_m'])-center)@basis*1000
        outline=vertices[ConvexHull(vertices).vertices]
        samples.append(outline)
    xy=np.concatenate([points.reshape(-1,2) for points in samples])
    low,high=xy.min(axis=0),xy.max(axis=0)
    scale=min(246/max(high[0]-low[0],1e-6),200/max(high[1]-low[1],1e-6))
    centroid=(low+high)/2
    row=hydro['resolutions'][resolution][row_index]
    d.rounded_rectangle((0,0,285,267),radius=10,fill=BG,outline=RULE)
    graphics.text(d,(18,13),'沿进给方向看' if outline is not None else '完整接触面投影',17,INK,True)

    def pixel(x, y):
        return (143+scale*(x-centroid[0]),138-scale*(y-centroid[1]))

    if outline is not None:
        d.polygon([pixel(x,y) for x,y in outline], fill='#253541', outline='#7d99a8')
        if (cut := hydro.get('section_v_mm')) is not None:
            x0,y = pixel(low[0],cut)
            x1,_ = pixel(high[0],cut)
            for x in np.arange(x0,x1,8):
                d.line((x,y,min(x+4,x1),y),fill='#aa92cd')
            graphics.text(d,(max(5,x0-12),y-13),'A',12,'#c0a7e6')
            graphics.text(d,(min(274,x1+3),y-13),'A',12,'#c0a7e6')
    mesh=project(row['triangles'])
    depth=-np.asarray(row['separation_mm'])
    maximum=max(.001,max((float(np.max(-np.asarray(x['separation_mm']))) for rows in hydro['resolutions'].values()
                         for x in rows if x.get('separation_mm')),default=0.))
    for idx in np.argsort(depth):
        c=float(np.clip(depth[idx]/maximum,0,1))
        points=[pixel(x,y) for x,y in mesh[idx]]
        d.polygon(points,fill=(int(28+70*c),int(117+102*c),int(125+94*c)))
    d.line((17,250,17+scale,250),fill=INK,width=2)
    graphics.text(d,(27+scale,242),'1 mm',13,MUTED)
    return image


def contact_image(hand, hydro, resolution, row_index, graphics):
    image = photo(RAW/hand/f'hydro_{resolution}_{row_index}.jpg',(724,514)).copy()
    image.paste(contact_projection(hydro,resolution,row_index,graphics),(420,228))
    return image


class Film:
    def __init__(self, hand, g):
        self.hand, self.g = hand, g
        self.folder = RAW/hand
        self.data = {k:load(hand,k) for k in ('native','loaded','hydro','released')}
        self.report = load_report()[hand]

    def page(self, stage):
        img = Image.new('RGB', SIZE, BG)
        d = ImageDraw.Draw(img)
        self.g.text(d,(42,22),HANDS[self.hand]+'  /  腱传动参数试验',20,MUTED)
        self.g.text(d,(42,62),TITLES[stage],42,INK,True)
        self.g.text(d,(1558,31),'Newton  →  OVStage  →  OVRTX',20,TEAL,anchor='rt')
        d.line((42,124,1558,124),fill=RULE,width=1)
        labels = ('松弛','欠驱动','Bowden','接口','接触面','腕指耦合')
        for i,(s,label) in enumerate(zip(STAGES,labels,strict=True)):
            x=42+i*253
            color=GOLD if s==stage else RULE
            d.rectangle((x,849,x+239,852),fill=color)
            self.g.text(d,(x,862),label,17,INK if s==stage else MUTED)
        return img,d

    def section(self,img,d,x,source,title,data,color):
        d.rounded_rectangle((x,140,x+724,775),radius=10,fill=PANEL,outline=RULE)
        self.g.text(d,(x+18,155),title,24,color,True)
        img.paste(photo(source,(724,514)),(x,190))
        self.g.text(d,(x+18,725),data,21,INK)

    def dual_motion(self,stage,t):
        cases = {'slack':(('slack_0','余绳 0 mm'),('slack_14','余绳 +14 mm'),'native'),
                 'adaptation':(('load_low','张力上限 0.06 N'),('load_high','张力上限 3 N'),'loaded'),
                 'wrist':(('preload_0','锁线 · 0 N 预紧'),('preload_3','锁线 · 3 N 预紧'),'native')}
        low,high,key=cases[stage]
        i = min(range(0,72,5),key=lambda n:abs(n-t))
        img,d = self.page(stage)
        for x,(case,title),color in ((42,low,TEAL),(834,high,GOLD)):
            row=self.data[key][case]['frames'][i]
            if stage=='slack':
                data=f"收线 {row['travel_mm']:.1f} mm    孔后 {row['tension_out_N']:.3f} N    PIP {row['joint_deg'][2]:.1f}°"
            elif stage=='adaptation':
                data=f"PIP / DIP {row['angles_deg'][0]:.1f}° / {row['angles_deg'][1]:.1f}°    末节腱力矩 {row['tau_mNm'][1]:.2f} mN·m"
            else:
                data=f"第一腕轴 / PIP {row['joint_deg'][0]:.1f}° / {row['joint_deg'][2]:.1f}°    腕轴腱力矩 {row['wrist_tendon_mNm'][0]:+.1f} mN·m"
            self.section(img,d,x,self.folder/case/f'{i:03d}.jpg',title,data,color)
        notes = {'slack':'同一 24 mm 行程。青线表示孔后张力低于 0.015 N，橙线表示达到起拉阈值。',
                 'adaptation':'两侧中节止挡均为 10°，末节承受相同 0.005 N·m/rad 反向弹簧负载。',
                 'wrist':'两侧收线行程为 0 mm，采用同一摆腕命令。腕轴载荷由所有受拉绳段重建。'}
        self.g.text(d,(44,800),notes[stage],20,MUTED)
        return img

    def hydro(self):
        stage='hydro'
        img,d=self.page(stage)
        data=self.data[stage]['resolutions']
        key=max(data,key=int)
        for x,k,color in ((42,0,TEAL),(834,2,GOLD)):
            row=data[key][k]
            self.section(img,d,x,self.folder/f'hydro_{key}_{k}.jpg',f"名义压入 {row['depth_mm']:.2f} mm",
                f"受载面积 {row['area_mm2']:.2f} mm²     原生面片 {row['patch_faces']} 个",color)
            img.paste(contact_image(self.hand,self.data[stage],key,k,self.g),(x,190))
        full,reduced=data[key][2:]
        self.g.text(d,(44,800),f"角窗用同一比例投影原生受载面片。接触缩减让记录数从 {full['solver_rows']} 降至 {reduced['solver_rows']}。",19,MUTED)
        return img

    def curve(self,d,plot):
        x0,y0,x1,y1=875,353,1521,668
        xs=np.concatenate([s['x'] for s in plot['series']]); ys=np.concatenate([s['y'] for s in plot['series']])
        xlo,xhi=xs.min(),xs.max(); ylo,yhi=min(0,ys.min()),max(1.,ys.max())*1.045
        def point(x,y): return (x0+(x1-x0)*(x-xlo)/(xhi-xlo),y1-(y1-y0)*(y-ylo)/(yhi-ylo))
        for y in np.linspace(ylo,yhi,5):
            _,p=point(0,y); d.line((x0,p,x1,p),fill=RULE,width=1)
            self.g.text(d,(x0-8,p),f'{y:.1f}',15,MUTED,anchor='rm')
        for x in np.linspace(xlo,xhi,5):
            p,_=point(x,0);self.g.text(d,(p,y1+19),f'{x:.1f}',15,MUTED,anchor='mt')
        self.g.text(d,(x0,y0-36),plot['ylabel'],18,MUTED)
        self.g.text(d,(x1,y1+38),plot['xlabel'],17,MUTED,anchor='rt')
        for i,s in enumerate(plot['series']):
            d.line([point(x,y) for x,y in zip(s['x'],s['y'],strict=True)],fill=COLORS[i],width=4)
            x=x0+i*216
            d.line((x,y1+68,x+21,y1+68),fill=COLORS[i],width=3)
            self.g.text(d,(x+29,y1+56),s['label'],16,MUTED)

    def explanation(self,stage):
        img,d=self.page(stage)
        self.section(img,d,42,self.folder/'slack_0'/'040.jpg','实际手模与原生路径','Newton 状态离线回放',TEAL)
        d.rounded_rectangle((834,140,1558,775),radius=10,fill=PANEL,outline=RULE)
        if stage=='bowden':
            info=self.report[stage]
            self.g.text(d,(855,154),'包角与摩擦改变远端可用拉力',25,INK,True)
            self.g.text(d,(855,216),f"轻摩擦 / 大包角高摩擦 · 张力传递 {info['stats'][0]['value']}% → {info['stats'][3]['value']}%",22,GOLD,True)
            self.g.text(d,(855,269),'保持指节角固定，追踪同一行程的收线与放线。',19,MUTED)
            self.curve(d,info['charts'][1])
            caption='Bowden 工况用于比较自定义 Warp 传动模型。摩擦和回差参数为放大工况。'
        else:
            a=self.report[stage]['index']
            self.g.text(d,(855,154),'按关节名称及控制类型写入',25,INK,True)
            blocks=[('关节位置','set_positions_rad({关节名: 弧度})',f"位置目标使用坐标槽 · 本手第一腕轴槽 {a['wrist']['target']}"),
                    ('被动关节力矩','Bowden → RᵀT → joint_f',f"使用力矩 DOF 槽 · 本手食指中节槽 {a['finger']['dof']}"),
                    ('原生腱驱动','set_winch_mm(行程)', '运动学收线端移动，由 Newton 求解受拉约束')]
            for j,(name,title,detail) in enumerate(blocks):
                y=224+134*j
                d.line((855,y-13,1537,y-13),fill=RULE)
                self.g.text(d,(855,y),name,17,TEAL,True)
                self.g.text(d,(855,y+34),title,25,INK,True)
                self.g.text(d,(855,y+77),detail,19,MUTED)
            self.g.text(d,(855,648),'混合关节实测索引',20,MUTED)
            self.g.text(d,(855,694),'位置目标 [7]  ·  自由度力矩 [6]',30,GOLD,True)
            caption='接口测试包含带自由关节的异构模型。被动指节的位置输入在写缓冲区之前被拒绝。'
        self.g.text(d,(44,800),caption,19,MUTED)
        return img


def load_report():
    import json
    return json.loads((OUTPUT/'comparison.json').read_text())


def make(hand):
    dest=OUTPUT/f'{hand}_tendon_parameter_study_ovrtx.mp4'
    temp=dest.with_suffix('.partial.mp4')
    g=Graphics(locate_font('NotoSansCJK-Regular.ttc'),locate_font('NotoSansCJK-Bold.ttc'))
    film=Film(hand,g)
    with imageio.get_writer(temp, fps=FPS, codec='libx264', quality=8, macro_block_size=1,
                            pixelformat='yuv420p', ffmpeg_params=['-movflags','+faststart']) as video:
        for stage in STAGES:
            if stage in ('slack','adaptation','wrist'):
                for i in range(0,72,5):
                    frame=np.asarray(film.dual_motion(stage,i))
                    for _ in range(10): video.append_data(frame)
            else:
                frame=np.asarray(film.hydro() if stage=='hydro' else film.explanation(stage))
                for _ in range(5*FPS): video.append_data(frame)
    temp.replace(dest)
    print(f'Saved {dest}',flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('hand',choices=HANDS)
    make(ap.parse_args().hand)
