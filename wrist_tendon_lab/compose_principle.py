"""Add Chinese explanations and synchronized telemetry to the OVRTX recording."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs/tendon_principle'
FPS = 30
FILM = (1600, 900)
VIEW = (40, 140, 1048, 828)
PANEL = (1072, 140, 1560, 828)
BG, SURFACE, LINE = '#101922', '#172532', '#344857'
INK, MUTED = '#F2F6F5', '#AAC0CD'
GOLD, TEAL, LILAC = '#FFC777', '#63D6D5', '#BEAEFA'
SCENES = {
    'actuation': ('收线如何弯曲手指', '收线位移 → 腱张力 → 指节弯曲',
                  ('腕部、拇指和近侧关节采用位置驱动。', '四指的中节和末节由屈伸腱带动。')),
    'sweep': ('为什么转腕也会带动手指', '锁住收线端，驱动两轴手腕',
              ('偏轴导向孔跟随腕部和手掌转动。', '跨腕腱长、折角和张力随之改变。')),
    'contact': ('物体接触如何改变传动响应', '接触反力参与指节动力学',
                ('固定球与指腹使用 Hydroelastic 接触。', '记录接触面片与各指垫的合力。')),
}


class Graphics:
    def __init__(self, regular, bold):
        self.regular, self.bold = regular, bold

    @lru_cache(maxsize=64)
    def font(self, size, bold=False):
        path = self.bold if bold else self.regular
        return ImageFont.truetype(str(path), size, index=2 if path.suffix == '.ttc' else 0)

    def text(self, draw, xy, value, size=22, color=INK, bold=False, anchor='lt'):
        draw.text(xy, value, font=self.font(size, bold), fill=color, anchor=anchor)

    def header(self, draw, heading, solver):
        draw.rectangle((40, 33, 65, 36), fill=GOLD)
        self.text(draw, (78, 25), 'XYNOVA FLEX2  /  原生空间腱', 20, MUTED)
        self.text(draw, (40, 61), heading, 42, INK, True)
        self.text(draw, (1560, 29), f'Newton {solver}  →  OVStage  →  OVRTX', 20, TEAL, anchor='rt')
        self.text(draw, (1560, 81), '右手模型  ·  零重力  ·  自碰撞开启', 19, MUTED, anchor='rt')
        draw.line((40, 119, 1560, 119), fill=LINE)

    def footer(self, draw, stages, chapter):
        names = [*stages, 'summary']
        labels = {'actuation': '主动收线', 'sweep': '锁线摆腕', 'contact': '抓取接触', 'summary': '可观测信息'}
        width = 1520 / len(names)
        for i, name in enumerate(names):
            x = 40 + i * width
            color = GOLD if name == chapter else LINE
            draw.rectangle((x, 850, x + width - 12, 852), fill=color)
            self.text(draw, (x, 865), labels[name], 17, INK if name == chapter else MUTED)

    def callout(self, draw, point, label, v, right=False, color=GOLD):
        px, py = VIEW[0] + point[0], VIEW[1] + point[1]
        w = int(self.font(18, True).getlength(label)) + 28
        x = (1024 - w) if right else 59
        n = x if right else x + w
        lead = n - 17 if right else n + 17
        draw.line([(px, py), (lead, v + 18), (n, v + 18)], fill=color, width=2)
        draw.ellipse((px-5, py-5, px+5, py+5), fill=BG, outline=color, width=2)
        draw.rounded_rectangle((x, v, x + w, v + 36), radius=6, fill=BG, outline=color)
        self.text(draw, (x + 14, v + 9), label, 18, INK, True)

    def scene_frame(self, draw, chapter, row):
        points = row['guides_px']
        if chapter == 'actuation':
            self.callout(draw, points[0], '虚拟收线端', 662)
            self.callout(draw, points[2], '掌部导向孔', 508)
            self.callout(draw, row['joints_px']['FF2'], '食指中节 J2', 232, right=True, color=TEAL)
            self.callout(draw, row['joints_px']['FF1'], '食指末节 J1', 286, right=True, color=LILAC)
        elif chapter == 'sweep':
            self.callout(draw, points[0], '收线端固定', 663)
            self.callout(draw, points[1], '腕部偏轴导向孔', 532)
            self.callout(draw, points[2], '掌部导向孔', 425)
        else:
            self.callout(draw, points[-1], '食指末端锚点', 300, right=True)
            self.callout(draw, row['object_px'], '固定测试球', 510, color=TEAL)
        draw.rectangle((40, 785, 1048, 827), fill=BG)
        draw.line((58, 806, 84, 806), fill=GOLD, width=3)
        self.text(draw, (96, 797), '食指屈肌', 17)
        draw.line((229, 806, 255, 806), fill=TEAL, width=3)
        self.text(draw, (267, 797), '其余腱路', 17)
        time = f"仿真时间 {row['t']:.2f} s"
        self.text(draw, (1030, 797), time, 17, MUTED, anchor='rt')

    def values(self, draw, entries):
        draw.line((1096, 296, 1536, 296), fill=LINE)
        draw.line((1096, 400, 1536, 400), fill=LINE)
        draw.line((1317, 314, 1317, 486), fill=LINE)
        for i, (label, value, unit) in enumerate(entries):
            x, y = (1096 if i % 2 == 0 else 1340), (314 if i < 2 else 419)
            self.text(draw, (x, y), label, 17, MUTED)
            self.text(draw, (x, y + 33), value, 34, GOLD if i == 0 else INK, True)
            offset = self.font(34, True).getlength(value) + 9
            self.text(draw, (x + offset, y + 46), unit, 17, MUTED)

    def plot(self, draw, area, x, series, title, labels, unit, xlabel, index=None, baseline=True):
        x0, y0, x1, y1 = area
        plot_left, plot_top, plot_right, plot_bottom = x0 + 48, y0 + 53, x1 - 9, y1 - 71
        low = min(float(np.min(s)) for s, _ in series)
        high = max(float(np.max(s)) for s, _ in series)
        if baseline:
            low = min(0., low)
        high = max(high, low + 1e-6)
        padded = (high - low) * .06
        low = low if baseline else low - padded
        high += padded

        def px(value):
            return plot_left + (plot_right - plot_left) * (value - x[0]) / (x[-1] - x[0])

        def py(value):
            return plot_bottom - (plot_bottom - plot_top) * (value - low) / (high - low)

        self.text(draw, (x0, y0), title, 20, INK, True)
        self.text(draw, (x1, y0 + 3), unit, 16, MUTED, anchor='rt')
        for value in np.linspace(low, high, 3):
            y = py(value)
            draw.line((plot_left, y, plot_right, y), fill=LINE)
            self.text(draw, (plot_left - 8, y), f'{value:.1f}', 13, MUTED, anchor='rm')
        for value in np.linspace(x[0], x[-1], 5):
            p = px(value)
            self.text(draw, (p, plot_bottom + 11), f'{value:.1f}', 13, MUTED, anchor='mt')
        self.text(draw, (plot_right, plot_bottom + 29), xlabel, 14, MUTED, anchor='rt')
        stop = len(x) - 1 if index is None else index
        for (series_values, color), label in zip(series, labels, strict=True):
            pts = [(px(a), py(b)) for a, b in zip(x, series_values, strict=True)]
            draw.line(pts, fill=LINE, width=2)
            if stop > 0:
                draw.line(pts[:stop+1], fill=color, width=3)
            if index is not None:
                p, q = pts[stop]
                draw.ellipse((p-4, q-4, p+4, q+4), fill=color)
            if label:
                draw.line((x0, y1-10, x0+19, y1-10), fill=color, width=3)
                self.text(draw, (x0 + 26, y1 - 18), label, 15, MUTED)
                x0 += 42 + int(self.font(15).getlength(label))
        if index is not None:
            p = px(x[index])
            draw.line((p, plot_top, p, plot_bottom), fill=MUTED, width=1)


def series(rows, key):
    return np.array([r[key] for r in rows])


def telemetry_panel(gfx, draw, chapter, data, index):
    rows = data['frames']
    row = rows[index]
    _, caption, details = SCENES[chapter]
    gfx.text(draw, (1096, 164), caption, 26, INK, True)
    for j, line in enumerate(details):
        gfx.text(draw, (1096, 220 + j * 32), line, 20, MUTED)
    labels = ('中节 J2', '末节 J1')
    chart, unit = '食指被动关节角', '°'
    values = [(np.array([r['angle_deg'][name] for r in rows]), color)
              for name, color in zip(('FF2', 'FF1'), (TEAL, LILAC), strict=True)]
    if chapter == 'actuation':
        metrics = [('收线位移', f"{row['spool_mm']:.1f}", 'mm'),
                   ('食指屈肌腱长', f"{row['route_mm']:.1f}", 'mm'),
                   ('腕孔前张力', f"{row['load_in_n']:.2f}", 'N'),
                   ('腕孔后张力', f"{row['load_out_n']:.2f}", 'N')]
        notes = ('收线量按两节目标角之和换算，', 'Newton 在每个子步求解腱力和指节响应。')
    elif chapter == 'sweep':
        delta = row['bridge_mm'] - rows[0]['bridge_mm']
        metrics = [('收线位移', f"{row['spool_mm']:.1f}", 'mm'),
                   ('跨腕腱长变化', f'{delta:+.2f}', 'mm'),
                   ('腕孔处包角', f"{row['bend_deg']:.1f}", '°'),
                   ('导向孔合力（推算）', f"{row['reaction_n']:.2f}", 'N')]
        chart, unit, labels = '腕孔两侧绳段张力', 'N', ('腕孔前', '腕孔后')
        values = [(series(rows, 'load_in_n'), GOLD), (series(rows, 'load_out_n'), TEAL)]
        notes = ('孔前与孔后的张力沿绳方向求和，', '得到导向孔承受的三维合力。')
    else:
        pad_loads = np.array([max(math.hypot(*pad['force_n']) for pad in r['pad_wrenches_world'].values())
                              for r in rows]) * 1000
        metrics = [('指垫最大合力', f'{pad_loads[index]:.1f}', 'mN'),
                   ('接触面片记录', f"{row['contact_faces']}", '个'),
                   ('腕孔后张力', f"{row['load_out_n']:.2f}", 'N'),
                   ('自碰撞接触点', f"{row['self_contacts']}", '个')]
        chart, unit, labels = '手部接触合力', 'mN', ('各指垫中最大值',)
        values = [(pad_loads, TEAL)]
        notes = ('每个指垫的接触力和力矩可单独记录。', '面片数用于观察分布接触。')
    gfx.values(draw, metrics)
    gfx.plot(draw, (1096, 515, 1535, 748), series(rows, 't'), values, chart, labels, unit, '仿真时间 (s)', index)
    for j, line in enumerate(notes):
        gfx.text(draw, (1096, 772 + j * 24), line, 17, MUTED)


def summary_panel(gfx, draw, data):
    gfx.text(draw, (1096, 167), '从同一段仿真读取', 27, INK, True)
    items = [
        ('控制量', ('收放线位移、关节目标', '查看命令在哪个位置进入传动。')),
        ('几何量', ('路径长度、包角、腕部力臂', '查看转腕如何改变传动比。')),
        ('动力学量', ('分段张力、导向孔合力、指节角', '查看松弛、传力和弯曲程度。')),
        ('接触量', ('接触面片、指垫力与力矩', '查看接触区域与产生的反力。')),
    ]
    for j, (label, lines) in enumerate(items):
        y = 233 + 125 * j
        draw.line((1096, y-14, 1536, y-14), fill=LINE)
        gfx.text(draw, (1096, y), label, 17, GOLD, True)
        gfx.text(draw, (1096, y+30), lines[0], 23, INK, True)
        gfx.text(draw, (1096, y+65), lines[1], 18, MUTED)
    gfx.text(draw, (1096, 770), '孔位与摩擦参数为实验设定。', 17, MUTED)
    gfx.text(draw, (1096, 797), '导向孔合力可用于设计传感器量程。', 17, MUTED)

    scan = [(name, np.degrees(s['wrist_rad']), np.asarray(s['moment_arm_m_per_rad'])[:, 0] * 1000)
            for name, s in zip(('WR1', 'WR2'), data['scan'], strict=True)]
    name, angles, arms = max(scan, key=lambda s: np.ptp(s[2]))
    draw.rounded_rectangle((59, 532, 516, 805), radius=9, fill=BG, outline=LINE)
    gfx.plot(draw, (78, 554, 498, 773), angles, [(arms, GOLD)],
             '食指屈肌几何力臂 −dL/dq', (f'{name} 单轴几何扫描',), 'mm/rad', '腕角 (°)', baseline=False)
    gfx.text(draw, (78, 779), '其他关节保持在中立位', 15, MUTED)


def draw_frame(gfx, chapter, all_data, raw, index):
    key = 'sweep' if chapter == 'summary' else chapter
    data = all_data[key]
    image = Image.new('RGB', FILM, BG)
    with Image.open(raw / key / f'{index:04d}.jpg') as render:
        image.paste(render, VIEW[:2])
    draw = ImageDraw.Draw(image)
    draw.rectangle(PANEL, fill=SURFACE, outline=LINE, width=1)
    heading = '原生空间腱能提供哪些观测量' if chapter == 'summary' else SCENES[chapter][0]
    gfx.header(draw, heading, data['solver'])
    if chapter == 'summary':
        summary_panel(gfx, draw, data)
    else:
        gfx.scene_frame(draw, chapter, data['frames'][index])
        telemetry_panel(gfx, draw, chapter, data, index)
    gfx.footer(draw, all_data, chapter)
    return image


def locate_font(file):
    return Path('/usr/share/fonts/opentype/noto') / file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path, default=OUTPUT / 'raw')
    ap.add_argument('--output', type=Path, default=OUTPUT)
    ap.add_argument('--font', type=Path, default=locate_font('NotoSansCJK-Regular.ttc'))
    ap.add_argument('--bold-font', type=Path, default=locate_font('NotoSansCJK-Bold.ttc'))
    ap.add_argument('--without-contact', action='store_true')
    args = ap.parse_args()
    chapters = ['actuation', 'sweep'] if args.without_contact else list(SCENES)
    all_data = {name: json.loads((args.raw / name / 'telemetry.json').read_text()) for name in chapters}
    args.output.mkdir(parents=True, exist_ok=True)
    gfx = Graphics(args.font, args.bold_font)
    video_path = args.output / 'flex2_tendon_principle_ovrtx.mp4'
    encoding = video_path.with_suffix('.partial.mp4')
    with imageio.get_writer(encoding, fps=FPS, codec='libx264', quality=8, macro_block_size=1,
                            pixelformat='yuv420p', ffmpeg_params=['-movflags', '+faststart']) as video:
        for chapter, data in all_data.items():
            n = len(data['frames'])
            speed = {'actuation': .68, 'sweep': .64, 'contact': .62}[chapter]
            indices = [0] * 38 + [min(n-1, round(i * speed)) for i in range(round(n / speed))] + [n-1] * 22
            previous = None
            for index in indices:
                if index != previous:
                    frame = np.asarray(draw_frame(gfx, chapter, all_data, args.raw, index))
                    previous = index
                video.append_data(frame)
        sweep = all_data['sweep']['frames']
        index = max(range(len(sweep)), key=lambda i: sweep[i]['load_out_n'])
        frame = np.asarray(draw_frame(gfx, 'summary', all_data, args.raw, index))
        for _ in range(5 * FPS):
            video.append_data(frame)
    encoding.replace(video_path)
    actuation = all_data['actuation']['frames']
    index = max(range(len(actuation)), key=lambda i: actuation[i]['angle_deg']['FF2'])
    draw_frame(gfx, 'actuation', all_data, args.raw, index).save(args.output / 'flex2_tendon_principle.png')
    (args.output / 'flex2_tendon_principle_telemetry.json').write_text(json.dumps(all_data, separators=(',', ':')) + '\n')
    print(f'Saved {video_path}')


if __name__ == '__main__':
    main()
