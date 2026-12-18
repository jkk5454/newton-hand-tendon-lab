"""Validate the parameter sweeps and write the compact six-section report data."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'wrist_tendon_lab/outputs/parameter_study'
HANDS = {'shadow':'Shadow Hand', 'flex2':'Xynova Flex2'}


def load(hand, section):
    return json.loads((OUT/f'{hand}_{section}.json').read_text())


def y(rows, key):
    return np.asarray([x[key] for x in rows])


def line(label, rows, key, idx=None, x='t'):
    values = y(rows, key)
    if idx is not None:
        values = values[:,idx]
    return {'label':label, 'x':np.round(y(rows,x),5).tolist(), 'y':np.round(values,5).tolist()}


def graph(title, xlabel, ylabel, *series):
    return dict(title=title, xlabel=xlabel, ylabel=ylabel, series=list(series))


def stat(label, value, unit=''):
    return dict(label=label, value=value, unit=unit)


def slack(native):
    cases = [(n,native[f'slack_{n}']['frames']) for n in (0,7,14)]
    onsets = []
    for n, rows in cases:
        assert np.min(y(rows,'tension_out_N')) >= 0.
        onsets.append(next(r['travel_mm'] for r in rows if r['tension_out_N']>.015))
    assert onsets[0] < onsets[1] < onsets[2] and onsets[2]-onsets[0]>11
    return dict(stats=[stat(f'{n} mm 余绳起拉行程', round(s,2), 'mm') for (n,_),s in zip(cases,onsets,strict=True)],
        charts=[graph('同一收线指令下的孔后张力','仿真时间 (s)','张力 (N)',
                *(line(f'余绳 {n} mm', frames, 'tension_out_N') for n,frames in cases)),
                graph('越过余绳后中节开始明显屈曲','仿真时间 (s)','PIP 角度 (°)',
                *(line(f'余绳 {n} mm', frames, 'joint_deg',2) for n,frames in cases))])


def adaptation(loaded,bowden):
    if any(c.get('model') != 'bowden_two_span_v2' for c in (loaded['load_low'], loaded['load_high'], bowden['free_3'])):
        raise ValueError('Regenerate bowden and loaded data with tendon_experiments.py')
    free = bowden['free_3']['frames']
    stop = bowden['stop_3']['frames']
    low = loaded['load_low']['frames']
    high = loaded['load_high']['frames']
    for rows,limit in ((low,.06),(high,3.)):
        assert np.max(y(rows,'tension_N')) <= limit + 1e-7
        assert np.max(np.abs(y(rows,'tau_mNm')) - y(rows,'tau_bound_mNm')) < 1e-5
        assert np.max(y(rows,'map_error_mNm')) < 1e-5
        assert np.max(y(rows,'fd_error_mm')) < .2
        assert not np.any(y(rows,'direct_input_Nm'))
        assert np.max(y(rows,'angles_deg')[:,0]) < 11
    free_angle = y(free,'angles_deg').max(axis=0)
    stop_angle = y(stop,'angles_deg').max(axis=0)
    low_tip, high_tip = (round(y(x,'angles_deg')[:,1].max(),1) for x in (low,high))
    assert high_tip-low_tip>15, (low_tip,high_tip)
    return dict(stats=[stat('无止挡 PIP / DIP 峰值',f'{free_angle[0]:.1f} / {free_angle[1]:.1f}','°'),
        stat('有止挡 PIP / DIP 峰值',f'{stop_angle[0]:.1f} / {stop_angle[1]:.1f}','°'),
        stat('有负载 DIP 峰值 · 0.06 / 3 N',f'{low_tip} / {high_tip}','°'),
        stat('带载 DIP 腱力矩峰值 · 0.06 / 3 N',
             f'{np.max(np.abs(y(low,"tau_mNm")[:,1])):.2f} / {np.max(np.abs(y(high,"tau_mNm")[:,1])):.2f}', 'mN·m')],
        charts=[graph('PIP 止挡下，腱力继续作用于 DIP','仿真时间 (s)','角度 (°)',
                line('PIP · 无止挡',free,'angles_deg',0), line('DIP · 无止挡',free,'angles_deg',1),
                line('PIP · 10° 止挡',stop,'angles_deg',0),line('DIP · 10° 止挡',stop,'angles_deg',1)),
                graph('同一末节弹性负载下的张力上限对照','仿真时间 (s)','带载 DIP 角度 (°)',
                line('腱张力上限 0.06 N',low,'angles_deg',1),line('腱张力上限 3 N',high,'angles_deg',1)),
                graph('两指节的腱驱力矩和末节反向负载','仿真时间 (s)','力矩 (mN·m)',
                line('腱力至 PIP · 3 N 档',high,'tau_mNm',0),line('腱力至 DIP · 3 N 档',high,'tau_mNm',1),
                line('DIP 弹簧负载幅值 · 3 N 档',high,'opposing_load_mNm'))])


def bowden_study(d):
    cases = [('base','μ=.035, θ=1.5'), ('high_mu','μ=.55, θ=1.5'),
             ('high_wrap','μ=.035, θ=6'), ('high_bend','μ=.55, θ=6')]
    vals = []
    for case, name in cases:
        v = d[case]
        if v.get('model') != 'bowden_two_span_v2':
            raise ValueError('Regenerate bowden and loaded data with tendon_experiments.py')
        rows, p = v['frames'], v['params']
        proximal = y(rows,'proximal_N')
        distal = y(rows,'tension_N')[:,0]
        x = y(rows,'travel_play_mm')
        ds = np.diff(y(rows,'guide_mm'), prepend=rows[0]['guide_mm'])
        r = np.exp(-p['mu']*p['wrap'])  # fixed posture, wrap_gain = 0
        assert np.min(distal-r*proximal) >= -2e-5 and np.min(proximal-r*distal) >= -2e-5
        loaded = (proximal>.001) & (distal>.001)
        pull, release = loaded & (ds>1e-6), loaded & (ds < -1e-6)
        assert pull.any() and release.any(), case
        forward = distal[pull]/proximal[pull]
        reverse = distal[release]/proximal[release]
        np.testing.assert_allclose(forward, r, rtol=2e-4)
        np.testing.assert_allclose(reverse, 1/r, rtol=2e-4)
        assert max(proximal[0],proximal[-1],distal[0],distal[-1]) < 1e-5
        work = np.sum(.5*(proximal[:-1]+proximal[1:])*np.diff(x))
        assert work > 0, (case, work)
        vals.append(stat('收线滑动 · '+name, round(np.median(forward)*100,2),'%'))
        if case == 'high_mu':
            example = rows
            extra = [stat('反向滑动 · μ=.55, θ=1.5',round(np.median(reverse)*100,2),'%'),
                     stat('入口循环功 · μ=.55, θ=1.5',round(work,2),'mJ')]
    return dict(stats=vals+extra, charts=[
        graph('各包角和摩擦条件的远端张力','仿真时间 (s)','远端张力 (N)',
              *(line(n,d[k]['frames'],'tension_N',0) for k,n in cases)),
        graph('收放线双端张力 · μ=.55, θ=1.5','入口行程 (mm)','张力 (N)',
              line('入口',example,'proximal_N',x='travel_play_mm'),
              line('出口',example,'tension_N',0,x='travel_play_mm')),
        graph('回差对起拉行程的影响','电机行程 (mm)','入口行程 (mm)',
              *(line(n,d[k]['frames'],'travel_play_mm',x='motor_mm')
                for k,n in [('base','半宽 0.15 mm'),('play','半宽 4.5 mm')])),
        graph('Dahl 摩擦对电机驱动力的影响','电机行程 (mm)','驱动力 (N)',
              *(line(n,d[k]['frames'],'motor_effort_N',x='motor_mm')
                for k,n in [('base','无电机摩擦'),('dahl','Dahl 力 1.1 N')]))])


def interface(a):
    assert a['rejected_passive_position']
    assert a['mixed']['target']==7 and a['mixed']['dof']==6
    assert np.count_nonzero(a['force'])==1
    return dict(stats=[stat('腕目标坐标槽',a['wrist']['target']),stat('食指中节力矩 DOF 槽',a['finger']['dof']),
                      stat('混合关节模型 · 位置 / 力矩槽','7 / 6'),stat('被动关节位置命令','已拒绝')],
                charts=[], index=a)


def hydro_study(d):
    r = sorted(d['resolutions'],key=int)
    coarse, fine = (d['resolutions'][k] for k in r)
    assert fine[2]['area_mm2']>fine[0]['area_mm2'] and fine[2]['patch_faces']>100
    assert fine[3]['solver_rows']<fine[2]['solver_rows']
    return dict(stats=[stat(f'SDF {r[0]} / {r[1]} 的面积',f'{coarse[2]["area_mm2"]:.2f} / {fine[2]["area_mm2"]:.2f}','mm²'),
                       stat('细网格完整受载三角面',fine[2]['patch_faces']),
                       stat('细网格全量 / 缩减接触记录',f'{fine[2]["solver_rows"]} / {fine[3]["solver_rows"]}'),
                       stat('细网格受载面积范围',f'{fine[0]["area_mm2"]:.2f} → {fine[2]["area_mm2"]:.2f}','mm²')],
        charts=[graph('三种名义压入量下的接触补片面积','探针名义压入 (mm)','受载面积 (mm²)',
                     line(f'SDF {r[0]}',coarse[:3],'area_mm2',x='depth_mm'),line(f'SDF {r[1]}',fine[:3],'area_mm2',x='depth_mm'))],
        resolution=r)


def wrist_study(native,released):
    cases = [('放松 30 mm',released['frames'])]+[(f'锁定 · {n:g} N 预紧',native[f'preload_{n:g}']['frames']) for n in (0.,.8,3.)]
    peaks = [np.abs(y(f,'wrist_tendon_mNm')).max(axis=0) for _,f in cases]
    errs = [np.abs(y(f,'joint_deg')[:,:2]-y(f,'target_deg')).max() for _,f in cases]
    pip_ranges = [np.ptp(y(frames,'joint_deg')[:,2]) for _,frames in cases]
    assert all(max(abs(y(frames,'travel_mm'))) < .005 for _,frames in cases)
    assert pip_ranges[-1] > pip_ranges[0]+20
    assert max(peaks[0])<.01*max(peaks[-1]) and max(peaks[-1])>max(peaks[1])*3
    return dict(stats=[stat(name,f'{p[0]:.2f} / {p[1]:.2f}','mN·m') for (name,_),p in zip(cases,peaks,strict=True)]+
                [stat('放松 / 3 N 锁定最大腕角误差',f'{errs[0]:.1f} / {errs[-1]:.1f}','°'),
                 stat('放松 / 3 N 锁定中节摆幅',f'{pip_ranges[0]:.1f} / {pip_ranges[-1]:.1f}','°')],
        charts=[graph('全部腱线对第一腕轴的合力矩','仿真时间 (s)','腕轴寄生力矩估计 (mN·m)',
                    *(line(name,frames,'wrist_tendon_mNm',0) for name,frames in cases)),
                graph('同一腕角命令下的实际角度','仿真时间 (s)','第一腕轴角度 (°)',
                    line('相同腕轴指令',cases[0][1],'target_deg',0),
                    *(line(name,frames,'joint_deg',0) for name,frames in (cases[0],cases[-1]))),
                graph('零收线行程时的腕指耦合','仿真时间 (s)','食指 PIP 角度 (°)',
                    *(line(name,frames,'joint_deg',2) for name,frames in cases))])


def pack():
    report = {}
    for h in HANDS:
        native, bd, hyd, load_cases, loose = (load(h,s) for s in ('native','bowden','hydro','loaded','released'))
        report[h] = dict(slack=slack(native), adaptation=adaptation(load_cases,bd), bowden=bowden_study(bd),
                         interface=interface(bd['index']), hydro=hydro_study(hyd), wrist=wrist_study(native,loose))
    return report


if __name__ == '__main__':
    report = pack()
    (OUT/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    print('Verified all six sections for both hands')
