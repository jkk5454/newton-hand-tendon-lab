"""Quantitative comparison of recorded simulations, with exportable plots."""
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.runtime/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,PASSIVE,FINGERS
from trajectory import reference_path

OUT=ROOT/'outputs'
TAGS=('isaacsim_vbd_bowden_on','isaacsim_xpbd_bowden_on','isaacsim_vbd_bowden_off','isaacsim_vbd_none_on')
LABELS=('VBD + compensation','XPBD + compensation','VBD, uncompensated','VBD, transmission removed')
COLORS=('#2463a5','#2c8061','#b56a22','#777777')


def inspect(path,expected_frames=None):
    data=json.loads(path.read_text());rows=data['history'];q=np.array([r['q'] for r in rows]);t=np.array([r['t'] for r in rows])
    assert len(rows)==data['frames'] and np.isfinite(q).all()
    if expected_frames is not None:assert data['frames']==expected_frames,(path.name,data['frames'])
    assert data.get('completed',True),path
    passive=[data['names'].index(n) for n in PASSIVE]
    ref=np.array([r['reference_q'] for r in rows]);error=np.degrees(q-ref)
    gaps=np.array([r['joint_gap_m'] for r in rows]);assert gaps.max()<.002
    assert data['mimic_constraints']==0 and data['native_tendons']==0
    if data['drive']!='direct':
        assert data['direct_joint_count']==15 and data['passive_position_stiffness']==[0.]*8
    metrics={'frames':data['frames'],'duration_s':float(t[-1]),'all_joint_rmse_deg':float(np.sqrt(np.mean(error**2))),
        'passive_joint_rmse_deg':float(np.sqrt(np.mean(error[:,passive]**2))),
        'max_joint_gap_mm':float(gaps.max()*1000),
        'per_joint_rmse_deg':dict(zip(data['names'],np.sqrt(np.mean(error**2,axis=0)).tolist()))}
    coupling=np.array([q[:,data['names'].index(f+'2')]-q[:,data['names'].index(f+'1')] for f in FINGERS]).T
    metrics['max_coupling_deflection_deg']=float(np.max(np.abs(np.degrees(coupling))))
    if data['drive']=='bowden':
        tension=np.array([r['tension'] for r in rows]);joint_f=np.array([r['joint_f'] for r in rows])
        assert np.isfinite(tension).all() and tension.min()>=0 and tension.max()<=8+1e-6
        direct=[i for i in range(23) if i not in passive]
        assert np.all(joint_f[:,direct]==0)
        metrics['max_active_tendon_tension_N']=float(tension.max())
        desired=np.array([r['desired'] for r in rows])
        metrics['distal_tension_tracking_rmse_N']=float(np.sqrt(np.mean((tension-desired)**2)))
    if data['scene']=='gestures' and Path(data['reference']).stem=='isaacsim':
        metrics['reopened_passive_max_abs_deg']=float(np.max(np.abs(np.degrees(q[t>=19.5][:,passive])))) if t[-1]>=19.5 else None
        closed=(t>=4.5)&(t<=5.5)
        if closed.any():metrics['fist_passive_mean_deg']=dict(zip(PASSIVE,np.degrees(q[closed][:,passive]).mean(0).tolist()))
    elif data['scene']=='grasp':
        counts=np.array([r['hydro']['contact_count'] for r in rows]);assert counts.max()>0
        metrics['max_contact_faces']=int(counts.max())
        metrics['max_contact_force_N']=max(r['hydro']['max_body_force_N'] for r in rows)
        metrics['max_group_force_N']=np.array([r['group_force_N'] for r in rows]).max(0).tolist()
        metrics['last_group_force_N']=rows[-1]['group_force_N']
        metrics['object_displacement_max_mm']=float(np.linalg.norm(np.array([r['object_position'] for r in rows])-[.045,.025,.315],axis=1).max()*1000)
        if 'grasp_strength' in rows[-1]:
            metrics['last_grasp_strength']=rows[-1]['grasp_strength']
            metrics['frames_with_any_frozen_finger']=sum(any(v>=0 for v in r['frozen_strength']) for r in rows)
    metrics['pass']=True
    return data,metrics


def main():
    data=[];report={'gestures':{}}
    for tag in TAGS:
        d,m=inspect(OUT/f'{tag}.json',600);data.append(d);report['gestures'][tag]=m
    assert report['gestures'][TAGS[0]]['passive_joint_rmse_deg']<1.5
    assert report['gestures'][TAGS[1]]['passive_joint_rmse_deg']<3
    assert report['gestures'][TAGS[0]]['passive_joint_rmse_deg']<report['gestures'][TAGS[2]]['passive_joint_rmse_deg']
    assert report['gestures'][TAGS[3]]['passive_joint_rmse_deg']>10
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    first=data[0];t=np.array([r['t'] for r in first['history']]);index=first['names'].index('FF2')
    official=np.degrees([r['reference_q'][index] for r in first['history']])
    axes[0,0].plot(t,official,color='black',ls='--',label='Official PhysX measured')
    for d,label,color in zip(data[:3],LABELS[:3],COLORS[:3]):
        axes[0,0].plot(t,np.degrees([r['q'][index] for r in d['history']]),color=color,label=label,lw=1.3)
    axes[0,0].set(title='Index PIP joint: actual trajectories',xlabel='Simulation time (s)',ylabel='FF2 angle (deg)')
    axes[0,0].legend(fontsize=8)
    for d,label,color in zip(data[:3],LABELS[:3],COLORS[:3]):
        ids=[d['names'].index(n) for n in PASSIVE]
        q=np.array([r['q'] for r in d['history']]);ref=np.array([r['reference_q'] for r in d['history']])
        error=np.sqrt(np.mean(np.degrees(q[:,ids]-ref[:,ids])**2,axis=1))
        axes[0,1].plot(t,error,label=label,color=color)
    axes[0,1].set(title='Eight tendon-driven joints: instantaneous RMSE',xlabel='Simulation time (s)',ylabel='RMSE against PhysX (deg)')
    axes[0,1].legend(fontsize=8)
    for d,label,color in zip((data[0],data[2]),(LABELS[0],LABELS[2]),(COLORS[0],COLORS[2])):
        tension=np.array([r['tension'] for r in d['history']]);desired=np.array([r['desired'] for r in d['history']])
        error=np.sqrt(np.mean((tension-desired)**2,axis=1))
        axes[1,0].plot(t,error,label=label,color=color)
    axes[1,0].set(title='Distal tension tracking error across eight Bowden cables',xlabel='Simulation time (s)',ylabel='Tension RMSE (N)')
    axes[1,0].legend(fontsize=8)
    values=[report['gestures'][tag]['passive_joint_rmse_deg'] for tag in TAGS]
    axes[1,1].bar(np.arange(4),values,color=COLORS)
    for i,value in enumerate(values):axes[1,1].text(i,value+.3,f'{value:.2f}',ha='center')
    axes[1,1].set_xticks(range(4),['VBD\ncompensated','XPBD\ncompensated','VBD\nuncompensated','VBD\nno transmission'])
    axes[1,1].set(title='Full 20 s ablation comparison',xlabel='Solver / transmission',ylabel='Passive joint RMSE (deg)')
    fig.suptitle('Flex2: same vendor command trace, different transmission physics',fontsize=14)
    fig.savefig(OUT/'gesture_comparison.png',dpi=170);plt.close(fig)
    report['contact']={}
    for tag in ('grasp_vbd_bowden_on','grasp_vbd_bowden_on_force_stop','grasp_free'):
        path=OUT/f'{tag}.json'
        if path.exists():
            _,m=inspect(path,105);report['contact'][tag]=m
    grasp=json.loads((OUT/'grasp_vbd_bowden_on.json').read_text())
    official=np.load(reference_path('grasp'))
    fig,axes=plt.subplots(5,1,figsize=(11,10),sharex=True,layout='constrained')
    force=np.array([r['group_force_N'] for r in grasp['history']]);time=np.array([r['t'] for r in grasp['history']])
    for i,(ax,name) in enumerate(zip(axes,('Thumb','Index','Middle','Ring','Little'))):
        ax.plot(official['t'],official['group_force'][:,i],color='black',ls='--',label='Official Tacta/PhysX')
        ax.plot(time,force[:,i],color=COLORS[0],label='Newton Hydroelastic, replayed commands')
        feedback=OUT/'grasp_vbd_bowden_on_force_stop.json'
        if feedback.exists():
            fb=json.loads(feedback.read_text());ax.plot([r['t'] for r in fb['history']],np.array([r['group_force_N'] for r in fb['history']])[:,i],color=COLORS[1],label='Newton Hydroelastic, force-stop feedback')
        ax.set(title=name,ylabel='Group force (N)');ax.legend(fontsize=8,loc='upper right')
    axes[-1].set_xlabel('Simulation time (s)')
    fig.suptitle('Sphere contact: different materials / sensing models; forces are NOT calibrated equivalents',fontsize=12)
    fig.savefig(OUT/'contact_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,finger in zip(axes,('FF','LF')):
        for suffix,color in zip(('2','1'),COLORS[:2]):
            name=finger+suffix;oi=official['names'].tolist().index(name);ni=grasp['names'].index(name)
            ax.plot(official['t'],np.degrees(official['q'][:,oi]),color=color,ls='--',label=f'{name} official measured')
            ax.plot(time,np.degrees([r['q'][ni] for r in grasp['history']]),color=color,label=f'{name} Newton measured')
        ax.set(title='Index finger' if finger=='FF' else 'Little finger',xlabel='Simulation time (s)',ylabel='Joint angle (deg)')
        ax.legend(fontsize=8)
    fig.suptitle('Grasp difference: vendor state rewrites vs continuous elastic coupling',fontsize=13)
    fig.savefig(OUT/'grasp_pose_comparison.png',dpi=170);plt.close(fig)
    for tag in ('mujoco_v1_vbd_bowden_on','coupling_off'):
        path=OUT/f'{tag}.json'
        if path.exists():_,report[tag]=inspect(path)
    report['notes']=['RMSE compares measured simulated joint angles, not hardware.',
        'Contact forces use different geometries/materials/aggregation and are not calibrated equivalents.',
        'Grasp replay uses vendor master commands and the URDF mimic intent; vendor state rewrites leave distal joints far from that intent.',
        'The Newton port uses 15 direct drives, 8 Bowden cables and 8 passive differential cables.']
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:{a:round(b['passive_joint_rmse_deg'],4) for a,b in v.items()} for k,v in report.items() if k=='gestures'},indent=2))


if __name__=='__main__':main()
