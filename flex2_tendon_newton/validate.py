"""Audit completed simulations, original assets, and delivered video frames."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from common import ROOT
from compare import inspect,TAGS
from trajectory import reference_path


def main():
    out=ROOT/'outputs';report={}
    manifest=json.loads((ROOT/'provenance.json').read_text());archives=[]
    for release in manifest['releases']:
        archive=ROOT/'vendor/archives'/release['url'].split('/')[-1]
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==release['sha256']
        count=0
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if entry.is_dir():continue
                extracted=ROOT/'vendor'/release['tag']/entry.filename
                assert extracted.is_file(),extracted
                assert hashlib.sha256(extracted.read_bytes()).digest()==hashlib.sha256(z.read(entry)).digest(),extracted
                count+=1
        archives.append({'tag':release['tag'],'sha256_verified':True,'original_files_unchanged':count})
    report['assets']=archives
    report['official']={}
    for name in ('isaacsim','mujoco_v1','mujoco_demo','grasp'):
        d=np.load(reference_path(name))
        assert d['q'].shape[1]==23 and np.isfinite(d['q']).all() and np.isfinite(d['target']).all()
        assert np.all(np.diff(d['t'])>0)
        report['official'][name]={'steps':len(d['t']),'duration_s':float(d['t'][-1]),'finite':True}
    report['checks']={}
    for name in ('model_check','transmission_check','grasp_control_check'):
        d=json.loads((out/f'{name}.json').read_text());assert d['pass']
        report['checks'][name]=True
    report['simulations']={}
    cases={**dict.fromkeys(TAGS,600),'mujoco_v1_vbd_bowden_on':687,'coupling_off':180,
        'grasp_vbd_bowden_on':105,'grasp_vbd_bowden_on_force_stop':105,'grasp_free':105}
    for name,frames in cases.items():
        d,m=inspect(out/f'{name}.json',frames)
        if d['scene']=='grasp':
            assert m['max_contact_faces']<16384
            assert np.isfinite([r['pad_force_N'] for r in d['history']]).all()
            assert len(d['contact_modules'])==15
        report['simulations'][name]=m
    feedback=report['simulations']['grasp_vbd_bowden_on_force_stop']
    assert feedback['frames_with_any_frozen_finger']>0
    assert report['simulations']['grasp_free']['object_displacement_max_mm']>.1
    assert report['simulations']['grasp_vbd_bowden_on']['object_displacement_max_mm']<.001
    report['videos']={}
    videos={'flex2_official_isaacsim_ovrtx':600,'flex2_tendon_ovrtx':600,'flex2_comparison_ovrtx':600,
            'flex2_grasp_ovrtx':105,'flex2_grasp_feedback_ovrtx':105}
    for name,frames in videos.items():
        reader=imageio.get_reader(out/f'{name}.mp4')
        assert reader.count_frames()==frames
        first=reader.get_data(0);middle=reader.get_data(min(frames-1,119));last=reader.get_data(frames-1)
        assert first.std()>10 and last.std()>10
        delta=float(np.abs(first.astype(float)-middle.astype(float)).mean())
        assert delta>.1,(name,delta)
        report['videos'][name]={'frames':frames,'fps':reader.get_meta_data()['fps'],
                               'shape':list(first.shape),'motion_pixel_mean_abs_change':delta}
        reader.close()
    for name in ('flex2_official_isaacsim_ovrtx','flex2_tendon_ovrtx'):
        meta=json.loads((out/f'{name}.render.json').read_text())
        assert meta['measured_q_replay'] and not meta['physics_resimulation']
        assert meta['rendering']['renderer']=='OVRTX'
    commit=subprocess.check_output(['git','-C',str(ROOT.parent/'newton'),'rev-parse','HEAD'],text=True).strip()
    assert commit==manifest['newton_commit']
    report['newton_commit']=commit
    report['pass']=True
    report['scope']='Reproduction and numerical/structural checks; not hardware or tactile-force calibration.'
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'pass':True,'original_archives':len(archives),'simulations':len(cases),'videos':len(videos)}))


if __name__=='__main__':main()
