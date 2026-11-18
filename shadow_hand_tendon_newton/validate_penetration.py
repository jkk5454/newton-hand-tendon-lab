"""Validate independent visual-surface depth, collision coverage and video."""
import hashlib
import json
import imageio.v2 as imageio
import numpy as np
from contact_geometry import ROOT
from validate_contact_bowden import inspect


def main():
    out=ROOT/'outputs/penetration_fix'
    report={'simulations':{}}
    required={'rh_palm'}|{f'rh_{f}{s}' for f in ('ff','mf','rf','lf','th') for s in ('proximal','middle','distal')}
    for tag in ('vbd_bowden_on_hydro_ovrtx','xpbd_bowden_on_hydro','vbd_hydro'):
        d=json.loads((out/f'{tag}.json').read_text());stats=inspect(tag,out);rows=d['history']
        assert d['contact']['response']=='backed'
        assert required<=set(d['contact']['rigid_contact_bodies'])
        assert d['contact']['skin_compression_m']==.00025
        assert max(r['rigid_backing']['contact_count'] for r in rows)>0
        names=rows[0]['penetration']['by_body_mm']
        depths={name:max(r['penetration']['by_body_mm'][name] for r in rows) for name in names}
        assert all(np.isfinite(list(r['penetration']['by_body_mm'].values())).all() for r in rows)
        distal=max(v for n,v in depths.items() if n.endswith('distal'))
        structural=max(v for n,v in depths.items() if not n.endswith('distal'))
        assert distal<.5 and structural<.2,(tag,distal,structural)
        assert rows[-1]['penetration']['max_mm']<.05
        stats.update(max_distal_penetration_mm=distal,max_structural_penetration_mm=structural,
            max_visual_penetration_mm=max(depths.values()),body_max_mm=depths,
            max_rigid_contacts=max(r['rigid_backing']['contact_count'] for r in rows),
            visual_surface_samples=rows[0]['penetration']['sample_count'],
            pose_source='actual simulated body poses, not reconstructed FK')
        report['simulations'][tag]=stats
    previous=json.loads((out/'previous_penetration.json').read_text())
    report['previous_max_mm']=previous['max_mm']
    report['previous_pose_source']=previous['pose_source']
    assert previous['max_mm']>10
    reader=imageio.get_reader(out/'grasp_backed_ovrtx.mp4')
    try:
        assert reader.count_frames()==210
        first,closed=reader.get_data(0),reader.get_data(89)
        assert first.std()>10 and np.abs(first.astype(float)-closed.astype(float)).mean()>1
        report['video']={'frames':210,'fps':reader.get_meta_data()['fps'],'renderer':'OVRTX'}
    finally:reader.close()
    for name in ('vbd_ovrtx','xpbd','native'):
        log=(out/f'{name}.log').read_text().lower()
        assert all(s not in log for s in ('traceback','error:','overflowed','overflow:'))
    for path,sha in json.loads((ROOT/'provenance.json').read_text())['asset_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha
    report['original_assets_unchanged']=True
    report['limits']='Finite-stiffness contact; <=2 mm visual mesh surface sampling, not a mathematical zero-intersection guarantee; self-collision remains disabled.'
    report['pass']=True
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({tag:{k:v for k,v in stats.items() if k not in ('body_max_mm',)} for tag,stats in report['simulations'].items()},indent=2))


if __name__=='__main__':main()
