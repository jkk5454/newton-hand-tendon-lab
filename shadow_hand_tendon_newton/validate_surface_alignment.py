"""Validate the actual surface-mesh contact runs and OVRTX deliverables."""
import json
import imageio.v2 as imageio
import numpy as np
from contact_geometry import ROOT
from validate_contact_bowden import inspect


def main():
    out=ROOT/'outputs/surface_alignment'
    geometry=json.loads((out/'geometry_check.json').read_text())
    assert geometry['pass'] and geometry['original_assets_unchanged']
    report={'geometry':geometry,'simulations':{}}
    for tag in ('xpbd_bowden_on_hydro','vbd_hydro','vbd_bowden_on_hydro_ovrtx'):
        data=json.loads((out/f'{tag}.json').read_text())
        assert data['contact']['geometry']=='surface'
        surfaces=data['contact']['surface_meshes']
        assert len(surfaces)==5 and all(s['watertight'] and s['surface_offset_m']==0 for s in surfaces)
        report['simulations'][tag]=inspect(tag,out)
    default=json.loads((out/'default_view/vbd_bowden_on_hydro_ovrtx.json').read_text())
    assert not default['contact']['show_contact_shapes'] and default['contact']['geometry']=='surface'
    assert default['rendering']['renderer']=='OVRTX'
    reader=imageio.get_reader(out/'grasp_surface_ovrtx.mp4')
    try:
        assert reader.count_frames()==210
        first,last=reader.get_data(0),reader.get_data(89)
        change=float(np.abs(first.astype(float)-last.astype(float)).mean())
        assert change>1
        report['video']={'frames':210,'fps':reader.get_meta_data()['fps'],
            'renderer':'OVRTX','contact_geometry_visible':True,'motion_image_difference':change}
    finally:reader.close()
    for name in ('geometry_check','vbd_surface_ovrtx','xpbd_surface','native_surface','default_view'):
        log=(out/f'{name}.log').read_text().lower()
        assert all(bad not in log for bad in ('traceback','error:','overflowed','overflow:')),name
    report['pass']=True
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'pass':True,'simulations':report['simulations'],'video':report['video']},indent=2))


if __name__=='__main__':main()
