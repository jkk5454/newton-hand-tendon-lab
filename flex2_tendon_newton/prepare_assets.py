"""Download pinned releases, verify hashes, and derive the no-mimic URDF."""
from pathlib import Path
import hashlib
import json
import os
from tempfile import TemporaryDirectory
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent
RELEASES=(
    ('sim-assets-v1.0.0','Flex2.Xynova_Hand_Urdf-V1.0.0.zip','32539d292cacd6f06bb51cbda26ac724db565dc1083b657d0e041a20c2297684'),
    ('Demo-V1.1.0','Xynova_Hand_Flex2_Demo_V1.1.0.zip','c116141e7f47dd84ef2c311af09e746e70a30b944f11b619c7ec15b8953b3afd'),
)


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    manifest={'releases':[]}
    vendor=ROOT/'vendor';(vendor/'archives').mkdir(parents=True,exist_ok=True)
    for tag,name,digest in RELEASES:
        path=vendor/'archives'/name
        url=f'https://github.com/xynova-tech/Flex2/releases/download/{tag}/{name}'
        if not path.exists():
            with TemporaryDirectory(dir=path.parent) as temporary:
                downloaded = Path(temporary) / name
                urllib.request.urlretrieve(url, downloaded)
                if digest_file(downloaded) != digest:
                    raise ValueError(f'Flex2 archive SHA-256 mismatch for {name}')
                downloaded.replace(path)
        elif digest_file(path) != digest:
            raise ValueError(f'Flex2 archive SHA-256 mismatch for {path}')
        if not (vendor/tag).exists():
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    if not (vendor/tag/info.filename).resolve().is_relative_to((vendor/tag).resolve()):
                        raise ValueError('Archive path escapes extraction root')
                archive.extractall(vendor/tag)
        manifest['releases'].append({'tag':tag,'url':url,'sha256':digest,'bytes':path.stat().st_size})
    assets=vendor/'sim-assets-v1.0.0/xynova_hand_flex2_description'
    source=assets/'urdf/xynova_flex2_right.urdf';root=ET.parse(source).getroot();removed=[]
    for joint in root.findall('joint'):
        for mimic in joint.findall('mimic'):
            removed.append({'slave':joint.get('name'),**mimic.attrib});joint.remove(mimic)
    output_dir = ROOT / 'assets'
    for mesh in root.findall('.//mesh'):
        relative=mesh.get('filename').split('package://xynova_flex2/')[-1]
        mesh.set('filename', os.path.relpath(assets / relative, output_dir))
    output_dir.mkdir(exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_dir / 'flex2_right_no_mimic.urdf', encoding='utf-8', xml_declaration=True)
    manifest['source_urdf_sha256']=digest_file(source)
    manifest['derived_urdf_changes']=['resolve mesh paths','remove four mimic elements']
    manifest['removed_mimics']=removed
    manifest['newton_commit']='5e514c6022df1d97cf18d9ae2b665bd055b5241f'
    manifest['ported_pipeline_source']='../shadow_hand_tendon_newton'
    manifest['hardware_parameters_identified']=False
    (ROOT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Verified both release archives; generated assets/flex2_right_no_mimic.urdf')


if __name__=='__main__':main()
