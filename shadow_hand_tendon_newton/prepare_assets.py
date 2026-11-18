"""Install the exact Shadow Hand USD payloads listed in provenance.json."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    manifest = json.loads((ROOT / 'provenance.json').read_text())
    asset_base = manifest['asset_origin'].rsplit('/', 1)[0]
    for relative, expected in manifest['asset_sha256'].items():
        path = ROOT / relative
        if path.is_file():
            if digest(path) != expected:
                raise ValueError(f'Shadow Hand asset SHA-256 mismatch for {path}')
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f'{asset_base}/{path.relative_to(ROOT / "assets").as_posix()}'
        with TemporaryDirectory(dir=path.parent) as temporary:
            downloaded = Path(temporary) / path.name
            with urlopen(url, timeout=60) as source, downloaded.open('wb') as output:
                shutil.copyfileobj(source, output)
            if digest(downloaded) != expected:
                raise ValueError(f'Shadow Hand asset SHA-256 mismatch for {url}')
            downloaded.replace(path)
    print('Verified the Shadow Hand USD assets.')


if __name__ == '__main__':
    main()
