"""Download missing ReCanvas weights from their publishers. Never overwrite an existing file."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def resources():
    for line in (ROOT / '.github/model-assets.sha256').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        sha, name = line.split('*', 1)
        yield name, sha.strip().lower(), 'https://github.com/Cec1c/Aletheia-Lens/releases/download/models-v1/' + Path(name).name
    card = json.loads((ROOT / 'models/lama/provenance.json').read_text(encoding='utf-8-sig'))
    yield 'models/lama/lama-manga.onnx', card['sha256'], (
        'https://huggingface.co/mayocream/lama-manga-onnx/resolve/' + card['revision'] + '/lama-manga.onnx')
    yield ('models/anime/animevideov3.onnx', '139f166bd2b955c7d4cd31ca2616eb97dacc4365c1c315d880735ce72a0663d9',
           'https://huggingface.co/Tomoali/realesr-animevideov3-onnx/resolve/'
           '903f497f80951d432ca187d50d4df7ccddf822bb/animevideov3_nchw_256x256_fp32.onnx')
    yield 'models/deepcreampy/bar.onnx', 'ba32b5abe0303cd452c466516c2f88f3cbf0337b34867470dbdf4ffa6ec55b2a', None
    yield 'models/deepcreampy/mosaic.onnx', '339503f625ad0aea902b5acd4adc491741e53235e47b6c4ddd77aa3cc1d351f2', None


def verify(path, sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'SHA-256 mismatch. Expected {sha}. Keep the current file separately and retry.')


def prepare(name, sha, url, check):
    target = ROOT / name
    if target.exists():
        verify(target, sha)
        return
    if not url:
        raise FileNotFoundError('Missing repository asset. Restore from the ReCanvas source archive.')
    if check:
        raise FileNotFoundError('Missing file. Run without --check.')
    print('Downloading', name, flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        tmp = Path(directory) / 'download'
        with urlopen(Request(url, headers={'User-Agent': 'ReCanvas-Setup'}), timeout=90) as response, tmp.open('xb') as f:
            shutil.copyfileobj(response, f, length=1024*1024)
        verify(tmp, sha)
        # Hard-link the verified temporary file without replacing any existing destination.
        try:
            target.hardlink_to(tmp)
        except FileExistsError:
            verify(target, sha)
        except OSError:
            with target.open('xb') as out, tmp.open('rb') as src:
                shutil.copyfileobj(src, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify local files only, without network access.')
    args = parser.parse_args()
    failed = False
    for name, sha, url in resources():
        try:
            prepare(name, sha, url, args.check)
            print('OK', name)
        except (OSError, ValueError) as error:
            failed = True
            print('ERROR', name, error, url or '', file=sys.stderr)
    if not all((ROOT/'tools/7zip'/name).is_file() for name in ('7z.dll', '7z.exe')):
        print('Optional RAR/CBR support requires 7-Zip. See README_RESTORE.md.')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
