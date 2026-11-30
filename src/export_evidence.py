import argparse
import base64
import hashlib
import json
from pathlib import Path
import zipfile


def export(root, out, tag):
    if not tag.isalnum():
        raise ValueError('export tag must be alphanumeric')
    root, out = Path(root), Path(out)
    paths = [out/(tag+suffix) for suffix in ('.zip', '.txt', '.json')]
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    out.mkdir(parents=True, exist_ok=True)
    zip_path, txt_path, meta_path = paths
    # Exclusive opens also protect against collisions after the preflight.
    with zipfile.ZipFile(zip_path, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as arc:
        for file in sorted((root/'results').rglob('*')):
            if not file.is_file() or file.suffix not in ('.json', '.csv', '.log', '.status'):
                continue
            arc.write(file, file.relative_to(root))
    blob = zip_path.read_bytes(); enc = base64.b64encode(blob).decode('ascii'); chunk = 3000
    with txt_path.open('x', encoding='ascii', newline='\n') as f:
        for i,n in enumerate(range(0, len(enc), chunk)):
            f.write(f'E7PART{i:06d}:{enc[n:n+chunk]}\n')
    info = dict(size=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                lines=(len(enc)+chunk-1)//chunk, chunk=chunk)
    with meta_path.open('x') as f:
        json.dump(info, f)
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('tag')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); print(json.dumps(export(args.root, args.output, args.tag)))
