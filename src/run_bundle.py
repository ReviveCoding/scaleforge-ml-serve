"""Freeze a local G2 checkout and execute its launchers against one results tree."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

from artifacts import save_new

WORK = Path(__file__).resolve().parents[1]
LAUNCHERS = {'cpu': 'cpu.sh', 'gpu': 'gpu.sh', 'diagnostic': 'diagnostic.sh',
             'parity': 'cpu_parity.sh', 'monitor': 'monitor.sh',
             'report': 'postprocess.sh', 'pilot': 'adapter_pilot.sh', 'cpu-pilot': 'cpu.sh'}


def inputs(root):
    paths = [root / name for name in LAUNCHERS.values()]
    if (root/'src/e8.py').is_file():
        from e8_contract import design_file
        design = design_file(root)
        paths.extend([design,root/'MODEL_POINTERS.json',root/'DATA_MANIFEST.json'])
        paths.extend(sorted((root/'tests').glob('*.py')))
        if design.name == 'experiment-design.json':
            paths.extend(sorted((root/'scripts').glob('*.py')))
    for folder, pattern in [('src', '*.py'), ('analysis', '*.py'), ('data', '*.json')]:
        paths.extend(sorted((root / folder).glob(pattern)))
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def source_revision(root):
    if (root / '.git').exists():
        git = ['git', '--no-optional-locks', '-C', str(root)]
        head = subprocess.check_output(git + ['rev-parse', '--verify', 'HEAD'], text=True).strip()
        branch = subprocess.check_output(git + ['branch', '--show-current'], text=True).strip()
        return head, branch
    stamp = root / 'archive-commit.txt'
    if stamp.is_file():
        head = stamp.read_text(encoding='ascii').strip()
        if re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', head):
            return head, ''
    raise ValueError('Cannot identify this source. Use a release ZIP or clone the Git bundle.')


def initialize(root, *, e8_job=None):
    if os.path.lexists(root):
        raise FileExistsError(root)
    head, branch = source_revision(WORK)
    hashes = inputs(WORK)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / 'snapshot'
        stage.mkdir()
        for name in hashes:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(WORK / name, target)
        if inputs(stage) != hashes:
            raise ValueError('source changed during snapshot')
        (stage / 'results').mkdir()
        manifest = dict(schema=1, bundle_id=uuid4().hex, source=str(WORK),
                        inputs=hashes, head=head, branch=branch)
        if e8_job is not None:
            from e8_contract import digest
            save_new(stage / 'e8-job.json', e8_job)
            manifest['e8_job_digest'] = digest(e8_job)
        save_new(stage / 'bundle.json', manifest)
        # Claim an unused destination before publishing the complete directory.
        root.mkdir()
        try:
            stage.replace(root)
        except OSError:
            root.rmdir()
            raise


def launch(stage, root):
    manifest = json.loads((root / 'bundle.json').read_bytes())
    if inputs(root) != manifest['inputs']:
        raise ValueError('bundle inputs differ from the frozen snapshot')
    results = root / 'results'
    env = dict(os.environ, G2_RUN_ROOT=str(results), G2_INPUT_ROOT=str(root),
               G2_SHARED_LOCKS=str(Path(manifest['source']) / 'results'),
               G2_DIAGNOSTIC_OUT=str(results / 'diagnostic'), G2_HOST_OUTPUT=str(results / 'host.csv'),
               G2_ANALYSIS_OUT=str(root / 'analysis_out'), G2_REPORT_OUTPUT=str(root / 'report.md'),
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1')
    args = ['bash', str(root / LAUNCHERS[stage])]
    if stage in ('cpu', 'cpu-pilot'):
        from gpu_preflight import check_project_resources
        check_project_resources()
    if stage == 'cpu-pilot':
        args.append('adapter-pilot')
    return subprocess.call(args, cwd=root, env=env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['init', *LAUNCHERS])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.stage == 'init':
        initialize(root)
    else:
        sys.exit(launch(args.stage, root))
