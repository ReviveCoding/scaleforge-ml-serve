"""Validate the frozen run order, workload cells, token caps, source hashes and hardware timing separation."""
from eligibility import require
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys


def load(path):
    return json.loads(path.read_text())


def verify(root, analysis_dir=None):
    if analysis_dir is None:raise ValueError("an explicit analysis directory is required")
    destination=analysis_dir/"design_check.json"
    if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
    if (root/'bundle.json').is_file():
        manifest = load(root/'bundle.json')
        frozen = manifest['inputs']
        for name, digest in frozen.items():
            require(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, 'bundle snapshot differs: '+name)
        inputs = {name:digest for name,digest in frozen.items() if name.startswith(('data/', 'src/'))}
        for folder in ('cpu','gpu','diagnostic','cpu_parity'):
            recorded = load(root/'results'/folder/'identity.json')
            require(recorded['device'] == folder and recorded['inputs'] == inputs and
                    recorded.get('bundle_id') == manifest['bundle_id'], 'run identity differs: '+folder)
        require((root/'results/diagnostic/diagnostic_done.json').is_file() and
                (root/'results/cpu_parity/finished.json').is_file(), 'missing run follow-up completion')
    settings = load(root/'data/protocol.json')
    freeze = load(root/'results/gpu/freeze.json')
    require(freeze['protocol'] == settings, 'frozen protocol differs')
    require(freeze['mixed_design'] == load(root/'data/gpu_mixed_protocol.json'), 'frozen mixed design differs')
    for filename, digest in freeze['source_sha256'].items():
        require(hashlib.sha256((root/'src'/filename).read_bytes()).hexdigest() == digest, f"source digest differs: {filename}")
    public = load(root/'data/public.json')
    questions = {row['example_id']: row for row in public[32:]}
    early_ids = {row['example_id'] for row in public[:32]}
    require(not (set(questions) & early_ids), 'public split overlaps')
    cpu_times, gpu_times, used = [], [], set()
    checks = 0
    cpu_arms = list(settings['cpu_arms'])
    Random(settings['order_seed_cpu']).shuffle(cpu_arms)
    for index, seed in enumerate(settings['cpu_main_seeds']):
        files = (root/'results/cpu/windows').glob(f'{seed}-*.json')
        windows = sorted((load(f) for f in files), key=lambda w: w['utc_start'])
        shift = index % len(cpu_arms)
        require([w['arm'] for w in windows] == cpu_arms[shift:] + cpu_arms[:shift], 'CPU order differs')
        cpu_times.extend((w['utc_start'], w['utc_end']) for w in windows)
        checks += len(windows)
    for block in freeze['specs']:
        folder = root/'results/gpu/windows'/block['group']
        windows = sorted((load(f) for f in folder.glob(f"{block['seed']}-*.json")),key=lambda w:w['utc_start'])
        require([w['arm'] for w in windows] == block['arms'] and all(w['index'] == block['index'] for w in windows), 'GPU order or index differs')
        for w in windows:
            gpu_times.append((w['utc_start'], w['utc_end']))
            normals = [r for r in w['rows'] if r['role'] == 'normal']
            require(len(normals) == 16 and all(len(r['tokens']) <= r['cap'] for r in normals), 'normal offers or token cap differs')
            math = [r for r in normals if r.get('public_id') is not None]
            if w['group'] == 'structured':
                require(not math, 'unexpected public input')
            else:
                require(len(math) == 2 * (8-block['count']), 'mixed public count differs')
                for row in math:
                    source = questions[row['public_id']]
                    require(row['body'] == source['question'] and row['gold'] == source['answer'], 'public reference differs')
                    require(row['cap'] == block['cap'] and row['field_len'] == 0 and row['audit'] == '', 'public input contract differs')
                    used.add(row['public_id'])
            checks += 1
    for times in (cpu_times, gpu_times):
        times.sort()
        require(all(a <= b for a,b in times), 'invalid window interval')
        require(all(first[1] <= later[0] for first,later in zip(times,times[1:])), 'timed windows overlap')
    require(cpu_times[-1][1] <= gpu_times[0][0], 'hardware timings overlap')
    require(checks == 136 and len(used) == 24, 'incomplete experiment design')
    evidence = {'verified': True, 'timed_window_orders_checked': checks, 'cpu_windows':len(cpu_times),
        'gpu_windows':len(gpu_times), 'cpu_last_timed_end_unix':cpu_times[-1][1], 'gpu_first_timed_start_unix':gpu_times[0][0],
        'timed_hardware_overlap_seconds':0, 'source_files_matched':len(freeze['source_sha256']),
        'unique_public_questions_used':len(used), 'public_questions_previously_used_in_E6_mixed':len(used&early_ids)}
    with destination.open('x') as f:json.dump(evidence,f,indent=2)
    print(json.dumps(evidence))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--analysis-dir',type=Path,required=True)
    args=p.parse_args();verify(args.root,args.analysis_dir)
