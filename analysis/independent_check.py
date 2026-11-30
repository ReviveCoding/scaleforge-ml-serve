"""Recount normal-request successes from worker deliveries without using the gateway's emitted-token arrays."""
from eligibility import require
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def p95(values):
    if not values:
        return 0.0
    values = sorted(values)
    position = (len(values) - 1) * 0.95
    fraction = position - math.floor(position)
    return values[math.floor(position)] * (1.0 - fraction) + values[math.ceil(position)] * fraction


def recount(root, analysis_dir=None):
    if analysis_dir is None:raise ValueError("an explicit analysis directory is required")
    destination=analysis_dir/"independent_check.json"
    if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
    summary = read(analysis_dir/'summary.json')
    result = {}
    for device in ('cpu', 'gpu'):
        results = root / 'results' / device
        for path in sorted((results / 'windows').rglob('*.json')):
            experiment = read(path)
            group = experiment.get('group', 'structured')
            name = f"{device}/{group}/{experiment['arm']}"
            current = result.setdefault(name, Counter())
            oracle_dir = results / 'oracles'
            if device == 'gpu':
                oracle_dir = oracle_dir / group
            reference = read(oracle_dir / f"{experiment['seed']}.json")
            for req in experiment['rows']:
                if req['role'] != 'normal':
                    continue
                current['normal'] += 1
                delivered = [(token, event['delivered']) for event in experiment['events']
                             if event['rid'] == req['rid'] and event['delivered'] < req['stop']
                             for token in event['tokens']]
                require([item[0] for item in delivered] == req['tokens'], 'worker tokens differ')
                if req['status'] != 'completed':
                    continue
                current['completed'] += 1
                key = str(req['case']) if device == 'gpu' else f"{req['case']}|{experiment['form']}"
                equal = reference[key] == [item[0] for item in delivered]
                current['finish_mismatch'] += int(not equal)
                if not delivered or req['text'].strip() != req['gold']:
                    continue
                times = [stamp - req['offset'] for _, stamp in delivered]
                meets = (times[0] <= 4.331527035000363
                         and req['terminal'] - req['offset'] <= 7.219211725000605
                         and p95([second - first for first, second in zip(times, times[1:])]) <= 0.7219211725000605)
                current['good'] += int(meets)
                current['strict'] += int(meets and equal)
    checked = ['normal', 'completed', 'finish_mismatch', 'good', 'strict']
    comparisons = 0
    require(set(result) == set(summary['totals']), 'condition groups differ')
    for tag, counts in result.items():
        for key in checked:
            require(counts[key] == summary['totals'][tag].get(key, 0), f"aggregate count differs: {(tag, key)}")
            comparisons += 1
    report = {'condition_groups': len(result), 'counts_independently_recomputed': comparisons,
              'agreed': True, 'summary_sha256': hashlib.sha256((analysis_dir/'summary.json').read_bytes()).hexdigest()}
    with destination.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--analysis-dir',type=Path,required=True)
    args=p.parse_args();recount(args.root,args.analysis_dir)
