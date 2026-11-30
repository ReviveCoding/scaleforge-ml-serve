"""Read frozen E7 guard windows. Output contains aggregates and source hashes only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adapter_pilot import public_outcome, score
from audit import quant, cancel_outcome, FIRST, GAP, FINAL
from artifacts import save_new


def summarize(root):
    samples = defaultdict(list)
    crossovers = []
    public = Counter()
    public_by_cap = defaultdict(Counter)
    sources = {}
    recount = defaultdict(Counter)
    for path in sorted((root/'results/gpu/windows').glob('*/*-guard_verify.json')):
        raw = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        window = json.loads(raw)
        oracle = root/'results/gpu/oracles'/window['group']/f"{window['seed']}.json"
        raw_oracle = oracle.read_bytes()
        sources[str(oracle.relative_to(root))] = hashlib.sha256(raw_oracle).hexdigest()
        by_case = json.loads(raw_oracle)
        refs = {r['rid']:by_case[str(r['case'])] for r in window['rows'] if r['role']!='acl'}
        recount[window['group']].update(score(window,refs,(FIRST,GAP,FINAL),quant,cancel_outcome)['counts'])
        if window['group'] != 'structured':
            for row in window['rows']:
                if row['role']=='normal' and row['kind']=='public_math':
                    outcome = public_outcome(row)
                    public[outcome] += 1
                    public_by_cap[row['cap']][outcome] += 1
            continue
        rows = {row['rid']:row for row in window['rows']}
        seen = set()
        last_adapter = None
        pairs = defaultdict(dict)
        for event in window['events']:
            rid = event['rid']
            if rid in seen:
                continue
            seen.add(rid)
            row = rows[rid]
            route = row['route']
            if route == 'base':
                continue
            if last_adapter is not None and row['role']=='normal':
                mode = 'warm' if last_adapter==route else 'switch'
                duration = event['end']-event['start']
                samples[mode].append(duration)
                key = (row['case'],row['identity'],row['body'],row['audit'],row['cap'],row['tenant'],route)
                pairs[key][mode] = duration
            last_adapter = route
        for times in pairs.values():
            if len(times)==2:
                crossovers.append((window['seed'],times['switch']-times['warm']))
    return dict(stage='frozen_e7_descriptive',source_sha256=sources,score_recount=recount,
                first_step={mode:dict(n=len(times),median_s=median(times)) for mode,times in samples.items()},
                same_input_pairs=len(crossovers),paired_seeds=len({s for s,_ in crossovers}),
                positive_pairs=sum(d>0 for _,d in crossovers),median_paired_difference_s=median(d for _,d in crossovers),
                public_offers=sum(public.values()),public_outputs=public,public_by_cap=public_by_cap)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    save_new(args.output,summarize(args.root))
