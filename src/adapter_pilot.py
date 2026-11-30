"""Development-only paired GPU adapter pilot. Use --plan without a GPU or ML packages."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import os
import sys
import time

from e8_data import recorded_formats
from adapter_loader import loader, preload
from artifacts import run_destination, run_identity, save_new, verify_frontend
from attempts import window_attempt

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('disk', 'host')
MICRO_SEEDS = (281101, 281103, 281107, 281109)
WINDOW_SEEDS = (282101, 282103, 282107, 282109)
TRANSITIONS = (('bank', 'bank'), ('bank', 'code'), ('code', 'bank'), ('bank', 'base', 'bank'))
# The eight items after the E6 split that did not occur in the frozen E7 mixed windows.
PUBLIC_INDEX = (32, 37, 42, 47, 49, 52, 59, 62)


def plan():
    windows = []
    for i, seed in enumerate(WINDOW_SEEDS):
        groups = ('structured', 'mixed') if i % 2 == 0 else ('mixed', 'structured')
        for group in groups:
            arms = ARMS if (i + (group == 'mixed')) % 2 == 0 else ARMS[::-1]
            windows.extend(dict(group=group, seed=seed, arm=arm) for arm in arms)
    return dict(stage='development', micro_seeds=MICRO_SEEDS, transitions=TRANSITIONS,
                micro_trials=32, legacy_parity_checks=4, control_windows=4, public_indices=PUBLIC_INDEX,
                windows=windows, normal_per_window=16, controls_per_window=2,
                first_gate='all output/control checks and positive paired median bind and first-step savings in both switch directions',
                window_gate='structured strict gain >= 1 per window, mixed strict, mixed final and each group long final nondecreasing, all parity and controls pass')


def tenant(route):
    return 'B' if route == 'code' else 'A'


def micro_gate(rows):
    pairs = {(r['seed'], tuple(r['transition']), r['arm']): r for r in rows}
    expected = {(s, t, a) for s in MICRO_SEEDS for t in TRANSITIONS for a in ARMS}
    if len(rows) != len(expected) or set(pairs) != expected:
        raise ValueError('incomplete micro trial matrix')
    savings = {}
    for transition in (('bank', 'code'), ('code', 'bank')):
        deltas = {}
        for metric in ('bind_s', 'first_step_s'):
            deltas[metric] = median(pairs[s,transition,'disk'][metric] - pairs[s,transition,'host'][metric]
                                    for s in MICRO_SEEDS)
        savings['-'.join(transition)] = deltas
    return dict(paired_median_savings=savings, passed=all(r['parity'] for r in rows)
                and all(delta > 0 for values in savings.values() for delta in values.values()))


def public_outcome(row):
    """Mutually exclusive descriptive buckets; token-limit contact does not prove truncation."""
    if row['status'] != 'completed':
        return row['status']
    if row['correct']:
        return 'exact_correct'
    if len(row['tokens']) == row['cap']:
        return 'wrong_at_cap'
    if row['text'].strip().lstrip('+-').isdigit():
        return 'wrong_numeric'
    return 'other_output_format'


def score(window, refs, deadlines, quantile, cancel_outcome):
    first, gap, final = deadlines
    counts = Counter()
    outcomes = Counter()
    tenants = {}
    for row in window['rows']:
        status, role = row['status'], row['role']
        counts[role] += 1
        if role == 'acl':
            counts['control_error'] += not (row['cause'] == 'permission' and not row['tokens'] and row['dispatch'] is None)
            continue
        if role == 'cancel':
            counts['cancel_' + status] += 1
            events = [e for e in window['events'] if e['rid'] == row['rid']]
            try:
                counts['cancel_outcome_' + cancel_outcome(row, events)] += 1
            except ValueError:
                counts['control_error'] += 1
        tokens, reference = row['tokens'], refs[row['rid']]
        complete = status == 'completed'
        parity = tokens == (reference if complete else reference[:len(tokens)])
        counts['parity_error'] += not parity or status == 'aborted'
        if role != 'normal':
            continue
        counts[status] += 1
        emit = row['emit']
        gaps = [b-a for a,b in zip(emit, emit[1:])]
        on_time = bool(emit) and emit[0]-row['offset'] <= first
        final_ok = complete and row['correct'] and row['terminal']-row['offset'] <= final
        counts['final'] += bool(final_ok)
        counts['long_final'] += bool(final_ok and row['size'] == 'long')
        strict = bool(on_time and final_ok and parity and (len(emit) == 1 or (gaps and quantile(gaps, .95) <= gap)))
        counts['strict'] += strict
        counts['first_on_time'] += on_time
        t = tenants.setdefault(row['tenant'], dict(offered=0,strict=0,dispatch_wait_s=[]))
        t['offered'] += 1
        t['strict'] += strict
        if row['dispatch'] is not None:
            t['dispatch_wait_s'].append(row['dispatch']-row['offset'])
        if row['kind'] == 'public_math':
            outcomes[public_outcome(row)] += 1
    if (counts['normal'], counts['acl'], counts['cancel']) != (16, 1, 1):
        raise ValueError('incorrect scheduled denominator')
    return dict(counts=dict(counts), public_outputs=dict(outcomes), tenants=tenants)


def window_gate(cells):
    indexed = {(c['group'], c['seed'], c['arm']): c['score']['counts'] for c in cells}
    expected = {(g,s,a) for g in ('structured','mixed') for s in WINDOW_SEEDS for a in ARMS}
    if len(cells) != len(expected) or set(indexed) != expected:
        raise ValueError('incomplete fixed-arrival pilot matrix')
    deltas = {}
    for group in ('structured','mixed'):
        deltas[group] = {key: sum(indexed[group,s,'host'][key]-indexed[group,s,'disk'][key]
                                  for s in WINDOW_SEEDS)/len(WINDOW_SEEDS) for key in ('strict','final','long_final')}
    passed = (deltas['structured']['strict'] >= 1 and deltas['mixed']['strict'] >= 0
              and deltas['mixed']['final'] >= 0 and all(v['long_final'] >= 0 for v in deltas.values())
              and all(not c['parity_error'] and not c['control_error'] for c in indexed.values()))
    return dict(mean_paired_differences=deltas, passed=passed, stage='development')


class DevicePilot:
    def __init__(self):
        from common import torch, generate, cases, workload, FIRST, GAP, FINAL, read
        from engine import set_peft_model_state_dict, load_file
        from run_gpu import arm_setup, build, frontend, service_prepare
        from gateway import execute
        from worker import Pool, isolated
        self.torch, self.generate, self.prepare = torch, generate, service_prepare
        self.setup, self.pool, self.execute, self.isolated = arm_setup, Pool, execute, isolated
        self.cases, self.workload, self.deadlines = cases, workload, (FIRST,GAP,FINAL)
        self.apply, self.load_file = set_peft_model_state_dict, load_file
        self.public = read(ROOT/'data/public.json')
        self.cpus = sorted(os.sched_getaffinity(0))[:4]
        os.sched_setaffinity(0,self.cpus)
        start = time.perf_counter()
        self.engine = build()
        self.engine_load_s = time.perf_counter()-start
        self.front = frontend()
        verify_frontend(self.engine, self.front)

    def reference(self, rows):
        # No candidate loader is installed while computing any reference.
        cache, refs = {}, {}
        for row in rows:
            if row['role'] == 'acl':
                continue
            query = self.prepare(self.front, row, 'full')
            key = (query['key'], tuple(query['ids']))
            if key not in cache:
                cache[key] = self.generate(self.engine, query)
            refs[row['rid']] = cache[key]
        return refs

    def verify_e6(self, out, check):
        from common import read
        inputs = {item['name']: item for item in read(ROOT/'data/diagnostic_inputs.json')}
        for name in ('main-265069-2','main-265079-0'):
            item = inputs[name]
            query = self.prepare(self.front,item['row'],'full')
            check(allow_self=True)
            reference = self.generate(self.engine,query)
            for arm in ARMS:
                check(allow_self=True)
                runner, _ = self.setup(self.engine,'guard_verify',1.0)
                with loader(self.engine,self.states if arm=='host' else None,self.apply):
                    try:
                        result = self.isolated(runner,query,10000,8)
                    finally:
                        runner.close()
                passed = reference==item['ref'] and result['tokens']==reference and not result['abort_reason']
                save_new(out/'legacy_parity'/f'{name}-{arm}.json',dict(arm=arm, case=name, passed=passed,
                         archived=item['ref'],reference=reference,measurement=result))
                if not passed:
                    raise ValueError('E6 regression or independent reference disagreement')

    def micro(self, row, transition, arm, references):
        cuda = self.torch.cuda
        query = self.prepare(self.front, row, 'full')
        runner, _ = self.setup(self.engine, 'guard_verify', 1.0)
        runner.clear(1)
        try:
            with loader(self.engine, self.states if arm == 'host' else None, self.apply, cuda.synchronize) as samples:
                prelude = []
                for prior in precursor_rows(row, transition):
                    tokens = self.generate(self.engine,self.prepare(self.front,prior,'full'))
                    prelude.append(dict(route=prior['route'], parity=tokens==references[prior['rid']]))
                reference = references[row['rid']]
                samples.clear()
                cuda.synchronize()
                cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                job = runner.add(query)
                first_step = first_emit = abort = None
                while not job['finished']:
                    event = runner.advance(query['rid'], 10000, 8)
                    cuda.synchronize()
                    elapsed = time.perf_counter()-start
                    if first_step is None:
                        first_step = elapsed
                    if first_emit is None and event['tokens']:
                        first_emit = elapsed
                    abort = event.get('abort_reason')
                return dict(arm=arm, transition=transition, rid=row['rid'], tokens=job['tokens'], reference=reference,
                            parity=job['tokens']==reference and not abort and all(p['parity'] for p in prelude),
                            prelude=prelude, abort_reason=abort,
                            bind_s=sum(v['end']-v['start'] for v in samples), bind_events=samples,
                            first_step_s=first_step, first_emit_s=first_emit, elapsed_s=elapsed,
                            peak_cuda_bytes=cuda.max_memory_allocated())
        finally:
            runner.close()

    def window(self, arm, rows, cancel_after=()):
        runner, options = self.setup(self.engine, 'guard_verify', 1.0)
        options.update(cancel_after_first=cancel_after, record_clock_origin=True)
        self.torch.cuda.reset_peak_memory_stats()
        with loader(self.engine, self.states if arm=='host' else None, self.apply) as bindings:
            warm = dict(rid='warm',tenant='A',route='base',body=recorded_formats()["warmup"],audit='',cap=6)
            warmup = self.isolated(runner,self.prepare(self.front,warm,'full'),10000,8)
            if warmup['abort_reason']:
                raise ValueError('warmup aborted')
            bindings.clear()
            pool = self.pool(runner,'cuda',self.cpus)
            try:
                result = self.execute(pool,self.front,rows,arm,'full',options)
            finally:
                pool.close()
        result.update(bind_events=[dict(route=b['route'],start=b['start']-result['clock_origin'],
                                     end=b['end']-result['clock_origin']) for b in bindings], peak_cuda_bytes=self.torch.cuda.max_memory_allocated())
        return result

    def arrivals(self, group, seed, index):
        rows = self.workload(seed,index)
        if group == 'mixed':
            for row in rows:
                if row['role'] == 'normal' and row['case'] in (4, 5):
                    q = self.public[PUBLIC_INDEX[2*index+row['case']-4]]
                    row.update(kind='public_math',size='public',gold=q['answer'],body=q['question'],
                               audit='',cap=6,public_id=q['example_id'])
        return rows


def precursor_rows(row, transition):
    return [dict(row,rid=f"{row['rid']}-prior-{i}",route=route,tenant=tenant(route))
            for i,route in enumerate(transition[:-1])]


def control_rows(cases, follow):
    # An unaccelerated multi-digit generation exercises cancellation with a live canonical stream.
    rows = cases(280091, 1)
    cancel = dict(rows[0], rid='cancel',role='cancel',offset=0.,tenant='A',route='bank')
    after = dict(rows[5],rid='next',role='normal',offset=.001,tenant='B',route='code')
    return [cancel, after] if follow else [cancel]


def control_ok(window, refs):
    by_id = {row['rid']: row for row in window['rows']}
    cancel = by_id['cancel']
    tokens = cancel['tokens']
    if window.get('worker_error') or cancel['status'] != 'cancelled' or not tokens:
        return False
    if (tokens != refs['cancel'][:len(tokens)] or cancel['cleanup_done'] is None or
            not cancel['dispatch'] <= cancel['emit'][-1] <= cancel['terminal'] <= cancel['cleanup_done']):
        return False
    late = any(e['rid']=='cancel' and e['delivered']>=cancel['terminal'] for e in window['events'])
    other = by_id.get('next')
    return late and (other is None or (other['status']=='completed' and other['tokens']==refs['next']))


def run(out):
    from gpu_preflight import check
    check()  # Before torch, CUDA or model imports and before allocating an output directory.
    import platform
    sys.path.insert(0, str(ROOT/'analysis'))
    from audit import quant, cancel_outcome
    out = run_destination(out, run_identity(ROOT,'adapter_pilot'))
    save_new(out/'plan.json', plan())
    try:
        device = DevicePilot()
        from engine import ADAPTERS
        from common import torch
        save_new(out/'runtime_identity.json', run_identity(ROOT,'adapter_pilot'))
        with torch.device('cuda'), torch.inference_mode():
            health = check(allow_self=True)
            start = time.perf_counter()
            device.states = preload(device.engine, device.load_file)
            save_new(out/'environment.json', dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                     cuda=torch.version.cuda, platform=platform.platform(), weights=device.engine.weight_hash,
                     engine_load_s=device.engine_load_s,
                     tokenizer_assets=device.engine.asset_hashes, adapters={r:ADAPTERS[r][2] for r in ('bank','code')},
                     health=health, host_preload_s=time.perf_counter()-start,
                     host_tensor_bytes=sum(t.numel()*t.element_size() for d in device.states.values() for t in d.values())))
            device.verify_e6(out, check)
            run_phases(out, device, check, quant, cancel_outcome)
    except BaseException as exc:
        save_new(out/'interrupted.json',dict(error=type(exc).__name__,detail=str(exc),
                 micro_recorded=len(list((out/'micro').glob('*.json'))),
                 controls_recorded=len(list((out/'controls').glob('*.json'))),
                 fixed_windows_recorded=len(list((out/'windows').glob('*/*.json')))))
        raise


def run_phases(out, device, check, quant, cancel_outcome):
    trials = []
    for i, seed in enumerate(MICRO_SEEDS):
        for j, transition in enumerate(TRANSITIONS):
            route = transition[-1]
            row = dict(device.cases(seed,i)[0],rid=f'{seed}-{j}',role='normal',route=route,tenant=tenant(route))
            check(allow_self=True)
            refs = device.reference([*precursor_rows(row,transition),row])
            for arm in (ARMS if (i+j)%2==0 else ARMS[::-1]):
                check(allow_self=True)
                trial = device.micro(row,transition,arm,refs)
                trial['seed'] = seed
                save_new(out/'micro'/f'{seed}-{j}-{arm}.json', trial)
                trials.append(trial)
                if not trial['parity']:
                    raise ValueError('micro output disagreement')
    decision = micro_gate(trials)
    save_new(out/'micro_gate.json',decision)
    for follow in (False,True):
        rows = control_rows(device.cases,follow)
        check(allow_self=True)
        refs = device.reference(rows)
        for arm in ARMS:
            check(allow_self=True)
            dest = out/'controls'/f'{int(follow)}-{arm}.json'
            with window_attempt(out,dest,'cancel-control',int(follow),arm,rows) as block:
                block.update(device.window(arm,rows,('cancel',)),reference=refs)
                block['passed'] = control_ok(block,refs)
            if not block['passed']:
                raise ValueError('in-flight cancellation control failed')
    if not decision['passed']:
        save_new(out/'finished.json',dict(stage='development',outcome='stop_after_micro',fixed_windows_run=0))
        return
    cells = []
    refs_by_trace = {}
    for cell in plan()['windows']:
        group,seed,arm = cell['group'],cell['seed'],cell['arm']
        rows = device.arrivals(group,seed,WINDOW_SEEDS.index(seed))
        dest = out/'windows'/group/f'{seed}-{arm}.json'
        with window_attempt(out,dest,group,seed,arm,rows) as block:
            check(allow_self=True)
            if (group,seed) not in refs_by_trace:
                refs_by_trace[group,seed] = device.reference(rows)
                save_new(out/'oracles'/group/f'{seed}.json',refs_by_trace[group,seed])
            refs = refs_by_trace[group,seed]
            block.update(device.window(arm,rows))
            block['score'] = score(block, refs, device.deadlines, quant, cancel_outcome)
        cells.append(dict(cell,score=block['score']))
        c = block['score']['counts']
        if c['control_error'] or c['parity_error']:
            raise ValueError('window output or control disagreement')
    save_new(out/'finished.json',dict(window_gate(cells),cells=cells))


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--plan', action='store_true')
    choice.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(), indent=2))
    else:
        run(args.output)
