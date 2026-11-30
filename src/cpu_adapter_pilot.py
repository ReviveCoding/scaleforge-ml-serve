"""Paired, full-prefill CPU development diagnostic with no cross-request KV reuse."""
import argparse
import os
from pathlib import Path
from statistics import median

from artifacts import run_destination, run_identity, save_new, verify_frontend
from gpu_preflight import check_project_resources

SEEDS = (283101, 283103, 283107, 283109, 283111, 283117, 283121, 283129)


def run(output):
    check_project_resources()
    from common import WORK, cases, generate, prepare, torch, FIRST
    from cpu_backend import CPUBackend, PrimedRunner
    from runtime import frontend, new_engine
    from worker import isolated
    out = run_destination(output, run_identity(WORK,'cpu_adapter_pilot'))
    save_new(out/'plan.json',dict(stage='development', seeds=SEEDS, form='full', kv_prefix=False,
                                  arms=['disk','resident'], first_deadline=FIRST, trials=2*len(SEEDS)))
    cpus = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0,cpus)
    trials = []
    try:
        engine, front = new_engine(cpus), frontend()
        verify_frontend(engine,front)
        backend = CPUBackend(engine)
        save_new(out/'environment.json',dict(torch=str(torch.__version__),cpus=cpus,weights=engine.weight_hash,
                 assets=engine.asset_hashes,staging_seconds=backend.stage_seconds,
                 adapter_bytes=sum(v.nbytes for group in backend.adapter.values() for v in group.values())))
        for i,seed in enumerate(SEEDS):
            row = dict(cases(seed,i)[i],rid=f'cpu-{seed}')
            query = prepare(front,row,'full')
            backend.mode(False)
            reference = generate(engine,query)
            for arm in (('disk','resident') if i%2==0 else ('resident','disk')):
                check_project_resources()
                backend.mode(arm=='resident')
                runner = PrimedRunner(engine,backend,False)
                measurement = isolated(runner,query,10000,1)
                parity = measurement['tokens']==reference and not measurement.get('abort_reason')
                trial = dict(seed=seed,arm=arm,route=row['route'],input_tokens=len(query['ids']),
                             reference=reference,parity=parity,**measurement)
                save_new(out/'trials'/f'{seed}-{arm}.json',trial)
                trials.append(trial)
                if not parity or measurement['prefix']!=0:
                    raise ValueError('CPU full-prefill parity or cache contract failed')
        summary = {}
        for arm in ('disk','resident'):
            first = [t['first'] for t in trials if t['arm']==arm and t['first'] is not None]
            summary[arm] = dict(offered=len(SEEDS),first_observed=len(first),on_time=sum(t<=FIRST for t in first),
                                median_first_s=median(first) if first else None)
        save_new(out/'finished.json',dict(stage='development',arms=summary))
    except BaseException as exc:
        save_new(out/'interrupted.json',dict(error=type(exc).__name__,recorded=len(trials),planned=len(SEEDS)*2))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
