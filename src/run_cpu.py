import argparse
from artifacts import run_destination, run_identity, preserve_metadata, verify_frontend
import os
import platform
import random
import time
from pathlib import Path
from common import WORK, E6, generate, prepare, read, save, torch, cases, workload
from cpu_backend import CPUBackend, PrimedRunner
from runtime import new_engine, frontend
from gateway import execute
from worker import Pool, isolated
from attempts import window_attempt


def main(output=None, resume=False):
    out=run_destination(output,run_identity(WORK,'cpu'),resume)
    spec=read(WORK/'data/protocol.json')
    cpus=sorted(os.sched_getaffinity(0))[:4];os.sched_setaffinity(0,set(cpus));e=new_engine(cpus);f=frontend();verify_frontend(e,f);backend=CPUBackend(e)
    backend.prime()
    preserve_metadata(out/'environment.json',dict(torch=str(torch.__version__),cpus=cpus,platform=platform.platform(),weights=e.weight_hash,assets=e.asset_hashes,storage=e.g2_storage,staging_seconds=backend.stage_seconds,priming=backend.prime_times,adapter_bytes=sum(v.nbytes for group in backend.adapter.values() for v in group.values())),['torch','cpus','platform','weights','assets','storage'],required=resume)
    def timed(config):
        form='compact' if 'compact' in config else 'full';resident='opt' in config or config=='resident';primed='opt' in config or config=='prefix'
        backend.mode(resident);r=PrimedRunner(e,backend,primed)
        return form,r
    # One distinct case per task family/length and all routes, randomized within input.
    for i,s in enumerate(spec['cpu_micro_seeds']):
        target=out/'micro'/f'{s}.json'
        if target.exists():continue
        row=cases(s,i)[i%8];row['rid']=f'micro-{s}';rec={}
        order=['full','compact','resident','prefix','opt_full','opt_compact'];random.Random(s).shuffle(order)
        backend.mode(False);ref={form:generate(e,prepare(f,row,form)) for form in ('full','compact')}
        for arm in order:
            form,r=timed(arm);q=prepare(f,row,form);z=isolated(r,q);z.update(match=z['tokens']==ref[form],input_len=len(q['ids']),form=form)
            rec[arm]=z
        save(target,dict(row=row,reference=ref,order=order,runs=rec));print('micro',s,flush=True)
    seeds=spec['cpu_main_seeds'];arms=spec['cpu_arms'];sequence=list(arms);random.Random(spec['order_seed_cpu']).shuffle(sequence)
    for i,s in enumerate(seeds):
        offered=workload(s,i);path=out/'oracles'/f'{s}.json'
        if not path.exists():
            backend.mode(False);refs={}
            for x in offered:
                if x['role']=='acl':continue
                for form in ('full','compact'):
                    k=f"{x['case']}|{form}"
                    if k not in refs:refs[k]=generate(e,prepare(f,x,form))
            save(path,refs)
        order=sequence[i%len(arms):]+sequence[:i%len(arms)]
        for arm in order:
            dest=out/'windows'/f'{s}-{arm}.json'
            if dest.exists():continue
            with window_attempt(out,dest,'structured',s,arm,offered) as b:
                form,r=timed(arm);pool=Pool(r,'cpu',cpus);t=time.time()
                try:b.update(execute(pool,f,offered,arm,form,dict(early=False,width=1,chunk=10000,prefix=r.estimate)))
                finally:pool.close()
                b.update(index=i,utc_start=t,utc_end=time.time())
            print('window',s,arm,flush=True)
    save(out/'finished.json',dict(seeds=len(seeds),windows=len(seeds)*len(arms),utc=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true')
    args=p.parse_args();main(args.output,args.resume)
