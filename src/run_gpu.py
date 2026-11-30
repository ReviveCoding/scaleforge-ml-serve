from pathlib import Path
from e8_data import recorded_formats
from gpu_preflight import check as device_check
from artifacts import run_destination, run_identity, preserve_metadata, verify_frontend
import argparse
import hashlib
import os
import random
import time
from common import WORK, E6, generate, read, save, prepare, torch, cases, workload, ReleaseRunner
from cpu_backend import plain_prefix
from gpu_diagnostic import build, telemetry
from gpu_policy import service_prepare, GuardedRunner
from runtime import frontend
from gateway import execute
from worker import Pool, isolated
from attempts import window_attempt


ARM_SPEC={'e6_fcfs':(1,10000,False),'exact_scalar':(1,10000,False),'guard_verify':(8,10000,False),
          'chunk_verify':(8,32,False),'early_verify':(8,32,True)}


def arm_setup(e,arm,margin):
    width,chunk,early=ARM_SPEC[arm]
    if arm=='e6_fcfs':r=ReleaseRunner(e);prefix=plain_prefix
    else:r=GuardedRunner(e,margin=margin);prefix=lambda q,old:0
    return r,dict(width=width,chunk=chunk,early=early,prefix=prefix,prepare=service_prepare,
        costs=read(WORK/'data/gpu_e6_costs.json')['costs'])


def mix(seed,index,count,cap,public):
    rows=workload(seed,index);order=[0,5,2,7,1,4,3,6];offset=2*index%8
    retained=set((order[offset:]+order[:offset])[:count]);start=32+8*index
    for x in rows:
        if x['role']=='normal' and x['case'] not in retained:
            v=public[start+x['case']]
            x.update(body=v['question'],gold=v['answer'],audit='',cap=cap,kind='public_math',size='public',public_id=v['example_id'])
    return rows


def certify(e,f,out,margin,*,sealed=False,guard=None):
    sources=[(x['name'],x['row']) for x in read(WORK/'data/diagnostic_inputs.json')]
    for i in range(8):
        x=cases(273011+i*6,i)[i];x['rid']=f'qual-{i}';sources.append((x['rid'],x))
    arms=('exact_scalar','guard_verify','chunk_verify')
    names=[name for name,_ in sources]
    if (len(names)!=19 or any(not isinstance(n,str) or not n or n in ('.','..') or Path(n).name!=n for n in names)
            or len(set(names))!=19):
        raise ValueError('invalid qualification case set')
    states=out/'qual'/f'margin{margin}';answers=[]
    if {p.name for p in states.glob('*.json')} - {n+'.json' for n in names}:
        raise ValueError('unexpected qualification case')
    def valid_tokens(tokens):
        return isinstance(tokens,list) and all(type(t) is int and t>=0 for t in tokens)
    for name,x in sources:
        path=states/(name+'.json')
        if path.is_symlink():raise ValueError('unexpected qualification symlink')
        existing=path.exists()
        if existing:result=read(path)
        else:
            if sealed:raise ValueError('sealed qualification case missing')
            if guard:guard()
            q=service_prepare(f,x,'full');ref=generate(e,q);runs={}
            for arm in arms:
                r,d=arm_setup(e,arm,margin)
                try:z=isolated(r,q,d['chunk'],d['width'])
                finally:r.close()
                runs[arm]=dict(tokens=z['tokens'],parity=z['tokens']==ref and not z.get('abort_reason'),
                               steps=len(z['events']),verified=sum(v['verify']>0 for v in z['events']))
                if z.get('abort_reason'):runs[arm]['abort_reason']=z['abort_reason']
            result=dict(name=name,reference=ref,runs=runs)
        if (not isinstance(result,dict) or result.get('name')!=name
                or not valid_tokens(result.get('reference'))
                or not isinstance(result.get('runs'),dict) or set(result['runs'])!=set(arms)):
            raise ValueError('incomplete qualification case: '+name)
        for arm in arms:
            run=result['runs'][arm]
            if not isinstance(run,dict) or not valid_tokens(run.get('tokens')):
                raise ValueError('invalid qualification token sequence')
            equal=run['tokens']==result['reference'] and not run.get('abort_reason')
            if (run.get('parity') is not equal or type(run.get('steps')) is not int
                    or type(run.get('verified')) is not int or not 0<=run['verified']<=run['steps']
                    or run['steps']<1):
                raise ValueError('inconsistent qualification result')
            answers.append(equal)
        if not existing:save(path,result)
    return dict(margin=margin,cases=len(sources),comparisons=len(answers),matched=sum(answers),passed=all(answers))


def run(stage, output=None, resume=False):
    identity=run_identity(WORK,'gpu')
    if resume:out=run_destination(output,identity,True)
    device_check()
    if not resume:out=run_destination(output,identity)
    spec=read(WORK/'data/protocol.json')
    cpus=sorted(os.sched_getaffinity(0))[:4];os.sched_setaffinity(0,set(cpus));e=build();f=frontend();verify_frontend(e,f)
    preserve_metadata(out/'model_identity.json',dict(weights=e.weight_hash,assets=e.asset_hashes,device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda_runtime=torch.version.cuda),['weights','assets','device','torch','cuda_runtime'],required=resume)
    with torch.device('cuda'),torch.inference_mode():
        warm=dict(body=recorded_formats()["warmup"],audit='',tenant='A',route='base',rid='warm',cap=6)
        generate(e,service_prepare(f,warm,'full'))
        def guard():
            device_check(allow_self=True)
        qualification=out/'qualification.json'
        sealed=qualification.exists()
        if not sealed and stage=='bench':raise ValueError('benchmark requires sealed qualification')
        guard()
        qual=certify(e,f,out,1.0,sealed=sealed,guard=guard)
        if sealed:
            import json
            if json.dumps(read(qualification),sort_keys=True)!=json.dumps(qual,sort_keys=True):
                raise ValueError('qualification aggregate differs from case results')
        else:
            save(qualification,qual);print('qualification',qual,flush=True)
        if not qual['passed']:raise ValueError('development parity failed; source review required')
        if stage=='cert':return
        margin=qual['margin'];public=read(WORK/'data/public.json')
        if len(public)!=64:raise ValueError('invalid public corpus size')
        # Freeze run order and exact implementation before any new arrival window is read.
        specs=[];arms=list(ARM_SPEC);random.Random(spec['order_seed_gpu']).shuffle(arms)
        for i,s in enumerate(spec['gpu_main_seeds']):
            order=arms[i%len(arms):]+arms[:i%len(arms)];specs.append(dict(group='structured',seed=s,index=i,arms=order))
        for i,s in enumerate(spec['gpu_mix_seeds']):
            combos=[(n,c) for n in spec['mixed_structured_slots'] for c in spec['public_caps']];random.Random(s+101).shuffle(combos)
            for k,(n,cap) in enumerate(combos):
                mix_order=['exact_scalar','guard_verify','chunk_verify','early_verify']
                random.Random(85213+10*n+cap).shuffle(mix_order)
                order=mix_order[i%4:]+mix_order[:i%4]
                specs.append(dict(group=f'mix{n}_cap{cap}',seed=s,index=i,count=n,cap=cap,arms=order))
        frozen=dict(protocol=spec,mixed_design=read(WORK/'data/gpu_mixed_protocol.json'),qualification=qual,arms=ARM_SPEC,specs=specs,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((WORK/'src').glob('*.py')) if p.name in ('run_gpu.py','gpu_policy.py','diagnose.py','gateway.py','common.py','worker.py','zero_probe.py','attempts.py','gpu_preflight.py','artifacts.py','cpu_backend.py','telemetry_e7.py')})
        frozen=__import__('json').loads(__import__('json').dumps(frozen))
        freeze=out/'freeze.json'
        had_freeze=freeze.exists()
        if had_freeze and read(freeze)!=frozen:raise ValueError('frozen run configuration differs')
        if not had_freeze:save(freeze,frozen)
        from zero_probe import measure
        preserve_metadata(out/'environment.json',dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda_runtime=torch.version.cuda,cpus=cpus,weights=e.weight_hash,assets=e.asset_hashes,preflight=telemetry(),qualification=qual),['device','torch','cuda_runtime','cpus','weights','assets','qualification'],required=had_freeze)
        guard();measure(e,f,out/'zero_probe.json')
        for block in specs:
            s=block['seed'];i=block['index'];group=block['group'];rows=workload(s,i) if group=='structured' else mix(s,i,block['count'],block['cap'],public)
            op=out/'oracles'/group/f'{s}.json'
            if not op.exists():
                ref={}
                for x in rows:
                    k=str(x['case'])
                    if x['role']!='acl' and k not in ref:
                        guard();ref[k]=generate(e,service_prepare(f,x,'full'))
                save(op,ref)
            for arm in block['arms']:
                dest=out/'windows'/group/f'{s}-{arm}.json'
                if dest.exists():continue
                with window_attempt(out,dest,group,s,arm,rows) as b:
                    guard()
                    r,d=arm_setup(e,arm,margin);q=service_prepare(e,warm,'full')
                    warmup=isolated(r,q,d['chunk'],d['width'])
                    if warmup.get('abort_reason'):raise RuntimeError(warmup['abort_reason'])
                    before=telemetry();pool=Pool(r,'cuda',cpus);t=time.time()
                    try:b.update(execute(pool,f,rows,arm,'full',d))
                    finally:pool.close()
                    b.update(index=i,utc_start=t,utc_end=time.time(),before=before,after=telemetry())
                    guard()
                print(group,s,arm,flush=True)
    save(out/'finished.json',dict(windows=sum(len(b['arms']) for b in specs),utc=time.time(),device=torch.cuda.get_device_name()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['cert','bench','all']);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true');args=p.parse_args()
    try:run(args.stage,args.output,args.resume)
    except InterruptedError as ex:print(ex,flush=True);raise SystemExit(75)
