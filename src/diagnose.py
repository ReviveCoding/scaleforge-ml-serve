import os
import json
import time
import argparse
from pathlib import Path
from contextlib import contextmanager
from artifacts import run_destination, run_identity, preserve_metadata
from common import WORK, generate, prepare, read, save, torch, ReleaseRunner
from engine_e5 import DynamicCache, legacy
from gpu_diagnostic import build, telemetry
from gpu_preflight import check as device_check


@contextmanager
def explicit_inputs(engine, enabled):
    def hook(mod, args, kw):
        ids = kw['input_ids']; cache = kw.get('past_key_values'); past = cache.get_seq_length() if cache is not None else 0
        n = ids.shape[-1]; positions = torch.arange(past, past+n, device=ids.device)
        kw.update(attention_mask=torch.ones((1,past+n),dtype=torch.long,device=ids.device),
                  position_ids=positions.unsqueeze(0),cache_position=positions)
        return args, kw
    handle = engine.model.register_forward_pre_hook(hook, with_kwargs=True) if enabled else None
    try: yield
    finally:
        if handle: handle.remove()


def candidates(row):
    ids = torch.argsort(row, descending=True, stable=True)[:5].tolist()
    return [[i, float(row[i])] for i in ids]


def trace(e, q, previous, chunk, width, explicit, ref, scores):
    r = ReleaseRunner(e)
    with explicit_inputs(e, explicit), torch.device('cuda'), torch.inference_mode():
        if previous is not None:
            e._bind(q['route'])
            with e.scope(q['route']):
                out = e.model(input_ids=torch.tensor([previous['ids']]),past_key_values=DynamicCache(),use_cache=True,logits_to_keep=1)
            r.store[r.release_key(q)].append((previous['ids'],legacy(out.past_key_values)))
        job=r.add(q); steps=[]; logs=[]; offset=0; verify_calls=0
        def capture(mod,args,out):
            logs.append(out.logits[0].detach().float().cpu())
        handle=e.model.register_forward_hook(capture)
        try:
            while not job['finished']:
                ev=r.advance(q['rid'],chunk,width)
                if ev['verify']: verify_calls+=1
                assert len(logs)==1, len(logs)
                raw=logs.pop()
                if ev['tokens'] or ev['done']:
                    n=len(ev['tokens'])+int(ev['done'] and len(job['tokens'])<q['cap'])
                    rows=raw[:n] if ev['verify'] else raw[-1:]
                    for row in rows:
                        steps.append(row); offset+=1
        finally: handle.remove()
    observed=job['tokens']; end=len(ref); diff=next((i for i,(a,b) in enumerate(zip(ref,observed)) if a!=b),min(end,len(observed)))
    index=diff if ref!=observed else None
    logit_pair=None
    if index is not None and index<len(scores) and index<len(steps):
        a=ref[index] if index<len(ref) else e.eos; b=observed[index] if index<len(observed) else e.eos
        u=scores[index];v=steps[index]
        logit_pair=dict(position=index+1,ref_token=a,served_token=b,ref_scores=[float(u[a]),float(u[b])],served_logits=[float(v[a]),float(v[b])],reference_top=candidates(u),served_top=candidates(v))
    return dict(tokens=observed,parity=observed==ref,first_difference=None if index is None else index+1,
                divergence=logit_pair,cached_tokens=job['used'],verify_calls=verify_calls)


def validate_snapshot(info, case):
    """Reject incomplete or incompatible case records before reusing evidence."""
    def tokens(value):
        return isinstance(value, list) and all(type(t) is int and t >= 0 for t in value)

    required = {'archived_reference', 'fresh_reference', 'fresh_repeat',
                'archived_equal', 'repeat_equal', 'telemetry', 'variants'}
    if not isinstance(info, dict) or set(info) != required:
        raise ValueError('invalid diagnostic snapshot fields')
    ref = info['fresh_reference']
    if (not all(tokens(info[k]) for k in ('archived_reference', 'fresh_reference', 'fresh_repeat'))
            or info['archived_reference'] != case['ref']
            or info['archived_equal'] is not (ref == case['ref'])
            or info['repeat_equal'] is not (info['fresh_repeat'] == ref)):
        raise ValueError('invalid diagnostic snapshot references')
    modes = {'full', 'full_explicit', 'chunk32', 'verify8'}
    if case['previous']: modes.update(('prefix', 'prefix_verify8'))
    if not isinstance(info['variants'], dict) or set(info['variants']) != modes:
        raise ValueError('incomplete diagnostic snapshot variants')
    for variant in info['variants'].values():
        fields = {'tokens', 'parity', 'first_difference', 'divergence', 'cached_tokens', 'verify_calls'}
        if not isinstance(variant, dict) or set(variant) != fields or not tokens(variant['tokens']):
            raise ValueError('invalid diagnostic snapshot variant')
        observed = variant['tokens']
        diff = None if observed == ref else 1 + next(
            (i for i, (a, b) in enumerate(zip(ref, observed)) if a != b), min(len(ref), len(observed)))
        if (variant['parity'] is not (observed == ref) or variant['first_difference'] != diff
                or any(type(variant[k]) is not int or variant[k] < 0 for k in ('cached_tokens', 'verify_calls'))):
            raise ValueError('inconsistent diagnostic snapshot variant')


def main(output=None, resume=False):
    if output is None: raise ValueError('an explicit fresh --output destination is required')
    p=Path(output)/'diagnostic.json'
    done=p.parent/'diagnostic_done.json'
    if done.exists() or done.is_symlink() or (not resume and (p.exists() or p.is_symlink())):
        raise FileExistsError('diagnostic evidence is sealed')
    if not resume and not Path(output).exists():device_check()
    out=run_destination(output,run_identity(WORK,'diagnostic'),resume)
    all_cases=read(WORK/'data/diagnostic_inputs.json');data={}
    names=[x['name'] for x in all_cases]
    if (len(set(names)) != len(names)
            or any(not name or name in ('.', '..') or Path(name).name != name for name in names)):
        raise ValueError('diagnostic case names must be unique safe filenames')
    progress=out/'diagnostic_progress'
    if progress.exists():
        expected={name+'.json': x for name,x in zip(names,all_cases)}
        for snapshot in sorted(progress.iterdir()):
            if snapshot.name not in expected or not snapshot.is_file() or snapshot.is_symlink():
                raise ValueError('unexpected diagnostic snapshot')
            info=read(snapshot);case=expected[snapshot.name]
            validate_snapshot(info,case);data[case['name']]=info
    if p.exists() or p.is_symlink():
        # Finalization can be interrupted between the two write-once publications.
        # Recover only from complete frozen evidence, before touching the model.
        if p.is_symlink() or not p.is_file() or set(data) != set(names):
            raise ValueError('diagnostic aggregate recovery requires all complete snapshots')
        metadata_path=out/'model_identity.json'
        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise ValueError('diagnostic recovery model metadata is absent or invalid')
        metadata=read(metadata_path)
        fields={'weights', 'assets', 'device', 'torch', 'cuda_runtime'}
        if (not isinstance(metadata,dict) or set(metadata) != fields
                or any(not isinstance(metadata[k],str) or not metadata[k] for k in ('weights','device','torch'))
                or not isinstance(metadata['assets'],dict)
                or metadata['torch'] != str(torch.__version__)
                or metadata['cuda_runtime'] != torch.version.cuda):
            raise ValueError('diagnostic recovery model metadata is invalid or runtime differs')
        def unique_fields(pairs):
            obj={}
            for key,value in pairs:
                if key in obj: raise ValueError('duplicate diagnostic aggregate field')
                obj[key]=value
            return obj
        try:
            aggregate=json.loads(p.read_text(encoding='utf-8'),object_pairs_hook=unique_fields)
            # Canonical JSON compares semantics without accepting bool/int coercion,
            # duplicate keys or nonfinite numbers, and leaves all original bytes intact.
            canonical=lambda obj: json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)
            if canonical(aggregate) != canonical({name:data[name] for name in names}):
                raise ValueError('aggregate differs from complete snapshots')
        except (ValueError,UnicodeError) as exc:
            raise ValueError('invalid diagnostic aggregate for recovery: '+str(exc)) from exc
        save(done,dict(cases=len(data),device=metadata['device'],torch=metadata['torch'],
                       weights=metadata['weights'],assets=metadata['assets'],utc=time.time()))
        return
    if resume:device_check()
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]));e=build()
    metadata=dict(weights=e.weight_hash,assets=e.asset_hashes,device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),cuda_runtime=torch.version.cuda)
    preserve_metadata(out/'model_identity.json',metadata,list(metadata),required=resume)
    with torch.device('cuda'):
        for x in all_cases:
            name=x['name']
            if name in data: continue
            device_check(allow_self=True)
            q=prepare(e,x['row'],'full');prev=prepare(e,x['previous'],'full') if x['previous'] else None
            ref,scores=generate(e,q,True);alt=generate(e,q)
            info=dict(archived_reference=x['ref'],fresh_reference=ref,fresh_repeat=alt,archived_equal=ref==x['ref'],repeat_equal=alt==ref,telemetry=telemetry(),variants={})
            variants=[('full',10000,1,False,None),('full_explicit',10000,1,True,None),('chunk32',32,1,True,None),('verify8',10000,8,True,None)]
            if prev is not None: variants+= [('prefix',10000,1,True,prev),('prefix_verify8',10000,8,True,prev)]
            for mode,chunk,width,explicit,prior in variants:
                info['variants'][mode]=trace(e,q,prior,chunk,width,explicit,ref,scores)
            data[name]=info;save(p.parent/'diagnostic_progress'/f'{name}.json',info);print(name,{k:v['parity'] for k,v in info['variants'].items()},flush=True)
    save(p,{name:data[name] for name in names})
    save(out/'diagnostic_done.json',{'cases':len(data),'device':torch.cuda.get_device_name(),'torch':str(torch.__version__),'weights':e.weight_hash,'assets':e.asset_hashes,'utc':time.time()})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    main(args.output,args.resume)
