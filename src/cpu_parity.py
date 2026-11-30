"""Trace CPU disagreements using the original prompt form, independent reference and recorded cache history."""
import argparse
from pathlib import Path
from artifacts import run_identity, preserve_metadata, verify_frontend
import os
import time
from collections import defaultdict
from common import WORK, cases, generate, prepare, read, save, torch
from cpu_backend import CPUBackend, PrimedRunner
from runtime import new_engine, frontend


def first_diff(a,b):
    return next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))


def get_cases(out):
    result={}
    for path in sorted((out/'windows').glob('*.json')):
        win=read(path); seed=win['seed'];form=win['form'];refs=read(out/'oracles'/f'{seed}.json')
        for row in win['rows']:
            if row['role']!='normal' or (not row['tokens'] and row['status']!='completed'):continue
            ref=refs[f"{row['case']}|{form}"];obs=row['tokens'];expected=ref if row['status']=='completed' else ref[:len(obs)]
            if obs==expected:continue
            key=f"{seed}-{row['case']}-{form}";entry=result.setdefault(key,dict(row=row,form=form,archived_reference=ref,occurrences=[]));
            earlier=sorted((x for x in win['rows'] if x['status']=='completed' and x.get('worker_done') is not None and x['worker_done']<row['dispatch'] and x.get('lane')==row.get('lane') and x['tenant']==row['tenant'] and x['route']==row['route'] and x['cap']==row['cap']),key=lambda x:x['worker_done'])
            entry['occurrences'].append(dict(arm=win['arm'],rid=row['rid'],history=earlier,prefix=row['prefix'],tokens=obs,status=row['status']))
    return result


def run_variant(engine,front,backend,query,form,reference,scores,resident,primed,history):
    backend.mode(resident);r=PrimedRunner(engine,backend,primed)
    for i,x in enumerate(history):
        previous=prepare(front,dict(x,rid=f'history-{i}'),form);j=r.add(previous);r.advance(previous['rid'],10000,1)
        assert j['snapshot'] is not None
        r.remove(previous['rid'],True)
    j=r.add(query);score_rows=[]
    def collect(mod,args,out):score_rows.append(out.logits[0,-1].detach().float().cpu())
    hook=engine.model.register_forward_hook(collect)
    try:
        while not j['finished']:r.advance(query['rid'],10000,1)
    finally:hook.remove()
    tokens=j['tokens'];pos=None;logits=None
    if tokens!=reference:
        pos=first_diff(tokens,reference);a=reference[pos] if pos<len(reference) else engine.eos;b=tokens[pos] if pos<len(tokens) else engine.eos
        if pos<len(score_rows) and pos<len(scores):logits={'reference_token':a,'served_token':b,'reference_logits':[float(scores[pos][a]),float(scores[pos][b])],'served_logits':[float(score_rows[pos][a]),float(score_rows[pos][b])]}
    return dict(tokens=tokens,parity=tokens==reference,cached=j['used'],first_difference=None if pos is None else pos+1,logits=logits)


def main(results):
    base = results/'cpu'
    identity = run_identity(WORK, 'cpu_parity')
    for device in ('cpu', 'gpu'):
        recorded = read(results/device/'identity.json')
        if (not (results/device/'finished.json').is_file() or recorded['inputs'] != identity['inputs']
                or recorded.get('bundle_id') != identity.get('bundle_id')):
            raise ValueError('completed device inputs differ from this run')
    out = results/'cpu_parity'
    out.mkdir(exist_ok=True)
    preserve_metadata(out/'identity.json', identity, identity.keys(), required=any(out.iterdir()))
    if (out/'finished.json').is_file():
        return
    spec=read(WORK/'data/cpu_diagnostic_protocol.json');targets=get_cases(base)
    bad=list(targets)
    for item in spec['fresh_corrected_additions']:
        seed=item['seed'];idx=item['index'];x=cases(seed,idx)[4];x['rid']=f'new-{seed}';assert 'corrected second addend' in x['body']
        targets[x['rid']]=dict(row=x,form='compact',archived_reference=None,occurrences=[])
    cpus=sorted(os.sched_getaffinity(0))[:4];os.sched_setaffinity(0,set(cpus));e=new_engine(cpus);f=frontend();verify_frontend(e,f);backend=CPUBackend(e);backend.prime()
    results={}
    for name,trial in targets.items():
        path=out/(name+'.json')
        if path.exists():results[name]=read(path);continue
        row=trial['row'];form=trial['form'];query=prepare(f,row,form);backend.mode(False);ref,scores=generate(e,query,True);runs={}
        for label,resident,prefix in [('original_full_prefill',False,False),('resident_full_prefill',True,False),('static_prefix_only',False,True),('resident_static_prefix',True,True)]:
            runs[label]=run_variant(e,f,backend,query,form,ref,scores,resident,prefix,[])
        live=[]
        for occ in trial['occurrences']:
            flag='opt' in occ['arm'];actual=run_variant(e,f,backend,query,form,ref,scores,flag,flag,occ['history']);k=len(occ['tokens']);delivered=actual['tokens'] if occ['status']=='completed' else actual['tokens'][:k]
            live.append(dict(arm=occ['arm'],rid=occ['rid'],history=len(occ['history']),recorded_prefix=occ['prefix'],replayed_prefix=actual['cached'],recorded_tokens=occ['tokens'],reproduced=delivered==occ['tokens'],replay=actual))
        record=dict(name=name,form=form,role='service_disagreement' if name in bad else 'independent_targeted_input',route=row['route'],kind=row['kind'],body=row['body'],gold=row['gold'],reference=ref,reference_text=e.tok.decode(ref,skip_special_tokens=True),archived_reference=trial['archived_reference'],runs=runs,live=live)
        save(path,record);results[name]=record;print(name,{k:v['parity'] for k,v in runs.items()},flush=True)
    from zero_probe import measure
    backend.mode(False);measure(e,f,base/'zero_probe.json')
    save(out/'finished.json',dict(weight_hash=e.weight_hash,cpus=cpus,unique_mismatching_inputs=bad,independent_cases=len(spec['fresh_corrected_additions']),results=len(results),utc=time.time()))

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    main(parser.parse_args().results)
