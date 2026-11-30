"""Reconstruct G2 E7 scores from request tokens, release-matched independent outputs and real event clocks."""
import argparse
import csv
import itertools
import json
import math
import random
import statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from eligibility import expected_cells, require, validate_matrix

FIRST=4.331527035000363
GAP=0.7219211725000605
FINAL=7.219211725000605
NORMAL=16

def read(p):return json.loads(Path(p).read_text())

def quant(x,p):
    if not x:return None
    v=sorted(x);n=p*(len(v)-1);k=int(n);return v[k]+(v[min(k+1,len(v)-1)]-v[k])*(n-k)

def paired(seq, *, repetitions=30000):
    x=list(seq);n=len(x);require(n, 'empty paired comparison')
    rng=random.Random(480617);obs=sum(x)
    bootstrap=[sum(x[i] for i in rng.choices(range(n),k=n))/n for _ in range(repetitions)]
    p=sum(abs(sum(a*b for a,b in zip(signs,x)))>=abs(obs)-1e-9 for signs in itertools.product((-1,1),repeat=n))/(2**n)
    return dict(diff=x,mean=obs/n,low=quant(bootstrap,.025),high=quant(bootstrap,.975),p_exact=p)

def write_csv(path,items,empty_columns=()):
    keys=list(dict.fromkeys(k for r in items for k in r)) if items else list(empty_columns)
    if not keys:return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(items)

def nosame(seq):return len(seq)==len(set(seq))

def expected(seed,index):
    times=[0,.43,.82,1.17,1.54,1.94,2.43,2.94,6,7.7,9.4,11.1,12.8,14.4,16.,17.6]
    return {(seed,w,(k+index+4*w)%8):t for j,t in enumerate(times) for w,k in [divmod(j,8)]}


def count_attempts(directory, completed, planned=None):
    """One ended window per scheduled cell, plus every interrupted or orphaned try."""
    counts=Counter(attempts=0,normal_offers=0,offers=0,interrupted=0,incomplete=0,
                   completed_windows=0,known_wall_seconds=0.,unknown_duration_attempts=0)
    failed_statuses=Counter()
    published={}
    additional_cells=set()
    recorded_cells=set()
    for block in completed:
        recorded_cells.add((block.get('group','structured'),block['seed'],block['arm']))
        counts['attempts']+=1
        counts['completed_windows']+=1
        counts['offers']+=len(block['rows'])
        counts['normal_offers']+=sum(r['role']=='normal' for r in block['rows'])
        counts['known_wall_seconds']+=block.get('attempt_seconds',block['duration'])
        attempt_id=block.get('attempt_id')
        if attempt_id:
            if attempt_id in published:raise ValueError('duplicate published attempt')
            published[attempt_id]=block

    def failed(cell,scheduled,rows,elapsed,incomplete):
        additional_cells.add((cell.get('group','structured'),cell['seed'],cell['arm']))
        counts['attempts']+=1
        counts['incomplete' if incomplete else 'interrupted']+=1
        counts['offers']+=len(scheduled)
        states={r['rid']:r for r in rows}
        if len(states)!=len(rows) or set(states)-{r['rid'] for r in scheduled}:
            raise ValueError('failed attempt contains unexpected or duplicate rows')
        for r in scheduled:
            if r['role']=='normal':
                counts['normal_offers']+=1
                failed_statuses[states.get(r['rid'],{}).get('status','incomplete')]+=1
        if elapsed is None:counts['unknown_duration_attempts']+=1
        else:counts['known_wall_seconds']+=elapsed

    for folder in sorted((directory/'attempts').glob('*')):
        start=read(folder/'started.json')
        if start['id']!=folder.name:raise ValueError('attempt identity mismatch')
        scheduled=start['scheduled']
        if len({r['rid'] for r in scheduled})!=len(scheduled):raise ValueError('duplicate scheduled RID')
        terminal=folder/'interrupted.json'
        block=published.pop(folder.name,None)
        if block is not None:
            if (terminal.exists() or any(block[k]!=start[k] for k in ('group','seed','arm'))
                    or [(r['role'],r['rid']) for r in scheduled]!=[(r['role'],r['rid']) for r in block['rows']]):
                raise ValueError('published window conflicts with attempt record')
        elif terminal.exists():
            record=read(terminal)
            if record['id']!=folder.name:raise ValueError('interrupted attempt identity mismatch')
            failed(start,scheduled,record['window'].get('rows',[]),record['elapsed'],False)
        else:
            failed(start,scheduled,[],None,True)
    if published:raise ValueError('published window lacks its start record')
    for path in sorted((directory/'interrupted').glob('*.json')):
        block=read(path)
        failed(block,block['rows'],block['rows'],block.get('duration'),False)
    if planned is not None:
        not_started=planned-(recorded_cells | additional_cells)
        counts['planned_windows']=len(planned)
        counts['planned_normal_offers']=NORMAL*len(planned)
        counts['not_started_windows']=len(not_started)
        counts['not_started_normal_offers']=NORMAL*len(not_started)
    return dict(counts,failed_statuses=dict(failed_statuses),
                additional_attempt_cells=[dict(group=g,seed=s,arm=a) for g,s,a in sorted(additional_cells)])


def cancel_outcome(row,events):
    status,cause=row['status'],row['cause']
    dispatched=row.get('dispatch') is not None
    delivered=[(token,event['delivered']) for event in events if event['delivered']<row['stop']
               for token in event['tokens']]
    if (row['tokens']!=[t for t,_ in delivered] or row['emit']!=[at for _,at in delivered]
            or (not dispatched and (events or row['tokens']))):
        raise ValueError('cancel control has inconsistent deliveries')
    if status=='rejected' and cause=='capacity' and not dispatched:return 'capacity'
    if status=='cancelled' and cause=='client_cancel' and row['terminal']>=row['stop']:
        outcome='inflight' if dispatched else 'queued'
    elif status=='completed' and dispatched and row['terminal']<row['stop']:
        outcome='completed_before_cancel'
    elif status=='aborted' and dispatched:
        outcome='aborted'
    else:raise ValueError('invalid cancel control transition')
    if dispatched and 'cleanup_done' in row:
        ack=row['cleanup_done']
        if ack is None or ack<row['terminal']:raise ValueError('cancel control cleanup unacknowledged')
    return outcome


def evaluate(root,partial=False,output=None):
    if output is None:raise ValueError('an explicit fresh --output directory is required')
    out=Path(output)
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    spec=read(root/'data/protocol.json')
    requests=[];blocks=[];devs={};windows={};pair_inputs={};events=[];oracle_sets={};assertions=Counter()
    attempt_counts={}
    for device in ('cpu','gpu'):
        published=[]
        r=root/'results'/device
        if not partial:require((r/'finished.json').is_file(), f"missing completion marker: {device}")
        for path in sorted((r/'windows').rglob('*.json')):
            block=read(path);group='structured' if device=='cpu' else block['group'];s=block['seed'];arm=block['arm'];form=block['form'];rows=block['rows'];ev=block['events'];index=block['index']
            published.append(dict(attempt_id=block.get('attempt_id'),group=group,seed=s,arm=arm,
                                  rows=[dict(role=r['role'],rid=r['rid']) for r in rows],
                                  attempt_seconds=block.get('attempt_seconds',block['duration']),duration=block['duration']))
            require(len(rows)==18 and nosame([x['rid'] for x in rows]), 'unexpected window size or duplicate request'); require(Counter(x['role'] for x in rows)=={'normal':16,'acl':1,'cancel':1}, 'incorrect role denominator')
            timing=expected(s,index); orc_path=(r/'oracles'/f'{s}.json') if device=='cpu' else (r/'oracles'/group/f'{s}.json');refs=read(orc_path)
            fingerprint=[(x['rid'],x['offset'],x['tenant'],x['route'],x['body'],x['audit'],x['gold'],x['cap']) for x in rows]
            k=device,group,s;require(pair_inputs.setdefault(k,fingerprint)==fingerprint, 'paired inputs differ')
            e_by=defaultdict(list)
            for v in ev:
                require(v['end']>=v['start'] and v['delivered']+1.e-5>=v['end'], 'invalid worker event clock');e_by[v['rid']].append(v)
                if v['guest'] and not v.get('pinned_resume'):
                    events.append(dict(device=device,group=group,seed=s,arm=arm,donor=v.get('incumbent'),recipient=v['rid'],start=v['start'],end=v['end'],issued=len(v['tokens'])))
            recs={};count=Counter();slices=defaultdict(Counter)
            for x in rows:
                role=x['role'];rid=x['rid'];tok=x['tokens'];emit=x['emit'];complete=x['status']=='completed';ce=e_by[rid]
                require(len(tok)==len(emit) and emit==sorted(emit) and x['received']>=x['offset']-1e-5 and x['terminal']>=x['offset']-1e-5, 'invalid request clock or token count')
                if role=='acl':
                    require(x['cause']=='permission' and not ce and not tok, 'ACL control produced activity');assertions['ACL_rejections']+=1;continue
                if role=='cancel':
                    outcome=cancel_outcome(x,ce)
                    assertions['cancel_'+outcome]+=1
                    assertions['cancel_controls']+=1
                    continue
                require(timing[(s,x['wave'],x['case'])]==x['offset'], 'arrival schedule mismatch')
                reported_received=[(token,v['delivered']) for v in ce if v['delivered']<x['stop'] for token in v['tokens']]
                require([token for token,_ in reported_received]==tok and all(abs(t-u)<1e-6 for (_,t),u in zip(reported_received,emit)), 'recorded tokens or delivery times differ')
                ref=refs[f"{x['case']}|{form}" if device=='cpu' else str(x['case'])]
                exact=(tok==ref) if complete else (tok==ref[:len(tok)]);correct=bool(complete and x['text'].strip()==x['gold']);require(x['correct']==correct, 'recorded correctness differs')
                tt=emit[0]-x['offset'] if emit else None;g=[b-a for a,b in zip(emit,emit[1:])];gap95=quant(g,.95);elapsed=x['terminal']-x['offset']
                first=tt is not None and tt<=FIRST;final=complete and correct and elapsed<=FINAL;valid_gap=(gap95 is not None and gap95<=GAP) or len(tok)==1;good=bool(first and valid_gap and final);strict=good and exact
                delivered=bool(tok or complete);scope='public' if x['kind']=='public_math' else 'structured'
                row=dict(device=device,group=group,seed=s,arm=arm,form=form,rid=rid,scope=scope,kind=x['kind'],tenant=x['tenant'],route=x['route'],wave=x['wave'],position=x['position'],cap=x['cap'],status=x['status'],cause=x['cause'],ttft=tt,gap95=gap95,elapsed=elapsed,prefix=x['prefix'],n_tokens=len(tok),complete=int(complete),correct=int(correct),first=int(first),final=int(final),long_final=int(final and x['size']=='long'),good=int(good),strict=int(strict),parity_evaluable=int(delivered),parity=int(exact) if delivered else None,finish_mismatch=int(complete and not exact),partial_mismatch=int(not complete and bool(tok) and not exact))
                requests.append(row);recs[rid]=row
                keys={'normal':1,'completed':complete,'correct':correct,'first':first,'final':final,'long_final':row['long_final'],'good':good,'strict':strict,'finish_mismatch':row['finish_mismatch'],'partial_evaluable':not complete and bool(tok),'partial_mismatch':row['partial_mismatch'],'evaluated_outputs':delivered,'first_observed':bool(emit),'capacity':x['cause']=='capacity','timeout':x['status']=='timeout','replayed_prefix_mismatch':sum(not a.get('replay_prefix_equal',True) for a in ce),'realigned_calls':sum(bool(a.get('realigned_zero_count')) and (a['verify'] or a.get('discarded_verify',0))>0 for a in ce),'guard_fallbacks':sum(a.get('canonical_reason')=='low_margin' for a in ce),'verify_calls':sum(a['verify']>0 for a in ce),'donations':sum(a['guest'] and not a.get('pinned_resume') for a in ce)}
                count.update(keys);slices[scope].update(keys)
            tag=(device,group,arm);windows.setdefault(tag,{})[s]={'counts':dict(count),'rows':recs,'scope':dict(slices)}
            blocks.append(dict(device=device,group=group,arm=arm,seed=s,utc_start=block['utc_start'],utc_end=block['utc_end'],duration=block['duration'],**count));assertions['complete_windows']+=1;assertions['normal_request_decisions']+=len(recs)
        planned={(g,seed,arm) for d,g,seed,arm in expected_cells(spec) if d==device}
        attempt_counts[device]=count_attempts(r,published,planned)
    if not partial:validate_matrix(blocks,spec)
    totals={};comparisons={};mixed_slices={}
    for (dev,g,arm),ss in sorted(windows.items()):
        tag=f'{dev}/{g}/{arm}';totals[tag]=dict(sum((Counter(b['counts']) for b in ss.values()),Counter()));totals[tag]['seeds']=len(ss)
        if g!='structured':
            mixed_slices[tag]={sl:dict(sum((Counter(b['scope'].get(sl,{})) for b in ss.values()),Counter())) for sl in ('structured','public')}
    for dev,g in sorted({(d,g) for d,g,a in windows}):
        checks=([('opt_full','full'),('compact','full'),('opt_compact','compact'),('opt_compact','full'),('opt_compact','opt_full')] if dev=='cpu' else [('guard_verify','exact_scalar'),('exact_scalar','e6_fcfs'),('guard_verify','e6_fcfs'),('chunk_verify','guard_verify'),('early_verify','chunk_verify'),('early_verify','guard_verify')])
        for a,b in checks:
            if (dev,g,a) not in windows or (dev,g,b) not in windows:continue
            aa=windows[dev,g,a];bb=windows[dev,g,b];seeds=sorted(set(aa)&set(bb));
            if not seeds:continue
            deltas={k:paired([aa[s]['counts'].get(k,0)-bb[s]['counts'].get(k,0) for s in seeds]) for k in ('strict','good','first','final','long_final')}
            won=lost=0
            for s in seeds:
                for rid,x in aa[s]['rows'].items():
                    change=x['strict']-bb[s]['rows'][rid]['strict'];won+=change==1;lost+=change==-1
            require(won-lost==sum(deltas['strict']['diff']), 'paired win/loss mismatch');all_parity=all(aa[s]['counts'].get(k,0)==0 for s in seeds for k in ('finish_mismatch','partial_mismatch','replayed_prefix_mismatch'))
            retried=any(cell['group']==g and cell['arm'] in (a,b) and cell['seed'] in seeds
                        for cell in attempt_counts[dev]['additional_attempt_cells'])
            comparisons[f'{dev}/{g}/{a}-{b}']=dict(n=len(seeds),won=won,lost=lost,all_candidate_parity=all_parity,gate=None if partial or retried else all_parity and deltas['strict']['low']>0 and deltas['final']['low']>=0 and deltas['long_final']['low']>=0,deltas=deltas)
    donation_pairs=[]
    for v in events:
        if v['arm']!='early_verify':continue
        k=(v['device'],v['group']);s=v['seed'];a=windows.get((*k,'early_verify'),{}).get(s);c=windows.get((*k,'chunk_verify'),{}).get(s)
        for role in ('donor','recipient'):
            rid=v[role];v[f'{role}_strict_delta']=None if not (c and a and rid in a['rows'] and rid in c['rows']) else a['rows'][rid]['strict']-c['rows'][rid]['strict']
        donation_pairs.append(v)
    micro={};files=sorted((root/'results/cpu/micro').glob('*.json'))
    if files:
        rows=[read(p) for p in files]
        for arm in rows[0]['runs']:
            runs=[x['runs'][arm] for x in rows];tt=[x['first'] for x in runs if x['first'] is not None];micro[arm]=dict(n=len(runs),first_observed=len(tt),median_ttft=st.median(tt) if tt else None,first_on_time=sum(t<=FIRST for t in tt),matched=sum(x['match'] for x in runs),median_prefill_tokens=st.median(x['input_len']-x['prefix'] for x in runs))
    diagnostic_path = root/('results/diagnostic/diagnostic.json' if (root/'bundle.json').is_file() else 'results/diagnostic.json')
    diag=read(diagnostic_path) if diagnostic_path.exists() else {};diagnostic={}
    for variant in sorted({k for v in diag.values() for k in v['variants']}):
        rec=[v['variants'][variant] for v in diag.values() if variant in v['variants']];diagnostic[variant]=dict(n=len(rec),match=sum(v['parity'] for v in rec),logged=sum(v['divergence'] is not None for v in rec))
    diag_meta=dict(n=len(diag),repeat_equal=sum(v['repeat_equal'] for v in diag.values()),archived_equal=sum(v['archived_equal'] for v in diag.values()),variants=diagnostic)
    source_reports=[]
    for v in sorted((root/'results/cpu/oracles').glob('*.json')):
        refs=read(v);g=next((p for p in (root/'results/cpu/windows').glob(v.stem+'-full.json')),None)
        if not g:continue
        b=read(g);by={x['case']:x for x in b['rows'] if x['role']=='normal'}
        source_reports.append(dict(seed=int(v.stem),cases=len(by),changed=sum(refs[f'{k}|full']!=refs[f'{k}|compact'] for k in by)))
    if not partial:
        require(len(files)==len(spec['cpu_micro_seeds']) and len(diag)==11, 'incomplete diagnostic or CPU micro results')
        require(len([b for b in blocks if b['device']=='cpu'])==len(spec['cpu_main_seeds'])*4, 'CPU window count mismatch')
        require(len([b for b in blocks if b['device']=='gpu'])==len(spec['gpu_main_seeds'])*5+len(spec['gpu_mix_seeds'])*16, 'GPU window count mismatch')
        require(read(root/'results/gpu/qualification.json')['passed'], 'qualification failed')
    result=dict(attempts=attempt_counts,assertions=dict(assertions),totals=totals,comparisons=comparisons,mixed_slices=mixed_slices,cpu_micro=micro,diagnostic=diag_meta,oracle_form_changes=source_reports,partial=partial)
    out.mkdir(parents=True,exist_ok=False)
    with (out/'summary.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    write_csv(out/'requests.csv',requests);write_csv(out/'windows.csv',blocks);write_csv(out/'scheduling_transfers.csv',donation_pairs,['device','group','seed','arm','donor','recipient','start','end','issued','donor_strict_delta','recipient_strict_delta'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--partial',action='store_true');p.add_argument('--output',type=Path,required=True);args=p.parse_args();res=evaluate(args.root,args.partial,args.output);print(res['assertions'])
