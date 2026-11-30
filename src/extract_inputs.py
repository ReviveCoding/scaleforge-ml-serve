import json
from pathlib import Path
import sys

src=Path(sys.argv[1])/'results/gpu_e6';dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
load=lambda p:json.loads(p.read_text())
fields=('rid','body','audit','tenant','route','cap')
select=lambda x:{k:x[k] for k in fields}
items={}
for div in load(src/'parity_diagnosis.json')['divergences']:
    split,s,c=div['split'],div['seed'],div['case']
    if split not in ('main','mixed'):continue
    key=f'{split}-{s}-{c}';b=load(src/split/f"{s}-{div['arm']}-{div['form']}.json")
    row=next(r for r in b['rows'] if r['rid']==div['rid']); oracle=load(src/('mixed_oracle' if split=='mixed' else 'oracle')/f'{s}.json');ref=next(r for r in oracle if r['case']==c and r['form']==div['form'])
    out=items.setdefault(key,dict(name=key,row=select(row),ref=ref['tokens'],previous=None,prior_length=0,source=[]));out['source'].append([split,s,div['arm'],div['rid'],div['first_different_token_1_based']]);
    if row['prefix']<=out['prior_length']:continue
    prev=[x for x in b['rows'] if x['status']=='completed' and x['worker_done']<=row['dispatch'] and x['lane']==row['lane'] and (x['tenant'],x['route'],x['cap'])==(row['tenant'],row['route'],row['cap'])]
    if prev:
        out['previous']=select(max(prev,key=lambda r:r['worker_done']));out['prior_length']=row['prefix']
(dest/'diagnostic_inputs.json').write_text(json.dumps(list(items.values()),ensure_ascii=False,indent=1));assert len(items)==11
