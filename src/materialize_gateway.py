from pathlib import Path
import hashlib
import sys

p=Path(sys.argv[1]);dest=Path(sys.argv[2]);src=p.read_text();start=src.index('def execute(')
# Retain the E6 admission, queue, cancellation and clock code. Only expose the experimental switches.
src=src[start:];prefix='from collections import Counter\nfrom multiprocessing.connection import wait\nfrom time import perf_counter\nfrom design import FIRST, GAP, FINAL, TIMEOUT, CANCEL, HORIZON\nfrom runtime import prepare\nfrom engine_e5 import common\nfrom serving import select, get\n\n'
changes=[("early=arm in ('early','both')", "early=dev.get('early',False)"),("width=dev['width'] if arm in ('verify','both') else 1","width=dev['width']"),('return common(old,c[\'ids\']) if old else 0',"return dev['prefix'](c,old)"),('w=32 if early else 10000',"w=dev.get('chunk',10000)"),('lane[\'inflight\']=chosen',"lane['inflight']=chosen\n        lane['incumbent']=head['rid']\n        lane['selected_at']=rel()"),("rid=x['rid'],lane=li,guest=lane['prior_guest']","rid=x['rid'],lane=li,guest=lane['prior_guest'],incumbent=lane['incumbent'],selected_at=lane['selected_at']")]
for old,new in changes:
    assert src.count(old)==1,old
    src=src.replace(old,new)
# A suspended native generation owns the single adapter slot until its next token or cancellation.
# CPU and E6 comparator paths retain their original scheduling behavior.
prefix=prefix.replace('from runtime import prepare', 'from runtime import prepare')
src=src.replace("try:x['contract']=prepare(front,x,form)", "try:x['contract']=dev.get('prepare',prepare)(front,x,form)")
src=src.replace("if early and lane['active'] and not lane['prior_guest']:", "pinned=next((a for a in lane['active'] if a.get('canonical_active')),None)\n        if pinned is not None:chosen=pinned\n        if pinned is None and early and lane['active'] and not lane['prior_guest']:")
src=src.replace("events.append(ev);x['pos']+=ev['prefill'];expire(x,at)", "events.append(ev);x['canonical_active']=ev.get('canonical_active',False);x['pos']+=ev['prefill'];expire(x,at)")
src=src.replace("lane['selected_at']=rel()", "lane['selected_at']=rel()\n        lane['pinned_resume']=pinned is not None")
src=src.replace("selected_at=lane['selected_at']", "selected_at=lane['selected_at'],pinned_resume=lane['pinned_resume']")
dest.write_text(prefix+src)
