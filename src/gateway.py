from collections import Counter
from multiprocessing.connection import wait
from time import perf_counter

# E8 plans and injected transports can import this module without importing a device backend.
def _load_legacy():
    global FIRST, GAP, FINAL, TIMEOUT, CANCEL, HORIZON, prepare, common, select, get
    from design import FIRST, GAP, FINAL, TIMEOUT, CANCEL, HORIZON
    from runtime import prepare
    from engine_e5 import common
    from serving import select, get


import sys
if 'design' in sys.modules:
    _load_legacy()
else:
    FIRST = GAP = FINAL = TIMEOUT = CANCEL = HORIZON = prepare = common = select = get = None


def execute(pool, front, arrivals, arm, form, dev):
    if 'e8_transport' in dev:
        from e8_gateway import Gateway
        return Gateway(dev['e8_transport'], dev['prepare'], dev['decode'], dev).run(arrivals)
    if TIMEOUT is None:
        _load_legacy()
    return legacy_execute(pool, front, arrivals, arm, form, dev)


def legacy_execute(pool,front,arrivals,arm,form,dev):
    early=dev.get('early',False)
    width=dev['width']
    # Development control: send a cancellation while the next step is in flight.
    cancel_on_next_step = dev.get('cancel_after_first', ())
    lanes=[dict(active=[],inflight=None,clean=[],awaiting=None,cache={},prior_guest=False) for _ in pool.workers]
    cons=[c for _,c in pool.workers];chan={c:i for i,c in enumerate(cons)}
    original=list(arrivals);idx=0;rows=[];queue=[];events=[];counts=Counter()
    origin=perf_counter()
    def rel():return perf_counter()-origin
    def stop(x,status,cause,at):
        if x['status']!='pending':return
        x.update(status=status,cause=cause,terminal=at)
        if x in queue:queue.remove(x)
        if status=='completed':
            x['text']=front.tok.decode(x['tokens'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            x['correct']=x['text'].strip()==x['gold']
    def expire(x,t):
        if x['status']=='pending' and t>=x['stop']:
            cancel=x['role']=='cancel' and x['rid'] not in cancel_on_next_step
            stop(x,'cancelled' if cancel else 'timeout','client_cancel' if cancel else 'deadline',t)
    def offer(a):
        x=dict(a,status='pending',cause=None,received=rel(),dispatch=None,terminal=None,worker_done=None,cleanup_done=None,
               correct=False,emit=[],tokens=[],prefix=None,pos=None,text=None)
        x['stop']=a['offset']+(CANCEL if a['role']=='cancel' and a['rid'] not in cancel_on_next_step else TIMEOUT)
        rows.append(x)
        try:x['contract']=dev.get('prepare',prepare)(front,x,form)
        except PermissionError:
            stop(x,'rejected','permission',rel());return
        expire(x,rel())
        if x['status']!='pending':return
        now=rel()
        for waiting in queue[:]:expire(waiting,now)
        for lane in lanes:
            for active in lane['active'][:]:
                expire(active,now)
                if active['status']!='pending' and active is not lane['inflight']:
                    detach(active,lane)
        occupied=len(queue)+sum(len(l['active']) for l in lanes)
        x['occupied_on_arrival']=occupied
        if occupied>=7:stop(x,'rejected','capacity',rel())
        else:queue.append(x)
    def detach(x,lane):
        lane['active'].remove(x)
        good=x['status']=='completed'
        lane['clean'].append(x)
        if good:
            c=x['contract'];lane['cache'][c['tenant'],c['route'],c['cap'],c['form']]=c['ids']
    def dispatch(li):
        lane=lanes[li]
        if lane['awaiting'] is not None:return
        for x in lane['active'][:]:
            if x['status']!='pending':detach(x,lane)
        cleanup=[(x['rid'],x['status']=='completed') for x in lane['clean']]
        if not lane['active'] and not queue:
            if cleanup:
                lane['awaiting']=lane['clean'];lane['clean']=[]
                lane['selected_at']=rel()
                cons[li].send(dict(op='cleanup',cleanup=cleanup))
            return
        def saved(x):
            c=x['contract'];old=lane['cache'].get((c['tenant'],c['route'],c['cap'],c['form']))
            return dev['prefix'](c,old)
        def remain(x):
            return max(0,len(x['contract']['ids'])-(x['pos'] if x['pos'] is not None else saved(x)))
        head=(lane['active'] or queue)[0];chosen=head
        w=dev.get('chunk',10000)
        pinned=next((a for a in lane['active'] if a.get('canonical_active')),None)
        if pinned is not None:chosen=pinned
        if pinned is None and early and lane['active'] and not lane['prior_guest']:
            cand=lane['active'][1:] or queue[:2]
            if len(queue) and rel()-queue[0]['offset']>5.775:cand=cand[:1]
            selection=select(head,cand,rel(),remain,dev['costs'],len(lane['active'])==2,counts)
            if selection:chosen,w=selection
        lane['prior_guest']=chosen is not head
        new=None
        if chosen['dispatch'] is None:
            queue.remove(chosen);lane['active'].append(chosen);chosen['dispatch']=rel();chosen['lane']=li
            new=chosen['contract'];chosen['prefix']=saved(chosen);chosen['pos']=chosen['prefix']
        lane['inflight']=chosen
        lane['incumbent']=head['rid']
        lane['selected_at']=rel()
        lane['pinned_resume']=pinned is not None
        lane['awaiting']=lane['clean'];lane['clean']=[]
        cons[li].send(dict(op='step',rid=chosen['rid'],new=new,width=w,verify=width,cleanup=cleanup))
        if chosen['role']=='cancel' and chosen['rid'] in cancel_on_next_step and chosen['tokens']:
            stop(chosen,'cancelled','client_cancel',rel())
    failure=None
    try:
        pool.reset()
        origin=perf_counter()
        while True:
            t=rel()
            while idx<len(original) and original[idx]['offset']<=t:
                offer(original[idx]);idx+=1;t=rel()
            for x in rows:expire(x,t)
            for li in range(len(lanes)):dispatch(li)
            if idx==len(original) and not queue and all(not l['active'] and l['awaiting'] is None for l in lanes):break
            clocks=[x['stop'] for x in rows if x['status']=='pending']
            for lane in lanes:
                if lane['awaiting'] is not None:
                    deadline=lane['selected_at']+dev.get('worker_timeout',120)
                    if rel()>=deadline:raise TimeoutError('worker response timed out')
                    clocks.append(deadline)
            if idx<len(original):clocks.append(original[idx]['offset'])
            timeout=min(.25,max(0,min(clocks,default=t+.1)-rel()))
            for c in wait(cons,timeout):
                li=chan[c];lane=lanes[li];x=lane['inflight'];ev=get(c);lane['inflight']=None;at=rel()
                expected=[(row['rid'],row['status']=='completed') for row in lane['awaiting']]
                if ev.pop('cleaned',None)!=expected:raise RuntimeError('invalid cleanup acknowledgement')
                for row in lane['awaiting']:row['cleanup_done']=at
                lane['awaiting']=None
                if x is None:continue
                if ev['prefix']!=x['prefix']:raise RuntimeError('worker prefix differs from dispatch')
                ev.update(start=ev['start']-origin,end=ev['end']-origin,delivered=at,rid=x['rid'],lane=li,guest=lane['prior_guest'],incumbent=lane['incumbent'],selected_at=lane['selected_at'],pinned_resume=lane['pinned_resume'])
                events.append(ev);x['canonical_active']=ev.get('canonical_active',False);x['pos']+=ev['prefill'];expire(x,at)
                if x['status']=='pending':
                    x['tokens'].extend(ev['tokens'])
                    # All verified tokens in one block become client-visible together.
                    x['emit'].extend([at]*len(ev['tokens']))
                    if ev.get('abort_reason'):stop(x,'aborted',ev['abort_reason'],at)
                    elif ev['done']:stop(x,'completed','worker',at)
                if ev['done'] or x['status']!='pending':
                    x['worker_done']=rel();detach(x,lane)
    except (OSError,EOFError,RuntimeError) as exc:
        failure=str(exc) or type(exc).__name__
        pool.failure=failure
        at=rel()
        for x in rows:stop(x,'aborted','worker_failure',at)
        for a in original[len(rows):]:
            rows.append(dict(a,status='deferred',cause='worker_failure',received=None,
                             dispatch=None,terminal=None,worker_done=None,cleanup_done=None,
                             correct=False,emit=[],tokens=[],text=None,pos=None,prefix=None))
    for x in rows:
        if 'contract' in x:
            c=x.pop('contract');x.update(input_len=len(c['ids']),identity=c['key'],field_len=len(c['field']))
    if len(rows)!=len(original) or any(x['status']=='pending' for x in rows):
        raise RuntimeError('incomplete gateway accounting')
    timing = {'clock_origin':origin} if dev.get('record_clock_origin') else {}
    return dict(**timing,arm=arm,form=form,worker_error=failure,horizon=HORIZON,duration=rel(),rows=rows,events=events,decisions=dict(counts))
