import queue
import threading
import time
from common import generate, torch, ReleaseRunner
from runtime import ONE, prepare
from diagnose import explicit_inputs


def service_prepare(front,row,form):
    q=prepare(front,row,form)
    q['single_copy']=ONE.fullmatch(row['body']) is not None
    return q


class DiscardRequest(Exception):
    pass


class GreedyStream:
    """The generator waits at each real emitted token until the worker asks for the next one."""
    def __init__(self,engine,q):
        self.events=queue.Queue();self.signal=queue.Queue();self.first=True;self.pending=False
        def run():
            try:
                with torch.device('cuda'):
                    generate(engine,q,streamer=self)
                self.events.put(('end',None))
            except DiscardRequest:pass
            except BaseException as exc:self.events.put(('error',repr(exc)))
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()

    def put(self,value):
        if self.first:
            self.first=False;return
        assert value.numel()==1
        self.events.put(('token',int(value.item())))
        if self.signal.get()=='stop':raise DiscardRequest()

    def end(self):pass

    def next_token(self):
        if self.pending:self.signal.put('next')
        tag,value=self.events.get(timeout=120)
        if tag!='token':raise RuntimeError((tag,value))
        self.pending=True
        return value

    def close(self,completed=False):
        if self.thread.is_alive():
            self.signal.put('next' if completed else 'stop');self.thread.join(60)
        if self.thread.is_alive():raise RuntimeError('canonical stream did not release the model')
        if completed:
            tag,value=self.events.get(timeout=10)
            if tag!='end':raise RuntimeError((tag,value))


class GuardedRunner(ReleaseRunner):
    def __init__(self,engine,margin=1.0):
        self.streams={};self.margin=margin
        self.zero_id=engine.tok.encode('0',add_special_tokens=False)
        assert len(self.zero_id)==1
        super().__init__(engine)

    def cached(self,q):return 0,()

    def remember(self,j):pass

    def clear(self,capacity):
        for stream in self.streams.values():stream.close()
        self.streams.clear();super().clear(capacity)

    def remove(self,rid,complete):
        if rid in self.streams:self.streams.pop(rid).close()
        super().remove(rid,complete)

    def close(self):
        for stream in self.streams.values():stream.close()
        self.streams.clear()

    def canonical(self,j,prefill,prior,start,reason):
        rid=j['rid'];fresh=rid not in self.streams
        if fresh:
            st=GreedyStream(self.e,j);self.streams[rid]=st
            for index,expected in enumerate(prior,1):
                observed=st.next_token()
                if observed!=expected:
                    st.close()
                    del self.streams[rid]
                    j.update(tokens=prior, finished=True, kv=(), snapshot=None)
                    return dict(start=start,end=time.perf_counter(),prefill=prefill,tokens=[],
                                done=True,prefix=0,verify=0,matched=0,mismatch=False,past=None,
                                canonical_active=False,canonical_reason=reason,prior_replayed=index,
                                replay_prefix_equal=False,abort_reason='replay_prefix_mismatch')
        st=self.streams[rid];token=st.next_token();emitted=[] if token==self.e.eos else [token]
        j['tokens']=prior+emitted;j['pos']=len(j['ids']);j['finished']=token==self.e.eos or len(j['tokens'])>=j['cap']
        if j['finished']:self.streams.pop(rid).close(completed=True)
        return dict(start=start,end=time.perf_counter(),prefill=prefill,tokens=emitted,done=j['finished'],prefix=0,verify=0,matched=0,mismatch=False,past=None,
                    canonical_active=not j['finished'],canonical_reason=reason,prior_replayed=len(prior) if fresh else 0,replay_prefix_equal=True)

    def advance(self,rid,width,verify):
        j=self.active[rid];start=time.perf_counter();prior=list(j['tokens']);remaining=len(j['ids'])-j['pos']
        if rid in self.streams or not j['single_copy']:
            return self.canonical(j,remaining,prior,start,'resume' if rid in self.streams else 'schema')
        original=j['field'];trimmed=0
        if prior and prior!=original[:len(prior)] and verify>1:
            while trimmed<len(original) and original[trimmed]==self.zero_id[0]:trimmed+=1
            if trimmed and original[trimmed:trimmed+len(prior)]==prior and any(t!=self.zero_id[0] for t in prior):j['field']=original[trimmed:]
            else:trimmed=0
        grabbed=[]
        def hook(mod,args,out):grabbed.append(out.logits[0].detach())
        handle=self.e.model.register_forward_hook(hook)
        try:
            with explicit_inputs(self.e,True):event=super().advance(rid,width,verify)
        finally:handle.remove();j['field']=original
        n=len(event['tokens'])+int(event['done'] and len(j['tokens'])<j['cap'])
        event['realigned_zero_count']=trimmed;event['canonical_active']=False
        if n:
            assert len(grabbed)==1
            used=grabbed[0][:n] if event['verify'] else grabbed[0][-1:]
            top=used.float().topk(2,dim=-1).values
            min_margin=float((top[:,0]-top[:,1]).min())
            event['min_margin']=min_margin
            if min_margin<=self.margin:
                j['tokens']=prior;j['finished']=False;j['kv']=();j['snapshot']=None
                rec=self.canonical(j,event['prefill'],prior,start,'low_margin');rec['min_margin']=min_margin;rec['discarded_verify']=event['verify'];rec['realigned_zero_count']=trimmed
                return rec
        return event
