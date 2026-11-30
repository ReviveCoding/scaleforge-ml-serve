import os
import time
import traceback
from multiprocessing import Pipe
from threading import Thread
from contextlib import suppress
from common import torch
from serving import get


class Pool:
    def __init__(self,runner,device,cpus):
        self.runner=runner;self.device=device
        parent,child=Pipe()
        def work():
            try:
                os.sched_setaffinity(0,set(cpus))
                with torch.device(device),torch.inference_mode():
                    while True:
                        msg=child.recv()
                        if msg['op']=='stop':
                            break
                        if msg['op']=='reset':
                            runner.clear(1);child.send({'reset':True});continue
                        for k,done in msg['cleanup']:runner.remove(k,done)
                        if msg['op']=='cleanup':
                            child.send({'cleaned':msg['cleanup']})
                            continue
                        if msg.get('inject_failure'):
                            raise ConnectionError('injected development-worker disconnect')
                        if msg['op']=='batch':
                            items=msg['items']
                            if len(items)!=2:raise ValueError('mixed step requires exactly two jobs')
                            for item in items:
                                if item['new'] is not None:runner.add(item['new'])
                            start=time.perf_counter()
                            batch=runner.step([i['rid'] for i in items],[i['width'] for i in items])
                            if device=='cuda':torch.cuda.synchronize()
                            end=time.perf_counter()
                            if batch['batch']!=2:raise RuntimeError('backend did not execute a joint forward')
                            events=[dict(rid=v['rid'],tokens=[] if v['token'] is None else [v['token']],
                                         done=v['finished'],prefill=v['prompt'],start=start,end=end)
                                    for v in batch['events']]
                            child.send(dict(batch_events=events,widths=batch['widths'],cleaned=msg['cleanup']))
                            continue
                        if msg.get('new') is not None:runner.add(msg['new'])
                        start=time.process_time() if device=='cpu' else time.thread_time()
                        event=runner.advance(msg['rid'],msg['width'],msg['verify'])
                        if device=='cuda':torch.cuda.synchronize()
                        event['end']=time.perf_counter()
                        event['cpu_seconds']=(time.process_time() if device=='cpu' else time.thread_time())-start
                        event['telemetry_schema']=2
                        event['cpu_seconds_scope']='process' if device=='cpu' else 'worker_thread'
                        event['cleaned']=msg['cleanup']
                        child.send(event)
            except BaseException:
                self.failure=traceback.format_exc()
                with suppress(OSError):child.send({'error':self.failure})
            finally:
                try:
                    if hasattr(runner,'close'):runner.close()
                except Exception:
                    self.failure=traceback.format_exc()
                finally:child.close()
        self.failure=None
        thread=Thread(target=work,daemon=True);self.workers=[(thread,parent)];thread.start()

    def reset(self):
        if self.failure:raise RuntimeError('worker pool is unusable: '+self.failure)
        for _,c in self.workers:
            c.send({'op':'reset'})
            if not c.poll(120):raise TimeoutError('worker reset timed out')
            if get(c)!={'reset':True}:raise RuntimeError('invalid worker reset reply')

    def close(self):
        for t,c in self.workers:
            if t.is_alive():
                with suppress(OSError):c.send({'op':'stop'})
            t.join(15)
            c.close()
            if t.is_alive():
                self.failure='worker did not release the engine'
                raise TimeoutError(self.failure)
            if self.failure:raise RuntimeError(self.failure)


def isolated(r,q,chunk=10000,width=1):
    r.clear(1);t=time.perf_counter();j=r.add(q);first=None;events=[]
    while not j['finished']:
        v=r.advance(q['rid'],chunk,width)
        if next(r.e.model.parameters()).is_cuda:torch.cuda.synchronize()
        stamp=time.perf_counter()-t
        if v['tokens'] and first is None:first=stamp
        events.append({'t':stamp,'emit':v['tokens'],'prefill':v['prefill'],'verify':v['verify'],'mismatch':v['mismatch']})
    return dict(tokens=j['tokens'],abort_reason=v.get('abort_reason') if events else None,first=first,elapsed=time.perf_counter()-t,prefix=j['used'],events=events)
