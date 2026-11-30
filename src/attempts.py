"""Record the whole scheduled window before warming or dispatching a retry."""
from contextlib import contextmanager
from time import perf_counter, time
from uuid import uuid4

from artifacts import save_new


@contextmanager
def window_attempt(out, destination, group, seed, arm, arrivals):
    attempt_id=uuid4().hex
    directory=out/'attempts'/attempt_id
    scheduled=[{k:row[k] for k in ('rid','role','offset')} for row in arrivals]
    save_new(directory/'started.json',dict(id=attempt_id,utc_start=time(),group=group,
                                          seed=seed,arm=arm,scheduled=scheduled))
    block=dict(attempt_id=attempt_id,group=group,seed=seed,arm=arm)
    start=perf_counter()
    try:
        yield block
        if block.get('worker_error'):raise RuntimeError(block['worker_error'])
        published = block['rows']
        if 'cell' in block:
            published = [r for r in published if not r.get('attempt',0)]
        if [r['rid'] for r in published] != [r['rid'] for r in scheduled]:
            raise ValueError('window did not account for its arrivals')
        block['attempt_seconds']=perf_counter()-start
        save_new(destination,block)
    except BaseException as exc:
        save_new(directory/'interrupted.json',dict(id=attempt_id,utc_end=time(),
                 elapsed=perf_counter()-start,error=type(exc).__name__,detail=str(exc),window=block))
        raise
