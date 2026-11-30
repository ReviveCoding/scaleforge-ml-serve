"""Exercise existing delivery contracts with fake dependencies, clocks and transports."""
import importlib.util
from pathlib import Path
import queue
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[1]


def load(name, stubs):
    spec = importlib.util.spec_from_file_location('tested_'+name, ROOT/'src'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class CanonicalTests(unittest.TestCase):
    def setUp(self):
        self.mod = load('gpu_policy', {'common': NS(generate=None, torch=None, ReleaseRunner=object),
                                      'runtime': NS(ONE=None, prepare=None), 'diagnose': NS(explicit_inputs=None)})

    def canonical(self, tokens, prior, cap):
        stream = NS(next_token=iter(tokens).__next__, close=lambda **kw: None)
        runner = self.mod.GuardedRunner.__new__(self.mod.GuardedRunner)
        runner.e = NS(eos=99); runner.streams = {}
        job = dict(rid='r', ids=[1,2], tokens=prior, cap=cap)
        with patch.object(self.mod, 'GreedyStream', return_value=stream):
            event = runner.canonical(job, 2, prior, 0, 'schema')
        return event, job, runner

    def test_eos_cap_and_replay_mismatch(self):
        event, job, runner = self.canonical([99], [], 3)
        self.assertEqual(event['tokens'], []); self.assertTrue(event['done'])
        event, job, runner = self.canonical([8], [], 1)
        self.assertEqual(job['tokens'], [8]); self.assertTrue(event['done'])
        event, job, runner = self.canonical([7,8], [6], 3)
        self.assertFalse(event['replay_prefix_equal'])
        self.assertEqual(event['prior_replayed'], 1)
        self.assertFalse(event['canonical_active'])
        self.assertEqual(job['tokens'], [6])
        self.assertEqual(event['tokens'], [])
        self.assertEqual(event['abort_reason'], 'replay_prefix_mismatch')
        self.assertFalse(runner.streams)
        event, job, runner = self.canonical([99], [6], 3)
        self.assertEqual(event['abort_reason'], 'replay_prefix_mismatch')
        self.assertTrue(job['finished'])

    def test_stream_error_missing_response_and_shutdown_failure(self):
        stream = self.mod.GreedyStream.__new__(self.mod.GreedyStream)
        stream.pending = False; stream.signal = queue.Queue()
        class Events:
            def get(self, **kwargs): raise queue.Empty
        stream.events = Events()
        with self.assertRaises(queue.Empty): stream.next_token()
        stream.events = queue.Queue(); stream.events.put(('error', 'fake failure'))
        with self.assertRaises(RuntimeError): stream.next_token()
        stream.thread = NS(is_alive=lambda: True, join=lambda timeout: None)
        with self.assertRaisesRegex(RuntimeError, 'did not release'): stream.close()


class WorkerTests(unittest.TestCase):
    def test_clock_scope_and_exception_forwarding(self):
        for device in ('cpu', 'cuda'):
            for fail in (False, True):
                with self.subTest(device=device, fail=fail):
                    torch = NS(device=lambda _: nullcontext(), inference_mode=nullcontext,
                               cuda=NS(synchronize=lambda: None))
                    mod = load('worker', {'common': NS(torch=torch), 'serving': NS(get=None)})
                    messages = iter([dict(op='step', cleanup=[], rid='r', width=1, verify=1), dict(op='stop')])
                    sent = []
                    child = NS(recv=messages.__next__, send=sent.append, close=lambda: None)
                    class Thread:
                        def __init__(self, target, **kwargs): self.target=target
                        def start(self): self.target()
                    def advance(*args):
                        if fail: raise RuntimeError('fake worker failure')
                        return {}
                    runner = NS(advance=advance)
                    with patch.object(mod, 'Pipe', return_value=(None, child)), patch.object(mod, 'Thread', Thread), \
                         patch.object(mod.os, 'sched_setaffinity'), \
                         patch.object(mod.time, 'process_time', side_effect=[10,13]) as process, \
                         patch.object(mod.time, 'thread_time', side_effect=[20,22]) as thread:
                        mod.Pool(runner, device, [0])
                    if fail:
                        self.assertIn('fake worker failure', sent[0]['error'])
                    else:
                        self.assertEqual(sent[0]['cpu_seconds'], 3 if device=='cpu' else 2)
                        self.assertEqual(sent[0]['cpu_seconds_scope'], 'process' if device=='cpu' else 'worker_thread')
                        self.assertEqual(sent[0]['telemetry_schema'], 2)
                        self.assertEqual((process.call_count,thread.call_count), (2,0) if device=='cpu' else (0,2))


class GatewayTests(unittest.TestCase):
    def run_gateway(self, count=1, late=False, pinned=False):
        now = [0.0]; pending = []; sent = []; steps = {}
        def prepare(front, row, form):
            return dict(row, ids=[1], key='id', field=[], form=form)
        mod = load('gateway', {'design': NS(FIRST=1,GAP=1,FINAL=10,TIMEOUT=10,CANCEL=2,HORIZON=18),
                              'runtime': NS(prepare=prepare), 'engine_e5': NS(common=None),
                              'serving': NS(select=lambda head,cand,*args: (cand[0],1) if cand else None,
                                            get=lambda c: pending.pop(0))})
        def send(msg):
            sent.append(msg)
            if msg['op']=='cleanup':
                pending.append(dict(cleaned=msg['cleanup']))
                return
            rid=msg['rid']; steps[rid]=steps.get(rid,0)+1
            active=pinned and rid=='r0' and steps[rid]==1
            pending.append(dict(cleaned=msg['cleanup'],start=now[0],end=now[0],prefix=0,tokens=[3,4],prefill=0,
                                done=not active,canonical_active=active))
        conn = NS(send=send)
        # Gateway maps connection objects by identity.
        class Connection:
            pass
        conn = Connection(); conn.send=send
        def wait(cons, timeout):
            now[0] += 11 if late else .1
            return cons if pending else []
        rows=[dict(rid=f'r{i}',offset=0,role='normal',tenant='a',route='base',cap=9,gold='ok') for i in range(count)]
        pool=NS(workers=[(None,conn)],reset=lambda: None)
        with patch.object(mod, 'perf_counter', side_effect=lambda: now[0]), patch.object(mod, 'wait', wait):
            result=mod.execute(pool,NS(tok=NS(decode=lambda *a,**k:'ok')),rows,'arm','full',
                               dict(width=1,prefix=lambda *a:0,early=pinned,costs={}))
        return result, sent

    def test_block_delivery_timestamp_and_capacity_denominator(self):
        result, _ = self.run_gateway(count=9)
        self.assertEqual(len(result['rows']),9)
        self.assertEqual(sum(r['cause']=='capacity' for r in result['rows']),2)
        self.assertEqual(result['rows'][0]['emit'],[.1,.1])

    def test_expired_delivery_not_visible(self):
        result, _ = self.run_gateway(late=True)
        self.assertEqual(result['rows'][0]['status'],'timeout')
        self.assertEqual(result['rows'][0]['tokens'],[])
        self.assertEqual(len(result['events']),1)
        self.assertIsNotNone(result['rows'][0]['cleanup_done'])

    def test_canonical_lane_ownership(self):
        result, sent = self.run_gateway(count=2,pinned=True)
        self.assertEqual([s['rid'] for s in sent if s['op']=='step'],['r0','r0','r1'])
        self.assertTrue(result['events'][1]['pinned_resume'])


class ResumeEntryTests(unittest.TestCase):
    def test_changed_configuration_refuses_before_model_or_metadata(self):
        import json
        import tempfile
        from unittest.mock import Mock
        from artifacts import run_destination, run_identity
        for device in ('cpu','gpu'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);(root/'data').mkdir();(root/'src').mkdir()
                protocol=root/'data/protocol.json';protocol.write_text('{"seed":1}')
                out=root/'run';run_destination(out,run_identity(root,device))
                (out/'environment.json').write_bytes(b'sealed environment')
                before={p.name:p.read_bytes() for p in out.iterdir()}
                protocol.write_text('{"seed":2}')
                build=Mock(side_effect=AssertionError('model must not be loaded'))
                common=NS(WORK=root,E6=root,generate=None,prepare=None,
                          read=lambda p:json.loads(p.read_text()),save=None,torch=None,
                          cases=None,workload=None,ReleaseRunner=None)
                stubs={'common':common,'cpu_backend':NS(CPUBackend=None,PrimedRunner=None,plain_prefix=None),
                       'runtime':NS(new_engine=build,frontend=None), 'gateway':NS(execute=None),
                       'worker':NS(Pool=None,isolated=None),'gpu_diagnostic':NS(build=build,telemetry=None,compute_pids=None),
                       'gpu_policy':NS(service_prepare=None,GuardedRunner=None)}
                mod=load('run_'+device,stubs)
                with self.assertRaisesRegex(ValueError,'identity'):
                    if device=='cpu':mod.main(out,resume=True)
                    else:mod.run('bench',out,resume=True)
                build.assert_not_called()
                self.assertEqual(before,{p.name:p.read_bytes() for p in out.iterdir()})
