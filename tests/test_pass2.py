import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis')]
from test_contracts import load


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.arms=('exact_scalar','guard_verify','chunk_verify')
        self.names=[f'old-{i}' for i in range(11)]+[f'qual-{i}' for i in range(8)]
        common=NS(WORK=self.root,E6=None,generate=None,read=lambda p:json.loads(p.read_text()),
                  save=None,prepare=None,torch=None,cases=lambda *_:[{} for _ in range(8)],
                  workload=None,ReleaseRunner=None)
        self.mod=load('run_gpu',dict(common=common,cpu_backend=NS(plain_prefix=None),
            gpu_diagnostic=NS(build=None,telemetry=None,compute_pids=None),
            gpu_policy=NS(service_prepare=None,GuardedRunner=None),runtime=NS(frontend=None),
            gateway=NS(execute=None),worker=NS(Pool=None,isolated=None)))
        (self.root/'data').mkdir()
        (self.root/'data/diagnostic_inputs.json').write_text(json.dumps(
            [dict(name=name,row={}) for name in self.names[:11]]))
        self.path=self.root/'qual/margin1.0';self.path.mkdir(parents=True)
        for name in self.names:
            (self.path/(name+'.json')).write_text(json.dumps(dict(name=name,reference=[3],
                runs={arm:dict(tokens=[3],parity=True,steps=1,verified=0) for arm in self.arms})))

    def test_qualification_validates_every_cached_arm_and_token(self):
        self.assertEqual(self.mod.certify(None,None,self.root,1.0)['matched'],57)
        path=self.path/'qual-0.json';original=path.read_text()
        for kind in ('empty','missing','inconsistent','bad-token'):
            item=json.loads(original)
            if kind=='empty':item['runs']={}
            if kind=='missing':del item['runs']['chunk_verify']
            if kind=='inconsistent':item['runs']['exact_scalar']['tokens']=[4]
            if kind=='bad-token':item['runs']['exact_scalar']['tokens']=[True]
            path.write_text(json.dumps(item))
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                self.mod.certify(None,None,self.root,1.0)


class CancellationTests(unittest.TestCase):
    def test_expiry_before_offer_and_acknowledged_cleanup(self):
        requests=[dict(rid=str(i),offset=0 if i<7 else 2,role='cancel' if i==1 else 'normal',
                       tenant='A',route='base',cap=6,gold='g') for i in range(8)]
        window,messages=self.run_window(requests,first_wait=2)
        self.assertEqual(window['rows'][1]['status'],'cancelled')
        self.assertEqual(window['rows'][7]['status'],'completed')
        self.assertEqual(window['rows'][7]['occupied_on_arrival'],6)
        self.assertEqual(sum(len(m['cleanup']) for m in messages),7)
        self.assertIsNone(window['rows'][1]['cleanup_done'])

    def run_window(self,rows,first_wait=0,drop=False,fail=False,step=None,cancel_after=()):
        now=[0.0];pending=[];messages=[]
        def get(c):
            if fail:raise RuntimeError('failed step')
            return pending.pop(0)
        mod=load('gateway',dict(design=NS(FIRST=1,GAP=1,FINAL=10,TIMEOUT=10,CANCEL=2,HORIZON=18),
             runtime=NS(prepare=lambda f,x,form:dict(x,ids=[1],key='id',field=[],form=form)),
             engine_e5=NS(common=None),serving=NS(select=None,get=get)))
        class Connection:
            def send(self,m):
                messages.append(m)
                ev=dict(cleaned=m['cleanup'])
                if m['op']=='step':
                    ev.update(start=now[0],end=now[0],prefix=0,tokens=[1],prefill=1,done=True)
                    if step:ev.update(step(m,now))
                pending.append(ev)
        def wait(cs,t):
            if now[0]>30:raise AssertionError('gateway did not terminate')
            if now[0]==0 and first_wait:
                now[0]=first_wait
                return []
            now[0]+=max(t,.01) if drop else .01
            return cs if pending and not drop else []
        with patch.object(mod,'perf_counter',side_effect=lambda:now[0]),patch.object(mod,'wait',wait):
            window=mod.execute(NS(workers=[(None,Connection())],reset=lambda:None),
                       NS(tok=NS(decode=lambda *a,**k:'g')),rows,'arm','full',
                       dict(width=1,prefix=lambda *a:0,worker_timeout=3,cancel_after_first=cancel_after))
        return window,messages

    def test_inflight_cancel_discards_late_event_and_releases_once(self):
        req=dict(rid='cancel',offset=0,role='cancel',tenant='A',route='base',cap=6,gold='g')
        w,m=self.run_window([req],first_wait=2)
        r=w['rows'][0]
        self.assertEqual(r['tokens'],[]);self.assertEqual(r['status'],'cancelled')
        self.assertGreaterEqual(r['cleanup_done'],r['worker_done'])
        self.assertEqual([x['cleanup'] for x in m],[[],[('cancel',False)]])

    def test_missing_or_failed_worker_retains_scheduled_rows(self):
        rows=[dict(rid=str(i),offset=t,role='normal',tenant='A',route='base',cap=6,gold='g')
              for i,t in enumerate([0,1,8])]
        for drop in (False,True):
            w,_=self.run_window(rows,drop=drop,fail=not drop)
            self.assertTrue(w['worker_error']);self.assertEqual(len(w['rows']),3)
            self.assertEqual(w['rows'][0]['status'],'aborted')
            self.assertEqual(w['rows'][-1]['status'],'deferred')

    def test_pinned_stream_cancel_and_next_request(self):
        first=dict(rid='a',offset=0,role='cancel',tenant='A',route='base',cap=6,gold='g')
        rows=[first,dict(first,rid='b',offset=.005,role='normal')]
        def step(message,clock):
            if message['rid']=='b':return {}
            if message['new'] is None:
                clock[0]=2
            return dict(canonical_active=True,done=False,tokens=[7])
        w,m=self.run_window(rows,step=step)
        a,b=w['rows']
        self.assertEqual((a['status'],a['tokens']),('cancelled',[7]))
        self.assertEqual(b['status'],'completed')
        self.assertEqual([x['rid'] for x in m if x['op']=='step'],['a','a','b'])
        self.assertEqual(m[2]['cleanup'],[('a',False)])
        self.assertIsNotNone(a['cleanup_done'])

    def test_replay_abort_preserves_prefix_and_next_request(self):
        row=dict(rid='a',offset=0,role='normal',tenant='A',route='base',cap=6,gold='g')
        def step(message,clock):
            if message['rid']=='b':return {}
            if message['new']:return dict(tokens=[6],done=False)
            return dict(tokens=[],abort_reason='replay_prefix_mismatch',replay_prefix_equal=False)
        w,m=self.run_window([row,dict(row,rid='b')],step=step)
        a,b=w['rows']
        self.assertEqual((a['tokens'],a['status'],a['cause']),([6],'aborted','replay_prefix_mismatch'))
        self.assertEqual(b['status'],'completed')
        self.assertIn([('a',False)],[x['cleanup'] for x in m])


class PreflightTests(unittest.TestCase):
    def test_permission_queue_telemetry_and_exact_pid(self):
        import gpu_preflight as gpu
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'status.json'
            path.write_text(json.dumps(dict(performance_experiments_allowed=True,
                                           active_unrelated_dqv_workload=False)))
            env={'G2_PROJECT_STATUS':str(path),'G2_GPU_QUEUE_CHECK':'fake-queue','CUDA_VISIBLE_DEVICES':'0'}
            with patch.dict(os.environ,env),patch.object(gpu,'gpu_sample',return_value=['2','0','GPU-test','50','0','10','5','ok']),patch.object(gpu.subprocess,'run') as run:
                def outputs(pids,queue_rc=0):
                    run.side_effect=[NS(returncode=queue_rc,stdout=''),NS(returncode=0,stdout=pids)]
                outputs('');gpu.check()
                outputs(str(os.getpid()));gpu.check(allow_self=True)
                for output,exc in [('N/A',ValueError),('99999999',InterruptedError)]:
                    outputs(output)
                    with self.assertRaises(exc):gpu.check(allow_self=True)
                outputs('',1)
                with self.assertRaises(RuntimeError):gpu.check()
                path.write_text('{}')
                with self.assertRaises(RuntimeError):gpu.check()


class IdentityTests(unittest.TestCase):
    def test_external_source_and_adapter_config_drift(self):
        import artifacts
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'work';(base/'study').mkdir();root.mkdir()
            asset=base/'e5/assets';cfg=asset/'adapters/code/adapter_config.json'
            cfg.parent.mkdir(parents=True);cfg.write_text('{}')
            dep=base/'study/runtime.py';dep.write_text('x=1')
            with patch.dict(os.environ,G2_BASE=tmp),patch.dict(sys.modules,runtime=NS(__file__=str(dep))):
                first=artifacts.run_identity(root,'gpu');dep.write_text('x=2')
                second=artifacts.run_identity(root,'gpu')
                self.assertNotEqual(first,second)
                cfg.write_text('{"r":8}')
                self.assertNotEqual(second,artifacts.run_identity(root,'gpu'))


class AttemptTests(unittest.TestCase):
    def test_retry_and_orphan_count_once_each(self):
        from attempts import window_attempt
        from audit import count_attempts
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'results/gpu';dest=out/'windows/structured/7-arm.json'
            rows=[dict(rid='r',role='normal',offset=0)]
            def attempt():return window_attempt(out,dest,'structured',7,'arm',rows)
            with self.assertRaises(InterruptedError),attempt() as b:
                b.update(rows=[dict(rows[0],status='aborted')],duration=2)
                raise InterruptedError('other owner')
            with attempt() as b:b.update(rows=[dict(rows[0],status='completed')],duration=1)
            orphan=out/'attempts/orphan';orphan.mkdir()
            (orphan/'started.json').write_text(json.dumps(dict(id='orphan',group='structured',
                seed=7,arm='arm',scheduled=[dict(rid='r',role='normal',offset=0)])))
            w=json.loads(dest.read_text())
            a=count_attempts(out,[w])
            self.assertEqual((a['attempts'],a['normal_offers'],a['interrupted'],a['incomplete']),(3,3,1,1))
            self.assertEqual(a['failed_statuses'],{'aborted':1,'incomplete':1})
            self.assertEqual(a['unknown_duration_attempts'],1)


class ControlScoringTests(unittest.TestCase):
    def test_four_cancel_outcomes_and_cleanup(self):
        from audit import cancel_outcome
        row=dict(stop=2,dispatch=None,terminal=.1,tokens=[],emit=[],status='rejected',cause='capacity')
        self.assertEqual(cancel_outcome(row,[]),'capacity')
        row.update(terminal=2,status='cancelled',cause='client_cancel')
        self.assertEqual(cancel_outcome(row,[]),'queued')
        row.update(dispatch=0,cleanup_done=2.3)
        late=[dict(tokens=[9],delivered=2.1)]
        self.assertEqual(cancel_outcome(row,late),'inflight')
        with self.assertRaises(ValueError):cancel_outcome(dict(row,cleanup_done=None),late)
        row.update(status='completed',cause='worker',terminal=1,tokens=[5],emit=[1])
        self.assertEqual(cancel_outcome(row,[dict(tokens=[5],delivered=1)]),'completed_before_cancel')


class OptimizedPythonTests(unittest.TestCase):
    def test_reset_ack_and_frozen_hash_in_both_modes(self):
        import subprocess
        program="""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock
from test_contracts import load
from check_design import verify
get=Mock(return_value={'reset':True})
worker=load('worker',{'common':NS(torch=None),'serving':NS(get=get)})
conn=Mock();worker.Pool.reset(NS(workers=[(None,conn)],failure=None));get.assert_called_once_with(conn)
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    for folder in ('src','results/gpu','data','analysis'): (root/folder).mkdir(parents=True)
    (root/'src/x.py').write_text('different')
    (root/'data/protocol.json').write_text('{}')
    (root/'data/gpu_mixed_protocol.json').write_text('{}')
    (root/'results/gpu/freeze.json').write_text(json.dumps(dict(protocol={},mixed_design={},source_sha256={'x.py':'wrong'})))
    try: verify(root,root/'analysis')
    except ValueError as exc:
        if 'x.py' not in str(exc):raise
    else:raise RuntimeError('accepted mismatched freeze')
"""
        for flags in ([],['-O']):
            proc=subprocess.run([sys.executable,'-B',*flags,'-c',program],
                env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(ROOT/d) for d in ('tests','src','analysis'))),
                capture_output=True,text=True,timeout=5)
            self.assertEqual(proc.returncode,0,proc.stderr)


class BoundaryTests(unittest.TestCase):
    def test_bad_frontend_assets_and_eos(self):
        import hashlib
        from artifacts import verify_frontend
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'tokenizer.json';path.write_text('{}')
            assets={path.name:hashlib.sha256(path.read_bytes()).hexdigest()}
            tok=NS(name_or_path=tmp,pad_token_id=9)
            engine=NS(weight_hash='synthetic',asset_hashes=assets,eos=9,tok=tok,prompt='s')
            front=NS(**vars(engine))
            verify_frontend(engine,front)
            front.eos=3
            with self.assertRaisesRegex(ValueError,'identities'):verify_frontend(engine,front)
            front.eos=9;path.write_text('[]')
            with self.assertRaisesRegex(ValueError,'tokenizer.json'):verify_frontend(engine,front)

    def test_unreleased_worker_fails_shutdown(self):
        worker=load('worker',{'common':NS(torch=None),'serving':NS(get=None)})
        t=Mock();t.is_alive.return_value=True
        c=Mock()
        with self.assertRaisesRegex(TimeoutError,'release'):
            worker.Pool.close(NS(workers=[(t,c)],failure=None))
        c.close.assert_called_once_with()

    def test_aggregate_only_recovery_never_checks_device(self):
        # The diagnostic recovery fixture exercises the real marker-only path.
        from test_review_repairs import DiagnosticResumeTests
        case=DiagnosticResumeTests();case.setUp()
        try:
            case.finalization_interrupted();case.device_check.reset_mock()
            case.mod.main(case.out,resume=True)
            case.device_check.assert_not_called()
        finally:case.doCleanups()

    def test_preflight_denies_cert_and_bench_before_model_build(self):
        case=QualificationTests();case.setUp()
        try:
            case.mod.build=Mock()
            for stage in ('cert','bench','all'):
                out=case.root/stage
                with patch.object(case.mod,'device_check',side_effect=InterruptedError('busy')):
                    with self.assertRaises(InterruptedError):case.mod.run(stage,out)
                self.assertFalse(out.exists())
            case.mod.build.assert_not_called()
        finally:case.doCleanups()

    def test_known_negative_qualification_is_preserved(self):
        case=QualificationTests();case.setUp()
        try:
            path=case.path/'qual-0.json';item=json.loads(path.read_text())
            item['runs']['guard_verify'].update(tokens=[8],parity=False,abort_reason='replay_prefix_mismatch')
            path.write_text(json.dumps(item));before=path.read_bytes()
            result=case.mod.certify(None,None,case.root,1.,sealed=True)
            self.assertEqual((result['matched'],result['passed']),(56,False))
            self.assertEqual(path.read_bytes(),before)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'missing'):case.mod.certify(None,None,case.root,1.,sealed=True)
        finally:case.doCleanups()


class RetryAnalysisTests(unittest.TestCase):
    def test_retry_preserves_scientific_denominator_and_disables_adoption(self):
        from test_analysis import fixture
        from audit import evaluate
        from attempts import window_attempt
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);gpu=root/'results/gpu'
            dest=gpu/'windows/structured/2-guard_verify.json'
            block=json.loads(dest.read_text());dest.unlink()
            def attempt():return window_attempt(gpu,dest,'structured',2,'guard_verify',block['rows'])
            with self.assertRaises(InterruptedError),attempt() as b:
                b.update(block)
                raise InterruptedError('synthetic interruption after delivery')
            with attempt() as b:b.update(block)
            summary=evaluate(root,output=root/'analysis')
            self.assertEqual(summary['totals']['gpu/structured/guard_verify']['normal'],16)
            self.assertEqual(summary['attempts']['gpu']['normal_offers'],96)
            self.assertEqual(summary['attempts']['gpu']['planned_normal_offers'],80)
            self.assertEqual(summary['attempts']['gpu']['not_started_windows'],0)
            self.assertEqual(summary['attempts']['gpu']['interrupted'],1)
            self.assertIsNone(summary['comparisons']['gpu/structured/guard_verify-exact_scalar']['gate'])
            self.assertIs(summary['comparisons']['gpu/structured/exact_scalar-e6_fcfs']['gate'],False)
            self.assertIs(summary['comparisons']['cpu/structured/opt_full-full']['gate'],False)
