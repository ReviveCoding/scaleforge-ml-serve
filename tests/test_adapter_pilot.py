"""Pilot checks use tiny fake tensors, a scripted worker and temporary evidence."""
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'analysis'))
import adapter_pilot as pilot
import run_bundle
from adapter_loader import loader, preload
from audit import cancel_outcome, quant, FIRST, GAP, FINAL
import test_pass2


class PilotTests(unittest.TestCase):
    def test_host_reads_twice_and_uses_original_slot_checks(self):
        class Engine:
            adapters = Path('fake'); model = object(); resident = None; slot_shapes = {'a':(2,)}
            def _bind(self,r):
                if r == 'base': return 'base'
                if self.resident == r: return 'warm'
                self.resident = r
                return 'cold'
            def reset_residency(self): self.resident=None
        engine = Engine()
        tensor = Mock(shape=(2,)); read = Mock(return_value={'a':tensor})
        states = preload(engine,read)
        self.assertEqual(read.call_count,2); self.assertEqual(tensor.clone.call_count,2)
        bad = NS(unexpected_keys=['x'],missing_keys=[])
        good = NS(unexpected_keys=[],missing_keys=['base.weight'])
        apply = Mock(side_effect=[good,good,bad])
        with loader(engine,states,apply) as samples:
            for route in ('bank','base','bank','code'): engine._bind(route)
            self.assertEqual([s['route'] for s in samples],['bank','code'])
            with self.assertRaisesRegex(ValueError,'partial'): engine._bind('bank')
            self.assertIsNone(engine.resident)
        self.assertEqual(engine._bind('code'),'cold')
        with self.assertRaisesRegex(ValueError,'schema'):
            preload(engine,Mock(return_value={}))

    def test_gates_need_complete_pairs_and_positive_effect_in_both_directions(self):
        trials=[dict(seed=s,transition=t,arm=a,parity=True,bind_s=1+(a=='disk'),first_step_s=2+(a=='disk'))
                for s in pilot.MICRO_SEEDS for t in pilot.TRANSITIONS for a in pilot.ARMS]
        self.assertTrue(pilot.micro_gate(trials)['passed'])
        for r in trials:
            if r['transition']==('code','bank'):r['bind_s']=1
        self.assertFalse(pilot.micro_gate(trials)['passed'])
        with self.assertRaisesRegex(ValueError,'matrix'):pilot.micro_gate(trials[:-1])
        cells=[dict(c,score={'counts':dict(strict=int(c['arm']=='host'),final=1,long_final=1,
                     parity_error=0,control_error=0)}) for c in pilot.plan()['windows']]
        self.assertEqual(len(cells),16);self.assertTrue(pilot.window_gate(cells)['passed'])
        cells[0]['score']['counts']['control_error']=1
        self.assertFalse(pilot.window_gate(cells)['passed'])
        with self.assertRaisesRegex(ValueError,'matrix'):pilot.window_gate(cells[1:])

    def test_forced_inflight_after_first_emit_idle_and_next_tenant(self):
        fixture = test_pass2.CancellationTests()
        for follow in (False,True):
            a=dict(rid='cancel',role='cancel',route='bank',tenant='A',offset=0,cap=9,gold='g')
            b=dict(a,rid='next',role='normal',route='code',tenant='B',offset=.001)
            rows=[a,b] if follow else [a]
            def step(msg, clock):
                if msg['rid']=='next':return dict(done=True,tokens=[6])
                return dict(done=False,tokens=[5],canonical_active=True)
            w,commands=fixture.run_window(rows,step=step,cancel_after=('cancel',))
            self.assertTrue(pilot.control_ok(w,{'next':[6],'cancel':[5,5,5]}))
            self.assertEqual(sum(('cancel',False) in c['cleanup'] for c in commands),1)
            self.assertEqual(w['rows'][0]['tokens'],[5])
            w['rows'][0]['cleanup_done']=None
            self.assertFalse(pilot.control_ok(w,{'next':[6],'cancel':[5,5,5]}))

    def test_bundle_freezes_inputs_uses_single_results_root_and_refuses_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'bundle';run_bundle.initialize(root)
            with patch.object(run_bundle.subprocess,'call',return_value=0) as call:
                run_bundle.launch('parity',root)
                env=call.call_args.kwargs['env']
                self.assertEqual(Path(env['G2_RUN_ROOT']),root/'results')
                self.assertEqual(Path(env['G2_SHARED_LOCKS']),ROOT/'results')
                self.assertEqual(Path(env['G2_INPUT_ROOT']),root)
                self.assertEqual(Path(env['G2_DIAGNOSTIC_OUT']),root/'results/diagnostic')
            from artifacts import run_identity
            self.assertEqual(run_identity(root,'gpu')['bundle_id'],json.loads((root/'bundle.json').read_bytes())['bundle_id'])
            self.assertFalse((root/'results/cpu/finished.json').exists())
            with self.assertRaises(FileExistsError):run_bundle.initialize(root)
            (root/'src/worker.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'frozen'):run_bundle.launch('pilot',root)

    def test_scoring_preserves_offered_denominator_and_clock_contract(self):
        from test_analysis import fixture
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            path=next((root/'results/gpu/windows/structured').glob('*guard_verify.json'))
            window=json.loads(path.read_bytes());refs={r['rid']:[7] for r in window['rows']}
            for r in window['rows']:
                r['dispatch']=r['offset'] if r['role']=='normal' else None
            normal=window['rows'][0]; normal.update(tokens=[],emit=[],correct=False,status='rejected',cause='capacity',dispatch=None)
            result=pilot.score(window,refs,(FIRST,GAP,FINAL),quant,cancel_outcome)['counts']
            self.assertEqual((result['strict'],result['normal'],result['rejected']),(15,16,1))
            self.assertEqual(result['control_error'],0)

    def test_development_pipeline_writes_paired_evidence_and_stops_at_negative_gate(self):
        class Fake:
            deadlines = FIRST,GAP,FINAL
            cases = staticmethod(lambda seed,i: [{} for _ in range(8)])
            reference = staticmethod(lambda rows: {r['rid']:[1,2] for r in rows if r['role']!='acl'})
            def micro(self,row,t,arm,ref):
                seconds = 2 if self.improves and arm=='disk' else 1
                return dict(transition=t,arm=arm,parity=True,bind_s=seconds,first_step_s=seconds)
            def arrivals(self,group,seed,index):
                roles = ['normal']*16+['acl','cancel']
                return [dict(rid=str(i),role=role,tenant='A',offset=0.,size='long',kind='copy',cap=6)
                        for i,role in enumerate(roles)]
            def window(self,arm,rows,cancel_after=()):
                result = [];events=[]
                for i,offered in enumerate(rows):
                    r = dict(offered, dispatch=0.,terminal=.5,cleanup_done=.6,status='completed',correct=True,
                             emit=[.1,.2],tokens=[1,2],stop=20.,cause='worker')
                    if r['role']=='cancel' and cancel_after:
                        r.update(status='cancelled',tokens=[1],emit=[.1]);events.append(dict(rid=r['rid'],delivered=.51))
                    elif r['role']!='normal' or (i==0 and arm=='disk'):
                        r.update(status='rejected',cause='permission' if r['role']=='acl' else 'capacity',
                                 dispatch=None,correct=False,tokens=[],emit=[])
                    result.append(r)
                return dict(rows=result,events=events,worker_error=None)
        device = Fake()
        for improves in (True,False):
            device.improves=improves
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                pilot.run_phases(root,device,Mock(),quant,cancel_outcome)
                summary=json.loads((root/'finished.json').read_bytes())
                self.assertEqual(len(list((root/'micro').glob('*.json'))),32)
                self.assertEqual(len(list((root/'controls').glob('*.json'))),4)
                if device.improves:
                    self.assertTrue(summary['passed'])
                    self.assertEqual(len(summary['cells']),16)
                    self.assertEqual(sum(c['score']['counts']['normal'] for c in summary['cells']),256)
                    self.assertEqual(len(list((root/'attempts').glob('*/started.json'))),20)
                else:
                    self.assertEqual(summary['outcome'],'stop_after_micro')
                    self.assertFalse((root/'windows').exists())

    def test_bundle_report_uses_current_counts_and_confirmed_summary_hash(self):
        from bundle_report import write_report
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); analyses=root/'analysis_out';analyses.mkdir()
            gpu=root/'results/gpu';gpu.mkdir(parents=True)
            (gpu/'environment.json').write_text(json.dumps({'device':'test device'}))
            summary=dict(totals={'cpu/structured/full':{'normal':16,'strict':1}},comparisons={},
                         attempts={'cpu':{'normal_offers':16,'interrupted':0,'incomplete':0}})
            path=analyses/'summary.json';path.write_text(json.dumps(summary))
            (analyses/'independent_check.json').write_text(json.dumps(dict(agreed=True,
                summary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),counts_independently_recomputed=5)))
            (analyses/'design_check.json').write_text(json.dumps({'verified':True}))
            dest=root/'report.md'; windows=[{'utc_start':0}]
            write_report(root,analyses,dest,summary,windows)
            self.assertIn('test device',dest.read_text());self.assertIn('1970-01-01',dest.read_text())
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'stale'):write_report(root,analyses,root/'other.md',summary,windows)

    def test_gpu_shell_entry_reaches_project_guard_without_model_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);status=root/'resource.json'
            status.write_text(json.dumps(dict(performance_experiments_allowed=False,active_unrelated_dqv_workload=True)))
            env=dict(os.environ,G2_GPU_PYTHON=sys.executable,G2_RUN_ROOT=str(root/'outputs'),
                     G2_SHARED_LOCKS=str(root/'locks'),G2_PROJECT_STATUS=str(status))
            result=subprocess.run(['bash',str(ROOT/'adapter_pilot.sh')],env=env,
                                  capture_output=True,text=True,timeout=5)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('resource status has not cleared device work',result.stderr)
            self.assertFalse((root/'outputs/adapter_pilot').exists())

    def test_cpu_pilot_only_changes_residency_with_full_prefill(self):
        import cpu_adapter_pilot as cpu
        class Backend:
            stage_seconds={};adapter={}
            def __init__(self,e): pass
            def mode(self,resident):self.resident=resident
        engine=NS(weight_hash='test',asset_hashes={})
        common=NS(WORK=ROOT, torch=NS(__version__='test'),FIRST=1,cases=lambda s,i:[dict(route='bank')]*8,
                  prepare=lambda f,r,form:dict(r,ids=[3],form=form),generate=lambda e,q:[4])
        def isolated(r,q,w,v):
            self.assertEqual((q['form'],r[1],w,v),('full',False,10000,1))
            return dict(tokens=[4],first=.5 if r[0].resident else 2.,prefix=0)
        modules=dict(common=common,cpu_backend=NS(CPUBackend=Backend,PrimedRunner=lambda e,b,p:(b,p)),
                     runtime=NS(frontend=lambda:None,new_engine=lambda cpus:engine),worker=NS(isolated=isolated))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,modules), patch.object(cpu,'check_project_resources'), patch.object(cpu,'verify_frontend'), patch.object(cpu.os,'sched_setaffinity'):
            out=Path(tmp)/'output';cpu.run(out)
            summary=json.loads((out/'finished.json').read_bytes())
            self.assertEqual(summary['arms']['disk']['on_time'],0)
            self.assertEqual(summary['arms']['resident']['on_time'],8)
            self.assertEqual(len(list((out/'trials').glob('*.json'))),16)
