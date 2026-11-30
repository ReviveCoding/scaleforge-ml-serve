import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis'))
import audit
from eligibility import expected_cells


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def fixture(root):
    spec = dict(cpu_main_seeds=[1], cpu_micro_seeds=[1],
                cpu_arms=['full','compact','opt_full','opt_compact'],
                gpu_main_seeds=[2],gpu_mix_seeds=[],mixed_structured_slots=[2,6],public_caps=[6,24])
    put(root/'data/protocol.json',spec)
    for device,group,seed,arm in expected_cells(spec):
        rows=[];events=[]
        for i, ((_,wave,case),offset) in enumerate(audit.expected(seed,0).items()):
            rid=f'r{i}'
            rows.append(dict(rid=rid,role='normal',tokens=[7],emit=[offset+.1],status='completed',
                             received=offset,offset=offset,terminal=offset+.2,cause='worker',stop=offset+20,
                             wave=wave,case=case,text='7',gold='7',correct=True,kind='copy',size='long',
                             tenant='a',route='base',position=i,cap=3,prefix=0,body='q',audit=''))
            events.append(dict(rid=rid,start=offset,end=offset+.05,delivered=offset+.1,guest=False,tokens=[7],verify=0))
        for role in ('acl','cancel'):
            rows.append(dict(rid=role,role=role,tokens=[],emit=[],status='rejected' if role=='acl' else 'cancelled',
                             cause='permission' if role=='acl' else 'client_cancel',received=0,offset=0,terminal=2,
                             stop=2,tenant='a',route='base',body='q',audit='',gold='7',cap=3))
        form='compact' if 'compact' in arm else 'full'
        block=dict(seed=seed,index=0,group=group,arm=arm,form=form,rows=rows,events=events,utc_start=0,utc_end=20,duration=20)
        base=root/'results'/device
        put(base/'windows'/group/f'{seed}-{arm}.json',block)
        refs={f'{k}|{f}':[7] for k in range(8) for f in ('full','compact')} if device=='cpu' else {str(k):[7] for k in range(8)}
        put((base/'oracles'/f'{seed}.json') if device=='cpu' else base/'oracles'/group/f'{seed}.json',refs)
        put(base/'finished.json',{})
    put(root/'results/gpu/qualification.json',{'passed':True})
    put(root/'results/diagnostic.json',{str(i):dict(variants={},repeat_equal=True,archived_equal=True) for i in range(11)})
    put(root/'results/cpu/micro/1.json',{'runs':{'full':dict(first=.1,match=True,input_len=1,prefix=0)}})
    return spec


class AnalysisTests(unittest.TestCase):
    def test_complete_scoring_partial_gates_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            complete=audit.evaluate(root,output=root/'complete')
            self.assertFalse(complete['partial'])
            self.assertEqual(complete['assertions']['normal_request_decisions'],144)
            for total in complete['totals'].values():
                self.assertEqual(total['normal'],16);self.assertEqual(total['strict'],16)
            for comp in complete['comparisons'].values():
                self.assertIs(comp['gate'],False)
                self.assertEqual(comp['deltas']['strict'],dict(diff=[0],mean=0,low=0,high=0,p_exact=1))
            partial=audit.evaluate(root,partial=True,output=root/'exploratory')
            self.assertEqual(complete['totals'],partial['totals'])
            for key,c in partial['comparisons'].items():
                self.assertIsNone(c['gate'])
                self.assertEqual(c['deltas'],complete['comparisons'][key]['deltas'])
            before={p.name:p.read_bytes() for p in (root/'complete').iterdir()}
            with self.assertRaises(FileExistsError):audit.evaluate(root,partial=True,output=root/'complete')
            self.assertEqual(before,{p.name:p.read_bytes() for p in (root/'complete').iterdir()})
            # A structurally complete partial summary with true gates must fail first.
            for c in partial['comparisons'].values():c['gate']=True
            put(root/'exploratory/summary.json',partial)
            dest=root/'report.md';dest.write_bytes(b'sealed report')
            result=subprocess.run([sys.executable,str(ROOT/'analysis/make_report.py'),'--root',str(root),
                                   '--analysis-dir',str(root/'exploratory'),'--output',str(dest)],capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('partial or unspecified completeness',result.stderr)
            self.assertEqual(dest.read_bytes(),b'sealed report')

    def test_missing_arm_full_analysis_refuses_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            (root/'results/gpu/windows/structured/2-early_verify.json').unlink()
            with self.assertRaisesRegex(ValueError,'matrix'):
                audit.evaluate(root,output=root/'new')
            self.assertFalse((root/'new').exists())
