"""Review repairs using temporary evidence, fake models and fake launcher processes."""
from contextlib import nullcontext
import fcntl
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from test_contracts import load
from artifacts import save_new


class LauncherLockTests(unittest.TestCase):
    launchers = ('gpu.sh', 'cpu.sh', 'diagnostic.sh', 'cpu_parity.sh')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.children = []
        self.addCleanup(self.stop_children)
        for name in self.launchers:
            shutil.copyfile(ROOT/name, self.root/name)
        for device in ('cpu', 'gpu'):
            p = self.root/'results'/device/'finished.json'
            p.parent.mkdir(parents=True)
            p.write_text('{}')
        self.bin = self.root/'bin'; self.bin.mkdir()
        self.script('taskset', '#!/bin/sh\nshift 2\nexec "$@"\n')
        self.script('nvidia-smi', '#!/bin/sh\nexit 0\n')
        self.script('flock', f'''#!{sys.executable}
import os, sys
from pathlib import Path
Path(os.environ['FAKE_ROOT'], os.environ['LABEL']+'-lock-'+sys.argv[1]).touch()
os.execv({shutil.which('flock')!r}, ['flock']+sys.argv[1:])
''')
        self.script('fake-python', f'''#!{sys.executable}
import os, sys, time
from pathlib import Path
root=Path(os.environ['FAKE_ROOT']); label=os.environ['LABEL']
active=root/'active'
try: active.mkdir()
except FileExistsError:
    (root/'overlap').touch()
    raise SystemExit(90)
try:
    with (root/(label+'-args')).open('a') as f: f.write(repr(sys.argv[1:])+'\\n')
    (root/(label+'-entered')).touch()
    while not (root/(label+'-release')).exists(): time.sleep(.01)
finally: active.rmdir()
''')

    def script(self, name, content):
        p = self.bin/name; p.write_text(content); p.chmod(0o755)

    def stop_children(self):
        # Release only our fake children, including launchers still waiting for a lock.
        for _, label in self.children: (self.root/(label+'-release')).touch()
        for child, _ in self.children:
            try: child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill(); child.communicate()

    def start(self, launcher, label):
        env = dict(os.environ, PATH=str(self.bin)+os.pathsep+os.environ['PATH'],
                   FAKE_ROOT=str(self.root), LABEL=label,
                   G2_RUN_ROOT=str(self.root/('run-'+label)),
                   G2_DIAGNOSTIC_OUT=str(self.root/('diagnostic-'+label)),
                   G2_CPU_BASE=str(self.root/'fake-base'), G2_GPU_BASE=str(self.root/'fake-base'),
                   G2_CPU_PYTHON=str(self.bin/'fake-python'), G2_GPU_PYTHON=str(self.bin/'fake-python'))
        if launcher == 'cpu_parity.sh':
            for device in ('cpu', 'gpu'):
                marker = Path(env['G2_RUN_ROOT'])/device/'finished.json'
                marker.parent.mkdir(parents=True)
                marker.write_text('{}')
        child = subprocess.Popen(['bash', str(self.root/launcher)], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.children.append((child,label))
        return child

    def wait_for(self, filename):
        deadline = time.monotonic()+5
        while not (self.root/filename).exists():
            if time.monotonic() > deadline: self.fail('timed out waiting for '+filename)
            time.sleep(.01)

    def finish(self, child, label):
        (self.root/(label+'-release')).touch()
        stdout, stderr = child.communicate(timeout=5)
        self.assertEqual(child.returncode, 0, (stdout, stderr))
        self.assertFalse((self.root/'overlap').exists())

    def test_all_launcher_pairs_exclude_each_other_across_destinations(self):
        for index, (first, second) in enumerate(itertools.combinations(self.launchers, 2)):
            with self.subTest(first=first, second=second):
                a, b = f'a{index}', f'b{index}'
                one = self.start(first, a); self.wait_for(a+'-entered')
                two = self.start(second, b)
                self.wait_for(b+('-lock-8' if second in ('gpu.sh', 'diagnostic.sh') else '-lock-9'))
                time.sleep(.1)
                self.assertIsNone(two.poll())
                self.assertFalse((self.root/(b+'-entered')).exists())
                self.finish(one, a)
                self.wait_for(b+'-entered'); self.finish(two, b)
                if first == 'gpu.sh':
                    args = (self.root/(a+'-args')).read_text()
                    self.assertIn("'cert'", args); self.assertIn("'bench'", args)
                    self.assertIn("'--output'", args); self.assertIn("'--resume'", args)
                if second == 'diagnostic.sh':
                    self.assertIn(str(self.root/('diagnostic-'+b)), (self.root/(b+'-args')).read_text())

    def test_legacy_shared_lock_identities_block_launchers(self):
        cases = [(name, 'device.lock') for name in self.launchers]
        cases += [(name, 'diagnostic.lock') for name in ('gpu.sh', 'diagnostic.sh')]
        for index, (launcher, lock) in enumerate(cases):
            with self.subTest(launcher=launcher, lock=lock):
                label = f'legacy{index}'
                p = self.root/'results'/lock
                with p.open('a') as held:
                    fcntl.flock(held, fcntl.LOCK_EX)
                    child = self.start(launcher, label)
                    self.wait_for(label+('-lock-8' if lock == 'diagnostic.lock' else '-lock-9'))
                    time.sleep(.1)
                    self.assertIsNone(child.poll())
                    self.assertFalse((self.root/(label+'-entered')).exists())
                    fcntl.flock(held, fcntl.LOCK_UN)
                self.wait_for(label+'-entered'); self.finish(child, label)


class DiagnosticResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); (self.root/'data').mkdir(); (self.root/'src').mkdir()
        self.cases = [dict(name=name, row=dict(rid=name), previous=None, ref=[1]) for name in ('a','b')]
        self.cases[0].update(previous=dict(rid='prior'), ref=[9])
        self.inputs = self.root/'data/diagnostic_inputs.json'
        self.inputs.write_text(json.dumps(self.cases))
        self.out = self.root/'fresh'
        self.engine = NS(weight_hash='synthetic-weights', asset_hashes={'adapter':'synthetic'})
        self.build = Mock(return_value=self.engine)
        torch = NS(device=lambda _: nullcontext(), cuda=NS(get_device_name=lambda:'fake-gpu'),
                   __version__='fake-torch', version=NS(cuda='fake-cuda'))
        common = NS(WORK=self.root, generate=None, prepare=lambda e,q,form:q,
                    read=lambda p:json.loads(p.read_text()), save=save_new, torch=torch, ReleaseRunner=None)
        self.mod = load('diagnose', {'common':common, 'engine_e5':NS(DynamicCache=None,legacy=None),
                                     'gpu_diagnostic':NS(build=self.build,telemetry=lambda:{},compute_pids=None)})
        preflight=patch.object(self.mod,'device_check')
        self.device_check=preflight.start();self.addCleanup(preflight.stop)
        self.calls = []
        self.interrupt = True
        def generate(e, q, scores=False):
            self.calls.append(q['rid'])
            if q['rid'] == 'b' and self.interrupt: raise RuntimeError('synthetic interruption')
            return ([1], []) if scores else [1]
        self.mod.generate = generate
        self.mod.trace = Mock(return_value=dict(tokens=[1], parity=True, first_difference=None,
                                                divergence=None, cached_tokens=0, verify_calls=0))
        affinity = patch.object(self.mod.os, 'sched_setaffinity'); affinity.start(); self.addCleanup(affinity.stop)

    def interrupted(self):
        with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'): self.mod.main(self.out)
        self.assertFalse((self.out/'diagnostic.json').exists())
        self.assertTrue((self.out/'diagnostic_progress/a.json').exists())
        self.interrupt = False; self.calls.clear(); self.mod.trace.reset_mock(); self.build.reset_mock()
        return {p.relative_to(self.out):p.read_bytes() for p in self.out.rglob('*') if p.is_file()}

    def assert_preserved(self, before):
        for path, content in before.items(): self.assertEqual((self.out/path).read_bytes(), content)

    def finalization_interrupted(self):
        self.interrupt = False
        def fail_marker(path, value):
            if Path(path).name == 'diagnostic_done.json':
                raise RuntimeError('synthetic finalization interruption')
            save_new(path, value)
        with patch.object(self.mod, 'save', side_effect=fail_marker):
            with self.assertRaisesRegex(RuntimeError, 'synthetic finalization interruption'):
                self.mod.main(self.out)
        self.assertTrue((self.out/'diagnostic.json').is_file())
        self.assertFalse((self.out/'diagnostic_done.json').exists())
        self.assertEqual(len(list((self.out/'diagnostic_progress').iterdir())), len(self.cases))
        self.calls.clear(); self.build.reset_mock(); self.mod.trace.reset_mock()
        # Recovery must not even query hardware or prepare a case.
        for name in ('build', 'prepare', 'generate', 'trace', 'telemetry'):
            guard = patch.object(self.mod, name, side_effect=AssertionError('recovery called '+name))
            guard.start(); self.addCleanup(guard.stop)
        guard = patch.object(self.mod.torch.cuda, 'get_device_name',
                             side_effect=AssertionError('recovery queried hardware'))
        guard.start(); self.addCleanup(guard.stop)
        return self.evidence_bytes()

    def evidence_bytes(self):
        return {p.relative_to(self.out):p.read_bytes() for p in self.out.rglob('*') if p.is_file()}

    def test_finalization_resume_publishes_only_missing_marker(self):
        before = self.finalization_interrupted()
        with self.assertRaises(FileExistsError): self.mod.main(self.out)
        self.assertEqual(self.evidence_bytes(), before)
        with patch.object(self.mod, 'save', wraps=save_new) as publish:
            self.mod.main(self.out, resume=True)
        self.assertEqual(publish.call_count, 1)
        self.assertEqual(publish.call_args.args[0], self.out/'diagnostic_done.json')
        self.assert_preserved(before)
        self.assertEqual(set(self.evidence_bytes()) - set(before), {Path('diagnostic_done.json')})
        marker = json.loads((self.out/'diagnostic_done.json').read_text())
        metadata = json.loads(before[Path('model_identity.json')])
        self.assertEqual(marker['cases'], len(self.cases))
        for key in ('weights','assets','device','torch'): self.assertEqual(marker[key], metadata[key])
        sealed = self.evidence_bytes()
        for resume in (False, True):
            with self.assertRaises(FileExistsError): self.mod.main(self.out, resume=resume)
        self.assertEqual(self.evidence_bytes(), sealed)

    def test_finalization_resume_accepts_semantic_equality_preserving_bytes(self):
        self.finalization_interrupted()
        aggregate = self.out/'diagnostic.json'
        aggregate.write_text(json.dumps(json.loads(aggregate.read_text()), sort_keys=True, indent=2)+'\n')
        before = self.evidence_bytes()
        self.mod.main(self.out, resume=True)
        self.assert_preserved(before)
        self.assertEqual(set(self.evidence_bytes()) - set(before), {Path('diagnostic_done.json')})

    def test_finalization_resume_rejects_invalid_aggregates_without_mutation(self):
        self.finalization_interrupted()
        aggregate = self.out/'diagnostic.json'
        original = json.loads(aggregate.read_text())
        for mutation in ('malformed','missing_case','extra_case','wrong_reference',
                         'wrong_variant','boolean_token','duplicate_case','nonfinite','wrong_type'):
            with self.subTest(mutation=mutation):
                value = json.loads(json.dumps(original))
                if mutation == 'missing_case': del value['b']
                if mutation == 'extra_case': value['unknown'] = value['a']
                if mutation == 'wrong_reference': value['a']['archived_reference'] = [99]
                if mutation == 'wrong_variant': value['b']['variants']['full']['tokens'] = [99]
                if mutation == 'boolean_token': value['b']['fresh_reference'] = [True]
                if mutation == 'nonfinite': value['b']['telemetry'] = {'value':float('nan')}
                if mutation == 'wrong_type': value = []
                payload = json.dumps(value)
                if mutation == 'malformed': payload = '{'
                if mutation == 'duplicate_case': payload = payload[:-1]+',"a":'+json.dumps(value['a'])+'}'
                aggregate.write_text(payload)
                before = self.evidence_bytes()
                with self.assertRaisesRegex(ValueError, 'diagnostic aggregate'):
                    self.mod.main(self.out, resume=True)
                self.assertEqual(self.evidence_bytes(), before)

    def test_finalization_resume_requires_provenance_and_complete_snapshots(self):
        original = self.finalization_interrupted()
        paths = ('identity.json','model_identity.json','diagnostic_progress/b.json')
        for name in paths:
            with self.subTest(missing=name):
                path = self.out/name; content = path.read_bytes(); path.unlink()
                before = self.evidence_bytes()
                with self.assertRaises(ValueError): self.mod.main(self.out, resume=True)
                self.assertEqual(self.evidence_bytes(), before)
                path.write_bytes(content)
        for name in paths:
            with self.subTest(invalid=name):
                path = self.out/name; content = path.read_bytes(); path.write_text('{}')
                before = self.evidence_bytes()
                with self.assertRaises(ValueError): self.mod.main(self.out, resume=True)
                self.assertEqual(self.evidence_bytes(), before)
                path.write_bytes(content)
        self.inputs.write_text(json.dumps(self.cases)+'\n')
        with self.assertRaisesRegex(ValueError, 'identity'): self.mod.main(self.out, resume=True)
        self.assertEqual(self.evidence_bytes(), original)

    def test_finalization_marker_publication_never_replaces_racing_destination(self):
        before = self.finalization_interrupted()
        link = os.link
        marker = self.out/'diagnostic_done.json'
        def race(source, destination):
            self.assertEqual(Path(destination), marker)
            marker.write_bytes(b'concurrent completion marker')
            link(source, destination)
        with patch('artifacts.os.link', side_effect=race):
            with self.assertRaises(FileExistsError): self.mod.main(self.out, resume=True)
        self.assert_preserved(before)
        self.assertEqual(marker.read_bytes(), b'concurrent completion marker')
        self.assertEqual(set(self.evidence_bytes()) - set(before), {Path('diagnostic_done.json')})

    def test_interruption_resume_reuses_snapshot_bytes_and_seals_aggregate(self):
        before = self.interrupted()
        self.mod.main(self.out, resume=True)
        self.assertEqual(self.calls, ['b','b'])
        self.assertEqual(self.mod.trace.call_count, 4)
        self.assert_preserved(before)
        aggregate = json.loads((self.out/'diagnostic.json').read_text())
        self.assertEqual(list(aggregate), ['a','b'])
        self.assertEqual(aggregate['a'], json.loads(before[Path('diagnostic_progress/a.json')]))
        self.assertFalse(aggregate['a']['archived_equal'])
        self.assertEqual(len(aggregate['a']['variants']), 6)
        self.assertEqual(json.loads((self.out/'diagnostic_done.json').read_text())['cases'], 2)
        sealed = {p.relative_to(self.out):p.read_bytes() for p in self.out.rglob('*') if p.is_file()}
        self.calls.clear()
        for resume in (False, True):
            with self.assertRaises(FileExistsError): self.mod.main(self.out, resume=resume)
        self.assertEqual(self.calls, []); self.assert_preserved(sealed)
        self.mod.main(self.root/'another-fresh')
        self.assertEqual(self.calls, ['a','a','b','b'])

    def test_changed_identity_and_model_refused_without_rewriting_snapshots(self):
        before = self.interrupted()
        self.inputs.write_text(json.dumps(self.cases)+'\n')
        with self.assertRaisesRegex(ValueError, 'identity'): self.mod.main(self.out, resume=True)
        self.build.assert_not_called(); self.assertEqual(self.calls, []); self.assert_preserved(before)
        self.inputs.write_text(json.dumps(self.cases))
        self.engine.weight_hash = 'changed'
        with self.assertRaisesRegex(ValueError, 'metadata'): self.mod.main(self.out, resume=True)
        self.assertEqual(self.calls, []); self.assert_preserved(before)

    def test_invalid_or_incomplete_snapshots_fail_closed(self):
        before = self.interrupted()
        snapshot = self.out/'diagnostic_progress/a.json'
        original = json.loads(snapshot.read_text())
        for mutation in ('missing_variant', 'wrong_reference', 'wrong_parity', 'malformed'):
            with self.subTest(mutation=mutation):
                info = json.loads(json.dumps(original))
                if mutation == 'missing_variant': del info['variants']['full']
                if mutation == 'wrong_reference': info['archived_reference'] = [99]
                if mutation == 'wrong_parity': info['variants']['full']['parity'] = False
                snapshot.write_text('{' if mutation == 'malformed' else json.dumps(info))
                corrupted = snapshot.read_bytes()
                with self.assertRaises(ValueError): self.mod.main(self.out, resume=True)
                self.assertEqual(snapshot.read_bytes(), corrupted)
                self.build.assert_not_called(); self.assertEqual(self.calls, [])
        snapshot.write_bytes(before[Path('diagnostic_progress/a.json')])
        extra = self.out/'diagnostic_progress/unknown.json'; extra.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'unexpected'): self.mod.main(self.out, resume=True)
        self.assertEqual(extra.read_bytes(), b'{}'); self.assert_preserved(before)

    def test_missing_provenance_and_implicit_destination_refused(self):
        before = self.interrupted()
        with self.assertRaises(ValueError): self.mod.main()
        with self.assertRaises(FileExistsError): self.mod.main(self.out)
        identity = self.out/'identity.json'; identity.unlink()
        with self.assertRaisesRegex(ValueError, 'identity'): self.mod.main(self.out, resume=True)
        identity.write_bytes(before[Path('identity.json')])
        model = self.out/'model_identity.json'; model.unlink()
        with self.assertRaisesRegex(ValueError, 'metadata'): self.mod.main(self.out, resume=True)
        self.assertEqual(self.calls, [])
        self.assertEqual((self.out/'diagnostic_progress/a.json').read_bytes(), before[Path('diagnostic_progress/a.json')])


if __name__ == '__main__': unittest.main()
