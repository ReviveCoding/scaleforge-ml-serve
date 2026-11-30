"""Synthetic regression checks; all filesystem writes stay in TemporaryDirectory."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'analysis')]

from artifacts import save_new, run_destination, preserve_metadata
from eligibility import expected_cells, validate_matrix, require_confirmatory
from export_evidence import export
from telemetry_e7 import gpu_sample, sample, FIELDS


class ArtifactTests(unittest.TestCase):
    def test_save_collision_and_serialization_failure_preserve_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'sealed.json'
            p.write_bytes(b'original\n')
            with self.assertRaises(FileExistsError):
                save_new(p, {'replacement': True})
            self.assertEqual(p.read_bytes(), b'original\n')
            with self.assertRaises(ValueError):
                save_new(Path(tmp)/'invalid.json', float('nan'))
            self.assertEqual(sorted(x.name for x in Path(tmp).iterdir()), ['sealed.json'])

    def test_resume_identity_before_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            identity = {'source': 'abc', 'protocol': {'seed': 7}}
            run_destination(out, identity)
            preserve_metadata(out/'environment.json', {'weights': 'x', 'elapsed': 1}, ['weights'])
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            for resume in (False, True):
                with self.assertRaises((FileExistsError, ValueError)):
                    run_destination(out, {'source': 'changed'}, resume=resume)
            run_destination(out, identity, resume=True)
            with self.assertRaises(ValueError):
                preserve_metadata(out/'environment.json', {'weights': 'y'}, ['weights'])
            preserve_metadata(out/'environment.json', {'weights': 'x', 'elapsed': 9}, ['weights'])
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_export_checks_every_destination_first(self):
        for suffix in ('.zip', '.txt', '.json'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); out = root/'exports'; out.mkdir()
                p = out/('tag'+suffix); p.write_bytes(b'sealed')
                with self.assertRaises(FileExistsError):
                    export(root, out, 'tag')
                self.assertEqual(list(out.iterdir()), [p])
                self.assertEqual(p.read_bytes(), b'sealed')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'results').mkdir()
            (root/'results'/'a.json').write_text('{}')
            info = export(root, root/'fresh', 'tag')
            self.assertGreater(info['size'], 0)


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(cpu_main_seeds=[1, 2], cpu_arms=['full', 'opt_full'],
                         gpu_main_seeds=[3, 4], gpu_mix_seeds=[5],
                         mixed_structured_slots=[2], public_caps=[6])
        self.blocks = [dict(device=d, group=g, seed=s, arm=a)
                       for d,g,s,a in expected_cells(self.spec)]

    def test_exact_matrix_and_missing_or_duplicate_cells(self):
        validate_matrix(self.blocks, self.spec)
        for blocks in (self.blocks[:-1], self.blocks + [self.blocks[0]],
                       [dict(b, seed=999) if i == 0 else b for i,b in enumerate(self.blocks)]):
            with self.assertRaises(ValueError):
                validate_matrix(blocks, self.spec)

    def test_partial_and_unspecified_rejected_even_with_true_gate(self):
        for partial in (True, None):
            summary = {'comparisons': {'a': {'gate': True}}}
            if partial is not None: summary['partial'] = partial
            with self.assertRaises(ValueError):
                require_confirmatory(summary, self.blocks, self.spec)
        require_confirmatory({'partial': False}, self.blocks, self.spec)


class TelemetryTests(unittest.TestCase):
    def test_fixed_width_errors_and_recovery(self):
        good = 'GPU-abc, 55, 20, 100, 42.5\n'
        responses = [subprocess.TimeoutExpired('nvidia-smi', 12),
                     OSError('missing'), Mock(returncode=1, stdout=''),
                     Mock(returncode=0, stdout=''),
                     Mock(returncode=0, stdout=good+good),
                     Mock(returncode=0, stdout='GPU-abc, nope, 20, 100, 42\n'),
                     Mock(returncode=0, stdout=good)]
        run = Mock(side_effect=responses)
        statuses = []
        for _ in responses:
            row = gpu_sample('GPU-abc', run=run)
            self.assertEqual(len(row), 8)
            statuses.append(row[-1])
        self.assertEqual(statuses[-1], 'ok')
        self.assertTrue(all(s != 'ok' for s in statuses[:-1]))
        self.assertIn('--id=GPU-abc', run.call_args.args[0])

    def test_full_row_width(self):
        row = sample('0', gpu_reader=lambda _: ['2', '0', '', '', '', '', '', 'timeout'],
                     host_reader=lambda: ([1, 2], list(range(8)), '100'), clock=lambda: 5)
        self.assertEqual(len(row), len(FIELDS))


if __name__ == '__main__':
    unittest.main()
