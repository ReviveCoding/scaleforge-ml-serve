"""Local workload staging preserves fixed inputs and rejects conflicting bytes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from e8_contract import digest, sha_file
from e8_data import validate_formats
from import_workload import stage


class WorkloadTests(unittest.TestCase):
    def test_content_mismatch_and_partial_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "data").mkdir()
            (source / "src").mkdir()
            payload = source / "data/reference.json"
            payload.write_text('{"fixture": 1}')
            forms = dict(original="{question}", integer="A {question}", direct_budget="A {question}",
                         scratch="B {question}", final="C {question} {scratch}", warmup="47")
            formats_source = {k: v for k, v in forms.items() if k not in ("final", "warmup")}
            (source / "src/e8_data.py").write_text(
                f"PROMPTS = {formats_source!r}\nFINAL_TEMPLATE = {forms['final']!r}\n"
            )
            (source / "src/run_gpu.py").write_text("warm = '47'\n")
            spec = dict(workload_files={payload.name: sha_file(payload)},
                        answer_format_sha256={k: digest(v) for k, v in forms.items()})
            (root / "DATA_MANIFEST.json").write_text(json.dumps(spec))
            dest = root / "out"
            with patch("import_workload.ROOT", root), patch("e8_data.expected_formats", return_value=spec["answer_format_sha256"]):
                names = stage(source, dest)
                self.assertEqual(names, stage(source, dest))
                self.assertEqual((dest / payload.name).read_bytes(), payload.read_bytes())
                self.assertEqual(validate_formats(json.loads((dest / "answer_formats.json").read_bytes())), forms)
                (dest / "answer_formats.json").unlink()
                self.assertEqual(names, stage(source, dest))
                (dest / payload.name).write_text("conflict")
                with self.assertRaises(FileExistsError):
                    stage(source, dest)
                self.assertEqual((dest / payload.name).read_text(), "conflict")
                with self.assertRaisesRegex(ValueError, "format mismatch"):
                    validate_formats(dict(forms, integer="Z {question}"))
                payload.write_text("different")
                with self.assertRaisesRegex(ValueError, "workload differs"):
                    stage(source, root / "empty")
                self.assertFalse((root / "empty").exists())
