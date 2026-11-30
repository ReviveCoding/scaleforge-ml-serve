import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_bundle
from e8_contract import load_json
from verify_evidence import verify_windows


class PortableReleaseTests(unittest.TestCase):
    def test_archive_identity_ignores_enclosing_git_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            (parent / ".git").mkdir()
            root = parent / "export"
            root.mkdir()
            stamp = root / "archive-commit.txt"
            stamp.write_text("$Format:%H$\n")
            with self.assertRaisesRegex(ValueError, "identify this source"):
                run_bundle.source_revision(root)
            stamp.write_text("a" * 40 + "\n")
            with patch.object(run_bundle.subprocess, "check_output", side_effect=AssertionError):
                self.assertEqual(run_bundle.source_revision(root), ("a" * 40, ""))

    def test_interrupted_freeze_can_be_retried_without_overwriting_a_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "snapshot"
            with patch.object(run_bundle.shutil, "copy", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    run_bundle.initialize(dest)
            self.assertFalse(dest.exists())
            run_bundle.initialize(dest)
            marker = (dest / "bundle.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run_bundle.initialize(dest)
            self.assertEqual(marker, (dest / "bundle.json").read_bytes())

    def test_recount_rejects_changed_cpu_flags_and_duplicate_requests(self):
        data = ROOT / "evidence/e7/analysis_out"
        with (data / "windows.csv").open(newline="") as stream:
            windows = list(csv.DictReader(stream))
        with (data / "requests.csv").open(newline="") as stream:
            requests = list(csv.DictReader(stream))
        spec = load_json(ROOT / "data/protocol.json")
        row = next(r for r in requests if r["device"] == "cpu")
        row["strict"] = str(1 - int(row["strict"]))
        with self.assertRaisesRegex(ValueError, "strict differs"):
            verify_windows(windows, requests, spec)
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            verify_windows(windows, [*requests, row], spec)
