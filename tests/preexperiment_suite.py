"""Device-free regression runner. Refuse production backend, imports and launcher subprocesses."""

import json
from pathlib import Path
import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis"), str(ROOT / "tests")]
from e8_execute import Production
import adapter_pilot
import audit

EXCLUDE = {
    "test_gpu_shell_entry_reaches_project_guard_without_model_packages",
    "test_all_launcher_pairs_exclude_each_other_across_destinations",
    "test_legacy_shared_lock_identities_block_launchers",
}
calls = dict(model_loader=0, gpu_initialization=0, experiment_process=0)


def forbidden(key):
    calls[key] += 1
    raise AssertionError("production boundary crossed: " + key)


def guard(event, args):
    if event == "import" and args[0].split(".")[0] in (
        "torch",
        "transformers",
        "peft",
        "safetensors",
        "cupy",
    ):
        forbidden("gpu_initialization" if args[0].startswith(("torch", "cupy")) else "model_loader")
    if event == "subprocess.Popen":
        words = args[1] if isinstance(args[1], list) else [args[1]]
        if list(words) == ["uname", "-p"]:
            return
        if not words or Path(words[0]).name not in ("git", Path(sys.executable).name):
            forbidden("experiment_process")
        if Path(words[0]).name != "git" and not any(
            str(x).endswith("/make_report.py") or x == "-c" for x in words
        ):
            forbidden("experiment_process")


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


def main():
    sys.addaudithook(guard)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    selected = unittest.TestSuite()
    skipped = []
    for t in flatten(suite):
        if t._testMethodName in EXCLUDE:
            skipped.append(t.id())
        elif not sys.argv[1:] or any(k in t.id() for k in sys.argv[1:]):
            selected.addTest(t)
    with ExitStack() as stack:
        for target, method, key in [
            (Production, "device", "model_loader"),
            (Production, "pilot", "experiment_process"),
            (Production, "resources", "experiment_process"),
            (adapter_pilot.DevicePilot, "__init__", "model_loader"),
        ]:
            stack.enter_context(
                patch.object(target, method, side_effect=lambda *a, k=key, **kw: forbidden(k))
            )
        original = audit.paired
        stack.enter_context(patch.object(audit, "paired", lambda seq: original(seq, repetitions=37)))
        result = unittest.TextTestRunner(verbosity=2).run(selected)
    print(
        json.dumps(
            dict(
                executed=result.testsRun,
                failures=len(result.failures),
                errors=len(result.errors),
                device_launcher_tests_excluded=skipped,
                boundary_calls=calls,
            ),
            sort_keys=True,
        )
    )
    return int(not result.wasSuccessful() or any(calls.values()))


if __name__ == "__main__":
    sys.exit(main())
