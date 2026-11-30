"""Validate stored bundle plans and parse future argument vectors without starting an experiment."""

import argparse
import json
from pathlib import Path
import shlex
import sys


def main(bundle):
    bundle = bundle.resolve()
    sys.path.insert(0, str(bundle / "src"))
    import e8
    from e8_protocol import ACTIONS, ANALYSIS, manifest
    from e8_contract import load_json, checked, digest
    from e8_execute import Production
    from unittest.mock import patch
    from contextlib import ExitStack

    m = manifest(bundle)
    modes = []
    with ExitStack() as stack:
        spies = [
            stack.enter_context(patch.object(Production, s, side_effect=AssertionError(s)))
            for s in ("resources", "device", "pilot")
        ]
        for stage, actions in ACTIONS.items():
            for action in actions:
                args = [
                    stage,
                    "--action",
                    action,
                    "--bundle",
                    str(bundle),
                    "--job",
                    str(bundle / "e8-job.json"),
                ]
                plan = e8.main(["plan", *args])
                parsed = e8.parser().parse_args(["execute", *args])
                checked(
                    parsed.bundle == bundle and parsed.stage == stage and parsed.action == action,
                    "different execution arguments",
                )
                cpu = stage == "E8.7"
                py = (
                    "python3"
                    if action in ANALYSIS
                    else '"$G2_CONFIRM_PYTHON"'
                    if action == "confirm"
                    else '"$G2_CPU_PYTHON"'
                    if cpu
                    else '"$G2_GPU_PYTHON"'
                )
                cmd = shlex.join([str(bundle / "src/e8.py"), *["execute", *args]])
                modes.append(
                    dict(
                        stage=stage,
                        action=action,
                        windows=len(plan["cells"]),
                        details=plan["details"],
                        plan_sha256=digest(plan),
                        prerequisites=plan["requires"],
                        missing=plan["missing"],
                        inputs=plan["inputs"],
                        plan="python3 -B " + shlex.join([str(bundle / "src/e8.py"), "plan", *args]),
                        future_execute=py + " -B " + cmd,
                        destination=str(bundle / "results/e8" / stage / action),
                        execution="미실행",
                        result=plan["result"],
                    )
                )
        checked(not any(s.call_count for s in spies), "device path used by plan")
    return dict(
        bundle=m["bundle_id"],
        source=load_json(bundle / "bundle.json")["source"],
        inputs=len(m["inputs"]),
        job=m["e8_job_digest"],
        modes=modes,
        production_boundary_calls=[s.call_count for s in spies],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    print(json.dumps(main(parser.parse_args().bundle), ensure_ascii=False, indent=2))
