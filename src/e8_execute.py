"""E8 dispatcher shared by the real CLI and injected test transports."""

import os
import fcntl
import sys
from contextlib import contextmanager, ExitStack
from pathlib import Path
from e8_contract import checked, digest, load_json, configuration
from e8_protocol import ANALYSIS, evidence_path, receipt, plan, prerequisites, publish, manifest
from e8_stages import compare, policy, run_cell, workload
from e8_offline import offline, public_rows, quality
from artifacts import save_new


class Production:
    scope = "production"

    def __init__(self, root, job):
        self.root, self.job = root, job

    @contextmanager
    def resources(self, cpu):
        from gpu_preflight import check_project_resources, check

        locks = Path(
            os.environ.get(
                "G2_SHARED_LOCKS", Path(load_json(self.root / "bundle.json")["source"]) / "results"
            )
        )
        locks.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            for name in ("device",) if cpu else ("diagnostic", "device"):
                lock = stack.enter_context((locks / f"{name}.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
            check_project_resources()
            if cpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
                for k, v in {
                    "OMP_NUM_THREADS": "4",
                    "MKL_NUM_THREADS": "4",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_WAIT_POLICY": "PASSIVE",
                    "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "1024",
                    "DNNL_PRIMITIVE_CACHE_CAPACITY": "1024",
                    "G2_PRIMITIVE_CACHE_CAPACITY": "1024",
                }.items():
                    os.environ[k] = v
            if not cpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["G2_GPU_ID"]
                self.preflight = check()
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["G2_BASE"] = os.environ["G2_CPU_BASE" if cpu else "G2_GPU_BASE"]
            if not cpu:
                sys.path.insert(0, os.environ["G2_GPU_PKG"])
            base = Path(os.environ["G2_BASE"])
            checked(
                (base / "study/runtime.py").is_file()
                and (base / "e5/assets/weights/model.safetensors").is_file(),
                "missing offline runtime or weights",
            )
            from e8_assets import verify_assets

            self.asset_record = verify_assets(base, hashes=True, required=True)
            expected = os.environ["G2_CPU_PYTHON" if cpu else "G2_GPU_PYTHON"]
            checked(os.path.samefile(sys.executable, expected), "wrong interpreter")
            if not cpu:
                checked(Path(os.environ["G2_GPU_PKG"]).is_dir(), "missing package root")
            yield

    def guard(self, cpu):
        from gpu_preflight import check_project_resources, check

        check_project_resources() if cpu else check(allow_self=True)

    def device(self, cpu, workers, precision):
        from e8_device import Device

        device = Device(cpu, workers, self.job["budgets"], precision)
        device.authorities = self.job["authorities"]
        # Hash the CPU host identity. Use the physical UUID for a selected GPU.
        device.hardware_id = (
            "cpu-" + digest(Path("/etc/machine-id").read_text().strip())[:24] if cpu else self.preflight[2]
        )
        device.identity.update(
            hardware_id=device.hardware_id,
            gpu_uuid=None if cpu else self.preflight[2],
            asset_manifest=self.asset_record["manifest_sha256"],
            gpu_id=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        return device

    def gateway(self, *args):
        from gateway import execute

        return execute(*args)

    def pilot(self, cpu, directory):
        if cpu:
            from cpu_adapter_pilot import run
        else:
            from adapter_pilot import run
        run(directory)


def pilot(runtime, action, out):
    cpu = action == "isolated"
    directory = out / "legacy"
    if directory.exists():
        from uuid import uuid4

        directory = out / ("legacy-retry-" + uuid4().hex)
    runtime.pilot(cpu, directory)
    source = load_json(directory / "finished.json")
    if cpu:
        from e8_data import cpu_expansion

        passed = cpu_expansion([load_json(p) for p in (directory / "trials").glob("*.json")])
    else:
        from adapter_pilot import micro_gate, window_gate

        passed = False
        if source.get("passed"):
            passed = (
                micro_gate([load_json(p) for p in (directory / "micro").glob("*.json")])["passed"]
                and window_gate(source["cells"])["passed"]
                and len(list((directory / "controls").glob("*.json"))) == 4
                and all(load_json(p)["passed"] for p in (directory / "controls").glob("*.json"))
                and len(list((directory / "legacy_parity").glob("*.json"))) == 4
                and all(load_json(p)["passed"] for p in (directory / "legacy_parity").glob("*.json"))
            )
    return dict(passed=passed, selected=("resident" if cpu else "host") if passed else None, summary=source)


def confirmation_run(root, job, prior, out, runtime):
    from e8_offline import scored_response

    sealed = prior["E8.9/seal"]
    lock = sealed["lock"]
    checked(
        digest(lock) == sealed["lock_digest"] and lock["config"] == configuration(job),
        "confirmation lock differs",
    )
    stage = lock["stage"]
    cpu = stage == "E8.7"
    required = lock.get("prerequisites", [])
    evidence = {k: receipt(root, k, runtime.scope) for k in required}
    checked(
        {k: digest(v) for k, v in evidence.items()} == lock["predecessor_hashes"], "selected artifact changed"
    )
    registry = receipt(root, "E8.6/register", runtime.scope)
    checked(
        digest(registry) == lock["public_registry_digest"]
        and {k: job["inputs"][k]["digest"] for k in lock["public_inputs"]} == lock["public_inputs"],
        "sealed question or scoring commitment changed",
    )
    rows = public_rows(job, registry, "confirmation")
    if stage == "E8.6" and lock["endpoint"] == "arithmetic":
        by_id = {r["id"]: r for r in rows}
        ids = lock["registration"]["items"]
        checked(len(ids) == len(set(ids)) and set(ids) <= set(by_id), "invalid sealed arithmetic items")
        questions = {}
        errors = 0
        with runtime.resources(False):
            dev = runtime.device(False, 1, "bf16")
            for i, item in enumerate(ids):
                r = by_id[item]
                q = dict(
                    rid=item,
                    body=r["question"],
                    audit="",
                    tenant="A",
                    route="base",
                    role="normal",
                    kind="public_math",
                )
                pair = {}
                for name in (
                    ("control", "candidate")
                    if not lock["order"][i % len(lock["order"])]
                    else ("candidate", "control")
                ):
                    runtime.guard(False)
                    mode = lock["arms"][name]
                    cap = lock["cap"]
                    value = scored_response(
                        dev, q, mode, cap, r["answer"], out / "questions" / item / (name + ".json")
                    )
                    errors += not value["score"]["parity"]
                    pair[name] = value["score"]["exact"]
                questions[item] = pair
        return dict(lock=lock, questions=questions, errors=errors, passed=True)
    public_questions = rows
    claims = {}
    with runtime.resources(cpu):
        dev = None
        device_key = None
        for claim, claim_spec in lock["claims"].items():
            cells = []
            for i, seed in enumerate(lock["seeds"]):
                for w in range(lock["width"]):
                    fingerprints = {}
                    for label in (
                        ("control", "candidate") if lock["order"][i] == 0 else ("candidate", "control")
                    ):
                        arm = claim_spec["arms"][label]
                        primary = None
                        guards = {}
                        errors = 0
                        observations = {}
                        raw_cells = {}
                        for population in ["primary", *lock["guards"]]:
                            case = claim_spec["populations"][population]
                            c = dict(
                                stage=stage,
                                seed=seed,
                                window=w,
                                trace_index=(i + w) % 8,
                                arm=arm,
                                duplicate_pct=case.get("duplicate_pct"),
                                population=population,
                                claim=claim,
                                label=label,
                            )
                            population_key = digest({k: v for k, v in case.items() if k != "metric"})
                            if population_key in observations:
                                source_key, sc = observations[population_key]
                                raw_cells[population] = source_key
                                guards[population] = sc["counts"][case["metric"]]
                                continue
                            public = None
                            if "mix_pct" in case:
                                c.update(mix_pct=case["mix_pct"], cap=case["cap"])
                                public = public_questions
                            cfg = policy(c, job, evidence)
                            signature = (cpu, cfg["workers"], "int8" if arm == "int8" else "bf16")
                            if signature != device_key:
                                del dev
                                dev = runtime.device(*signature)
                                device_key = signature
                            hardware = next(
                                g["device"] for g in lock["registration"]["groups"] if g["seed"] == seed
                            )
                            checked(
                                dev.hardware_id == hardware, "confirmation hardware differs from registration"
                            )
                            rows = workload(dev, c, public)
                            runtime.guard(cpu)
                            b = run_cell(dev, c, cfg, rows, out, runtime.scope, runtime.gateway)
                            checked(
                                fingerprints.setdefault(population_key, b["offered_digest"])
                                == b["offered_digest"],
                                "confirmation arms received different workloads",
                            )
                            sc = b["score"]
                            checked(
                                sc["counts"]["normal_originals"] == 16, "confirmation denominator differs"
                            )
                            source_key = digest(c)
                            observations[population_key] = (source_key, sc)
                            raw_cells[population] = source_key
                            errors += sc["counts"].get("control_errors", 0) + sc["counts"].get(
                                "parity_errors", 0
                            )
                            if population == "primary":
                                primary = sc["originals"]
                            else:
                                guards[population] = sc["counts"][case["metric"]]
                        cells.append(
                            dict(
                                seed=seed,
                                window=w,
                                trace_index=(i + w) % 8,
                                arm=label,
                                originals=primary,
                                guards=guards,
                                raw_cells=raw_cells,
                                errors=errors,
                            )
                        )
            claims[claim] = cells
    return dict(lock=lock, claims=claims, passed=True)


def perform(root, protocol, job, prior, out, runtime):
    stage, action = protocol["stage"], protocol["action"]
    if action in ANALYSIS:
        return offline(stage, action, root, job, prior, out)
    if action == "confirm":
        return confirmation_run(root, job, prior, out, runtime)
    cpu = stage == "E8.7"
    with runtime.resources(cpu):
        if action in ("pilot", "isolated"):
            return pilot(runtime, action, out)
        if action in ("quality", "select"):
            if action == "select":
                checked(
                    job["primary_cap"] == prior["E8.6/quality"]["primary_cap"],
                    "primary response budget changed",
                )
            return quality(
                runtime.device(False, 1, "bf16"),
                job,
                prior["E8.6/register"],
                out,
                "selection" if action == "select" else "development",
                prior.get("E8.6/quality", {}).get("eligible", ("integer", "scratch")),
            )
        if stage == "E8.8" and action in ("rollback", "recovery"):
            from e8_lifecycle import exercise

            return exercise(runtime, job, action, out)
        records = []
        dev = None
        signature = None
        public = None
        if action == "mixed":
            public = public_rows(job, receipt(root, "E8.6/register", runtime.scope), "selection")
        for cell in protocol["cells"]:
            cfg = policy(cell, job, prior)
            key = (cpu, cfg["workers"], "int8" if cell["arm"] == "int8" else "bf16")
            if signature != key:
                if dev is not None:
                    del dev
                    import gc

                    gc.collect()
                dev = runtime.device(*key)
                signature = key
            runtime.guard(cpu)
            rows = workload(dev, cell, public)
            records.append(run_cell(dev, cell, cfg, rows, out, runtime.scope, runtime.gateway))
        return compare(records, protocol)


def attempt_ledger(out):
    roots = [out, *[p for p in out.glob("legacy*") if p.is_dir()]]
    starts = [load_json(f) for root in roots for f in (root / "attempts").glob("*/started.json")]
    complete = {
        load_json(f)["attempt_id"]
        for root in roots
        for folder in ("windows", "controls")
        for f in (root / folder).rglob("*.json")
    }
    incomplete = [b for b in starts if b["id"] not in complete]
    return dict(
        executions=len(list((out / "executions").glob("*/started.json"))),
        offered_normal=sum(r["role"] == "normal" for b in starts for r in b["scheduled"]),
        incomplete_windows=len(incomplete),
        incomplete_normal=sum(r["role"] == "normal" for b in incomplete for r in b["scheduled"]),
        question_attempts=sum(
            1 for folder in ("quality", "questions") for _ in (out / folder).glob("*/attempts/*/started.json")
        ),
        isolated_trials=sum(1 for root in roots for _ in (root / "trials").glob("*.json")),
    )


def dispatch(root, stage, action, job, runtime, *, execute=False, resume=False):
    root = Path(root)
    m = manifest(root)
    p = plan(stage, action, job)
    checked(
        all(
            type(job[k]) is int and job[k] >= 0
            for k in ("entries", "cache_bytes", "subscriber_limit", "max_retries")
        )
        and job["ttl"] >= 0
        and job["retry_delay"] > 0
        and job["swap_threshold"] >= 0
        and job["cpu_loader"] in ("host", "disk")
        and all(type(job["budgets"][k]) is int and job["budgets"][k] > 0 for k in ("ram", "vram")),
        "invalid execution limits",
    )
    checked(
        runtime.scope in ("production", "fixture") and job["scope"] == runtime.scope, "invalid run namespace"
    )
    checked(
        (runtime.scope == "fixture") == (m.get("fixture") is True), "fixture/production namespace mismatch"
    )
    if runtime.scope == "fixture" and p["cells"]:
        p["cells"] = [c for c in p["cells"] if c["seed"] == p["cells"][0]["seed"]]
    evidence, missing = prerequisites(root, p, job, runtime.scope)
    missing_inputs = [key for key in p["inputs"] if key not in job.get("inputs", {})]
    if p["action"] == "rollback" and "release_update" not in job:
        missing_inputs.append("release_update")
    overview = dict(p, bundle=m["bundle_id"], missing=missing, missing_inputs=missing_inputs)
    if not execute:
        return overview
    checked(not missing, "missing qualification: " + ", ".join(missing))
    checked(not missing_inputs, "missing registered input: " + ", ".join(missing_inputs))
    key = stage + "/" + p["action"]
    out = evidence_path(root, stage, p["action"])
    checked(out.resolve().is_relative_to((root / "results/e8").resolve()), "outside E8 evidence directory")
    identity = dict(
        bundle=m["bundle_id"],
        scope=runtime.scope,
        plan=digest(p),
        job=digest(job),
        predecessors={k: digest(v) for k, v in evidence.items()},
    )
    if resume:
        checked(
            load_json(out / "identity.json") == identity and not (out / "receipt.json").exists(),
            "sealed or foreign resume",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        save_new(out / "identity.json", identity)
        save_new(out / "plan.json", overview)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checked(not (out / "receipt.json").exists(), "sealed execution")
        if resume and (out / "publication.json").exists():
            return publish(out, root, key, runtime.scope, None)
        from time import perf_counter
        from uuid import uuid4

        attempt = out / "executions" / uuid4().hex
        save_new(attempt / "started.json", dict(key=key, identity=digest(identity)))
        start = perf_counter()
        try:
            result = perform(root, p, job, evidence, out, runtime)
            if getattr(runtime, "preflight", None):
                result["gpu_preflight"] = runtime.preflight
        except BaseException as exc:
            save_new(
                attempt / "interrupted.json",
                dict(
                    error=type(exc).__name__,
                    detail=str(exc),
                    seconds=perf_counter() - start,
                    planned_cells=len(p["cells"]),
                    completed_cells=len(list((out / "windows").glob("*.json"))),
                    attempts=attempt_ledger(out),
                ),
            )
            raise
        save_new(attempt / "finished.json", dict(seconds=perf_counter() - start))
        ledger = attempt_ledger(out)
        result["attempt_ledger"] = ledger
        result["config"] = configuration(job)
        incomplete = ledger["incomplete_windows"]
        if (incomplete or result["attempt_ledger"]["executions"] > 1) and p["action"] != "recovery":
            result.update(passed=False, decision="hold_after_interruption")
        publish(out, root, key, runtime.scope, result)
        return result
