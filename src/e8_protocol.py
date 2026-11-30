"""Write-once protocol, prerequisites and evidence envelopes for future executions."""

import hashlib
from pathlib import Path
from e8_contract import ARMS, SEEDS, PCTS, design_file, design, checked, digest, load_json, window_specs
from artifacts import save_new
from adapter_pilot import plan as gpu_plan
from cpu_adapter_pilot import SEEDS as CPU_SEEDS

ACTIONS = {
    "E8.0": ("baseline", "history"),
    "E8.1": ("pilot", "dual"),
    "E8.2": ("compare",),
    "E8.3": ("fit", "evaluate"),
    "E8.4": ("calibrate", "evaluate", "compare"),
    "E8.5": ("factorial",),
    "E8.6": ("register", "quality", "select", "mixed"),
    "E8.7": ("isolated", "windows", "formats", "correction", "precision", "precision_windows"),
    "E8.8": ("width", "fields", "batch", "workers", "load", "clients", "recovery", "rollback"),
    "E8.9": ("power", "seal", "confirm", "analyze"),
}
ANALYSIS = {"history", "fit", "evaluate", "calibrate", "register", "power", "seal", "analyze"}
REQUIRES = {
    ("E8.1", "dual"): ("E8.1/pilot", "slot_cost_dominant"),
    ("E8.3", "evaluate"): ("E8.3/fit",),
    ("E8.4", "calibrate"): ("E8.3/fit",),
    ("E8.4", "evaluate"): ("E8.4/calibrate",),
    ("E8.4", "compare"): ("E8.4/evaluate", "reorder_opportunities"),
    ("E8.5", "factorial"): ("E8.1/pilot", "E8.2/compare"),
    ("E8.6", "quality"): ("E8.6/register",),
    ("E8.6", "select"): ("E8.6/register", "E8.6/quality"),
    ("E8.6", "mixed"): ("E8.6/select",),
    ("E8.7", "windows"): ("E8.7/isolated",),
    ("E8.7", "correction"): ("E8.0/history",),
    ("E8.7", "formats"): ("E8.0/history",),
    ("E8.7", "precision"): ("E8.0/history", "cpu_precision_needed"),
    ("E8.7", "precision_windows"): ("E8.7/precision",),
    ("E8.9", "seal"): ("E8.9/power", "E8.6/register", "independent_selection"),
    ("E8.9", "confirm"): ("E8.9/seal",),
    ("E8.9", "analyze"): ("E8.9/confirm",),
}
for stage, action in [
    ("E8.1", "pilot"),
    ("E8.2", "compare"),
    ("E8.3", "fit"),
    ("E8.6", "register"),
    ("E8.7", "isolated"),
    ("E8.9", "power"),
]:
    REQUIRES[stage, action] = ("E8.0/history",)
REQUIRES["E8.2", "compare"] += ("E8.0/baseline",)
for action in ACTIONS["E8.8"]:
    REQUIRES["E8.8", action] = ("E8.0/history", "mechanism_" + action)


def manifest(root):
    from run_bundle import inputs

    m = load_json(root / "bundle.json")
    checked(
        design_file(root).name in m["inputs"] and "src/e8.py" in m["inputs"] and inputs(root) == m["inputs"],
        "old or modified E8 bundle",
    )
    checked(m["inputs"][design_file(root).name] == design(root)["sha256"], "design digest differs")
    if m.get("fixture") is not True:
        checked(
            m.get("e8_job_digest") == digest(load_json(root / "e8-job.json")), "incomplete or modified E8 job"
        )
    return m


# Paths refer to split-scoped JSON records. The job pins each record's canonical JSON SHA-256.
INPUTS = {
    "confirm": ["questions", "confirmation_answers"],
    "fit": ["development"],
    "calibrate": ["calibration"],
    "evaluate": ["selection"],
    "register": ["questions", "exposure"],
    "quality": ["questions", "development_answers"],
    "select": ["questions", "selection_answers"],
    "mixed": ["questions", "selection_answers"],
    "power": ["paired_development"],
    "seal": [
        "selection_lock",
        "confirmation_registry",
        "exposed_groups",
        "questions",
        "confirmation_answers",
    ],
}


def plan(stage, action=None, spec=None):
    spec = spec or {}
    action = action or ACTIONS[stage][0]
    checked(action in ACTIONS[stage], "invalid experiment action")
    arms = ARMS[stage]
    seeds = SEEDS
    rates = None
    if stage == "E8.2" or stage == "E8.5":
        rates = PCTS
    if stage == "E8.4":
        rates = (0,)
    if stage == "E8.7":
        arms = {
            "windows": ("disk", "resident"),
            "formats": arms[3:8],
            "correction": arms[3:8],
            "precision": ("bf16", "int8"),
            "precision_windows": ("bf16", "int8"),
        }.get(action, ())
    if stage == "E8.8":
        arms = {
            "width": ("width8", "adaptive"),
            "fields": ("width8", "two_field"),
            "batch": ("full", "chunk", "mixed_batch"),
            "workers": ("one_worker", "two_workers"),
            "load": ("ordinary", "burst", "long", "tenant"),
            "clients": ("fixed_retry", "backoff", "allocation"),
            "recovery": ("normal", "restart"),
            "rollback": ("original", "updated", "rolled_back"),
        }[action]
    if stage == "E8.1":
        arms = ("host", "dual") if action == "dual" else ()
    if stage == "E8.6" and action == "mixed":
        arms = ("original", "selected")
    scenarios = ("ordinary", "burst", "long", "tenant")
    if stage == "E8.8" and action == "load":
        candidate = spec.get("load_policy")
        controls = {
            "adaptive": ("width8", "width"),
            "two_field": ("width8", "fields"),
            "mixed_batch": ("full", "batch"),
            "two_workers": ("one_worker", "workers"),
        }
        checked(candidate is None or candidate in controls, "invalid load comparison")
        arms = (controls[candidate][0], candidate) if candidate else ("width8",)
    details = dict(
        horizon_s=18,
        normal_per_window=16,
        control_per_window=2,
        logical_capacity=7,
        deadline_origin="scheduled_arrival",
        reference="independent greedy; same device/form/release",
    )
    if action == "pilot":
        details.update(gpu_plan())
    if action == "isolated":
        details.update(seeds=list(CPU_SEEDS), pairs=8, trials=16, cores=4)
    if stage == "E8.6":
        details.update(caps=[6, 24], splits=[64, 32, 32, 128])
    if stage == "E8.9":
        details.update(
            grid=[16, 24, 32, 48, 64, 96], power=0.8, bootstrap=30000, serving_gain=1, quality_gain=0.05
        )
    cells = (
        []
        if action in ANALYSIS
        or action in ("isolated", "pilot", "quality", "select", "confirm", "rollback", "recovery")
        else list(window_specs(stage, arms, seeds, rates))
    )
    if action == "load":
        cells = [dict(c, scenario=scenario) for c in cells for scenario in scenarios]
    if action == "correction":
        details.update(
            historical_seed=270127,
            historical_index=2,
            target_rid="270127-0-4",
            archived_output="111",
            archived_answer="71",
            use="exposed_diagnostic",
        )
        cells = [dict(c, trace_index=2) for c in window_specs(stage, arms, (270127,))]
    if action == "precision":
        cells = [dict(c, isolated_precision=True) for c in cells]
    if action == "mixed":
        cells = [dict(c, mix_pct=p, cap=cap) for c in cells for p in (25, 75) for cap in (6, 24)]
    if stage == "E8.6" and action in ("quality", "select"):
        details["arms"] = list(ARMS[stage])
    requires = list(REQUIRES.get((stage, action), ()))
    if action == "load" and candidate:
        requires.append("E8.8/" + controls[candidate][1])
    if stage == "E8.5" and spec.get("residency_source", "E8.1/pilot") != "E8.1/pilot":
        checked(spec["residency_source"] == "E8.1/dual", "unknown residency eligibility record")
        requires.append(spec["residency_source"])
    return dict(
        stage=stage,
        action=action,
        arms=list(arms),
        cells=cells,
        details=details,
        inputs=INPUTS.get(action, []),
        budgets=spec.get("budgets"),
        requires=requires,
        status="unmeasured",
        result=None,
    )


def evidence_path(root, stage, action):
    return root / "results/e8" / stage / action


def receipt(root, key, scope):
    stage, action = key.split("/")
    checked(stage in ACTIONS and action in ACTIONS[stage], "invalid prerequisite name")
    out = evidence_path(root, stage, action)
    record = load_json(out / "receipt.json")
    checked(
        record["scope"] == scope
        and record["bundle"] == load_json(root / "bundle.json")["bundle_id"]
        and record["key"] == key,
        "foreign evidence",
    )
    result = load_json(out / "result.json")
    checked(digest(result) == record["digest"], "prerequisite checksum differs")
    checked(
        {str(p.relative_to(out)) for p in out.rglob("*.json") if p.name != "receipt.json"}
        == set(record["files"]),
        "evidence file inventory changed",
    )
    for name, sha in record["files"].items():
        path = out / name
        checked(
            path.resolve().is_relative_to(out.resolve())
            and hashlib.sha256(path.read_bytes()).hexdigest() == sha,
            "recorded evidence changed",
        )
    return result


def publish(out, root, key, scope, result):
    pending = out / "publication.json"
    reserved = {"publication.json", "receipt.json", "result.json"}
    inputs = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*.json"))
        if p.parent != out or p.name not in reserved
    }
    if not pending.exists():
        save_new(pending, dict(key=key, scope=scope, inputs=inputs, result=result))
    record = load_json(pending)
    checked(
        record["inputs"] == inputs and record["key"] == key and record["scope"] == scope,
        "publication inputs changed",
    )
    result_path = out / "result.json"
    if not result_path.exists():
        save_new(result_path, record["result"])
    checked(load_json(result_path) == record["result"], "published result differs")
    files = dict(inputs)
    for p in (pending, result_path):
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    save_new(
        out / "receipt.json",
        dict(
            bundle=load_json(root / "bundle.json")["bundle_id"],
            key=key,
            scope=scope,
            digest=digest(record["result"]),
            files=files,
        ),
    )
    return record["result"]


MECHANISMS = {
    "slot_cost_dominant": "slot_apply_minus_other_seconds",
    "reorder_opportunities": "eligible_idle_choices",
    "cpu_precision_needed": "full_prefill_late_first",
    "mechanism_width": "wasted_verification_tokens",
    "mechanism_fields": "verified_two_field_opportunities",
    "mechanism_batch": "compatible_prefill_decode_pairs",
    "mechanism_workers": "parallel_ready_requests",
    "mechanism_load": "registered_shifted_loads",
    "mechanism_clients": "retryable_rejections",
    "mechanism_recovery": "dedicated_worker_available",
    "mechanism_rollback": "registered_release_pairs",
    "independent_selection": "locked_candidates",
}


def mechanism_passes(key, record):
    from math import isfinite

    metric = MECHANISMS[key]
    values = [row[metric] for row in record["observations"]]
    checked(all(type(v) in (int, float) and isfinite(v) for v in values), "invalid mechanism observations")
    return record.get("passed") is True and sum(values) / len(values) > 0


def prerequisites(root, protocol, job, scope):
    evidence = {}
    missing = []
    for key in protocol["requires"]:
        try:
            if "/" in key:
                r = receipt(root, key, scope)
            else:
                registered = job.get("qualification", {}).get(key)
                if not registered:
                    missing.append(key)
                    continue
                # External mechanism studies must carry measured events and a pinned, predeclared predicate.
                path = Path(registered["path"])
                r = load_json(path)
                checked(
                    digest(r) == registered["digest"]
                    and r["scope"] == scope
                    and r["criterion"] == key
                    and r["bundle"] == load_json(root / "bundle.json")["bundle_id"]
                    and r["observations"],
                    "invalid mechanism evidence",
                )
                if not mechanism_passes(key, r):
                    missing.append(key)
                    continue
            if r.get("passed") is not True:
                missing.append(key)
            else:
                evidence[key] = r
        except FileNotFoundError:
            missing.append(key)
    return evidence, missing
