"""E8 design, scheduling manifest and release-scoped contracts (no ML imports)."""

import hashlib
import json
import math
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "experiment-design.json"
# Public upstream uses a Git revision, not the question hash.
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
LIMITS = (4.331527035000363, 0.7219211725000605, 7.219211725000605)
TIMEOUT = 20.213792830001694
CANCEL = 0.28876846900002423
SEEDS = tuple(288001 + i * 19 for i in range(8))
PCTS = (0, 10, 25, 50)
ARMS = {
    "E8.0": ("guard_verify", "scalar", "canonical"),
    "E8.1": ("pilot", "dual"),
    "E8.2": ("off", "completed", "singleflight"),
    "E8.3": ("queue", "phase", "residual", "direct"),
    "E8.4": ("fcfs", "cost", "calibrated"),
    "E8.5": ("A", "B", "C", "D"),
    "E8.6": ("original", "integer", "scratch", "direct_budget"),
    "E8.7": (
        "isolated",
        "disk",
        "resident",
        "full_nokv",
        "compact_nokv",
        "full_kv",
        "compact_kv",
        "prefix_fallback",
        "int8",
    ),
    "E8.8": (
        "width8",
        "adaptive",
        "two_field",
        "full",
        "chunk",
        "mixed_batch",
        "one_worker",
        "two_workers",
        "fixed_retry",
        "backoff",
        "allocation",
    ),
    "E8.9": ("confirm",),
}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def checked(value, message):
    if not value:
        raise ValueError(message)


def load_json(path):
    def unique(items):
        result = dict(items)
        checked(len(result) == len(items), "duplicate JSON field")
        return result

    def invalid(value):
        raise ValueError("nonfinite value: " + value)

    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def design_file(root):
    current = root / DESIGN
    legacy = root / "G2_Integrated_Experiment_Design_v1_KO.md"
    return legacy if not current.exists() and legacy.is_file() else current


def design(root=ROOT):
    path = design_file(root)
    raw = path.read_bytes()
    content = raw if path.suffix == ".json" else raw.decode().split("```json\n", 1)[1].split("```", 1)[0]
    spec = json.loads(content)
    return dict(spec, sha256=hashlib.sha256(raw).hexdigest())


def window_specs(stage, arms, seeds=SEEDS, percentages=None):
    """Balanced cyclic orders; five windows, not five independent seed units."""
    for index, seed in enumerate(seeds):
        for pct in percentages if percentages is not None else (None,):
            width = 5 if pct is not None else 1
            for window in range(width):
                shift = (index + window) % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    yield dict(
                        stage=stage,
                        arm=arm,
                        seed=seed,
                        window=window,
                        trace_index=(index + window) % 8,
                        duplicate_pct=pct,
                    )


def repeat_count(pct, window, rotation):
    checked(pct in PCTS and 0 <= window < 5, "invalid duplicate block")
    return {0: 0, 10: (1, 2, 1, 2, 2)[(window + rotation) % 5], 25: 4, 50: 8}[pct]


def duplicate_schedule(rows, fresh, pct, window, rotation=0, seen=None):
    """fresh(index) supplies distinct semantic tasks, independently of service results."""
    repeat = repeat_count(pct, window, rotation)
    output = []
    originals = []
    if seen is None:
        seen = set()

    def identity(task):
        return tuple(task[k] for k in ("body", "audit", "tenant", "route", "cap"))

    for row in rows:
        x = dict(row)
        if row["role"] == "normal":
            i = len(originals)
            if i >= 16 - repeat:
                task = originals[i - (16 - repeat)]
            else:
                for retry in range(128):
                    task = fresh(i + 16 * retry)
                    if identity(task) not in seen:
                        break
                else:
                    raise ValueError("unable to create distinct semantic task")
                seen.add(identity(task))
            x.update(
                {k: task[k] for k in ("body", "audit", "tenant", "route", "cap", "gold", "kind", "size")}
            )
            originals.append(task)
        output.append(x)
    keys = [(x["body"], x["audit"], x["tenant"], x["route"], x["cap"]) for x in originals]
    checked(len(keys) == 16 and len(keys) - len(set(keys)) == repeat, "duplicate workload identity differs")
    return output


def authorize(row, authorities):
    entry = authorities.get(row["tenant"], {})
    if (
        row["route"] not in entry.get("routes", ())
        or row.get("scope", entry.get("scope")) != entry.get("scope")
        or row.get("epoch", entry.get("epoch")) != entry.get("epoch")
    ):
        raise PermissionError("route or permission epoch denied")
    return entry["scope"], entry["epoch"]


def sharing_key(contract, release):
    checked(
        all(
            k in release
            for k in ("model", "tokenizer", "adapter", "precision", "version", "scope", "epoch", "generation")
        ),
        "incomplete release identity",
    )
    return digest(
        [contract["tenant"], contract["route"], contract["form"], contract["cap"], contract["ids"], release]
    )


def configuration(job):
    keys = (
        "budgets",
        "ttl",
        "entries",
        "cache_bytes",
        "subscriber_limit",
        "retry_delay",
        "max_retries",
        "swap_threshold",
        "cpu_loader",
        "primary_cap",
        "random_seed",
        "residency_source",
        "authorities",
    )
    return {k: job[k] for k in keys if k in job}


def paired_order(seed, n):
    order = [i % 2 for i in range(n)]
    Random(seed).shuffle(order)
    return order


def quantile(values, p):
    vals = sorted(values)
    checked(vals and 0 <= p <= 1 and all(math.isfinite(x) for x in vals), "invalid quantile sample")
    pos = (len(vals) - 1) * p
    return vals[int(pos)] + (vals[math.ceil(pos)] - vals[int(pos)]) * (pos - int(pos))
