"""Public question registry and split firewall. The service never receives the answer map."""

import re
from functools import lru_cache
from e8_contract import ROOT, GSM_REV, checked, digest, load_json

SIZES = {"development": 64, "calibration": 32, "selection": 32, "confirmation": 128}
MODES = ("original", "integer", "direct_budget", "scratch")


@lru_cache(maxsize=1)
def expected_formats():
    return load_json(ROOT / "DATA_MANIFEST.json")["answer_format_sha256"]


def validate_formats(formats):
    expected = expected_formats()
    checked(isinstance(formats, dict) and set(formats) == set(expected), "incomplete answer formats")
    for key, value in formats.items():
        checked(isinstance(value, str) and digest(value) == expected[key], "answer format mismatch: " + key)
    return formats


@lru_cache(maxsize=1)
def recorded_formats():
    path = ROOT / "data/answer_formats.json"
    if not path.is_file():
        raise FileNotFoundError("Import the archived workload with scripts/import_workload.py")
    return validate_formats(load_json(path))



def fingerprints(question):
    text = " ".join(question.casefold().split())
    return digest(text), digest(re.sub(r"[-+]?\d+(?:[.,]\d+)*", "<number>", text))


def split_questions(items, exposed, revision, confirmation_count=128):
    checked(revision == GSM_REV, "unexpected GSM8K revision")
    blocked = {k: set() for k in ("id", "hash", "family")}
    for row in exposed:
        for k in blocked:
            blocked[k].add(row[k])
    eligible = []
    for row in items:
        checked(set(row) == {"id", "question"}, "supply a question-only catalog")
        checked(
            isinstance(row["id"], str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", row["id"]),
            "unsafe question identifier",
        )
        h, f = fingerprints(row["question"])
        meta = dict(id=row["id"], hash=h, family=f)
        if any(meta[k] in blocked[k] for k in meta):
            continue
        for k in meta:
            blocked[k].add(meta[k])
        eligible.append(dict(meta, raw_hash=digest(row["question"])))
    eligible.sort(key=lambda m: digest(["e8-split-v1", m["id"]]))
    groups = {}
    pos = 0
    checked(
        isinstance(confirmation_count, int) and confirmation_count >= 128,
        "invalid confirmation registry size",
    )
    sizes = dict(SIZES, confirmation=confirmation_count)
    for split, n in sizes.items():
        groups[split] = eligible[pos : pos + n]
        pos += n
    return dict(
        revision=revision,
        splits=groups,
        shortfall={s: n - len(groups[s]) for s, n in sizes.items()},
        unique=len(eligible),
        template_hashes={k: v for k, v in expected_formats().items() if k != "warmup"},
    )


def contract_calls(question, mode, cap, formats=None):
    checked(mode in MODES and cap in (6, 24), "unknown answer contract")
    # A scratch call has cap tokens; the visible answer has an independent cap.
    if formats is None:
        formats = recorded_formats()
    return formats[mode].format(question=question), cap * 2 if mode == "direct_budget" else cap


def arithmetic(row, mode, cap, generate, tokenize, clock, *, formats=None):
    start = clock()
    hidden = []
    question = row["body"]
    if formats is None:
        formats = recorded_formats()
    prompt, limit = contract_calls(question, mode, cap, formats)
    first = None
    visible = []
    emits = []
    calls = []

    def call(text, budget, public):
        nonlocal first
        ids = tokenize(text)

        def on_token(token):
            nonlocal first
            if public:
                now = clock()
                if first is None:
                    first = now - start
                visible.append(token)
                emits.append(now - start)
            else:
                hidden.append(token)

        text_out = generate(text, budget, on_token)
        calls.append(dict(visible=public, input_tokens=len(ids), cap=budget, prompt_hash=digest(ids)))
        return text_out

    if mode == "scratch":
        intermediate = call(prompt, limit, False)
        prompt = formats["final"].format(question=question, scratch=intermediate)
    answer = call(prompt, cap if mode == "scratch" else limit, True)
    return dict(
        text=answer,
        tokens=visible,
        emit=emits,
        first=first,
        elapsed=clock() - start,
        internal_tokens=len(hidden),
        generated_tokens=len(hidden) + len(visible),
        calls=calls,
    )


def arithmetic_score(served, ref, answer):
    text = served["text"].strip()
    numbers = re.findall(r"[-+]?\d+", text)
    return dict(
        exact=text == answer,
        reference_exact=ref["text"].strip() == answer,
        parity=served["tokens"] == ref["tokens"],
        last_number=numbers[-1] if numbers else None,
        parser_match=bool(numbers) and numbers[-1] == answer,
        cap_contact=len(served["tokens"]) == served["calls"][-1]["cap"],
        first=served["first"],
        generated_tokens=served["generated_tokens"],
    )


def cpu_expansion(trials):
    from statistics import median
    from cpu_adapter_pilot import SEEDS

    matrix = {(r["seed"], r["arm"]): r for r in trials}
    checked(
        len(matrix) == len(trials) == 16
        and set(matrix) == {(s, a) for s in SEEDS for a in ("disk", "resident")},
        "incomplete CPU pilot",
    )
    if any(r["parity"] is not True or r["prefix"] != 0 or r["first"] is None for r in trials):
        return False
    from e8_contract import LIMITS

    return (
        median(matrix[s, "disk"]["first"] - matrix[s, "resident"]["first"] for s in SEEDS) > 0
        and sum(
            (matrix[s, "resident"]["first"] <= LIMITS[0]) - (matrix[s, "disk"]["first"] <= LIMITS[0])
            for s in SEEDS
        )
        >= 0
    )
