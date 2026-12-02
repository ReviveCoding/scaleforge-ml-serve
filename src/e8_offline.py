"""Analysis and sealing actions. Every input carries an expected digest and use split."""

from collections import Counter
from pathlib import Path
from statistics import mean
from e8_contract import checked, digest, load_json, paired_order, GSM_REV, configuration
from e8_data import split_questions, arithmetic_score
from e8_predict import historical_samples, disjoint, grouping, train, calibrate, evaluate, upper, predict
from e8_analysis import confirmation, holm, mcnemar, arithmetic_power, power_grid, bootstrap
from e8_protocol import receipt
from artifacts import save_new


def artifact(job, key, split=None):
    ref = job["inputs"][key]
    item = load_json(ref["path"])
    checked(
        digest(item) == ref["digest"] and item["scope"] == job["scope"], "foreign or modified input " + key
    )
    if split:
        checked(item["split"] == split, "wrong use split: " + key)
    return item


def groups(rows):
    intervals = {}
    for row in rows:
        key = grouping(row)
        a, b = intervals.get(key, (row["utc_start"], row["utc_end"]))
        intervals[key] = min(a, row["utc_start"]), max(b, row["utc_end"])
    return [
        dict(device=d, session=s, seed=k, utc_start=a, utc_end=b)
        for (d, s, k), (a, b) in sorted(intervals.items())
    ]


def samples(job, split):
    record = artifact(job, split, split)
    output = []
    for item in record["windows"]:
        window = load_json(item["path"])
        checked(digest(window) == item["digest"], "raw event fingerprint differs")
        checked(window.get("scope", job["scope"]) == job["scope"], "raw event namespace differs")
        decisions = historical_samples(window, item["device"], item["session"])
        from math import isfinite

        a, b = window.get("utc_start"), window.get("utc_end")
        checked(
            all(type(t) in (int, float) and isfinite(t) for t in (a, b)) and a <= b,
            "missing raw observation interval",
        )
        if "hardware_id" in window.get("runtime", {}):
            checked(item["device"] == window["runtime"]["hardware_id"], "registered device differs")
        for r in decisions:
            r.update(utc_start=a, utc_end=b)
        from e8_predict import decision_opportunities

        if decisions:
            decisions[0]["choices"] = decision_opportunities(window)
        output.extend(decisions)
    checked(output, "empty time-series input")
    return output


def catalog(root, job):
    items = artifact(job, "questions")["rows"]
    exposed = list(artifact(job, "exposure")["rows"])
    index = root / "data/prior_exposure.json"
    if index.is_file():
        exposed.extend(load_json(index))
    else:
        from e8_data import fingerprints
        for row in load_json(root / "data/public.json"):
            h, f = fingerprints(row["question"])
            exposed.append(dict(id=row["example_id"], hash=h, family=f))
    return split_questions(
        items, exposed, artifact(job, "questions")["revision"], job.get("confirmation_count", 128)
    )


def public_rows(job, registry, split):
    checked(registry["revision"] == GSM_REV and registry["shortfall"][split] == 0, "public split not ready")
    questions = artifact(job, "questions")
    checked(questions["revision"] == registry["revision"], "question revision changed")
    by_id = {}
    for row in questions["rows"]:
        checked(set(row) == {"id", "question"}, "supply a question-only catalog")
        existing = by_id.setdefault(row["id"], row)
        checked(existing == row, "conflicting question ID")
    # Answers are a separate split-scoped scoring artifact. Confirmation is opened only after sealing.
    answers = artifact(job, split + "_answers", split)["answers"]
    checked(
        set(answers) == {r["id"] for r in registry["splits"][split]},
        "answer set differs from registered split",
    )
    from e8_data import fingerprints

    rows = []
    for meta in registry["splits"][split]:
        item = by_id[meta["id"]]
        checked(
            fingerprints(item["question"]) == (meta["hash"], meta["family"])
            and digest(item["question"]) == meta["raw_hash"],
            "question identity changed",
        )
        rows.append(dict(item, answer=answers[item["id"]]))
    return rows


def scored_response(device, offer, mode, cap, answer, path):
    """Preserve partial attempts and validate a finished item before reusing it on resume."""
    from uuid import uuid4

    identity = digest([offer, mode, cap, answer, device.identity])
    if path.exists():
        saved = load_json(path)
        body = {k: v for k, v in saved.items() if k != "digest"}
        checked(saved["digest"] == digest(body) and saved["identity"] == identity, "changed item on resume")
        checked(
            arithmetic_score(saved["served"], saved["reference"], answer) == saved["score"],
            "resumed item score differs",
        )
        return saved
    attempt = path.parent / "attempts" / uuid4().hex
    save_new(attempt / "started.json", dict(item=offer["rid"], cap=cap, mode=mode, identity=identity))
    try:
        ref = device.math(offer, mode, cap, True)
        served = device.math(offer, mode, cap, False)
        score = arithmetic_score(served, ref, answer)
        record = dict(
            item=offer["rid"],
            cap=cap,
            mode=mode,
            reference=ref,
            served=served,
            score=score,
            identity=identity,
            attempt=attempt.name,
        )
        save_new(path, dict(record, digest=digest(record)))
    except BaseException as exc:
        save_new(attempt / "interrupted.json", dict(error=type(exc).__name__))
        raise
    return record


def quality(device, job, registry, out, split, candidates):
    rows = public_rows(job, registry, split)
    counts = Counter()
    records = []
    for r in rows:
        offer = dict(
            rid=r["id"],
            body=r["question"],
            audit="",
            tenant="A",
            route="base",
            role="normal",
            kind="public_math",
        )
        for cap in (6, 24):
            for mode in ("original", "integer", "scratch", "direct_budget"):
                rec = scored_response(
                    device, offer, mode, cap, r["answer"], out / "quality" / r["id"] / f"{cap}-{mode}.json"
                )
                records.append(rec)
                counts[cap, mode] += rec["score"]["exact"]
    by_key = {(r["item"], r["cap"], r["mode"]): r for r in records}
    paired = {}
    for cap_value in (6, 24):
        for mode in ("original", "integer", "scratch", "direct_budget"):
            subset = [by_key[r["id"], cap_value, mode] for r in rows]
            base = [by_key[r["id"], cap_value, "original"]["score"]["exact"] for r in rows]
            paired[f"{cap_value}/{mode}"] = dict(
                wins=sum(x["score"]["exact"] and not b for x, b in zip(subset, base)),
                losses=sum(b and not x["score"]["exact"] for x, b in zip(subset, base)),
                generated_tokens=sum(x["served"]["generated_tokens"] for x in subset),
                input_tokens=sum(c["input_tokens"] for x in subset for c in x["served"]["calls"]),
                seconds=sum(x["served"]["elapsed"] for x in subset),
            )
    safe = all(r["score"]["parity"] for r in records)
    # The choice split and primary cap must be locked before looking at outcome scores.
    cap = job["primary_cap"]
    checked(cap in (6, 24), "unregistered cap")
    viable = [
        m
        for m in candidates
        if (counts[cap, m] - counts[cap, "original"]) / len(rows) >= 0.05
        and counts[cap, m] > counts[cap, "direct_budget"]
    ]
    selected = max(viable, key=lambda m: counts[cap, m]) if viable and safe and split == "selection" else None
    return dict(
        passed=(safe and bool(viable)) if split == "development" else selected is not None,
        eligible=viable if safe else [],
        selected=selected,
        parity=safe,
        primary_cap=cap,
        paired=paired,
        unique=len(rows),
        split=split,
        counts={f"{c}/{m}": v for (c, m), v in counts.items()},
    )


def selected_comparison(stage, candidate, endpoint):
    """Return the development receipt and matched comparators for a primary claim."""
    if endpoint == "arithmetic":
        checked(stage == "E8.6" and candidate in ("integer", "scratch"), "wrong arithmetic treatment")
        return "E8.6/select", ("original",)
    pairs = {
        "E8.1": {"host": ("pilot", "disk"), "dual": ("dual", "disk")},
        "E8.2": {a: ("compare", "off") for a in ("completed", "singleflight")},
        "E8.4": {a: ("compare", "fcfs") for a in ("cost", "calibrated")},
        "E8.5": {a: ("factorial", "A") for a in "BC"},
        "E8.6": {"selected": ("mixed", "original")},
        "E8.7": {
            "resident": ("windows", "disk"),
            "compact_nokv": ("formats", "full_nokv"),
            "full_kv": ("formats", "full_nokv"),
            "compact_kv": ("formats", "compact_nokv"),
            "prefix_fallback": ("formats", "full_nokv"),
            "int8": ("precision_windows", "bf16"),
        },
        "E8.8": {
            "adaptive": ("width", "width8"),
            "two_field": ("fields", "width8"),
            "mixed_batch": ("batch", "full"),
            "two_workers": ("workers", "one_worker"),
            "backoff": ("clients", "fixed_retry"),
            "allocation": ("clients", "fixed_retry"),
        },
    }
    if stage == "E8.5" and candidate == "D":
        return "E8.5/factorial", ("A", "B", "C")
    checked(endpoint == "serving" and candidate in pairs.get(stage, {}), "unimplemented primary treatment")
    action, control = pairs[stage][candidate]
    return stage + "/" + action, (control,)


def confirm_recount(root, claim, cells, lock):
    """Match each published endpoint to the frozen window, including guard aliases."""
    from collections import defaultdict
    from e8_analysis import score
    from e8_protocol import evidence_path
    import re

    spec = lock["claims"][claim]
    directory = evidence_path(root, "E8.9", "confirm") / "windows"
    totals = defaultdict(Counter)
    for cell in cells:
        checked(cell["raw_cells"].keys() == spec["populations"].keys(), "missing raw populations")
        errors = 0
        known = {}
        for population, key in cell["raw_cells"].items():
            checked(isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key), "invalid raw identifier")
            if key not in known:
                block = load_json(directory / (key + ".json"))
                c = block["cell"]
                checked(
                    digest(c) == key
                    and (c["claim"], c["seed"], c["window"], c["label"], c["arm"])
                    == (claim, cell["seed"], cell["window"], cell["arm"], spec["arms"][cell["arm"]]),
                    "raw confirmation cell differs",
                )
                raw = score(block, block["truth"])
                checked(
                    raw == block["score"] and len(raw["originals"]) == 16, "raw confirmation score differs"
                )
                known[key] = (c, raw, block["costs"])
                errors += raw["counts"]["control_errors"] + raw["counts"]["parity_errors"]
            c, raw, cost = known[key]
            desired = spec["populations"][population]
            checked(
                all(c.get(k) == desired.get(k) for k in ("duplicate_pct", "mix_pct", "cap")),
                "different protected population",
            )
            if population == "primary":
                checked(cell["originals"] == raw["originals"], "primary outcome differs from raw events")
            else:
                checked(
                    cell["guards"][population] == raw["counts"][desired["metric"]],
                    "guard differs from raw events",
                )
            t = totals[(cell["arm"], population)]
            t.update(raw["counts"])
            t["windows"] += 1
            t["model_forwards"] += cost["model_forwards"]
            t["peak_sampled_rss"] = max(t["peak_sampled_rss"], cost["ram"])
            t["peak_reserved_vram"] = max(t["peak_reserved_vram"], cost["vram"])
            for r in raw["requests"]:
                for reason in r["failures"]:
                    t["failure/" + reason] += 1
                if r["first_failure"]:
                    t["first_failure/" + r["first_failure"]] += 1
        checked(cell["errors"] == errors, "safety count differs from raw events")
    return [dict(arm=arm, population=pop, counts=counts) for (arm, pop), counts in sorted(totals.items())]


def offline(stage, action, root, job, prior, out):
    if action == "history":
        import sys

        sys.path.insert(0, str(root / "analysis"))
        from independent_check import recount
        from adapter_history import summarize
        from shutil import copyfile

        source = Path(job["history_root"])
        work = out / "recount"
        work.mkdir()
        copyfile(source / "analysis_out/summary.json", work / "summary.json")
        from contextlib import redirect_stdout

        with (work / "recount.log").open("x") as log, redirect_stdout(log):
            recount(source, work)
        counts = load_json(work / "independent_check.json")
        historical = summarize(source)
        row = historical["score_recount"]["structured"]
        return dict(
            passed=counts["agreed"]
            and counts["counts_independently_recomputed"] == 125
            and (row["strict"], row["normal"]) == (31, 128),
            claims="frozen E7",
            counts=counts,
            historical=historical,
        )
    if action == "register":
        registry = catalog(root, job)
        return dict(registry, passed=not registry["shortfall"]["development"])
    if stage == "E8.3" and action == "fit":
        development = samples(job, "development")
        return dict(model=train(development), groups=groups(development), passed=True)
    if action == "calibrate":
        fitted = prior["E8.3/fit"]
        rows = samples(job, "calibration")
        disjoint({"development": fitted["groups"], "calibration": rows}, hold_out_devices=True)
        checked(
            max(r["utc_end"] for r in fitted["groups"]) < min(r["utc_start"] for r in rows),
            "calibration chronology overlaps fit",
        )
        return dict(
            passed=True,
            model=fitted["model"],
            calibration=calibrate(fitted["model"], rows),
            groups=fitted["groups"] + groups(rows),
        )
    if action == "evaluate":
        fitted = next(iter(prior.values()))
        rows = samples(job, "selection")
        disjoint({"earlier": fitted["groups"], "selection": rows}, hold_out_devices=True)
        checked(
            max(r["utc_end"] for r in fitted["groups"]) < min(r["utc_start"] for r in rows),
            "evaluation chronology overlaps previous split",
        )
        methods = (
            ("queue", "phase", "residual", "direct")
            if stage == "E8.3"
            else ("center", "expanded", "signed", "bounded")
        )
        forecasts = {
            m: (
                lambda f, m=m: (
                    predict(fitted["model"], f, m)
                    if stage == "E8.3"
                    else upper(fitted["model"], f, fitted["calibration"], m)
                )
            )
            for m in methods
        }
        scores = {m: evaluate(rows, fn) for m, fn in forecasts.items()}
        from e8_predict import choose_head, occupancy_evaluation

        occupancy = {}
        if stage == "E8.3" and "occupancy" in fitted["model"]:
            for name in sorted({r["load"] for r in rows}):
                subset = [r for r in rows if r["load"] == name]
                metrics = {m: occupancy_evaluation(fitted["model"], subset, m) for m in methods}
                for values in metrics.values():
                    for metric in ("mae", "upper_loss"):
                        values[metric + "_minus_queue"] = (
                            values[metric] - metrics["queue"][metric] if values[metric] is not None else None
                        )
                occupancy[name] = metrics

        choices = [pair for r in rows for pair in r.get("choices", [])]
        swaps = Counter()
        for d in choices:
            for mode in ("cost", "calibrated") if "calibration" in fitted else ("cost",):
                ix, reason = choose_head(
                    d["heads"],
                    d["at"],
                    d["route"],
                    fitted["model"],
                    fitted.get("calibration"),
                    mode,
                    job["swap_threshold"],
                    5.775,
                    (0.0, 0.0, 0.0),
                )
                swaps[mode + "/" + reason] += 1
        opportunities = len(choices)
        by_load = {
            load: {m: evaluate([r for r in rows if r["load"] == load], fn) for m, fn in forecasts.items()}
            for load in sorted({r["load"] for r in rows})
        }
        baseline = scores[methods[0]]["mae"]
        for result in scores.values():
            result["upper_loss_minus_baseline"] = [
                None if a is None or b is None else a - b
                for a, b in zip(result["upper_loss"], scores[methods[0]]["upper_loss"])
            ]
            result["mae_minus_baseline"] = [
                None if v is None or b is None else v - b for v, b in zip(result["mae"], baseline)
            ]
        return dict(
            fitted,
            swap_threshold=job["swap_threshold"],
            scores=scores,
            by_load=by_load,
            remaining_occupancy=occupancy,
            opportunities=opportunities,
            predicted_choices=dict(swaps),
            observation_counts=dict(Counter(r["observation"] for r in rows)),
            passed=opportunities > 0 and all(scores[m]["complete"] > 0 for m in methods),
        )
    if action == "power":
        dev = artifact(job, "paired_development", "development")
        compare_spec = dev["comparison"]
        checked(set(compare_spec) == {"stage", "arms", "primary"}, "incomplete power comparison")
        _, controls = selected_comparison(
            compare_spec["stage"], compare_spec["arms"]["candidate"], dev["endpoint"]
        )
        checked(compare_spec["arms"]["control"] in controls, "wrong power comparator")
        practical = 0.05 if dev["endpoint"] == "arithmetic" else 1.0
        if dev["endpoint"] == "arithmetic":
            options = dict(simulations=4) if job["scope"] == "fixture" else {}
            power = arithmetic_power(dev["differences"], **options)
        else:
            checked(dev["endpoint"] == "serving", "unregistered endpoint")
            options = dict(simulations=3, reps=19) if job["scope"] == "fixture" else {}
            power = power_grid(dev["differences"], practical, **options)
        return dict(
            power=power,
            endpoint=dev["endpoint"],
            comparison=compare_spec,
            passed=power["1.0"]["selected"] is not None,
        )
    if action == "seal":
        power = prior["E8.9/power"]
        selection = artifact(job, "selection_lock", "selection")
        registration = artifact(job, "confirmation_registry", "confirmation")
        checked(
            set(registration) <= {"scope", "split", "groups", "item_hashes", "items", "families", "revision"},
            "only confirmation identifiers may be sealed",
        )
        checked(
            all(set(g) == {"device", "seed", "session"} for g in registration["groups"]),
            "unexpected sealed group field",
        )
        checked(selection["endpoint"] == power["endpoint"], "endpoint differs from power calculation")
        checked(
            not set(registration.get("families", [])) & set(selection.get("exposed_families", [])),
            "family exposure overlap",
        )
        exposed = artifact(job, "exposed_groups")["rows"]
        disjoint({"earlier": exposed, "confirmation": registration["groups"]})
        checked(
            not set(registration.get("item_hashes", [])) & set(selection["exposed_hashes"]),
            "item exposure overlap",
        )
        n = power["power"]["1.0"]["selected"]
        seeds = sorted(g["seed"] for g in registration["groups"])
        from e8_contract import SEEDS
        from adapter_pilot import MICRO_SEEDS, WINDOW_SEEDS
        from cpu_adapter_pilot import SEEDS as ISOLATED_SEEDS

        width = 5 if selection["stage"] in ("E8.2", "E8.5") else 1
        used = {s + w * 100003 for s in SEEDS for w in range(5)}
        used.update((*MICRO_SEEDS, *WINDOW_SEEDS, *ISOLATED_SEEDS, 270127))
        used.update(r["seed"] for r in exposed)
        allocated = [s + w * 100003 for s in seeds for w in range(width)]
        checked(
            len(set(allocated)) == len(allocated) and not used.intersection(allocated),
            "confirmation seed reuse",
        )
        checked(power["power"]["1.0"]["rates"][str(n)] >= 0.8, "underpowered registration")
        if power["endpoint"] == "arithmetic":
            items = registration["items"]
            checked(len(items) == len(set(items)) == n, "invalid powered unique item count")
            reg = receipt(root, "E8.6/register", job["scope"])
            sealed_items = {r["id"]: r for r in reg["splits"]["confirmation"]}
            checked(
                set(items) <= set(sealed_items)
                and {sealed_items[i]["hash"] for i in items} == set(registration["item_hashes"]),
                "sealed questions differ from registry",
            )
        else:
            checked(len(seeds) == len(set(seeds)) == n, "invalid powered confirmation block count")
        checked(
            selection["stage"] in ("E8.1", "E8.2", "E8.4", "E8.5", "E8.6", "E8.7", "E8.8"),
            "unregistered candidate type",
        )
        checked(
            set(selection["arms"]) == {"candidate", "control"}
            and selection["arms"]["candidate"] != selection["arms"]["control"],
            "empty or identical candidate",
        )
        stage = selection["stage"]
        candidate, control = (selection["arms"][k] for k in ("candidate", "control"))
        checked(
            prior["independent_selection"].get("selection_digest") == digest(selection),
            "independent approval differs from selection",
        )
        primary = (
            selection["claims"]["primary"]["populations"]["primary"]
            if power["endpoint"] == "serving"
            else {"cap": selection["cap"]}
        )
        checked(
            power["comparison"] == dict(stage=stage, arms=selection["arms"], primary=primary),
            "power study differs from selected comparison",
        )
        comparison, controls = selected_comparison(stage, candidate, power["endpoint"])
        checked(control in controls, "wrong primary control")
        if stage == "E8.5" and candidate == "D":
            checked(control == "A", "combined primary must use common baseline")
        if power["endpoint"] == "serving":
            checked("primary" in selection["claims"], "primary comparison absent")
            checked(
                {"mixed_strict", "mixed_final", "long_final"} <= set(selection["guards"]),
                "mandatory protection absent",
            )
            for name, claim in selection["claims"].items():
                checked(
                    claim["arms"]["candidate"] == selection["arms"]["candidate"]
                    and claim["arms"]["control"] in controls
                    and claim["arms"]["control"] != claim["arms"]["candidate"],
                    "unregistered comparison",
                )
                pops = claim["populations"]
                checked(set(pops) == {"primary", *selection["guards"]}, "incomplete protected populations")
                for label, pop in pops.items():
                    checked(
                        set(pop) <= {"duplicate_pct", "mix_pct", "cap", "metric"}, "unknown workload field"
                    )
                    checked(pop.get("duplicate_pct") in (None, 0, 10, 25, 50), "invalid duplicate population")
                    checked(("mix_pct" in pop) == ("cap" in pop), "incomplete mixed population")
                    if "mix_pct" in pop:
                        checked(
                            pop["mix_pct"] in (25, 75) and pop["cap"] in (6, 24), "invalid mixed workload"
                        )
                    if label == "primary":
                        checked(pop.get("metric", "strict") == "strict", "wrong primary endpoint")
                    else:
                        checked(
                            pop.get("metric") in ("strict", "long_final", "final_correct"), "invalid guard"
                        )
                for guard, metric in [
                    ("mixed_strict", "strict"),
                    ("mixed_final", "final_correct"),
                    ("long_final", "long_final"),
                ]:
                    checked(pops[guard].get("metric") == metric, "wrong protection endpoint")
                    if guard.startswith("mixed"):
                        checked(
                            pops[guard].get("mix_pct") in (25, 75) and pops[guard].get("cap") in (6, 24),
                            "wrong mixed load",
                        )
                primary_pop = pops["primary"]
                if stage in ("E8.1", "E8.2", "E8.4", "E8.5", "E8.7"):
                    checked("mix_pct" not in primary_pop, "structured primary population required")
                if stage in ("E8.1", "E8.7"):
                    checked(primary_pop.get("duplicate_pct") is None, "original E7 waveform required")
                if stage == "E8.4":
                    checked(primary_pop.get("duplicate_pct") == 0, "ordering requires fresh requests")
                if stage == "E8.6":
                    checked(
                        primary_pop.get("mix_pct") in (25, 75), "arithmetic serving requires mixed workload"
                    )
                if selection["stage"] in ("E8.2", "E8.5"):
                    checked(pops["primary"].get("duplicate_pct") == 25, "wrong primary duplicate rate")
            checked(selection["claims"]["primary"]["arms"] == selection["arms"], "primary comparison differs")
        prior_keys = set(selection.get("prerequisites", []))
        required = {comparison}
        if stage == "E8.4":
            required.add("E8.4/evaluate")
        if stage == "E8.5":
            required.update((job.get("residency_source", "E8.1/pilot"), "E8.2/compare"))
        if stage == "E8.6":
            required.add("E8.6/select")
        checked(required <= prior_keys, "missing selected policy artifact")
        predecessor_hashes = {}
        for k in prior_keys:
            rec = receipt(root, k, job["scope"])
            checked(rec["passed"] is True, "ineligible selected predecessor")
            if k == comparison:
                config = rec["config"]
                common = {"budgets", "authorities"}
                policy_keys = {
                    "E8.2": {"ttl", "entries", "cache_bytes", "subscriber_limit"},
                    "E8.4": {"swap_threshold"},
                    "E8.5": {"ttl", "entries", "cache_bytes", "subscriber_limit", "residency_source"},
                    "E8.6": {"primary_cap"},
                    "E8.7": {"cpu_loader"},
                    "E8.8": {"max_retries", "retry_delay"},
                }
                checked(
                    all(config.get(key) == job.get(key) for key in common | policy_keys.get(stage, set())),
                    "qualification policy or resource budget changed",
                )
                checked(
                    candidate in rec.get("eligible", []) or rec.get("selected") == candidate,
                    "candidate lacks matching development evidence",
                )
                if stage == "E8.5" and candidate == "D":
                    best = set(rec["best_singles"])
                    checked(
                        best
                        and best <= {"B", "C"}
                        and any(claim["arms"]["control"] in best for claim in selection["claims"].values()),
                        "combined claim lacks best single control",
                    )
            if k == "E8.2/compare" and stage == "E8.2":
                checked(candidate == rec.get("selected"), "sharing differs from selected policy")
            if k == "E8.6/select":
                checked(rec["selected"] in ("integer", "scratch"), "no arithmetic policy selected")
                checked(
                    selection.get("cap", job["primary_cap"]) == job["primary_cap"] == rec["primary_cap"],
                    "selected arithmetic cap differs",
                )
            predecessor_hashes[k] = digest(rec)
        public_registry = receipt(root, "E8.6/register", job["scope"])
        metadata = public_registry["splits"]["confirmation"]
        if power["endpoint"] == "arithmetic":
            registered_ids = set(registration["items"])
            metadata = [r for r in metadata if r["id"] in registered_ids]
        checked(
            not set(selection["exposed_hashes"]).intersection(r["hash"] for r in metadata)
            and not set(selection.get("exposed_families", [])).intersection(r["family"] for r in metadata),
            "registered public cohort previously exposed",
        )
        import re

        checked(
            all(
                re.fullmatch(r"[a-f0-9]{64}", job["inputs"][k]["digest"])
                for k in ("questions", "confirmation_answers")
            ),
            "invalid public data commitment",
        )
        lock = dict(
            selection,
            config=configuration(job),
            predecessor_hashes=predecessor_hashes,
            public_registry_digest=digest(public_registry),
            public_inputs={k: job["inputs"][k]["digest"] for k in ("questions", "confirmation_answers")},
            seeds=seeds,
            order=paired_order(job["random_seed"], n),
            strata=[0] * n,
            power=power["power"]["1.0"]["rates"][str(n)],
            random_seed=job["random_seed"],
            practical=0.05 if power["endpoint"] == "arithmetic" else 1,
            registration=registration,
            budgets=job["budgets"],
            width=5 if stage in ("E8.2", "E8.5") else 1,
            bootstrap=30000,
        )
        if power["endpoint"] == "serving":
            checked(
                len(lock["guards"]) == len(set(lock["guards"])) and lock["guard_range"] >= 32,
                "invalid protection range or duplicated guard",
            )
            checked(
                selection.get(
                    "duplicate_pct",
                    selection["claims"]["primary"]["populations"]["primary"].get("duplicate_pct"),
                )
                == selection["claims"]["primary"]["populations"]["primary"].get("duplicate_pct"),
                "primary duplicate rate differs",
            )
            checked(
                not lock.get("noninferiority")
                or (0 < lock["noninferiority"] <= lock["guard_range"] and lock.get("margin_rationale")),
                "unjustified protection margin",
            )
        else:
            checked(lock["cap"] in (6, 24), "unregistered response budget")
        return dict(passed=True, lock=lock, lock_digest=digest(lock))
    if action == "analyze":
        reps = 37 if job["scope"] == "fixture" else 30000
        rec = prior["E8.9/confirm"]
        lock = rec["lock"]
        if lock.get("endpoint") == "arithmetic":
            from e8_contract import quantile
            from random import Random

            pairs = rec["questions"]
            checked(
                set(pairs) == set(lock["registration"]["items"])
                and all(
                    set(v) == {"candidate", "control"} and all(type(x) is bool for x in v.values())
                    for v in pairs.values()
                ),
                "incomplete arithmetic pairs",
            )
            answers = artifact(job, "confirmation_answers", "confirmation")
            checked(
                digest(answers) == lock["public_inputs"]["confirmation_answers"], "answer commitment differs"
            )
            from e8_protocol import evidence_path

            directory = evidence_path(root, "E8.9", "confirm") / "questions"
            errors = 0
            costs = {label: Counter() for label in ("candidate", "control")}
            for item, pair in pairs.items():
                for label, outcome in pair.items():
                    r = load_json(directory / item / (label + ".json"))
                    value = arithmetic_score(r["served"], r["reference"], answers["answers"][item])
                    checked(
                        value["exact"] == outcome
                        and value == r["score"]
                        and (r["item"], r["cap"], r["mode"]) == (item, lock["cap"], lock["arms"][label]),
                        "arithmetic outcome differs from raw response",
                    )
                    errors += not value["parity"]
                    costs[label].update(
                        tokens=value["generated_tokens"],
                        seconds=r["served"]["elapsed"],
                        calls=len(r["served"]["calls"]),
                    )
            checked(errors == rec["errors"], "arithmetic error ledger differs")
            diff = [int(v["candidate"]) - int(v["control"]) for v in pairs.values()]
            distribution = bootstrap(diff, Random(lock["random_seed"]), reps)
            ci = quantile(distribution, 0.025)
            p = mcnemar(diff.count(1), diff.count(-1))
            return dict(
                n=len(diff),
                costs=costs,
                gain=mean(diff),
                low=ci,
                high=quantile(distribution, 0.975),
                wins=diff.count(1),
                losses=diff.count(-1),
                p=p,
                passed=mean(diff) >= 0.05 and ci > 0 and not rec["errors"],
            )
        checked(rec["claims"].keys() == lock["claims"].keys(), "registered claims differ")
        results = {claim: confirmation(rec["claims"][claim], lock, reps=reps) for claim in lock["claims"]}
        raw_totals = {name: confirm_recount(root, name, cells, lock) for name, cells in rec["claims"].items()}
        adjusted = holm({k: v["permutation_p"] for k, v in results.items()})
        return dict(
            results=results,
            raw_totals=raw_totals,
            holm=adjusted,
            permutation_family_rejected={k: v <= 0.05 for k, v in adjusted.items()},
            passed=all(
                v["decision"] == "promote" and (len(results) == 1 or adjusted[k] <= 0.05)
                for k, v in results.items()
            ),
        )
    raise ValueError("unrecognized analysis action")
