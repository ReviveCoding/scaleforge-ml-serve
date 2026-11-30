"""Execute declared E8 cells, journal attempts, score independent references and compare arms."""

from collections import Counter, defaultdict
from statistics import mean
import time

from artifacts import save_new
from attempts import window_attempt
from e8_contract import checked, digest, duplicate_schedule, load_json, repeat_count
from e8_analysis import factorial, score


def policy(cell, job, evidence):
    stage, arm = cell["stage"], cell["arm"]
    cfg = dict(
        sharing="off",
        loader="disk",
        form="full",
        width=8,
        chunk=10000,
        ttl=job["ttl"],
        entries=job["entries"],
        cache_bytes=job["cache_bytes"],
        subscriber_limit=job["subscriber_limit"],
        retry_delay=job["retry_delay"],
        max_retries=job["max_retries"],
        order="fcfs",
        workers=1,
    )
    if stage == "E8.0":
        cfg.update(width=1 if arm == "scalar" else 8, canonical=arm == "canonical")
    if stage == "E8.1":
        cfg["loader"] = arm
    if stage == "E8.2":
        cfg["sharing"] = arm
    if stage == "E8.4":
        model = evidence["E8.4/evaluate"]
        cfg.update(
            order=arm,
            model=model["model"],
            calibration=model["calibration"],
            threshold=model["swap_threshold"],
        )
    if stage == "E8.5":
        if arm in ("C", "D"):
            cfg["loader"] = evidence[job.get("residency_source", "E8.1/pilot")]["selected"]
        if arm in ("B", "D"):
            cfg["sharing"] = evidence["E8.2/compare"]["selected"]
    if stage == "E8.6":
        cfg.update(math_mode=evidence["E8.6/select"]["selected"] if arm == "selected" else "original")
    if stage == "E8.7":
        if arm in ("disk", "resident"):
            cfg.update(loader="host" if arm == "resident" else "disk")
        else:
            cfg.update(
                loader=job["cpu_loader"],
                form="compact" if "compact" in arm else "full",
                prefix=arm in ("full_kv", "compact_kv", "prefix_fallback"),
                fallback=arm == "prefix_fallback",
            )
        cfg["width"] = 1
    if stage == "E8.8":
        if cell.get("scenario") and arm == job.get("load_policy"):
            checked(
                any(arm in rec.get("eligible", []) for rec in evidence.values()), "unqualified load policy"
            )
        cfg.update(
            adaptive=arm == "adaptive",
            two_field=arm == "two_field",
            chunk=32 if arm in ("chunk", "mixed_batch") else 10000,
            scalar_steps=arm in ("chunk", "mixed_batch"),
            mixed_batch=arm == "mixed_batch",
            workers=2 if arm == "two_workers" else 1,
            retry={"fixed_retry": "fixed", "backoff": "backoff", "allocation": "allocation"}.get(arm),
            restart=arm == "restart",
        )
    return cfg


def workload(device, cell, public=None):
    seed = cell["seed"]
    window = cell["window"]
    index = cell.get("trace_index", window)
    arm = cell["arm"]
    trace_seed = seed + window * 100003
    rows = device.workload(trace_seed, index)
    if cell["duplicate_pct"] is not None:
        seen = set()
        for previous in range(window + 1):
            part_seed = seed + previous * 100003
            part_index = (index - window + previous) % 8
            source = rows if previous == window else device.workload(part_seed, part_index)

            def fresh(i, part_seed=part_seed):
                return device.cases(part_seed * 100 + i, i // 8)[i % 8]

            generated = duplicate_schedule(source, fresh, cell["duplicate_pct"], previous, seed % 5, seen)
        rows = generated
    if cell.get("isolated_precision"):
        normals = [r for r in rows if r["role"] == "normal"]
        r = normals[index % len(normals)]
        rows = [dict(r, offset=0.0)]
    scenario = cell.get("scenario", arm)
    if scenario == "burst":
        rows = [dict(r, offset=r["offset"] / 3 if r["offset"] < 6 else r["offset"]) for r in rows]
    if scenario == "long":
        long = device.cases(seed, 0)[0]
        rows = [
            dict(r, **{k: long[k] for k in ("kind", "size", "audit", "body", "gold", "cap")})
            if r["role"] == "normal" and r["position"] % 3 == 0
            else r
            for r in rows
        ]
    if arm in ("fixed_retry", "backoff", "allocation"):
        cases = device.cases(trace_seed, index)
        normal = [r for r in rows if r["role"] == "normal"]
        for i, r in enumerate(normal):
            task = cases[i // 2]
            tenant = ("A", "B")[(i + index) % 2]
            r.update({k: task[k] for k in ("body", "audit", "gold", "cap", "size", "kind")})
            r.update(
                tenant=tenant,
                route="base" if task["route"] == "base" else "bank" if tenant == "A" else "code",
            )
    if scenario == "tenant":
        rows = [
            dict(r, tenant="A", route="bank") if r["role"] == "normal" and r["position"] % 4 else r
            for r in rows
        ]
    if "mix_pct" in cell:
        n = 8 * cell["mix_pct"] // 100
        checked(public and len(public) >= n, "insufficient registered questions")
        slots = {}
        if cell["duplicate_pct"] is not None:
            needed = [2 * n - min(n, repeat_count(cell["duplicate_pct"], w, seed % 5)) for w in range(5)]
            checked(len(public) >= sum(needed), "insufficient unique questions for joint five-window mix")
            identities = {}
            for row in rows:
                if row["role"] == "normal":
                    key = tuple(row[k] for k in ("body", "audit", "tenant", "route", "cap"))
                    identities.setdefault(key, []).append(row)
            remaining = n * 2
            for i, group in enumerate(sorted(identities.values(), key=len, reverse=True)):
                if len(group) <= remaining:
                    for row in group:
                        slots[row["rid"]] = (seed + sum(needed[:window]) + i) % len(public)
                    remaining -= len(group)
            checked(remaining == 0, "joint workload composition differs")
        else:
            slots = {
                r["rid"]: (seed + index * 8 + r["case"]) % len(public)
                for r in rows
                if r["role"] == "normal" and r["case"] < n
            }
        for r in rows:
            if r["rid"] in slots:
                x = public[slots[r["rid"]]]
                r.update(
                    kind="public_math",
                    size="public",
                    audit="",
                    body=x["question"],
                    public_id=x["id"],
                    cap=cell["cap"],
                    gold=x["answer"],
                )
    return sorted(rows, key=lambda r: r["offset"])


def config_prepare(device, cfg, row):
    q, release = device.prepare(row, cfg["form"])
    q = dict(q)
    if cfg.get("canonical"):
        q["single_copy"] = False
    if cfg.get("two_field") and q.get("field"):
        q["single_copy"] = True
    if cfg.get("fallback"):
        q["risk"] = "corrected second addend" in row["body"].lower()
    if cfg.get("math_mode") and row["kind"] == "public_math":
        q.update(math_mode=cfg["math_mode"], public_row=row)
    return q, dict(release, answer_protocol=q.get("math_mode", "original"), contract=q.get("key"))


def run_cell(device, cell, cfg, rows, out, scope, gateway):
    # Remove gold before constructing any service input, policy or cache lookup.
    answers = {r["rid"]: r["gold"] for r in rows if r["role"] != "acl"}
    offered = [
        {k: v for k, v in r.items() if k not in ("gold", "correct", "text", "tokens", "terminal")}
        for r in rows
    ]
    truth = {}
    filename = digest(cell) + ".json"
    dest = out / "windows" / filename
    if dest.exists():
        prior = load_json(dest)
        seal_path = out / "checksums" / filename
        fingerprint = prior["payload_digest"]
        payload = {k: v for k, v in prior.items() if k not in ("payload_digest", "attempt_seconds")}
        checked(
            digest(payload) == fingerprint and prior["cell"] == cell and prior["scope"] == scope,
            "corrupt resumed cell",
        )
        checked(
            prior["offered_digest"] == digest(offered) and prior["runtime"] == device.identity,
            "resume input or device differs",
        )
        checked(score(prior, prior["truth"]) == prior["score"], "resume score differs")
        if not seal_path.exists():
            save_new(seal_path, dict(digest=digest(prior)))
        checked(load_json(seal_path)["digest"] == digest(prior), "resume cell differs")
        return prior
    with window_attempt(out, dest, cell["stage"], cell["seed"], cell["arm"], offered) as block:
        for r in offered:
            if r["role"] == "acl":
                continue
            expected = (
                device.math(r, cfg["math_mode"], r["cap"], True)["tokens"]
                if cfg.get("math_mode") and r["kind"] == "public_math"
                else device.reference(r, cfg["form"])
            )
            truth[r["rid"]] = dict(tokens=expected, text=device.decode(expected), answer=answers[r["rid"]])
        device.begin_window()
        starting_memory = dict(ram=device.peak_ram, vram=device.peak_gpu)
        clock = getattr(device, "now", time.perf_counter)
        utc_start = time.time()
        start = clock()
        with device.transport(cfg) as tr:
            ready = clock()
            data = gateway(
                None,
                None,
                offered,
                cell["arm"],
                cfg["form"],
                dict(
                    cfg,
                    e8_transport=tr,
                    prepare=lambda r: config_prepare(device, cfg, r),
                    decode=device.decode,
                ),
            )
            binds = []
            for group in tr.bindings:
                for b in group if isinstance(group, list) else [group]:
                    binds.append(
                        dict(
                            type="bind",
                            route=b["route"],
                            lane=b.get("lane"),
                            start=b["start"] - data["clock_origin"],
                            end=b["end"] - data["clock_origin"],
                        )
                    )
            steps = [ev for ev in data["events"] if ev["type"] == "step"]
            for bind in binds:
                bind["computes"] = [
                    ev["compute"]
                    for ev in steps
                    if ev["start"] <= bind["start"] <= ev["end"]
                    and (bind.get("lane") is None or ev.get("lane") == bind["lane"])
                ]
            data["events"].extend(binds)
        # The original scheduled list is the attempt ledger denominator. Client retries are separately linked.
        block.update(
            data,
            scope=scope,
            cell=cell,
            truth=truth,
            setup_seconds=ready - start,
            runtime=device.identity,
            costs=dict(
                initial_memory=starting_memory,
                model_forwards=tr.model_forwards,
                ram=device.peak_ram,
                vram=device.peak_gpu,
                binds=len(binds),
                bind_seconds=sum(b["end"] - b["start"] for b in binds),
            ),
            utc_start=utc_start,
            utc_end=time.time(),
            offered_digest=digest(offered),
        )
        block["score"] = score(block, truth)
        block["payload_digest"] = digest(block)
    save_new(out / "checksums" / filename, dict(digest=digest(block)))
    return block


def compare(records, protocol):
    checked(
        len(records) == len(protocol["cells"])
        and {digest(x["cell"]) for x in records} == {digest(c) for c in protocol["cells"]},
        "incomplete matrix",
    )
    if protocol["action"] == "load":
        by_scenario = {}
        for scenario in dict.fromkeys(c["scenario"] for c in protocol["cells"]):
            sub = dict(
                protocol,
                action="load_slice",
                cells=[c for c in protocol["cells"] if c["scenario"] == scenario],
            )
            by_scenario[scenario] = compare([b for b in records if b["cell"]["scenario"] == scenario], sub)
        safe = all(r["contract_valid"] for r in by_scenario.values())
        return dict(
            stage=protocol["stage"],
            action="load",
            scenarios=by_scenario,
            contract_valid=safe,
            passed=safe,
            confirmation="unmeasured",
        )

    totals = defaultdict(Counter)
    grouped = defaultdict(dict)
    pairs = defaultdict(dict)
    strata = defaultdict(Counter)
    choices = defaultdict(Counter)
    for block in records:
        c = block["cell"]
        v = block["score"]
        group = (c["seed"], c["window"], c["duplicate_pct"], c.get("mix_pct"), c.get("cap"))
        grouped[group][c["arm"]] = block
        totals[c["arm"]].update(v["counts"])
    for group, by_arm in grouped.items():
        checked(set(by_arm) == set(protocol["arms"]), "incomplete cell")
        if protocol["stage"] != "E8.8" or protocol["action"] != "load":
            checked(len({b["offered_digest"] for b in by_arm.values()}) == 1, "paired workload mismatch")
        ref = by_arm[protocol["arms"][0]]["score"]["originals"]
        for arm, b in by_arm.items():
            scores = b["score"]["originals"]
            checked(ref.keys() == scores.keys(), "missing original arrivals")
            stat = pairs[arm].setdefault(str(group[2]), Counter())
            stat.update(
                windows=1,
                wins=sum(v and not ref[k] for k, v in scores.items()),
                losses=sum(not v and ref[k] for k, v in scores.items()),
            )
            base = by_arm[protocol["arms"][0]]
            stat["avoided_model_forwards"] += base["costs"]["model_forwards"] - b["costs"]["model_forwards"]
            subset = strata[(arm, *group[2:])]
            subset["windows"] += 1
            subset["strict_delta"] += sum(scores.values()) - sum(ref.values())
            base_counts = base["score"]["counts"]
            for metric in ("long_final", "final_correct", "gap_met"):
                subset[metric] += b["score"]["counts"].get(metric, 0) - base_counts.get(metric, 0)
            by_original = {r.get("original", r["rid"]): r for r in b["rows"] if r["role"] == "normal"}
            for rid in scores:
                row = by_original[rid]
                change = int(scores[rid]) - int(ref[rid])
                if change:
                    for label in (
                        "tenant/" + row["tenant"],
                        "size/" + row["size"],
                        "public" if row["kind"] == "public_math" else "structured",
                    ):
                        subset[label + ("/wins" if change > 0 else "/losses")] += 1
            for e in b["events"]:
                if e["type"] == "choice":
                    choices[arm][e["reason"]] += 1
                    choices[arm]["candidates"] += 1
                    choices[arm]["decision_seconds"] += e["decision_seconds"]
            stat["avoided_calls"] += base["metrics"].get("calls", 0) - b["metrics"].get("calls", 0)
            stat["avoided_switches"] += base["costs"]["binds"] - b["costs"]["binds"]
            for k in ("long_final", "final_correct"):
                stat[k] += b["score"]["counts"].get(k, 0) - by_arm[protocol["arms"][0]]["score"][
                    "counts"
                ].get(k, 0)
    safe = all(not v["parity_errors"] and not v["control_errors"] for v in totals.values())
    result = dict(
        totals=dict(totals),
        paired=dict(pairs),
        passed=safe,
        stage=protocol["stage"],
        action=protocol["action"],
    )
    if protocol["stage"] == "E8.2":
        eligible = [
            a
            for a in ("completed", "singleflight")
            if pairs[a]["25"]["wins"] > pairs[a]["25"]["losses"]
            and min(pairs[a]["0"][k] for k in ("long_final", "final_correct")) >= 0
            and not totals["off"]["parity_errors"]
            and not totals["off"]["control_errors"]
            and not totals[a]["parity_errors"]
            and not totals[a]["control_errors"]
        ]
        result["selected"] = (
            max(eligible, key=lambda a: pairs[a]["25"]["wins"] - pairs[a]["25"]["losses"])
            if eligible
            else None
        )
        result["passed"] = bool(eligible)
        result["eligible"] = eligible
    if protocol["stage"] == "E8.5":
        by_seed = defaultdict(lambda: defaultdict(list))
        for (s, w, p, _, __), by_arm in grouped.items():
            for a, b in by_arm.items():
                by_seed[s, p][a].append(b["score"]["counts"]["strict"])
        result["effects"] = [
            dict(seed=s, duplicate_pct=p, **factorial({a: mean(v) for a, v in arms.items()}))
            for (s, p), arms in by_seed.items()
            if all(len(v) == 5 for v in arms.values())
        ]
        best = max(("B", "C"), key=lambda a: pairs[a]["25"]["wins"] - pairs[a]["25"]["losses"])
        best_score = pairs[best]["25"]["wins"] - pairs[best]["25"]["losses"]
        best_singles = [a for a in "BC" if pairs[a]["25"]["wins"] - pairs[a]["25"]["losses"] == best_score]
        result["best_singles"] = best_singles
        result["best_single"] = best_singles[0] if len(best_singles) == 1 else None
        result["eligible"] = [
            a
            for a in "BCD"
            if safe
            and pairs[a]["25"]["wins"] > pairs[a]["25"]["losses"]
            and min(pairs[a]["0"][k] for k in ("long_final", "final_correct")) >= 0
            and (
                a != "D"
                or pairs[a]["25"]["wins"] - pairs[a]["25"]["losses"]
                > pairs[best]["25"]["wins"] - pairs[best]["25"]["losses"]
            )
        ]
    if protocol["stage"] == "E8.7" and protocol["action"] in (
        "precision",
        "precision_windows",
        "formats",
        "correction",
    ):
        changes = Counter()
        for arms in grouped.values():
            for name, b in arms.items():
                other = (
                    "bf16"
                    if protocol["action"].startswith("precision")
                    else ("compact_nokv" if "compact" in name else "full_nokv")
                )
                for rid in b["score"]["originals"]:
                    ref = b["truth"][rid]
                    peer = arms[other]["truth"][rid]
                    if protocol["action"] in ("formats", "correction"):
                        full = arms["full_nokv"]["truth"][rid]
                        changes[name + "/form_changes_vs_full_reference"] += ref["tokens"] != full["tokens"]
                    changes[name + "/reference_token_changes"] += ref["tokens"] != peer["tokens"]
                    changes[name + "/task_delta"] += int(ref["text"].strip() == ref["answer"]) - int(
                        peer["text"].strip() == peer["answer"]
                    )
                changes[name + "/within_release_parity_errors"] += b["score"]["counts"]["parity_errors"]
        result["release_comparison"] = changes
        if protocol["action"] == "correction":
            rid = protocol["details"]["target_rid"]
            detail = {}
            for arm, block in next(iter(grouped.values())).items():
                target = next(r for r in block["rows"] if r["rid"] == rid)
                expected = block["truth"][rid]
                checked(
                    expected["answer"] == protocol["details"]["archived_answer"], "historical target differs"
                )
                detail[arm] = dict(
                    reference=expected["text"],
                    served=target["text"],
                    status=target["status"],
                    prefix=max(
                        (
                            e["prefix"]
                            for e in block["events"]
                            if e["type"] == "step" and e["compute"] == target["compute"]
                        ),
                        default=None,
                    ),
                    history=[r["rid"] for r in block["rows"] if r["offset"] < target["offset"]],
                )
            result["correction"] = detail
    if protocol["stage"] == "E8.7" and protocol["action"] == "precision":
        from statistics import median

        savings = []
        for by_arm in grouped.values():
            t = [by_arm[a]["score"]["requests"][0]["first"] for a in ("bf16", "int8")]
            if all(x is not None for x in t):
                savings.append(t[0] - t[1])
        result["paired_first_savings"] = savings
        result["passed"] = (
            safe and len(savings) == len(grouped) and median(savings) > 0 and changes["int8/task_delta"] >= 0
        )
    if protocol["stage"] == "E8.1" and protocol["action"] == "dual":
        savings = [
            sum(e["end"] - e["start"] for e in b["host"]["events"] if e["type"] == "bind")
            - sum(e["end"] - e["start"] for e in b["dual"]["events"] if e["type"] == "bind")
            for b in grouped.values()
        ]
        from statistics import median

        eligible = safe and median(savings) > 0 and totals["dual"]["strict"] >= totals["host"]["strict"]
        result.update(selected="dual" if eligible else None, paired_bind_savings=savings, passed=eligible)
    if protocol["stage"] == "E8.8" and protocol["action"] == "batch":
        mixed = [
            e
            for b in records
            for e in b["events"]
            if e["type"] == "batch" and min(e["prefill"]) == 0 < max(e["prefill"])
        ]
        result.update(
            mixed_steps=len(mixed),
            mixed_input_tokens=sum(e["input_tokens"] for e in mixed),
            max_padded_batch_tokens=max((e["padded_tokens"] for e in mixed), default=0),
            mixed_prefill_tokens=sum(sum(e["prefill"]) for e in mixed),
            passed=safe and bool(mixed),
        )
    stage, action = protocol["stage"], protocol["action"]
    if stage in ("E8.4", "E8.6", "E8.7", "E8.8") and action not in ("precision", "load", "correction"):
        candidates = []
        for a in protocol["arms"][1:]:
            base_arm = "compact_nokv" if action == "formats" and a == "compact_kv" else protocol["arms"][0]
            if action == "batch" and a != "mixed_batch":
                continue
            valid = not any(totals[x][k] for x in (a, base_arm) for k in ("parity_errors", "control_errors"))
            gain = totals[a]["strict"] > totals[base_arm]["strict"]
            protection = totals[a]["long_final"] >= totals[base_arm]["long_final"]
            if action == "mixed":
                protection &= all(
                    v["structured/wins"] >= v["structured/losses"]
                    and v["long_final"] >= 0
                    and v["strict_delta"] >= 0
                    for (arm, *rest), v in strata.items()
                    if arm == a
                )
            if action == "batch":
                protection &= (
                    bool(result["mixed_steps"]) and totals[a]["gap_met"] >= totals[base_arm]["gap_met"]
                )
            if action == "compare" and stage == "E8.4":
                protection &= choices[a]["swap"] > 0
            if action == "precision_windows":
                protection &= changes[a + "/task_delta"] >= 0
            if valid and gain and protection:
                candidates.append(a)
        result["eligible"] = candidates
    if "eligible" in result:
        result["passed"] = bool(result["eligible"])
    result["strata"] = [
        dict(arm=a, duplicate_pct=d, mix_pct=m, cap=c, counts=v) for (a, d, m, c), v in strata.items()
    ]
    result["choices"] = dict(choices)
    if action in ("width", "fields"):
        verification = defaultdict(Counter)
        for block in records:
            t = verification[block["cell"]["arm"]]
            for event in block["events"]:
                if event["type"] == "step":
                    t["requested_width/" + str(event["requested_verify"])] += 1
                    t["verified_calls"] += bool(event["verify"] or event["rollback"])
                    t["proposed"] += event["verify"] + event["rollback"]
                    t["accepted"] += event["matched"]
                    t["replayed"] += event["replayed"]
                    t["realigned_zeros"] += event["realigned_zeros"]
                    t["rollback"] += event["rollback"]
                    if event["canonical_reason"]:
                        t["canonical/" + event["canonical_reason"]] += 1
        result["verification"] = dict(verification)
    result["resources"] = {
        arm: dict(
            model_forwards=sum(b["costs"]["model_forwards"] for b in records if b["cell"]["arm"] == arm),
            peak_sampled_rss=max(b["costs"]["ram"] for b in records if b["cell"]["arm"] == arm),
            peak_reserved_vram=max(b["costs"]["vram"] for b in records if b["cell"]["arm"] == arm),
            setup_seconds=sum(b["setup_seconds"] for b in records if b["cell"]["arm"] == arm),
            evictions=sum(b["metrics"].get("evictions", 0) for b in records if b["cell"]["arm"] == arm),
        )
        for arm in protocol["arms"]
    }
    result["contract_valid"] = safe
    result["confirmation"] = "unmeasured"
    return result
