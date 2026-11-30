"""Raw-event scoring and paired, block-level E8 inference. No device dependencies."""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, log, sqrt
from random import Random
from statistics import mean
from e8_contract import LIMITS, CANCEL, TIMEOUT, checked, quantile


def score(window, truth):
    rows = window["rows"]
    events = window["events"]
    checked(len({r["rid"] for r in rows}) == len(rows), "duplicate attempt row")
    deliveries = defaultdict(list)
    physical = Counter()
    tokens = defaultdict(list)
    terminals = Counter()
    subscriptions = {}
    arrivals = Counter()
    dispatched = set()
    cleanup = {}
    batches = 0
    by_id = {r["rid"]: r for r in rows}
    for event in events:
        if event["type"] == "arrival":
            r = by_id[event["rid"]]
            checked(
                (event["scheduled"], event["at"], event["original"], event["attempt"])
                == (r["offset"], r["received"], r["original"], r["attempt"]),
                "arrival event differs",
            )
            arrivals[r["rid"]] += 1
        if event["type"] == "subscribe":
            rid, jid = event["rid"], event["compute"]
            checked(
                rid not in subscriptions
                and by_id[rid]["compute"] == jid
                and by_id[rid]["identity"] == by_id[jid]["identity"]
                and arrivals[rid] == 1,
                "invalid subscription",
            )
            subscriptions[rid] = jid
        if event["type"] == "dispatch":
            jid = event["compute"]
            checked(
                jid not in dispatched
                and event["subscribers"]
                and all(subscriptions.get(rid) == jid for rid in event["subscribers"]),
                "invalid dispatch",
            )
            dispatched.add(jid)
        if event["type"] == "cleanup":
            jid = event["compute"]
            checked(jid in dispatched and jid not in cleanup, "invalid worker cleanup")
            cleanup[jid] = event["at"]
        if event["type"] == "batch":
            batches += len(event["computes"]) - 1
        if event["type"] == "deliver":
            rid = event["rid"]
            jid = event["compute"]
            checked(
                rid in by_id and jid in dispatched and subscriptions.get(rid) == jid and not terminals[rid],
                "delivery crosses release or tenant",
            )
            pos = len(deliveries[rid])
            checked(
                event["tokens"] == tokens[jid][pos : pos + len(event["tokens"])],
                "delivery differs from physical token stream",
            )
            deliveries[rid].extend((t, event["at"]) for t in event["tokens"])
        if event["type"] == "step":
            checked(
                event["compute"] in dispatched and event["compute"] not in cleanup,
                "unknown or closed compute",
            )
            tokens[event["compute"]].extend(event["tokens"])
            physical[event["compute"]] += 1
        if event["type"] == "terminal":
            rid = event["rid"]
            checked(
                rid in by_id
                and event["status"] == by_id[rid]["status"]
                and (event["at"], event["cause"], event["compute"])
                == (by_id[rid]["terminal"], by_id[rid]["cause"], by_id[rid]["compute"]),
                "terminal event differs",
            )
            terminals[rid] += 1
    checked(set(deliveries) <= {r["rid"] for r in rows}, "unknown delivery subscriber")
    if not window.get("worker_error"):
        checked(cleanup.keys() == dispatched, "worker cleanup missing")
        metrics = window["metrics"]
        checked(
            len(dispatched) == metrics.get("calls", 0)
            and sum(physical.values()) - batches == metrics.get("worker_steps", 0),
            "physical call ledger differs",
        )
    counts = Counter(parity_errors=0, control_errors=0, long_final=0, final_correct=0)
    details = []
    originals = {}
    for r in rows:
        rid = r["rid"]
        role = r["role"]
        done = r["status"] == "completed"
        checked(
            r["status"]
            in ("completed", "rejected", "cancelled", "timeout", "aborted", "deferred", "incomplete")
            and r["terminal"] is not None,
            "invalid terminal",
        )
        checked(
            arrivals[rid] == terminals[rid] == int(r.get("received") is not None),
            "missing or duplicate terminal event",
        )
        counts[role] += 1
        counts[r["status"]] += 1
        received = deliveries[rid]
        checked(
            [v for v, t in received] == r["tokens"] and [t for v, t in received] == r["emit"],
            "corrupt delivery ledger",
        )
        checked(all(r["offset"] <= t <= r["terminal"] for _, t in received), "late or misordered delivery")
        if r.get("received") is not None:
            checked(
                r["stop"] == r["offset"] + (CANCEL if role == "cancel" else TIMEOUT), "scheduled stop changed"
            )
        checked(all(t < r["stop"] for _, t in received), "delivery after scheduled stop")
        checked(r.get("cleanup") is None or r["terminal"] <= r["cleanup"], "cleanup precedes terminal")
        checked(r["emit"] == sorted(r["emit"]), "nonmonotonic delivery")
        if role == "acl":
            counts["control_errors"] += int(
                r["status"] != "rejected"
                or r["cause"] != "permission"
                or bool(received)
                or r.get("compute") is not None
                or r.get("dispatch") is not None
            )
            continue
        expected = truth[r.get("original", rid)]
        exact = r["tokens"] == (expected["tokens"] if done else expected["tokens"][: len(received)])
        if done and exact and "text" in expected:
            checked(r["text"] == expected["text"], "visible text differs from reference tokens")
        counts["parity_errors"] += int(not exact or r["cause"] == "replay_prefix_mismatch")
        if role == "cancel":
            state = (
                "capacity"
                if r["cause"] == "capacity"
                else "completed_before_cancel"
                if done
                else "queued_cancel"
                if r["dispatch"] is None
                else "running_cancel"
            )
            counts["cancel/" + state] += 1
            valid = (
                r["status"] == "rejected"
                and r["cause"] == "capacity"
                or r["status"] == "cancelled"
                and r["terminal"] >= r["stop"]
                or done
                and r["terminal"] < r["stop"]
            )
            counts["control_errors"] += int(
                not valid or (r.get("dispatch") is not None and r.get("cleanup") is None)
            )
            continue
        t0 = r.get("original_offset", r["offset"])
        times = r["emit"]
        first = times[0] - t0 if times else None
        gap = (
            quantile([b - a for a, b in zip(times, times[1:])], 0.95)
            if len(times) > 1
            else (0.0 if times else None)
        )
        final = r["terminal"] - t0
        right = done and r["text"].strip() == expected["answer"]
        flags = (
            right,
            first is not None and first <= LIMITS[0],
            gap is not None and gap <= LIMITS[1],
            done and final <= LIMITS[2],
            exact,
        )
        strict = all(flags)
        key = r.get("original", rid)
        originals[key] = originals.get(key, False) or strict
        reasons = [
            name for name, flag in zip(("answer", "first", "gap", "final", "parity"), flags) if not flag
        ]
        for label, v in zip(("correct", "first_met", "gap_met", "final_met", "parity"), flags):
            counts[label] += v
        counts["strict_attempts"] += strict
        counts["final_correct"] += right and flags[3]
        counts["long_final"] += r.get("size") == "long" and right and flags[3]
        details.append(
            dict(
                rid=rid,
                original=key,
                strict=strict,
                correct=right,
                parity=exact,
                first=first,
                gap=gap,
                final=final,
                tenant=r["tenant"],
                route=r["route"],
                kind=r["kind"],
                failures=reasons,
                first_failure=next(iter(reasons), None),
                status=r["status"],
            )
        )
    counts.update(
        normal_originals=len(originals),
        strict=sum(originals.values()),
        physical_steps=sum(physical.values()) - batches,
        computation_steps=sum(physical.values()),
    )
    by_tenant = {}
    for tenant in sorted({r["tenant"] for r in rows if r["role"] == "normal"}):
        rs = [r for r in rows if r["tenant"] == tenant and r["role"] == "normal"]
        ids = {r.get("original", r["rid"]) for r in rs}
        waits = [
            r["dispatch"] - r.get("original_offset", r["offset"]) for r in rs if r["dispatch"] is not None
        ]
        by_tenant[tenant] = dict(
            originals=len(ids),
            attempts=len(rs),
            success=sum(originals[k] for k in ids),
            max_dispatch_wait=max(waits, default=None),
        )
    return dict(counts=dict(counts), requests=details, originals=originals, tenants=by_tenant)


def factorial(cells):
    checked(set(cells) == set("ABCD"), "incomplete factorial cells")
    a, b, c, d = (cells[k] for k in "ABCD")
    return dict(
        share_disk=b - a,
        share_resident=d - c,
        resident_off=c - a,
        resident_shared=d - b,
        share_main=(b - a + d - c) / 2,
        residency_main=(c - a + d - b) / 2,
        interaction=d - c - b + a,
    )


def bootstrap(differences, rng, reps=30000):
    checked(differences and reps > 0, "empty bootstrap")
    return [sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(reps)]


def randomization(diffs, order, strata, rng, reps):
    """Reassign actual AB/BA labels within randomization strata, preserving counts."""
    checked(
        len(order) == len(strata) == len(diffs) > 0 and all(o in (0, 1) for o in order),
        "invalid randomization strata",
    )
    groups = defaultdict(list)
    for i, block in enumerate(strata):
        groups[block].append(i)
    contrast = [d * (1 if o == 0 else -1) for d, o in zip(diffs, order)]
    obs = abs(sum(diffs))
    total = 1
    for group in groups.values():
        total *= comb(len(group), sum(order[i] for i in group))

    def statistic(ones):
        return abs(sum(-v if i in ones else v for i, v in enumerate(contrast))) >= obs - 1e-12

    if total <= reps:
        from itertools import product

        choices = [combinations(ix, sum(order[i] for i in ix)) for ix in groups.values()]
        return sum(statistic(set().union(*parts)) for parts in product(*choices)) / total
    wins = 0
    for _ in range(reps):
        ones = set()
        for ix in groups.values():
            ones.update(rng.sample(ix, sum(order[i] for i in ix)))
        wins += statistic(ones)
    return (1 + wins) / (1 + reps)


def holm(pvalues):
    output = {}
    maximum = 0.0
    for i, (k, p) in enumerate(sorted(pvalues.items(), key=lambda x: x[1])):
        checked(0 <= p <= 1, "invalid p value")
        maximum = max(maximum, min(1.0, (len(pvalues) - i) * p))
        output[k] = maximum
    return output


def mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def paired_blocks(cells, width):
    """Require the same original IDs in complete, identically keyed paired windows."""
    groups = defaultdict(dict)
    wins = losses = 0
    for c in cells:
        key = (c["seed"], c["window"])
        arm = c["arm"]
        checked(arm in ("candidate", "control") and arm not in groups[key], "duplicate cell")
        groups[key][arm] = c
    seeds = defaultdict(dict)
    guards = defaultdict(lambda: defaultdict(list))
    for (seed, w), pair in groups.items():
        checked(set(pair) == {"candidate", "control"}, "missing cell")
        a, b = pair["candidate"], pair["control"]
        checked(
            a["originals"].keys() == b["originals"].keys() and a["originals"], "different original demand"
        )
        checked(
            all(type(v) is bool for c in pair.values() for v in c["originals"].values())
            and all(
                type(v) is int and v >= 0 for c in pair.values() for v in (*c["guards"].values(), c["errors"])
            ),
            "invalid paired outcome",
        )
        for k, x in a["originals"].items():
            wins += x and not b["originals"][k]
            losses += not x and b["originals"][k]
        seeds[seed][w] = sum(a["originals"].values()) - sum(b["originals"].values())
        checked(a["guards"].keys() == b["guards"].keys(), "protection endpoints differ")
        for key in a["guards"]:
            guards[seed][key].append(a["guards"][key] - b["guards"][key])
    checked(seeds and all(set(ws) == set(range(width)) for ws in seeds.values()), "incomplete seed block")
    keys = set(next(iter(guards.values()))) if guards else set()
    checked(
        all(set(guards[s]) == keys and all(len(v) == width for v in guards[s].values()) for s in seeds),
        "missing protections",
    )
    return (
        sorted(seeds),
        [mean(seeds[s].values()) for s in sorted(seeds)],
        {k: [mean(guards[s][k]) for s in sorted(seeds)] for k in keys},
        wins,
        losses,
    )


def confirmation(cells, locked, *, reps=30000):
    seeds, diffs, guards, wins, losses = paired_blocks(cells, locked["width"])
    checked(seeds == sorted(locked["seeds"]) and len(set(seeds)) == len(locked["seeds"]), "unregistered seed")
    rng = Random(locked["random_seed"])
    samples = bootstrap(diffs, rng, reps)
    low, high = quantile(samples, 0.025), quantile(samples, 0.975)
    bounds = {}
    for k, v in guards.items():
        # A point mass of observed zeros cannot establish a zero noninferiority margin.
        bounds[k] = (
            -locked["guard_range"] * sqrt(log(20) / (2 * len(v)))
            if all(x == 0 for x in v)
            else quantile(bootstrap(v, rng, reps), 0.05)
        )
    checked(set(bounds) == set(locked["guards"]), "missing registered protection")
    p = randomization(diffs, locked["order"], locked["strata"], rng, reps)
    errors = sum(c["errors"] for c in cells)
    ok = (
        not errors
        and locked["power"] >= 0.8
        and mean(diffs) >= locked["practical"]
        and low > 0
        and all(v >= -locked.get("noninferiority", 0) for v in bounds.values())
    )
    return dict(
        n=len(diffs),
        differences=diffs,
        mean=mean(diffs),
        interval=[low, high],
        permutation_p=p,
        protection_lower=bounds,
        new_success=wins,
        lost_success=losses,
        control_errors=errors,
        decision="reject" if errors else "promote" if ok else "hold",
    )


def power_grid(development, practical=1, *, simulations=1000, reps=30000, seed=480617):
    checked(len(development) >= 2, "development variance unavailable")
    rng = Random(seed)
    avg = mean(development)
    output = {}
    for scale in (1.0, 1.5):
        population = [practical + (v - avg) * scale for v in development]
        rates = {}
        for n in (16, 24, 32, 48, 64, 96):
            hits = 0
            for _ in range(simulations):
                sample = rng.choices(population, k=n)
                if min(sample) == max(sample):
                    hits += sample[0] > 0
                elif reps >= 30000:
                    # Multinomial multiplicities are exactly a with-replacement seed bootstrap.
                    # Keep only O(repetitions * unique effects) values for each simulated block.
                    import numpy as np

                    values, counts = np.unique(sample, return_counts=True)
                    draws = np.random.default_rng(rng.getrandbits(64)).multinomial(n, counts / n, size=reps)
                    hits += bool(np.quantile((draws * values).sum(axis=1) / n, 0.025) > 0)
                else:
                    hits += quantile(bootstrap(sample, rng, reps), 0.025) > 0
            rates[n] = hits / simulations
        output[str(scale)] = dict(rates=rates, selected=next((n for n, p in rates.items() if p >= 0.8), None))
    return output


def arithmetic_power(
    differences, practical=0.05, *, simulations=1000, seed=480617, grid=(128, 256, 384, 512, 768, 1024)
):
    """Use development discordance to draw item pairs under the registered alternative."""
    checked(
        len(differences) >= 2 and all(x in (-1, 0, 1) for x in differences),
        "invalid paired item development scores",
    )
    discordance = sum(x != 0 for x in differences) / len(differences)
    rng = Random(seed)
    output = {}
    for scale in (1.0, 1.5):
        q = min(1.0, max(practical, discordance * scale))
        rates = {}
        critical = {}
        for n in grid:
            hits = 0
            for _ in range(simulations):
                wins = losses = 0
                for _ in range(n):
                    u = rng.random()
                    wins += u < (q + practical) / 2
                    losses += (q + practical) / 2 <= u < q
                key = (wins, losses)
                if key not in critical:
                    critical[key] = wins > losses and mcnemar(wins, losses) < 0.05
                hits += critical[key]
            rates[n] = hits / simulations
        output[str(scale)] = dict(
            rates=rates, selected=next((n for n, p in rates.items() if p >= 0.8), None), discordance=q
        )
    return output
