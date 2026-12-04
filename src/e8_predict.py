"""Decision-time features, residual-service models and nonpreemptive two-head choice."""

from collections import defaultdict
from statistics import median, mean
from e8_contract import LIMITS, checked, quantile


def features(row, now, queue, active, last_route):
    # Explicit allowlist; neither final tokens nor service labels enter this interface.
    return dict(
        queue=len(queue),
        age=max(0.0, now - row["offset"]),
        length=row.get("input_len") or 0,
        cap=row["cap"],
        cold=int(row["route"] != "base" and row["route"] != last_route),
        phase=active.get("phase", "idle"),
        elapsed=max(0.0, now - active.get("start", now)),
        emitted=active.get("emitted", 0),
        active_cap=active.get("cap", 0),
        remaining_prefill=active.get("remaining_prefill", 0),
        active_route=last_route or "none",
        ahead_switches=sum(
            a != b and b != "base"
            for a, b in zip(
                [last_route] + [q["route"] for q in queue], [q["route"] for q in queue] + [row["route"]]
            )
        ),
        ahead_cap=sum(q["cap"] for q in queue),
        kind=row["kind"],
        route=row["route"],
    )


def vector(f):
    return [
        1.0,
        f["queue"],
        f["age"],
        f["length"] / 128,
        f["cap"] / 32,
        f["cold"],
        f["elapsed"],
        f["emitted"] / 16,
        f["remaining_prefill"] / 128,
        f["ahead_cap"] / 64,
        float(f["phase"] == "prefill"),
        float(f["phase"] == "decode"),
        f["ahead_switches"],
        float(f["active_route"] == "bank"),
        float(f["active_route"] == "code"),
    ]


def ridge(xs, ys, penalty=1.0):
    checked(len(xs) == len(ys) and xs, "no observations for fit")
    n = len(xs[0])
    matrix = [
        [sum(x[i] * x[j] for x in xs) + (penalty if i == j else 0.0) for j in range(n)]
        + [sum(x[i] * y for x, y in zip(xs, ys))]
        for i in range(n)
    ]
    for i in range(n):
        p = max(range(i, n), key=lambda j: abs(matrix[j][i]))
        matrix[i], matrix[p] = matrix[p], matrix[i]
        scale = matrix[i][i]
        checked(abs(scale) > 1e-12, "singular regression")
        matrix[i] = [v / scale for v in matrix[i]]
        for j in range(n):
            if i != j:
                a = matrix[j][i]
                matrix[j] = [x - a * y for x, y in zip(matrix[j], matrix[i])]
    return [row[-1] for row in matrix]


def grouping(row):
    return (row["device"], row["session"], row["seed"])


def disjoint(partitions, *, hold_out_devices=False):
    devices = {}
    seen = {}
    seeds = {}
    sessions = {}
    for split, rows in partitions.items():
        for r in rows:
            g = grouping(r)
            if hold_out_devices:
                checked(devices.setdefault(g[0], split) == split, "device split leakage")
            for store, key in ((seen, g), (seeds, g[2]), (sessions, g[1])):
                checked(store.setdefault(key, split) == split, "split leakage")


def arrival_states(window):
    """Replay only events already seen by the gateway, including ties in recorded order."""
    states = {}
    owners = {}
    queue = []
    active = {}
    route = None
    rows = {r["rid"]: r for r in window["rows"]}
    for event in window["events"]:
        kind = event.get("type")
        if kind == "arrival":
            owner = next(iter(active), None)
            states[event["rid"]] = (list(queue), owner, dict(active.get(owner, {})), route)
        elif kind == "subscribe" and event["source"] == "new":
            owner = event["compute"]
            owners[owner] = {event["rid"]}
            queue.append(owner)
        elif kind == "subscribe" and event["source"] == "flight":
            owners[event["compute"]].add(event["rid"])
        elif kind == "dispatch":
            owner = event["compute"]
            queue.remove(owner)
            row = rows[owner]
            active[owner] = dict(
                start=event["at"],
                emitted=0,
                phase="prefill",
                cap=row["cap"],
                remaining_prefill=row["input_len"],
            )
            if row["route"] != "base":
                route = row["route"]
        elif kind == "step":
            state = active[event["compute"]]
            state["emitted"] += len(event["tokens"])
            state["remaining_prefill"] = max(0, state["remaining_prefill"] - event["prefill"])
            state["phase"] = "decode" if state["emitted"] else "prefill"
            state["start"] = event["at"]
        elif kind == "terminal" and event["compute"] in owners:
            owner = event["compute"]
            owners[owner].discard(event["rid"])
            if not owners[owner] and owner in queue:
                queue.remove(owner)
        elif kind == "cleanup":
            active.pop(event["compute"])
    return states


def historical_samples(window, device, session):
    """Read saved E7 or E8 events strictly as of each received request."""
    rows = window["rows"]
    # E7 has no subscription stream. E8 can reconstruct equal-clock event ordering exactly.
    has_subscriptions = any(e.get("type") == "subscribe" for e in window["events"])
    states = arrival_states(window) if has_subscriptions else {}
    indexed = {r["rid"]: r for r in rows}
    endings = {e["compute"]: e for e in window["events"] if e.get("type") == "cleanup"}
    output = []
    ordered = sorted(
        rows, key=lambda r: (r["received"] if r["received"] is not None else r["offset"], r["rid"])
    )
    for i, r in enumerate(ordered):
        if r["role"] != "normal":
            continue
        now = r.get("received")
        if now is None:
            now = r["offset"]
        if r["rid"] in states:
            queued, owner, active, route = states[r["rid"]]
            queue = [indexed[jid] for jid in queued]
            active_job = (indexed[owner], endings.get(owner, {}).get("at")) if owner else None
            completed_active = bool(owner and endings.get(owner, {}).get("completed"))
        else:
            older = [a for a in ordered[:i] if a.get("received") is not None and a["received"] <= now]
            queue = [
                a
                for a in older
                if (a.get("terminal") is None or a["terminal"] > now)
                and (a.get("dispatch") is None or a["dispatch"] > now)
            ]
            running = () if states else sorted(
                [a for a in older if a.get("dispatch") is not None and a["dispatch"] <= now],
                key=lambda a: a["dispatch"],
            )
            active = {}
            active_job = None
            route = None
            for a in running:
                if a.get("compute", a["rid"]) != a["rid"]:
                    continue
                if a.get("compute", a["rid"]) == a["rid"] and a["route"] != "base":
                    route = a["route"]
                end = next(
                    (
                        ev["at"]
                        for ev in window["events"]
                        if ev.get("type") == "cleanup" and ev["compute"] == a["rid"]
                    ),
                    a.get("cleanup") or a.get("terminal"),
                )
                if end is not None and end <= now:
                    continue
                active_job = (a, end)
                emitted = sum(t <= now for t in a["emit"])
                known = [
                    e
                    for e in window["events"]
                    if e.get("rid", e.get("compute")) in (a["rid"], a.get("compute", a["rid"]))
                    and e.get("type", "step") == "step"
                    and e.get("delivered", e.get("at", float("inf"))) <= now
                ]
                last = max([a["dispatch"]] + [e.get("delivered", e.get("at", 0)) for e in known])
                used = sum(e.get("prefill", 0) for e in known)
                active = dict(
                    phase="decode" if emitted else "prefill",
                    start=last,
                    emitted=emitted,
                    remaining_prefill=max(0, (a.get("input_len") or 0) - used),
                    cap=a["cap"],
                )
            completed_active = active_job is not None and active_job[0]["status"] == "completed"
        f = features(r, now, queue, active, route)
        ts = r["emit"]
        terminal = r.get("terminal")
        dispatch = r.get("dispatch")
        observed = (
            "unobserved"
            if r.get("received") is None
            else "undispatched"
            if dispatch is None
            else "completed"
            if r["status"] == "completed"
            else "censored"
        )
        y = [
            ts[0] - r["offset"] if ts else None,
            quantile([b - a for a, b in zip(ts, ts[1:])], 0.95) if len(ts) > 1 else 0.0 if ts else None,
            terminal - r["offset"] if observed == "completed" else None,
        ]
        output.append(
            dict(
                device=device,
                session=session,
                seed=window["seed"],
                rid=r["rid"],
                at=now,
                terminal=terminal,
                load="mixed"
                if window.get("cell", {}).get("mix_pct")
                or window.get("group") == "mixed"
                or any(x["kind"] == "public_math" for x in rows)
                else "structured",
                features=f,
                target=y,
                observation=observed,
                active_id=active_job[0]["rid"] if active_job else None,
                active_end=active_job[1] if active_job else None,
                # Future completion is a training/evaluation target only.
                remaining_target=(
                    active_job[1] - now if active_job[1] is not None and completed_active else None
                )
                if active_job
                else 0.0,
                observed_occupancy=terminal - dispatch
                if dispatch is not None and terminal is not None
                else None,
            )
        )
    return output


def phase_key(f):
    return "|".join((f["phase"], f["kind"], f["active_route"], f["route"], str(f["cold"])))


def phase_estimate(model, f):
    p = model["phase"].get(phase_key(f), model["fallback"])
    wait = remaining_work(model, f) + f["ahead_cap"] * model["service"][0]
    return [max(0.0, v + age) for v, age in zip(p, (f["age"] + wait, 0.0, f["age"] + wait))]


def remaining_work(model, f):
    if f["phase"] == "idle":
        return 0.0
    token_cost, prefill_cost, typical = model["service"]
    left = max(0, min(f.get("active_cap", typical), typical) - f["emitted"])
    return max(0.0, left * token_cost + f["remaining_prefill"] * prefill_cost - f["elapsed"])


def train(rows):
    eligible = [r for r in rows if r["observation"] == "completed" and None not in r["target"]]
    checked(eligible, "no complete training decisions")
    buckets = defaultdict(list)
    for r in eligible:
        buckets[phase_key(r["features"])].append(r)
    typical = median(r["features"]["cap"] for r in eligible)
    rates = [
        median(r["target"][1] for r in eligible),
        median(r["target"][0] / max(1, r["features"]["length"]) for r in eligible),
        typical,
    ]

    def center(group):
        return [
            median(
                r["target"][j]
                - (
                    r["features"]["age"]
                    + remaining_work({"service": rates}, r["features"])
                    + r["features"]["ahead_cap"] * rates[0]
                    if j != 1
                    else 0.0
                )
                for r in group
            )
            for j in range(3)
        ]

    model = dict(service=rates, fallback=center(eligible), phase={k: center(v) for k, v in buckets.items()})
    for mode in ("queue", "residual", "direct"):
        xs = [vector(r["features"]) for r in eligible]
        if mode == "queue":
            xs = [x[:2] for x in xs]
        coefficients = []
        for j in range(3):
            ys = [
                r["target"][j] - (phase_estimate(model, r["features"])[j] if mode == "residual" else 0.0)
                for r in eligible
            ]
            coefficients.append(ridge(xs, ys))
        model[mode] = coefficients
    observations = [r for r in rows if r.get("remaining_target") is not None]
    if observations:
        model["occupancy"] = {}
        for method in ("queue", "residual", "direct"):
            xs = [vector(r["features"]) for r in observations]
            ys = [r["remaining_target"] for r in observations]
            if method == "queue":
                xs = [x[:2] for x in xs]
            if method == "residual":
                ys = [v - remaining_work(model, r["features"]) for r, v in zip(observations, ys)]
            model["occupancy"][method] = ridge(xs, ys)
    calibration_predictions = [predict(model, r["features"], "residual") for r in eligible]
    model["expansion"] = [
        max(
            0.0,
            quantile([r["target"][j] - p[j] for r, p in zip(eligible, calibration_predictions)], 0.9),
        )
        for j in range(3)
    ]
    return model


def occupancy_evaluation(model, rows, method):
    """Predict remaining worker occupancy at arrival. Release labels only after completion."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[grouping(r)].append(r)
    errors = []
    censored = near_under = 0
    for group in grouped.values():
        completed = []
        feedback = 0.0
        n = 0
        observed_jobs = set()
        for r in sorted(group, key=lambda x: x["at"]):
            due = [p for p in completed if p[0] < r["at"]]
            completed = [p for p in completed if p[0] >= r["at"]]
            for _, error in sorted(due):
                n += 1
                feedback += (error - feedback) / (4 + n)
            f = r["features"]
            if method == "phase":
                value = remaining_work(model, f)
            else:
                x = vector(f)
                weights = model["occupancy"][method]
                value = sum(a * b for a, b in zip(x, weights))
                if method == "residual":
                    value += remaining_work(model, f)
            value = max(0.0, value)
            prediction = max(0.0, value + (feedback if method == "residual" else 0.0))
            truth = r["remaining_target"]
            if truth is None:
                censored += 1
                continue
            error = truth - prediction
            errors.append(error)
            near_under += any(abs(truth + f["age"] - t) <= 0.1 * t for t in LIMITS) and error > 0
            if r["active_id"] is not None and r["active_id"] not in observed_jobs:
                completed.append((r["active_end"], truth - value))
                observed_jobs.add(r["active_id"])
    return dict(
        observed=len(errors),
        censored=censored,
        mae=mean(map(abs, errors)) if errors else None,
        upper_loss=mean(max(0.9 * x, -0.1 * x) for x in errors) if errors else None,
        near_under=near_under,
    )


def predict(model, f, mode, feedback=(0.0, 0.0, 0.0)):
    base = phase_estimate(model, f)
    if mode == "phase":
        return base
    x = vector(f)
    if mode == "queue":
        x = x[:2]
    return [
        max(0.0, sum(a * b for a, b in zip(coef, x)) + (base[j] + feedback[j] if mode == "residual" else 0.0))
        for j, coef in enumerate(model[mode])
    ]


def calibrate(model, rows):
    residuals = [
        [r["target"][j] - predict(model, r["features"], "residual")[j] for j in range(3)]
        for r in rows
        if r["observation"] == "completed" and None not in r["target"]
    ]
    checked(residuals, "no calibration outcomes")
    signed = [quantile([r[j] for r in residuals], 0.9) for j in range(3)]
    a = model["expansion"]
    c = [min(v, max(0.0, v - d)) for v, d in zip(a, signed)]
    safety = max(0.0, quantile([max(r[j] - a[j] + c[j] for j in range(3)) for r in residuals], 0.95))
    return dict(signed=signed, contraction=c, safety=safety)


def upper(model, f, cal, method, feedback=(0.0, 0.0, 0.0)):
    b = predict(model, f, "residual", feedback)
    a = model["expansion"]
    if method == "center":
        return b
    if method == "expanded":
        return [v + x for v, x in zip(b, a)]
    if method == "signed":
        return [max(0.0, v + x) for v, x in zip(b, cal["signed"])]
    checked(
        method == "bounded" and all(0 <= c <= x for c, x in zip(cal["contraction"], a)),
        "invalid bounded correction",
    )
    return [v + x - c + cal["safety"] for v, x, c in zip(b, a, cal["contraction"])]


def evaluate(rows, forecast):
    errors = [[] for _ in LIMITS]
    cover = [0] * 3
    all_covered = complete = missed = false_alarm = near_under = 0
    first_misses = first_false = joint_missed_all = 0
    for r in rows:
        pred = forecast(r["features"])
        y = r["target"]
        first_misses += (y[0] is None or y[0] > LIMITS[0]) and pred[0] <= LIMITS[0]
        first_false += y[0] is not None and y[0] <= LIMITS[0] and pred[0] > LIMITS[0]
        for j, v in enumerate(y):
            if v is not None:
                errors[j].append(v - pred[j])
                cover[j] += v <= pred[j]
                near_under += abs(v - LIMITS[j]) <= 0.1 * LIMITS[j] and v > pred[j]
        allowed = all(p <= t for p, t in zip(pred, LIMITS))
        joint_missed_all += allowed and any(v is None or v > limit for v, limit in zip(y, LIMITS))
        if None not in y:
            complete += 1
            all_covered += all(v <= p for v, p in zip(y, pred))
            possible = all(v <= t for v, t in zip(y, LIMITS))
            allowed = all(p <= t for p, t in zip(pred, LIMITS))
            missed += allowed and not possible
            false_alarm += possible and not allowed
    return dict(
        offers=len(rows),
        complete=complete,
        mae=[mean(map(abs, e)) if e else None for e in errors],
        upper_loss=[mean(max(0.9 * v, -0.1 * v) for v in e) if e else None for e in errors],
        near_under=near_under,
        covered=cover,
        observed=[len(e) for e in errors],
        coverage=[n / len(e) if e else None for n, e in zip(cover, errors)],
        joint_coverage=all_covered / complete if complete else None,
        joint_missed_all=joint_missed_all,
        joint_covered=all_covered,
        missed_risk=missed,
        excluded_feasible=false_alarm,
        first_missed_all=first_misses,
        first_false_all=first_false,
    )


def choose_head(rows, now, active_route, model, cal, mode, threshold, long_wait, feedback):
    if any(any(r.get(k) is None for k in ("input_len", "cap", "route", "kind", "offset")) for r in rows[:2]):
        return 0, "missing_state"
    if len(rows) < 2 or mode == "fcfs" or not model or (mode == "calibrated" and not cal):
        return 0, "fcfs"
    a, b = rows[:2]
    if a.get("overtaken", 0) >= 1 or now - a["offset"] >= long_wait:
        return 0, "protected"

    def sequence(first, second):
        elapsed = 0.0
        route = active_route
        forecasts = {}
        for row in (first, second):
            f = features(row, now + elapsed, [], {}, route)
            v = (
                upper(model, f, cal, "bounded", feedback)
                if mode == "calibrated"
                else predict(model, f, "phase")
            )
            forecasts[row["rid"]] = v
            elapsed += max(0.0, v[-1] - f["age"])
            if row["route"] != "base":
                route = row["route"]
        return forecasts

    ab, ba = sequence(a, b), sequence(b, a)

    def utility(v):
        return sum(all(x <= lim for x, lim in zip(t, LIMITS)) for t in v.values())

    if ab[a["rid"]][-1] <= LIMITS[-1] < ba[a["rid"]][-1]:
        return 0, "final_protection"
    if utility(ba) - utility(ab) > threshold:
        return 1, "swap"
    return 0, "tie_or_no_gain"


def decision_opportunities(window):
    """Both orders are evaluated only where the worker actually became idle."""
    rows = window["rows"]
    decisions = []
    last_route = None
    for current in sorted(
        (r for r in rows if r.get("dispatch") is not None and r.get("compute", r["rid"]) == r["rid"]),
        key=lambda r: r["dispatch"],
    ):
        t = current["dispatch"]
        if any(
            r["dispatch"] is not None and r["dispatch"] < t < (r.get("cleanup") or r.get("terminal") or t)
            for r in rows
        ):
            continue
        ready = sorted(
            (
                r
                for r in rows
                if r.get("received") is not None
                and r["received"] <= t
                and (r["dispatch"] is None or r["dispatch"] >= t)
                and (r.get("terminal") is None or r["terminal"] > t)
            ),
            key=lambda r: (r["received"], r["offset"]),
        )
        if len(ready) >= 2 and all(r.get("input_len") is not None for r in ready[:2]):
            keys = ("rid", "input_len", "offset", "cap", "route", "kind")
            decisions.append(dict(at=t, route=last_route, heads=[{k: r[k] for k in keys} for r in ready[:2]]))
        if current["route"] != "base":
            last_route = current["route"]
    return decisions
