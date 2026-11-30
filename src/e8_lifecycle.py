"""Dedicated development-worker recovery and reversible release switching."""

from e8_contract import checked, digest


def exercise(runtime, job, action, out):
    from e8_stages import policy, run_cell
    from e8_contract import SEEDS

    device = runtime.device(False, 1, "bf16")
    cell = dict(stage="E8.8", arm="normal", seed=SEEDS[0], window=0, duplicate_pct=None)
    cfg = policy(cell, job, {})
    rows = device.workload(cell["seed"], 0)
    if action == "recovery":
        # Close only this trial's connection after the first dispatch. A fresh Pool joins its predecessor.
        def interrupt(*args):
            transport = args[-1]["e8_transport"]
            send = transport.send

            def fail_after_dispatch(lane, msg):
                send(lane, dict(msg, inject_failure=msg["op"] == "step"))

            transport.send = fail_after_dispatch
            return runtime.gateway(*args)

        try:
            run_cell(device, cell, cfg, rows, out, runtime.scope, interrupt)
        except RuntimeError as exc:
            checked("injected development-worker disconnect" in str(exc), "unexpected worker failure")
        else:
            raise ValueError("injected failure was not observed")
        cell = dict(cell, arm="restart")
        recovered = run_cell(device, cell, cfg, rows, out, runtime.scope, runtime.gateway)
        from e8_contract import load_json

        failures = [load_json(p) for p in (out / "attempts").glob("*/interrupted.json")]
        sent = {r["original"] for f in failures for r in f.get("window", {}).get("rows", []) if r["tokens"]}
        duplicates = sent & {r["original"] for r in recovered["rows"] if r["tokens"]}
        return dict(
            duplicate_delivery_originals=sorted(duplicates),
            failed_attempt_s=sum(f["elapsed"] for f in failures),
            passed=not duplicates
            and not recovered["worker_error"]
            and not any(recovered["score"]["counts"][k] for k in ("parity_errors", "control_errors")),
            attempts=2,
            originals=len(rows),
            failure_records=len(list((out / "attempts").glob("*/interrupted.json"))),
            recovery=recovered["attempt_seconds"],
            scores=recovered["score"],
        )
    release = job["release_update"]
    checked(
        release["axis"] in ("feature", "model") and release["original"] != release["updated"],
        "invalid single-axis release update",
    )
    records = []
    for name in ("original", "updated", "rolled_back"):
        value = release["updated" if name == "updated" else "original"]
        if release["axis"] == "feature":
            # A release-specific prefix is the only changed input field.
            arrivals = [dict(r, audit=value + r["audit"]) for r in rows]
        else:
            device.switch_model(value)
            arrivals = rows
        block = run_cell(device, dict(cell, arm=name), cfg, arrivals, out, runtime.scope, runtime.gateway)
        records.append(dict(release=digest(value), truth=block["truth"], scores=block["score"]))
    checked(records[0]["truth"] == records[-1]["truth"], "rollback reference mismatch")
    return dict(
        passed=all(
            r["scores"]["counts"][k] == 0 for r in records for k in ("parity_errors", "control_errors")
        ),
        releases=records,
    )
