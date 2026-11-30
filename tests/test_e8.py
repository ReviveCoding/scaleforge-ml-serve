import copy
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from artifacts import save_new
import e8
from e8_contract import configuration, CANCEL, GSM_REV, SEEDS, digest, load_json
from e8_protocol import ACTIONS, receipt, evidence_path, publish, manifest
from e8_gateway import Gateway, Compute, adaptive_width
from e8_analysis import score, factorial, confirmation, mcnemar, holm
from e8_data import arithmetic, arithmetic_score
from e8_predict import historical_samples, train, calibrate, upper, choose_head, disjoint
from e8_device import dual_loader
from e8_stages import policy, workload
from e8_fixture import TEST_FORMATS, Virtual, Device, Runtime, offer


def settings(stage="E8.0", arm="guard_verify"):
    job = e8.defaults(ROOT, 1024, 1024)
    return policy(dict(stage=stage, arm=arm), job, {})


def service(rows, **options):
    d = Device()
    clock = options.pop("clock", Virtual())
    cfg = dict(settings(), **options)
    clean = [{k: v for k, v in r.items() if k != "gold"} for r in rows]
    result = Gateway(clock, lambda r: d.prepare(r, "full"), d.decode, cfg).run(clean)
    truth = {
        r["rid"]: dict(tokens=list(map(ord, r["body"]))[: r["cap"]], answer=r["gold"])
        for r in rows
        if r["role"] != "acl"
    }
    return result, score(result, truth)


class EventTests(unittest.TestCase):
    def test_join_prefix_ttl_authority_and_delivery(self):
        rows = [
            offer("a"),
            offer("b", 0.13),
            offer("wrong", 0.14, role="acl", tenant="B", route="bank"),
            offer("scope", 0.15, scope="admin"),
            offer("epoch", 0.16, epoch="v2"),
            offer("tenant", 0.17, tenant="B"),
            offer("cache", 0.30),
            offer("expired", 2),
        ]
        data, s = service(rows, sharing="singleflight", ttl=0.5)
        self.assertEqual(data["metrics"]["calls"], 5)
        self.assertEqual(data["metrics"]["hits"], 1)
        self.assertEqual(data["metrics"]["joins"], 1)
        self.assertEqual(s["counts"]["control_errors"], 0)
        self.assertEqual(s["counts"]["parity_errors"], 0)
        self.assertEqual(data["rows"][1]["emit"], [0.13, 0.25])
        self.assertEqual(sum(e["type"] == "cleanup" for e in data["events"]), 5)

    def test_cancel_tie_late_event_last_slow_and_no_partial_cache(self):
        rows = [offer("c", role="cancel", body="0"), offer("again", 1, body="0")]
        r, s = service(rows, sharing="singleflight", clock=Virtual(step=CANCEL))
        self.assertEqual(r["rows"][0]["tokens"], [])
        self.assertEqual(r["rows"][0]["status"], "cancelled")
        self.assertEqual(s["counts"]["control_errors"], 0)
        self.assertEqual(r["metrics"]["calls"], 2)
        rows = [offer("slow", delivery_delay=3), offer("fast", 0.01), offer("cached", 1)]
        r, s = service(rows, sharing="singleflight", subscriber_limit=1)
        self.assertEqual([x["status"] for x in r["rows"]], ["aborted", "completed", "completed"])
        self.assertEqual(r["rows"][1]["tokens"], [48, 49])
        r, s = service([offer("a"), offer("b", 1)], clock=Virtual(fail=True), sharing="completed")
        self.assertEqual(r["metrics"]["calls"], 2)
        self.assertTrue(all(x["status"] == "aborted" for x in r["rows"]))

    def test_one_token_corruption_denominator_evictions_retry_and_batch(self):
        r, s = service([offer("t", body="0")])
        self.assertEqual(s["requests"][0]["gap"], 0)
        r["rows"][0]["tokens"] = []
        with self.assertRaisesRegex(ValueError, "ledger"):
            score(r, {"t": dict(tokens=[48], answer="0")})
        rows = [offer(str(i), body="0" + str(i)) for i in range(9)]
        r, s = service(rows, retry="backoff", entries=1, sharing="completed", mixed_batch=True)
        self.assertEqual(s["counts"]["normal_originals"], 9)
        self.assertGreater(s["counts"]["normal"], 9)
        self.assertGreater(r["metrics"]["evictions"], 0)
        self.assertTrue(
            any(e["type"] == "batch" and e["prefill"][0] == 0 < e["prefill"][1] for e in r["events"])
        )

    def test_original_clock_not_retry_arrival(self):
        rows = [offer("late", 9, original_offset=0.0, body="0")]
        r, s = service(rows)
        self.assertFalse(s["requests"][0]["strict"])
        self.assertGreater(s["requests"][0]["first"], 9)

    def test_duplicate_block_generator_all_rates(self):
        dev = Device()
        for p, duplicates in ((0, 0), (10, 8), (25, 20), (50, 40)):
            rows = [
                r
                for w in range(5)
                for r in workload(
                    dev, dict(stage="E8.2", arm="off", seed=SEEDS[0], window=w, duplicate_pct=p)
                )
                if r["role"] == "normal"
            ]
            self.assertEqual(
                (len(rows), len(rows) - len({(r["body"], r["tenant"], r["audit"]) for r in rows})),
                (80, duplicates),
            )

    def test_loader_switch_and_cleanup_before_and_after_budget_failure(self):
        class Model:
            def __init__(self):
                self.loaded = []
                self.active = []
                self.removed = []

            def load_adapter(self, path, adapter_name, is_trainable, autocast_adapter_dtype):
                self.loaded.append(adapter_name)

            def set_adapter(self, name):
                self.active.append(name)

            def delete_adapter(self, name):
                self.removed.append(name)

        model = Model()
        disk = []
        e = NS(model=model, adapters=Path("/fixture"), _bind=disk.append, resident=None)
        e.reset_residency = lambda: setattr(e, "resident", None)
        with dual_loader(e, 2, lambda: len(model.loaded)):
            for route in ("bank", "bank", "base", "code", "bank"):
                e._bind(route)
        self.assertEqual(disk, ["bank"])
        self.assertEqual(model.active, ["default", "default", "g2_e8_code", "default", "default"])
        self.assertEqual(model.loaded, model.removed)
        with self.assertRaisesRegex(ValueError, "budget"):
            with dual_loader(e, 0, lambda: 1):
                pass
        self.assertEqual(model.loaded, model.removed)

    def test_asof_features_missingness_calibration_and_no_future(self):
        rows = [offer("a"), offer("b", 0.13), offer("c", 0.14)]
        raw, _ = service(rows)
        raw["seed"] = 1
        old = historical_samples(raw, "gpu", "a")
        new = copy.deepcopy(raw)
        new["rows"][0]["emit"][1] += 1
        self.assertEqual(old[1]["features"], historical_samples(new, "gpu", "a")[1]["features"])
        model = train(old)
        cal = calibrate(model, old)
        f = old[1]["features"]
        self.assertTrue(all(0 <= c <= a for c, a in zip(cal["contraction"], model["expansion"])))
        self.assertEqual(len(upper(model, f, cal, "bounded")), 3)
        self.assertEqual(choose_head(rows, 1, None, None, None, "cost", 0, 5.775, ())[0], 0)
        self.assertEqual(
            choose_head([dict(rows[0], overtaken=1), rows[1]], 1, None, model, cal, "cost", 0, 5.775, ())[0],
            0,
        )
        with self.assertRaisesRegex(ValueError, "leak"):
            disjoint({"dev": old, "selection": old})
        new["rows"][1].update(status="aborted", dispatch=0.13)
        new["rows"][2].update(received=None, dispatch=None)
        labels = {r["rid"]: r["observation"] for r in historical_samples(new, "gpu", "a")}
        self.assertEqual(labels, {"a": "completed", "b": "censored", "c": "unobserved"})

    def test_answer_visibility_leading_zeros_and_71_111(self):
        clock = [0.0]

        def gen(prompt, n, emit):
            clock[0] += 1
            for t in [1, 2]:
                emit(t)
            return "071"

        v = arithmetic({"body": "fixture"}, "scratch", 6, gen, list, lambda: clock[0], formats=TEST_FORMATS)
        self.assertEqual((v["first"], v["internal_tokens"], v["generated_tokens"]), (2, 2, 4))
        self.assertFalse(arithmetic_score(v, v, "71")["exact"])
        self.assertTrue(arithmetic_score(v, v, "071")["exact"])
        for text, ref, gold, parity, correct in [
            ("111", "111", "71", True, False),
            ("111", "71", "71", False, False),
            ("71", "71", "71", True, True),
        ]:
            r = dict(v, text=text, tokens=list(text))
            s = arithmetic_score(r, dict(v, text=ref, tokens=list(ref)), gold)
            self.assertEqual((s["parity"], s["exact"]), (parity, correct))
        j = Compute("", dict(field=list(range(10))), [])
        self.assertEqual(adaptive_width(j), 8)
        j.tokens = list(range(5))
        self.assertEqual(adaptive_width(j), 4)
        j.last_margin = 0.9
        j.proposed = 5
        j.matched = 5
        self.assertEqual(adaptive_width(j), 1)

    def test_seed_block_interaction_randomization_and_decisions(self):
        self.assertEqual(factorial(dict(A=1, B=3, C=5, D=10))["interaction"], 3)
        lock = dict(
            width=5,
            seeds=list(range(8)),
            order=[0, 1] * 4,
            strata=[0] * 8,
            random_seed=1,
            power=0.9,
            practical=1,
            guards=["long"],
            guard_range=16,
        )
        cells = [
            dict(
                seed=s,
                window=w,
                arm=a,
                originals={"x": a == "candidate"},
                guards={"long": int(a == "candidate")},
                errors=0,
            )
            for s in lock["seeds"]
            for w in range(5)
            for a in ("candidate", "control")
        ]
        v = confirmation(cells, lock, reps=99)
        self.assertEqual((v["n"], v["mean"], v["new_success"], v["decision"]), (8, 1, 40, "promote"))
        self.assertEqual(confirmation(cells, dict(lock, power=0.5), reps=19)["decision"], "hold")
        for c in cells:
            c["guards"]["long"] = 0
        self.assertEqual(confirmation(cells, lock, reps=19)["decision"], "hold")
        cells[-1]["errors"] = 1
        self.assertEqual(confirmation(cells, lock, reps=19)["decision"], "reject")
        with self.assertRaisesRegex(ValueError, "missing cell"):
            confirmation(cells[:-1], lock, reps=19)
        self.assertEqual(mcnemar(5, 0), 0.0625)
        self.assertEqual(holm({"x": 0.02, "y": 0.04}), {"x": 0.04, "y": 0.04})


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        from run_bundle import initialize

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "bundle"
        initialize(self.root)
        path = self.root / "bundle.json"
        m = load_json(path)
        m["fixture"] = True
        path.write_text(json.dumps(m))
        self.job = dict(e8.defaults(ROOT, 1024, 1024), scope="fixture")

    def cmd(self, stage, action, mode="execute", resume=False):
        p = self.base / "current-job.json"
        p.write_text(json.dumps(self.job))
        return e8.main(
            [mode, stage, "--action", action, "--bundle", str(self.root), "--job", str(p)]
            + (["--resume"] if resume else []),
            runtime_factory=Runtime,
        )

    def input(self, key, **record):
        v = dict(record, scope="fixture")
        p = self.base / (key + ".json")
        save_new(p, v)
        self.job["inputs"][key] = dict(path=str(p), digest=digest(v))

    def qualify(self, key):
        p = self.base / (key + ".json")
        r = dict(
            scope="fixture",
            criterion=key,
            passed=True,
            bundle=manifest(self.root)["bundle_id"],
            observations=[{__import__("e8_protocol").MECHANISMS[key]: 1}],
        )
        if key == "independent_selection":
            r["selection_digest"] = self.job["inputs"]["selection_lock"]["digest"]
        save_new(p, r)
        self.job["qualification"][key] = dict(path=str(p), digest=digest(r))

    def history(self):
        # Only real read-only recount in this suite. No device or experimental analysis.
        self.assertTrue(self.cmd("E8.0", "history")["passed"])

    def test_all_mode_plans_and_blocked_receipt_namespace(self):
        for s, actions in ACTIONS.items():
            for a in actions:
                with self.subTest(s=s, a=a):
                    v = self.cmd(s, a, "plan")
                    self.assertIsNone(v["result"])
                    self.assertEqual(v["status"], "unmeasured")
        with self.assertRaisesRegex(ValueError, "missing qualification"):
            self.cmd("E8.5", "factorial")
        with self.assertRaisesRegex(ValueError, "namespace"):
            from e8_execute import dispatch, Production

            job = dict(self.job, scope="production")
            dispatch(self.root, "E8.0", "baseline", job, Production(self.root, job))
        legacy = self.base / "legacy"
        legacy.mkdir()
        (legacy / "bundle.json").write_text(json.dumps({"inputs": {}}))
        with self.assertRaisesRegex(ValueError, "old or modified"):
            manifest(legacy)

    def test_baseline_pilots_duplicate_matrix_factorial_and_conditional_extensions(self):
        self.history()
        self.assertTrue(self.cmd("E8.0", "baseline")["passed"])
        self.assertTrue(self.cmd("E8.1", "pilot")["passed"])
        self.qualify("slot_cost_dominant")
        self.assertTrue(self.cmd("E8.1", "dual")["contract_valid"])
        measured = self.cmd("E8.2", "compare")
        if not measured["passed"]:
            self.assertIsNone(measured["selected"])
            self.assertIn("E8.2/compare", self.cmd("E8.5", "factorial", "plan")["missing"])
        else:
            self.assertEqual(len(self.cmd("E8.5", "factorial")["effects"]), 4)
        self.assertTrue(self.cmd("E8.7", "isolated")["passed"])
        self.qualify("cpu_precision_needed")
        for a in ("windows", "formats", "precision"):
            self.assertTrue(self.cmd("E8.7", a)["contract_valid"])
        for a in ACTIONS["E8.8"]:
            self.qualify("mechanism_" + a)
            self.job["release_update"] = dict(axis="feature", original="v1", updated="v2")
            with self.subTest(action=a):
                rec = self.cmd("E8.8", a)
                self.assertIn("passed", rec)
        self.assertRaises(FileExistsError, self.cmd, "E8.0", "baseline")
        self.assertRaises(ValueError, self.cmd, "E8.0", "baseline", "execute", True)

    def test_positive_factorial_fixtures_and_corrupt_resume(self):
        for stage, action, selected in [("E8.1", "pilot", "host"), ("E8.2", "compare", "singleflight")]:
            out = evidence_path(self.root, stage, action)
            publish(out, self.root, stage + "/" + action, "fixture", dict(passed=True, selected=selected))
        result = self.cmd("E8.5", "factorial")
        self.assertEqual(len(result["effects"]), 4)
        loc = evidence_path(self.root, "E8.5", "factorial")
        window = next((loc / "windows").glob("*.json"))
        window.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            receipt(self.root, "E8.5/factorial", "fixture")

    def test_estimator_comparison_and_three_deadline_calibration(self):
        self.history()
        for i, split in enumerate(("development", "calibration", "selection")):
            raw, _ = service([offer(str(j), j * 0.01) for j in range(6)])
            raw.update(seed=i, utc_start=i * 20, utc_end=i * 20 + 10)
            p = self.base / ("raw-" + split + ".json")
            save_new(p, raw)
            self.input(
                split,
                split=split,
                windows=[dict(path=str(p), digest=digest(raw), device="gpu-" + split, session=split)],
            )
        for s, a in [("E8.3", "fit"), ("E8.3", "evaluate"), ("E8.4", "calibrate"), ("E8.4", "evaluate")]:
            self.assertTrue(self.cmd(s, a)["passed"])
        self.qualify("reorder_opportunities")
        self.assertIn("paired", self.cmd("E8.4", "compare"))

    def test_question_registry_prompt_comparison_and_mixed(self):
        self.history()
        rows = [dict(id=f"q{i}", question=chr(1450 + i) + " question") for i in range(256)]
        self.input("questions", rows=rows, revision=GSM_REV)
        self.input("exposure", rows=[])
        reg = self.cmd("E8.6", "register")
        for split in ("development", "selection"):
            self.input(split + "_answers", split=split, answers={r["id"]: "1" for r in reg["splits"][split]})
        self.assertTrue(self.cmd("E8.6", "quality")["passed"])
        self.assertEqual(self.cmd("E8.6", "select")["selected"], "integer")
        self.assertIn("paired", self.cmd("E8.6", "mixed"))

    def test_confirmation_pipeline_with_sealed_order_and_raw_pairs(self):
        self.history()
        self.input(
            "paired_development",
            split="development",
            differences=[0, 0],
            endpoint="serving",
            comparison=dict(stage="E8.1", arms=dict(candidate="host", control="disk"), primary={}),
        )
        size = self.cmd("E8.9", "power")["power"]["1.0"]["selected"]
        self.assertEqual(size, 16)
        publish(
            evidence_path(self.root, "E8.1", "pilot"),
            self.root,
            "E8.1/pilot",
            "fixture",
            dict(passed=True, selected="host", config=configuration(self.job)),
        )
        from e8_data import fingerprints

        questions = [dict(id=f"q{i}", question=chr(1500 + i)) for i in range(8)]
        meta = [
            dict(
                id=r["id"],
                raw_hash=digest(r["question"]),
                hash=fingerprints(r["question"])[0],
                family=fingerprints(r["question"])[1],
            )
            for r in questions
        ]
        publish(
            evidence_path(self.root, "E8.6", "register"),
            self.root,
            "E8.6/register",
            "fixture",
            dict(revision=GSM_REV, splits={"confirmation": meta}, shortfall={"confirmation": 0}, passed=True),
        )
        self.input("questions", rows=questions, revision=GSM_REV)
        self.input(
            "confirmation_answers", split="confirmation", answers={r["id"]: r["question"] for r in questions}
        )
        arms = dict(candidate="host", control="disk")
        pops = dict(
            primary={},
            long_final=dict(metric="long_final"),
            mixed_strict=dict(metric="strict", mix_pct=25, cap=6),
            mixed_final=dict(metric="final_correct", mix_pct=25, cap=6),
        )
        self.input(
            "selection_lock",
            split="selection",
            stage="E8.1",
            arms=arms,
            endpoint="serving",
            claims=dict(primary=dict(arms=arms, populations=pops)),
            guards=["long_final", "mixed_strict", "mixed_final"],
            guard_range=32,
            exposed_hashes=[],
            duplicate_pct=None,
            prerequisites=["E8.1/pilot"],
        )
        self.qualify("independent_selection")
        self.input("exposed_groups", rows=[dict(seed=1, device="gpu", session="dev")])
        self.input(
            "confirmation_registry",
            split="confirmation",
            groups=[dict(seed=999000 + i, device="gpu", session="sealed") for i in range(size)],
        )
        self.assertTrue(self.cmd("E8.9", "seal")["passed"])
        self.assertEqual(len(self.cmd("E8.9", "confirm")["claims"]["primary"]), 2 * size)
        v = self.cmd("E8.9", "analyze")
        self.assertFalse(v["passed"])
        self.assertEqual(v["results"]["primary"]["decision"], "hold")

    def test_independent_arithmetic_seal_and_paired_scorer(self):
        reg = {"confirmation": [dict(id=f"q{i}", hash=digest(["q", i]), family=f"f{i}") for i in range(128)]}
        from e8_data import fingerprints

        rows = [dict(id=r["id"], question=chr(1500 + i) + " math") for i, r in enumerate(reg["confirmation"])]
        for r, item in zip(reg["confirmation"], rows):
            r["raw_hash"] = digest(item["question"])
            r["hash"], r["family"] = fingerprints(item["question"])
        for st, ac, rec in [
            ("E8.6", "register", dict(splits=reg, revision=GSM_REV, shortfall={"confirmation": 0})),
            ("E8.6", "select", dict(selected="integer", primary_cap=6, config=configuration(self.job))),
            (
                "E8.9",
                "power",
                dict(
                    endpoint="arithmetic",
                    power={"1.0": dict(selected=128, rates={"128": 0.9})},
                    comparison=dict(
                        stage="E8.6", arms=dict(candidate="integer", control="original"), primary={"cap": 6}
                    ),
                ),
            ),
        ]:
            publish(
                evidence_path(self.root, st, ac), self.root, st + "/" + ac, "fixture", dict(rec, passed=True)
            )
        self.input("questions", rows=rows, revision=GSM_REV)
        arms = dict(candidate="integer", control="original")
        self.input(
            "selection_lock",
            split="selection",
            endpoint="arithmetic",
            stage="E8.6",
            arms=arms,
            cap=6,
            exposed_hashes=[],
            prerequisites=["E8.6/select"],
        )
        self.input(
            "confirmation_registry",
            split="confirmation",
            groups=[],
            items=[r["id"] for r in reg["confirmation"]],
            item_hashes=[r["hash"] for r in reg["confirmation"]],
        )
        self.qualify("independent_selection")
        self.input("exposed_groups", rows=[])
        self.input("confirmation_answers", split="confirmation", answers={r["id"]: "1" for r in rows})
        self.assertTrue(self.cmd("E8.9", "seal")["passed"])
        from e8_execute import confirmation_run

        altered = dict(self.job, inputs=dict(self.job["inputs"], confirmation_answers={"digest": "changed"}))
        prior = {"E8.9/seal": receipt(self.root, "E8.9/seal", "fixture")}
        with self.assertRaisesRegex(ValueError, "commitment changed"):
            confirmation_run(self.root, altered, prior, self.base, Runtime(self.root, altered))
        self.assertEqual(len(self.cmd("E8.9", "confirm")["questions"]), 128)
        res = self.cmd("E8.9", "analyze")
        self.assertEqual((res["wins"], res["losses"], res["low"]), (128, 0, 1))

    def test_actual_resume_after_interruption_keeps_first_attempt(self):
        from e8_execute import dispatch

        rt = Runtime(self.root, self.job)
        gateway = rt.gateway
        rt.gateway = lambda *args: (_ for _ in ()).throw(ConnectionError("synthetic drop"))
        with self.assertRaisesRegex(ConnectionError, "synthetic drop"):
            dispatch(self.root, "E8.0", "baseline", self.job, rt, execute=True)
        rt.gateway = gateway
        result = dispatch(self.root, "E8.0", "baseline", self.job, rt, execute=True, resume=True)
        self.assertEqual(result["decision"], "hold_after_interruption")
        self.assertEqual(result["attempt_ledger"]["incomplete_normal"], 16)
        self.assertEqual(result["attempt_ledger"]["offered_normal"], 64)

    def test_precision_expansion_and_checkpoint_rollback(self):
        for st, ac in [("E8.0", "history"), ("E8.7", "precision")]:
            publish(evidence_path(self.root, st, ac), self.root, st + "/" + ac, "fixture", dict(passed=True))
        self.assertIn("release_comparison", self.cmd("E8.7", "precision_windows"))
        self.qualify("mechanism_rollback")
        self.job["release_update"] = dict(axis="model", original={"sha256": "a"}, updated={"sha256": "b"})
        r = self.cmd("E8.8", "rollback")
        self.assertTrue(r["passed"])
        self.assertEqual(r["releases"][0]["release"], r["releases"][2]["release"])


class BackendContractTests(unittest.TestCase):
    def test_production_batch_packet_runs_one_joined_backend_call(self):
        from test_contracts import load
        from unittest.mock import Mock

        calls = []
        output = []
        mod = load(
            "worker",
            {
                "common": NS(
                    torch=NS(
                        device=lambda _: nullcontext(),
                        inference_mode=nullcontext,
                        cuda=NS(synchronize=lambda: None),
                    )
                ),
                "serving": NS(get=None),
            },
        )

        def step(ids, widths):
            calls.append((ids, widths))
            return dict(
                batch=2,
                widths=[1, 16],
                events=[dict(rid=rid, token=11, finished=False, prompt=n) for rid, n in zip(ids, (0, 16))],
            )

        messages = iter(
            [
                dict(
                    op="batch",
                    cleanup=[],
                    items=[dict(rid="d", new=None, width=1), dict(rid="p", new={"rid": "p"}, width=16)],
                ),
                dict(op="stop"),
            ]
        )

        class Immediate:
            def __init__(self, target, **kwargs):
                self.target = target

            def start(self):
                self.target()

        child = NS(recv=messages.__next__, send=output.append, close=lambda: None)
        with (
            patch.object(mod, "Pipe", return_value=(None, child)),
            patch.object(mod, "Thread", Immediate),
            patch.object(mod.os, "sched_setaffinity"),
        ):
            mod.Pool(NS(step=step, add=Mock()), "cpu", [0])
        self.assertEqual(calls, [(["d", "p"], [1, 16])])
        self.assertEqual([e["prefill"] for e in output[0]["batch_events"]], [0, 16])

    def test_authority_revocation_and_zero_unmeasured_selection(self):
        from e8_contract import authorize
        from e8_protocol import mechanism_passes

        a = {"A": dict(routes=["bank"], scope="service", epoch="2")}
        self.assertEqual(authorize(offer("a", epoch="2"), a), ("service", "2"))
        for r in (offer("b", epoch="1"), offer("c", scope="staff"), offer("d", tenant="B")):
            with self.assertRaises(PermissionError):
                authorize(r, a)
        self.assertFalse(
            mechanism_passes(
                "slot_cost_dominant",
                dict(passed=True, observations=[dict(slot_apply_minus_other_seconds=-1)]),
            )
        )

    def test_policy_swap_tie_missing_model_and_deadline_protection(self):
        rows = [dict(offer("a"), input_len=1), dict(offer("b"), input_len=1)]

        def bound(m, f, cal, method, feedback):
            # Both tasks meet the final deadline, but cold bank exceeds TTFT after an older slow request.
            cost = 3 if f["route"] == "code" else 2
            return [cost + f["age"], 0.1, cost + f["age"]]

        rows[0]["route"] = "code"
        with patch("e8_predict.upper", bound):
            a, b = choose_head(rows, 0, None, {"f": 1}, {"f": 1}, "calibrated", 0, 5.775, [0] * 3)
            self.assertEqual((a, b), (0, "tie_or_no_gain"))

        def switched(m, f, cal, method, feedback):
            first = f["route"] == "code"
            elapsed = 0.4 if first else 2.0
            return [(0.1 if first else 4.2) + f["age"], 0.1, elapsed + f["age"]]

        with patch("e8_predict.upper", switched):
            self.assertEqual(
                choose_head(rows, 0, None, {"m": 1}, {"c": 1}, "calibrated", 0, 5.775, [0] * 3), (1, "swap")
            )
            self.assertEqual(
                choose_head(rows, 6, None, {"m": 1}, {"c": 1}, "calibrated", 0, 5.775, [0] * 3),
                (0, "protected"),
            )

    def test_existing_window_gate_protects_all_four_populations(self):
        from adapter_pilot import plan, window_gate

        cells = [
            dict(
                c,
                score={
                    "counts": dict(
                        strict=10 + int(c["arm"] == "host"),
                        final=12,
                        long_final=4,
                        parity_error=0,
                        control_error=0,
                    )
                },
            )
            for c in plan()["windows"]
        ]
        self.assertTrue(window_gate(cells)["passed"])
        for group, metric in [
            ("structured", "strict"),
            ("mixed", "strict"),
            ("mixed", "final"),
            ("structured", "long_final"),
            ("mixed", "long_final"),
        ]:
            with self.subTest(group=group, metric=metric):
                rejected = copy.deepcopy(cells)
                for c in rejected:
                    if c["group"] == group and c["arm"] == "host":
                        c["score"]["counts"][metric] -= 2
                self.assertFalse(window_gate(rejected)["passed"])

    def test_device_holdout_and_public_family_shortfall(self):
        from e8_data import split_questions
        from e8_predict import disjoint

        with self.assertRaisesRegex(ValueError, "device split leakage"):
            disjoint(
                {
                    "development": [dict(device="same", session="1", seed=1)],
                    "selection": [dict(device="same", session="2", seed=2)],
                },
                hold_out_devices=True,
            )
        data = split_questions(
            [{"id": "q1", "question": "add 1 and 3"}, {"id": "q2", "question": "ADD 4 AND 6"}], [], GSM_REV
        )
        self.assertEqual(data["unique"], 1)
        self.assertEqual(data["shortfall"]["confirmation"], 128)
