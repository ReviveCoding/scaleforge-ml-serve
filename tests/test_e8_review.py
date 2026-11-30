"""Review regressions. All service calls use in-memory workers and synthetic inputs."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from artifacts import save_new
from e8_analysis import score
from e8_contract import CANCEL, digest, load_json
from e8_execute import attempt_ledger
from e8_fixture import Device, Virtual, offer
from e8_gateway import Gateway
from e8_offline import public_rows, selected_comparison, scored_response, offline
from e8_predict import historical_samples, train, occupancy_evaluation
from e8_protocol import plan
from e8_stages import compare, run_cell, workload, policy
from gateway import execute
from test_e8 import service, settings
import e8


class ReviewTests(unittest.TestCase):
    def test_only_registered_treatments_and_development_receipts(self):
        for stage, arm, receipt, control in [
            ("E8.4", "calibrated", "compare", "fcfs"),
            ("E8.7", "int8", "precision_windows", "bf16"),
            ("E8.8", "two_field", "fields", "width8"),
            ("E8.7", "compact_kv", "formats", "compact_nokv"),
            ("E8.5", "D", "factorial", "A"),
        ]:
            required, controls = selected_comparison(stage, arm, "serving")
            self.assertEqual(required, stage + "/" + receipt)
            self.assertIn(control, controls)
        for stage, arm, endpoint in [("E8.8", "long", "serving"), ("E8.7", "resident", "arithmetic")]:
            with self.assertRaises(ValueError):
                selected_comparison(stage, arm, endpoint)

    def test_seal_requires_cpu_comparison_and_independent_selection_digest(self):
        stage = "E8.7"
        arms = dict(candidate="resident", control="disk")
        pops = dict(
            primary={},
            long_final=dict(metric="long_final"),
            mixed_strict=dict(metric="strict", mix_pct=25, cap=6),
            mixed_final=dict(metric="final_correct", mix_pct=25, cap=6),
        )
        sel = dict(
            stage=stage,
            arms=arms,
            prerequisites=[],
            exposed_hashes=[],
            endpoint="serving",
            claims={"primary": dict(arms=arms, populations=pops)},
            guards=list(pops)[1:],
        )
        prior = {
            "E8.9/power": {"endpoint": "serving", "power": {"1.0": {"selected": 16, "rates": {"16": 0.9}}}},
            "independent_selection": {"selection_digest": "stale"},
        }
        prior["E8.9/power"]["comparison"] = dict(stage=stage, arms=arms, primary={})
        data = {
            "selection_lock": sel,
            "exposed_groups": {"rows": []},
            "confirmation_registry": {
                "groups": [dict(device="CPU", session="final", seed=500000 + i) for i in range(16)]
            },
        }
        with patch("e8_offline.artifact", side_effect=lambda job, key, *args: data[key]):
            with self.assertRaisesRegex(ValueError, "approval differs"):
                offline("E8.9", "seal", ROOT, {}, prior, None)
            prior["independent_selection"]["selection_digest"] = digest(sel)
            with self.assertRaisesRegex(ValueError, "missing selected policy"):
                offline("E8.9", "seal", ROOT, {}, prior, None)

    def test_public_raw_identity_and_ambiguous_ids(self):
        from e8_contract import GSM_REV
        from e8_data import fingerprints

        h, f = fingerprints("Alpha Beta")
        meta = dict(id="q", hash=h, family=f, raw_hash=digest("Alpha Beta"))
        reg = dict(revision=GSM_REV, shortfall={"confirmation": 0}, splits={"confirmation": [meta]})
        catalog = dict(revision=GSM_REV, rows=[dict(id="q", question="Alpha  Beta")])
        with patch(
            "e8_offline.artifact",
            side_effect=lambda job, k, *args: catalog if k == "questions" else {"answers": {"q": "1"}},
        ):
            with self.assertRaisesRegex(ValueError, "identity"):
                public_rows({}, reg, "confirmation")
            catalog["rows"].append(dict(id="q", question="Alpha Beta"))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                public_rows({}, reg, "confirmation")

    def test_all_slow_subscribers_cancel_before_delivery_does_not_seed_cache(self):
        rows = [offer("c", role="cancel", body="1", delivery_delay=2), offer("later", 1, body="1")]
        raw, _ = service(rows, sharing="singleflight")
        self.assertEqual(raw["rows"][0]["status"], "cancelled")
        self.assertEqual(raw["rows"][0]["tokens"], [])
        self.assertEqual(raw["metrics"]["calls"], 2)
        self.assertEqual(raw["metrics"].get("hits", 0), 0)

    def test_equal_key_unrelated_compute_cannot_supply_delivery(self):
        rows = [offer("x", body="1"), offer("y", 0.4, body="1")]
        raw, _ = service(rows)
        e = next(e for e in raw["events"] if e["type"] == "deliver" and e["rid"] == "y")
        e["compute"] = "x"
        with self.assertRaisesRegex(ValueError, "delivery"):
            score(raw, {r["rid"]: dict(tokens=[49], answer="1") for r in rows})

    def test_stalled_tokenization_cancel_tie_and_control_retry_denominator(self):
        tr = Virtual(step=0.125)
        device = Device()

        def prepare(row):
            if row["rid"] == "late":
                tr.clock += CANCEL
            return device.prepare(row, "full")

        rows = [offer("cancel", role="cancel"), offer("late", 0.125)]
        raw = Gateway(tr, prepare, device.decode, settings()).run(
            [{k: v for k, v in r.items() if k != "gold"} for r in rows]
        )
        self.assertEqual(raw["rows"][0]["tokens"], [])
        self.assertEqual(raw["rows"][0]["status"], "cancelled")
        rows = [offer(str(i), body=str(i)) for i in range(7)] + [offer("cancel", role="cancel")]
        raw, result = service(rows, retry="fixed")
        self.assertEqual(result["counts"]["cancel/capacity"], 1)
        self.assertFalse(any(r["rid"].startswith("cancel.retry") for r in raw["rows"]))

    def test_model_calls_batch_steps_and_unjustified_batch_promotion(self):
        p = plan("E8.8", "batch")
        p["cells"] = p["cells"][:3]
        dev = Device()
        with tempfile.TemporaryDirectory() as tmp:
            records = [
                run_cell(
                    dev,
                    c,
                    policy(c, e8.defaults(ROOT, 1000, 1000), {}),
                    [offer("a", body="1234"), offer("b", 0.02, body="1234")],
                    Path(tmp),
                    "fixture",
                    execute,
                )
                for c in p["cells"]
            ]
            mixed = next(b for b in records if b["cell"]["arm"] == "mixed_batch")
            self.assertEqual(mixed["metrics"]["worker_steps"], mixed["costs"]["model_forwards"])
            self.assertGreater(
                mixed["score"]["counts"]["computation_steps"], mixed["metrics"]["worker_steps"]
            )
            v = compare(records, p)
            self.assertTrue(v["contract_valid"])
            self.assertGreater(v["mixed_steps"], 0)
            self.assertNotIn("mixed_batch", v["eligible"])

    def test_grouped_occupancy_uses_past_physical_events_and_distinct_target(self):
        raw, _ = service(
            [offer("a", body="1234"), offer("b", 0.15, body="1234"), offer("c", 0.2, body="2")],
            sharing="singleflight",
        )
        raw["seed"] = 3
        rows = historical_samples(raw, "device", "session")
        follower = next(r for r in rows if r["rid"] == "c")
        self.assertEqual(follower["active_id"], "a")
        self.assertEqual(follower["features"]["emitted"], 1)
        self.assertAlmostEqual(follower["remaining_target"], 0.3)
        changed = copy.deepcopy(raw)
        next(e for e in changed["events"] if e["type"] == "cleanup" and e["compute"] == "a")["at"] += 3
        later = historical_samples(changed, "device", "session")[2]
        self.assertEqual(follower["features"], later["features"])
        self.assertNotEqual(follower["remaining_target"], later["remaining_target"])
        for m in ("phase", "residual", "direct", "queue"):
            ev = occupancy_evaluation(train(rows), rows, m)
            self.assertEqual(ev["observed"], 3)

    def test_item_resume_does_not_repeat_model_call_or_accept_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q" / "original.json"
            device = Device()
            row = dict(rid="abc", body="fixture")
            scored_response(device, row, "original", 6, "0", path)
            with patch.object(device, "math", side_effect=AssertionError):
                self.assertTrue(scored_response(device, row, "original", 6, "0", path)["score"]["exact"])
                with self.assertRaisesRegex(ValueError, "changed item"):
                    scored_response(device, row, "original", 6, "1", path)

    def test_load_comparison_matches_policy_within_each_waveform(self):
        p = plan("E8.8", "load", {"load_policy": "adaptive"})
        self.assertEqual(set(p["arms"]), {"width8", "adaptive"})
        self.assertIn("E8.8/width", p["requires"])
        p["cells"] = [c for c in p["cells"] if c["seed"] == p["cells"][0]["seed"]]
        job = dict(e8.defaults(ROOT, 1000, 1000), load_policy="adaptive")
        d = Device()
        with tempfile.TemporaryDirectory() as tmp:
            records = [
                run_cell(
                    d,
                    c,
                    policy(c, job, {"E8.8/width": {"eligible": ["adaptive"]}}),
                    workload(d, c),
                    Path(tmp),
                    "fixture",
                    execute,
                )
                for c in p["cells"]
            ]
            result = compare(records, p)
            self.assertEqual(set(result["scenarios"]), {"ordinary", "burst", "long", "tenant"})
            for s in result["scenarios"].values():
                self.assertEqual(s["totals"]["adaptive"]["normal_originals"], 16)
            self.assertNotIn("totals", result)

    def test_duplicate_and_public_mix_protect_both_registered_denominators(self):
        data = [dict(id=str(i), question=f"Question {i}", answer="1") for i in range(80)]
        for rate, count in ((0, 0), (10, 8), (25, 20), (50, 40)):
            for pct in (25, 75):
                rows = [
                    r
                    for w in range(5)
                    for r in workload(
                        Device(),
                        dict(seed=20, window=w, arm="off", duplicate_pct=rate, mix_pct=pct, cap=6),
                        data,
                    )
                    if r["role"] == "normal"
                ]
                self.assertEqual(sum(r["kind"] == "public_math" for r in rows), 80 * pct // 100)
                self.assertEqual(
                    80
                    - len({tuple(r[k] for k in ("body", "audit", "tenant", "route", "cap")) for r in rows}),
                    count,
                )

    def test_cpu_disk_uses_no_host_slots_and_logs_only_actual_switches(self):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from test_contracts import load
        from e8_device import timed_bind

        read = Mock(return_value={})
        backend = load(
            "cpu_backend",
            {
                "common": NS(prepare=None, torch=None, ReleaseRunner=object),
                "engine_e5": NS(DynamicCache=None, legacy=None, common=None, cut=None),
                "outputs": NS(template=None),
                "safetensors.torch": NS(load_file=read),
            },
        )
        engine = NS(
            model=NS(named_parameters=lambda: []),
            adapters=Path("fixture"),
            _bind=lambda route: "cold" if route == "bank" else "base",
        )
        disk = backend.CPUBackend(engine, stage_adapters=False)
        self.assertEqual(read.call_count, 0)
        records = []
        bind = timed_bind(disk.bind, records, 0)
        bind("bank")
        bind("base")
        self.assertEqual([e["route"] for e in records], ["bank"])
        backend.CPUBackend(engine)
        self.assertEqual(read.call_count, 2)

    def test_nested_ledger_retains_all_started_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory, key in [("legacy", "x"), ("legacy-retry-y", "y")]:
                save_new(
                    root / directory / "attempts" / key / "started.json",
                    dict(id=key, scheduled=[dict(role="normal"), dict(role="cancel")]),
                )
            save_new(root / "legacy-retry-y" / "windows" / "mixed" / "cell.json", dict(attempt_id="y"))
            counts = attempt_ledger(root)
            self.assertEqual(
                (counts["offered_normal"], counts["incomplete_normal"], counts["incomplete_windows"]),
                (2, 1, 1),
            )

    def test_published_cpu_correction_is_separate_and_preserves_preceding_arrivals(self):
        p = plan("E8.7", "correction")
        raw = load_json(ROOT / "evidence/e7/results/cpu/windows/270127-opt_compact.json")
        rid = p["details"]["target_rid"]
        original = next(r for r in raw["rows"] if r["rid"] == rid)
        self.assertEqual((original["gold"], original["text"].strip()), ("71", "111"))
        self.assertEqual(
            [(r["rid"]) for r in raw["rows"] if r["offset"] < original["offset"]],
            ["270127-0-2", "270127-0-3"],
        )

        class History(Device):
            def workload(self, seed, index):
                assert (seed, index) == (raw["seed"], raw["index"])
                return [
                    offer("270127-0-2", body="2"),
                    offer("270127-0-3", 0.5, body="3"),
                    offer(rid, 1, body="71"),
                ]

        dev = History()
        with tempfile.TemporaryDirectory() as tmp:
            records = [
                run_cell(
                    dev,
                    c,
                    policy(c, e8.defaults(ROOT, 1000, 1000), {}),
                    workload(dev, c),
                    Path(tmp),
                    "fixture",
                    execute,
                )
                for c in p["cells"]
            ]
            detail = compare(records, p)["correction"]["compact_kv"]
            self.assertEqual(detail["history"], ["270127-0-2", "270127-0-3"])
            self.assertEqual((detail["reference"], detail["served"]), ("71", "71"))
