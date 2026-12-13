"""Comprehensive tests for parser, evidence joins, calculators, pipeline, and evaluator."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = WORKSPACE_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from backend.calculators import (
    build_evidenced_decision,
    check_secondary_guardrail,
    compute_block_projection,
    compute_net_value,
    evaluate_inline_fixed_bundles,
)
from backend.evidence import EvidenceLoadError, EvidenceStore
from backend.parser import parse_request_row
from backend.pipeline import (
    OUTPUT_COLUMNS,
    DecisionPipeline,
    PromptBuildError,
    build_reviewer_payload,
    build_strategist_payload,
    build_strategist_prompt,
    check_task_coverage,
    detect_required_tasks,
    has_future_guarantee_claim,
    missing_historical_forecast_distinction,
    parse_reviewer_verdict,
    review_plan_against_evidence,
    validate_decision_and_stages,
)
from backend.providers import ProviderManager
from evaluation.evaluator import evaluate_csv_bytes, run_planted_error_tests, run_sample_evaluation


class WorkbenchTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.evidence = EvidenceStore(WORKSPACE_ROOT)
        cls.requests = {r["case_id"]: r for r in cls.evidence.fetch_all_requests()}
        cls.sample_evidence = EvidenceStore(
            WORKSPACE_ROOT, requests_filename="sample_marketing_requests.csv"
        )
        cls.sample_requests = {
            r["case_id"]: r for r in cls.sample_evidence.fetch_all_requests()
        }

    def test_500_requests_and_all_companion_tables_loaded(self) -> None:
        self.assertEqual(len(self.requests), 500)
        readiness = self.evidence.readiness_report()
        self.assertTrue(readiness["evidence_complete"])
        self.assertEqual(readiness["missing_companion_tables"], [])
        self.assertGreater(readiness["loaded_companion_tables"]["case_scopes"], 1000)
        self.assertGreater(readiness["loaded_companion_tables"]["delivery_report"], 2000)
        self.assertGreater(readiness["loaded_companion_tables"]["outcome_reports"], 4000)

    def test_missing_dataset_raises_clear_error_no_safe_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EvidenceLoadError):
                EvidenceStore(Path(tmp))

    def test_strategist_never_receives_empty_evidence_when_sql_rows_exist(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT, self.sample_evidence)
        for cid in ("case_01", "case_02", "case_03", "case_04", "case_05"):
            row = self.sample_requests[cid]
            parsed = parse_request_row(row)
            ev = self.sample_evidence.get_case_evidence(cid, parsed.as_of)
            self.assertGreater(ev["row_counts"]["scopes"], 0)
            self.assertGreater(ev["row_counts"]["deliveries"], 0)
            self.assertGreater(ev["row_counts"]["outcomes"], 0)
            trace = pipe.evaluate_single_case(row, use_llm=False)
            payload = build_strategist_payload(parsed, ev, trace["decision"])
            self.assertGreater(len(payload["evidence"]["scopes"]), 0)
            self.assertGreater(len(payload["evidence"]["deliveries"]), 0)

            # Empty evidence guard must raise
            bad_ev = dict(ev, row_counts={"scopes": 0, "deliveries": 0, "outcomes": 0, "secondary_reports": 0, "ads": 0})
            with self.assertRaises(EvidenceLoadError):
                build_strategist_payload(parsed, bad_ev, trace["decision"])

    def test_case_37_real_evidence_and_parser_fields(self) -> None:
        row = self.requests["case_37"]
        parsed = parse_request_row(row)
        self.assertEqual(parsed.secondary_metric, "seven_day_uninstall_rate")
        self.assertEqual(parsed.secondary_operator, "<=")
        self.assertEqual(parsed.secondary_limit_pct, 10.0)
        ev = self.evidence.get_case_evidence("case_37", parsed.as_of)
        self.assertEqual(ev["row_counts"]["eligible_scopes"], 2)
        self.assertGreaterEqual(ev["row_counts"]["deliveries"], 3)
        self.assertGreater(ev["row_counts"]["outcomes"], 0)
        self.assertGreater(ev["row_counts"]["secondary_reports"], 0)

    def test_reviewer_rejects_false_missing_data_claim_when_rows_exist(self) -> None:
        row = self.sample_requests["case_01"]
        parsed = parse_request_row(row)
        ev = self.sample_evidence.get_case_evidence("case_01", parsed.as_of)
        ok, reason = review_plan_against_evidence(
            ev, {"allocations": []}, "Supporting companion tables are absent so budget is unallocated."
        )
        self.assertFalse(ok)
        self.assertIn("FAIL", reason)

    def test_five_samples_match_sample_output_allocations(self) -> None:
        with (WORKSPACE_ROOT / "dataset" / "sample_output.csv").open("r", encoding="utf-8") as f:
            expected_by_id = {r["case_id"]: r for r in csv.DictReader(f)}

        pipe = DecisionPipeline(WORKSPACE_ROOT, self.sample_evidence)
        res = pipe.run_cases(
            case_ids=["case_01", "case_02", "case_03", "case_04", "case_05"],
            use_llm=False,
            write_output_csv=False,
        )
        self.assertEqual(res["total_processed"], 5)

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(res["csv_rows"])
        csv_bytes = buf.getvalue().encode("utf-8")
        subset_reqs = {cid: self.sample_requests[cid] for cid in ("case_01", "case_02", "case_03", "case_04", "case_05")}
        eval_res = evaluate_csv_bytes(csv_bytes, subset_reqs, self.sample_evidence)
        self.assertTrue(eval_res["passed"], eval_res["errors"])
        planted = run_planted_error_tests(csv_bytes, subset_reqs, self.sample_evidence)
        self.assertTrue(all(p["detected"] for p in planted))

        for csv_row in res["csv_rows"]:
            cid = csv_row["case_id"]
            exp = expected_by_id[cid]
            got_alloc = sorted(
                json.loads(csv_row["allocations_json"]),
                key=lambda x: (x["scope"]["scope_id"], x["ad_variant_id"]),
            )
            exp_alloc = sorted(
                json.loads(exp["allocations_json"]),
                key=lambda x: (x["scope"]["scope_id"], x["ad_variant_id"]),
            )
            self.assertEqual(got_alloc, exp_alloc, f"Allocation mismatch for {cid}")
            self.assertAlmostEqual(
                float(csv_row["unallocated_budget_usd"]),
                float(exp["unallocated_budget_usd"]),
                places=2,
                msg=f"Unallocated mismatch for {cid}",
            )

    def test_shared_cap_as_of_versioning(self) -> None:
        p82 = parse_request_row(self.requests["case_82"])
        self.assertIsNotNone(p82.shared_cap)
        self.assertEqual(p82.shared_cap["covered_ads"], ["ad_135", "ad_136"])
        self.assertEqual(p82.shared_cap["active_cap_usd"], 110.0)
        self.assertEqual(p82.shared_cap["active_effective_on"], "2026-10-05")

    def test_signed_contribution_extraction(self) -> None:
        p36 = parse_request_row(self.requests["case_36"])
        self.assertIsNotNone(p36.signed_contributions)
        self.assertTrue(p36.signed_contributions["eligible_by_as_of"])
        self.assertEqual(p36.signed_contributions["per_ad_usd"], {"ad_09": 22.0, "ad_11": 25.0})

    def test_product_contribution_comparison_and_validation_override(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence)

        # case_36: ad_09 (280 x $22 = $6160) leads ad_11 (224 x $25 = $5600)
        tr36 = pipe.evaluate_single_case(self.requests["case_36"], use_llm=False)
        self.assertTrue(tr36["validation"]["passed"])
        self.assertEqual(tr36["decision"]["allocations"][0]["ad_variant_id"], "ad_09")
        dm36 = {d["ad_variant_id"]: d for d in tr36["decision"]["decision_metrics"]}
        self.assertEqual(dm36["ad_09"]["qualifying_outcomes"], 280)
        self.assertEqual(dm36["ad_09"]["total_contribution_usd"], 6160.0)
        self.assertEqual(dm36["ad_11"]["qualifying_outcomes"], 224)
        self.assertEqual(dm36["ad_11"]["total_contribution_usd"], 5600.0)
        self.assertIn("Leading product: ad_09", tr36["decision"]["comparisons"][0]["finding"])

        # case_532: ad_11 (192 x $25 = $4800) leads ad_09 (240 x $18 = $4320)
        tr532 = pipe.evaluate_single_case(self.requests["case_532"], use_llm=False)
        self.assertTrue(tr532["validation"]["passed"])
        self.assertEqual(tr532["decision"]["allocations"][0]["ad_variant_id"], "ad_11")

        # Missing product evidence must not select a winner
        parsed36 = parse_request_row(self.requests["case_36"])
        ev36 = self.evidence.get_case_evidence("case_36", parsed36.as_of)
        partial_ev = dict(ev36, deliveries=[d for d in ev36["deliveries"] if d["ad_id"] == "ad_09"])
        dec_partial = build_evidenced_decision(parsed36, partial_ev)
        self.assertEqual(dec_partial["allocations"], [])
        self.assertEqual(dec_partial["comparisons"][0]["status"], "unavailable")

        # Failed strategist stage cannot be overridden
        val_fail = validate_decision_and_stages(
            parsed36,
            ev36,
            tr36["decision"],
            tr36["decision"]["rationale"],
            strategist_res={"ok": False, "error": "timeout"},
        )
        self.assertFalse(val_fail["passed"])
        self.assertTrue(val_fail["strategist_failed"])

    def test_fixed_bundle_math_case_293_and_442(self) -> None:
        p293 = parse_request_row(self.requests["case_293"])
        evals_293 = {e["option_name"]: e for e in evaluate_inline_fixed_bundles(p293)}
        self.assertEqual(evals_293["Two-market bundle"]["total_qualifying_orders"], 17)
        self.assertEqual(evals_293["Two-market bundle"]["total_spend_usd"], 100.0)
        self.assertTrue(evals_293["Two-market bundle"]["combined_guardrail_ok"])

        p442 = parse_request_row(self.requests["case_442"])
        evals_442 = {e["option_name"]: e for e in evaluate_inline_fixed_bundles(p442)}
        self.assertFalse(evals_442["Seattle video"]["per_market_guardrail_ok"])
        self.assertTrue(evals_442["Two-market bundle"]["eligible_before_sqlite_caps"])

    def test_ab_arm_deduplication_and_multi_delivery_pooling(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        dup_ids = [
            "case_52", "case_58", "case_107", "case_161", "case_219", "case_355",
            "case_412", "case_449", "case_457", "case_541", "case_565", "case_596",
            "case_638", "case_639",
        ]
        for cid in dup_ids:
            tr = pipe.evaluate_single_case(self.requests[cid], use_llm=False)
            self.assertTrue(tr["validation"]["passed"], f"{cid}: {tr['validation']['errors']}")
            comps = tr["decision"]["comparisons"]
            self.assertGreaterEqual(len(comps), 1)
            for comp in comps:
                arms = comp.get("arms") or []
                self.assertEqual(len(arms), len(set(arms)), f"{cid} has duplicate arms: {arms}")

        # Poolable multi-delivery arm: case_107 pools delivery_574 + delivery_575 cleanly
        tr107 = pipe.evaluate_single_case(self.requests["case_107"], use_llm=False)
        f107 = tr107["decision"]["comparisons"][0]["finding"]
        self.assertIn("delivery_574 + delivery_575, pooled", f107)
        self.assertIn("cost_per_outcome=3.47", f107)
        ref_ids_107 = {r["source_id"] for r in tr107["decision"]["evidence_refs"]}
        self.assertTrue({"delivery_573", "delivery_574", "delivery_575", "ab-test_107"}.issubset(ref_ids_107))

        # Non-poolable separate-scope refill: case_52 must NOT pool ineligible delivery_623
        tr52 = pipe.evaluate_single_case(self.requests["case_52"], use_llm=False)
        f52 = tr52["decision"]["comparisons"][0]["finding"]
        self.assertIn("not pooled", f52)
        self.assertEqual(tr52["decision"]["allocations"][0]["ad_variant_id"], "ad_71")

        # Non-poolable open publisher check / pending outcomes: case_58
        tr58 = pipe.evaluate_single_case(self.requests["case_58"], use_llm=False)
        self.assertIn("not pooled", tr58["decision"]["comparisons"][0]["finding"])
        self.assertEqual(tr58["decision"]["allocations"][0]["ad_variant_id"], "ad_131")

    def test_case_470_negative_net_value_vs_case_429_guardrail_failure(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)

        # case_470: both ad_101 & ad_102 pass <=8% cancellation guardrail, but both have negative net_value
        tr470 = pipe.evaluate_single_case(self.requests["case_470"], use_llm=False)
        dec470 = tr470["decision"]
        self.assertEqual(dec470["allocations"], [])
        self.assertEqual(dec470["unallocated_budget_usd"], 135)
        self.assertTrue(all(m["secondary"]["meets_limit"] is True for m in dec470["decision_metrics"]))
        self.assertTrue(all(m["primary"]["value"] < 0 for m in dec470["decision_metrics"]))
        self.assertIn("non-positive net_value", dec470["rationale"])
        self.assertNotIn("No eligible campaign placements met", dec470["rationale"])

        # case_429: both ad_107 (93%) & ad_108 (92%) fail >=94% guardrail
        tr429 = pipe.evaluate_single_case(self.requests["case_429"], use_llm=False)
        dec429 = tr429["decision"]
        self.assertEqual(dec429["allocations"], [])
        self.assertEqual(dec429["unallocated_budget_usd"], 140)
        self.assertTrue(all(m["secondary"]["meets_limit"] is False for m in dec429["decision_metrics"]))
        self.assertIn("first_attempt_assigned_test_link_share >= 94.0%", dec429["rationale"])

    def test_evaluator_catches_duplicate_arms_and_false_guardrail_rationale(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        with tempfile.TemporaryDirectory() as td:
            tmp_csv = Path(td) / "staged.csv"
            pipe.run_cases(case_ids=["case_36", "case_37"], use_llm=False, output_path=tmp_csv)
            csv_bytes = tmp_csv.read_bytes()
            sub_reqs = {cid: self.requests[cid] for cid in ("case_36", "case_37")}
            # Verify empty creative_recommendations_json / comparisons_json allowed on non-requiring cases
            ev_ok = evaluate_csv_bytes(csv_bytes, sub_reqs, self.evidence)
            self.assertTrue(ev_ok["passed"], ev_ok["errors"])
            planted = {p["test"]: p["detected"] for p in run_planted_error_tests(csv_bytes, sub_reqs, self.evidence)}
            self.assertTrue(planted["duplicate_ab_test_arms"])
            self.assertTrue(planted["false_guardrail_failure_rationale"])
            self.assertTrue(planted["false_missing_evidence_claim"])

    def test_strategist_prompt_failure_marks_case_failed(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        bad_row = dict(self.requests["case_37"], question="   ")
        res = pipe.analyze_case_with_ai(bad_row, include_parser=False, include_reviewer=True)
        self.assertTrue(res["case_failed"])
        self.assertFalse(res["validation"]["passed"])
        self.assertTrue(res["validation"].get("prompt_failed"))
        self.assertFalse(res["ai_stages"]["strategist_prompt"]["ok"])
        self.assertIn("Missing request question", res["ai_stages"]["strategist_prompt"]["error"])

        parsed = parse_request_row(self.requests["case_37"])
        ev = self.evidence.get_case_evidence("case_37", parsed.as_of)
        dec = pipe.evaluate_single_case(self.requests["case_37"], use_llm=False)["decision"]
        with self.assertRaises(PromptBuildError):
            build_strategist_prompt(parsed, dict(ev, campaign_briefs=[]), dec)

    def test_reviewer_receives_records_not_row_counts_and_handles_orders_vs_rows(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        row = self.requests["case_37"]
        parsed = parse_request_row(row)
        ev = self.evidence.get_case_evidence("case_37", parsed.as_of)
        dec = pipe.evaluate_single_case(row, use_llm=False)["decision"]
        strat_payload, strat_text = build_strategist_prompt(parsed, ev, dec)
        self.assertNotIn("row_counts", strat_payload)
        self.assertGreater(len(strat_payload["evidence"]["outcomes"]), 0)
        self.assertIn("output_rules", strat_payload)
        self.assertIn("limits", strat_payload)

        captured: list[tuple[str, dict]] = []

        def fake_call_role(role: str, prompt: str, system_prompt: str = "", **kwargs: Any) -> dict:
            if role == "strategist":
                return {
                    "ok": True,
                    "provider": "gemini",
                    "model": "mock-gemini",
                    "text": (
                        "Proposed new allocation: funded ad_98 in scope_655 ($65) and scope_656 ($35) based on settled "
                        "2026-10-15 delivery_1314 (154 qualifying orders, $6.79 CPO, 7.91% seven_day_uninstall_rate <= 10%) and "
                        "delivery_1316 (55 orders, $20.19 CPO, 6.25% seven_day_uninstall_rate), outperforming pending/alternative "
                        "ad_97, leaving $30 unallocated. Historical results do not guarantee identical future performance."
                    ),
                    "latency_ms": 1,
                }
            payload = json.loads(prompt)
            captured.append((role, payload))
            # Verify reviewer receives retrieved records (with order count 154 != outcome row count 7) and NOT row_counts
            self.assertNotIn("row_counts", payload)
            self.assertEqual(len(payload["evidence"]["outcomes"]), 7)
            counts = {o["report_id"]: o["count"] for o in payload["evidence"]["outcomes"]}
            self.assertEqual(counts["outcome-report_2768"], 154)
            return {
                "ok": True,
                "provider": "gemini",
                "model": "mock-gemini",
                "text": json.dumps({"verdict": "PASS", "problems": []}),
                "latency_ms": 1,
            }

        orig_call = pipe.providers.call_role
        pipe.providers.call_role = fake_call_role  # type: ignore[method-assign]
        try:
            res = pipe.analyze_case_with_ai(row, include_parser=False, include_reviewer=True)
        finally:
            pipe.providers.call_role = orig_call  # type: ignore[method-assign]

        self.assertFalse(res["case_failed"])
        self.assertTrue(res["validation"]["passed"])
        self.assertTrue(res["ai_stages"]["strategist_prompt"]["ok"])
        self.assertEqual(res["ai_stages"]["strategist_prompt"]["text"], strat_text)
        self.assertEqual(res["ai_stages"]["reviewer"]["verdict"], "PASS")
        self.assertTrue(res["ai_stages"]["reviewer"]["ok"])
        self.assertEqual(len(captured), 1)

    def test_reviewer_fail_retries_once_and_blocks_pass_on_wrong_number(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        row = self.requests["case_37"]
        calls: list[tuple[str, str]] = []

        def fake_call_role(role: str, prompt: str, system_prompt: str = "", **kwargs: Any) -> dict:
            calls.append((role, prompt))
            if role == "strategist":
                return {
                    "ok": True,
                    "provider": "gemini",
                    "model": "mock-gemini",
                    "text": "Funded ad_98 for 999 orders and $500 spend.",  # wrong numbers
                    "latency_ms": 1,
                }
            return {
                "ok": True,
                "provider": "gemini",
                "model": "mock-gemini",
                "text": json.dumps(
                    {"verdict": "FAIL", "problems": ["Rationale cites 999 orders and $500, which contradict evidence."]}
                ),
                "latency_ms": 1,
            }

        orig_call = pipe.providers.call_role
        pipe.providers.call_role = fake_call_role  # type: ignore[method-assign]
        try:
            res = pipe.analyze_case_with_ai(row, include_parser=False, include_reviewer=True)
        finally:
            pipe.providers.call_role = orig_call  # type: ignore[method-assign]

        # 1 initial strategist + 1 initial reviewer + 1 strategist retry + 1 second reviewer = 4 calls
        self.assertEqual([c[0] for c in calls], ["strategist", "reviewer", "strategist", "reviewer"])
        self.assertIn("REVIEW PROBLEMS TO FIX", calls[2][1])
        self.assertTrue(res["case_failed"])
        self.assertFalse(res["validation"]["passed"])
        self.assertEqual(res["ai_stages"]["reviewer"]["verdict"], "FAIL")
        self.assertFalse(res["ai_stages"]["reviewer"]["ok"])
        self.assertIn("strategist_retry", res["ai_stages"])

        # Correct plan verdict parser check
        self.assertEqual(
            parse_reviewer_verdict('```json\n{"verdict": "PASS", "problems": []}\n```'),
            {"verdict": "PASS", "problems": [], "parse_error": False},
        )

    def test_case_41_causal_isolation_and_replication_scope_rules(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        row41 = self.requests["case_41"]
        parsed41 = parse_request_row(row41)
        ev41 = self.evidence.get_case_evidence("case_41", parsed41.as_of)
        tr41 = pipe.evaluate_single_case(row41, use_llm=False)
        dec41 = tr41["decision"]

        self.assertTrue(tr41["validation"]["passed"])
        self.assertEqual(dec41["allocations"], [{"ad_variant_id": "ad_147", "scope": {"scope_id": "scope_140"}, "allocation_usd": 135}])
        self.assertEqual(dec41["unallocated_budget_usd"], 0)
        ca41 = dec41["causal_analyses"][0]
        self.assertEqual(ca41["comparison_id"], "ab-test_41")
        self.assertEqual(ca41["evidence_tier"], "causal_isolated_element")
        self.assertTrue(ca41["randomization_documented"])
        self.assertFalse(ca41["multiple_elements_changed"])
        self.assertEqual(ca41["isolated_element"], "opening line of ad copy")
        self.assertTrue(ca41["all_arms_passed_guardrail"])
        self.assertEqual(ca41["improvement"]["outcomes_delta"], 98)
        self.assertEqual(ca41["improvement"]["winning_arm"], "arm_02")

        rep41 = dec41["replication_analysis"]
        self.assertTrue(rep41["requested"])
        self.assertEqual(rep41["eligible_replication_scopes"], [])
        self.assertEqual([s["scope_id"] for s in rep41["ineligible_scopes"]], ["scope_141"])
        self.assertIn("scope_141", dec41["rationale"])
        self.assertIn("opening line", dec41["rationale"].lower())
        ref_ids = {r["source_id"] for r in dec41["evidence_refs"]}
        self.assertTrue({"ab-test_41", "scope_140", "scope_141", "delivery_543", "delivery_544"}.issubset(ref_ids))

    def test_causal_and_replication_edge_cases(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)

        # 1. Multiple changed elements (sample case_32)
        row32 = self.sample_requests["case_32"]
        parsed32 = parse_request_row(row32)
        ev32 = self.sample_evidence.get_case_evidence("case_32", parsed32.as_of)
        dec32 = build_evidenced_decision(parsed32, ev32)
        ca32 = dec32["causal_analyses"][0]
        self.assertTrue(ca32["multiple_elements_changed"])
        self.assertEqual(ca32["evidence_tier"], "causal_bundled_variants")
        self.assertIsNone(ca32["isolated_element"])

        # 2. Missing randomization evidence -> associational only
        row41 = self.requests["case_41"]
        parsed41 = parse_request_row(row41)
        ev41 = self.evidence.get_case_evidence("case_41", parsed41.as_of)
        ev_no_rand = dict(
            ev41,
            ab_tests=[
                dict(a, assignment_method="Observational post-hoc sample with no randomization documented.")
                for a in ev41["ab_tests"]
            ],
        )
        dec_no_rand = build_evidenced_decision(parsed41, ev_no_rand)
        ca_no_rand = dec_no_rand["causal_analyses"][0]
        self.assertFalse(ca_no_rand["randomization_documented"])
        self.assertEqual(ca_no_rand["evidence_tier"], "associational_non_randomized")
        self.assertFalse(ca_no_rand["supports_causal_claim"])

        # 3. One arm failing guardrail (case_161)
        tr161 = pipe.evaluate_single_case(self.requests["case_161"], use_llm=False)
        ca161 = tr161["decision"]["causal_analyses"][0]
        self.assertFalse(ca161["all_arms_passed_guardrail"])
        self.assertEqual(ca161["failed_guardrail_arms"], ["arm_02"])

        # 4. Missing/incomplete A/B evidence (case_58 pending arm_02 & stripped comparisons check)
        tr58 = pipe.evaluate_single_case(self.requests["case_58"], use_llm=False)
        self.assertEqual(tr58["decision"]["causal_analyses"][0]["evidence_tier"], "incomplete_or_pending")
        dec41 = build_evidenced_decision(parsed41, ev41)
        val_missing_comp = validate_decision_and_stages(
            parsed41, ev41, dict(dec41, comparisons=[]), dec41["rationale"]
        )
        self.assertFalse(val_missing_comp["passed"])

        # 5. Eligible replication scope present -> proposes controlled follow-up test
        extra_scope = dict(ev41["scopes"][0], scope_id="scope_998", region="Manchester", eligible=1, max_spend_usd=80.0)
        ev_with_elig_rep = dict(ev41, scopes=[ev41["scopes"][0], extra_scope])
        dec_rep = build_evidenced_decision(parsed41, ev_with_elig_rep)
        self.assertEqual([s["scope_id"] for s in dec_rep["replication_analysis"]["eligible_replication_scopes"]], ["scope_998"])
        self.assertTrue(any(c.get("status") == "proposed" for c in dec_rep["comparisons"]))

        # 6. Unsupported causal language, ineligible replication scope, and invented scope checks
        val_inelig = validate_decision_and_stages(
            parsed41,
            ev41,
            dec41,
            "We should repeat ad_147 in scope_141 (West Midlands) because the entire creative drove the lift.",
        )
        self.assertFalse(val_inelig["passed"])
        self.assertTrue(any("ineligible scope scope_141" in e for e in val_inelig["errors"]))
        self.assertTrue(any("entire creative" in e for e in val_inelig["errors"]))

        val_invented = validate_decision_and_stages(
            parsed41, ev41, dec41, "Repeat ad_147 in scope_9999 next week."
        )
        self.assertFalse(val_invented["passed"])
        self.assertTrue(any("unknown/invented scope ID: scope_9999" in e for e in val_invented["errors"]))

        val_unrand_overclaim = validate_decision_and_stages(
            parsed41,
            ev_no_rand,
            dec_no_rand,
            "This test causally proves that the opening line caused the gain.",
        )
        self.assertFalse(val_unrand_overclaim["passed"])
        self.assertTrue(any("Unsupported causal claim" in e for e in val_unrand_overclaim["errors"]))

        val_multi_overclaim = validate_decision_and_stages(
            parsed32,
            ev32,
            dec32,
            "This single edit caused and isolates the single creative lift.",
        )
        self.assertFalse(val_multi_overclaim["passed"])
        self.assertTrue(any("Unsupported single-element attribution" in e for e in val_multi_overclaim["errors"]))

    def test_shared_cap_fixed_bundle_and_historical_forecast_repairs(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)

        # Shared cap enforcement across all 9 previously violating cases (e.g. case_82 cap=$110)
        tr82 = pipe.evaluate_single_case(self.requests["case_82"], use_llm=False)
        self.assertTrue(tr82["validation"]["passed"], tr82["validation"]["errors"])
        alloc82 = sum(a["allocation_usd"] for a in tr82["decision"]["allocations"])
        self.assertLessEqual(alloc82, 110.0)
        self.assertEqual(alloc82 + tr82["decision"]["unallocated_budget_usd"], 125.0)

        # Fixed bundle optimization (case_293 & case_442 choose $100 Two-market bundle, leaving $20 unallocated)
        for cid in ("case_293", "case_442"):
            tr_b = pipe.evaluate_single_case(self.requests[cid], use_llm=False)
            self.assertTrue(tr_b["validation"]["passed"], tr_b["validation"]["errors"])
            self.assertEqual(tr_b["decision"]["unallocated_budget_usd"], 20)
            by_ad = {a["ad_variant_id"]: a["allocation_usd"] for a in tr_b["decision"]["allocations"]}
            self.assertEqual(by_ad, {"ad_13": 42, "ad_12": 58})

        # Historical vs future distinction (case_36)
        tr36 = pipe.evaluate_single_case(self.requests["case_36"], use_llm=False)
        self.assertIn("historical", tr36["decision"]["rationale"].lower())
        self.assertIn("Proposed new allocation", tr36["decision"]["rationale"])
        self.assertIn("do not guarantee identical future", tr36["decision"]["rationale"])

        # Fallback & LLM failure tracking + accurate cache usage summary (no cached-token double counting)
        from backend.providers import ProviderCallRecord, ProviderManager
        with tempfile.TemporaryDirectory() as td:
            pm = ProviderManager(Path(td))
            pm._record(ProviderCallRecord(1.0, "strategist", "gemini", "gemini-3.5-flash-lite", 1000, 100, 50, 0.00014, False, "ok"))
            pm._record(ProviderCallRecord(2.0, "strategist", "gemini", "gemini-3.5-flash-lite", 1000, 100, 0, 0.0, True, "ok"))
            us = pm.usage_summary()
            self.assertEqual(us["fresh_calls"], 1)
            self.assertEqual(us["cached_calls"], 1)
            self.assertEqual(us["total_input_tokens"], 1000)
            self.assertEqual(us["total_output_tokens"], 100)
            self.assertEqual(us["cached_tokens_saved"], 1100)

        def fail_call(role: str, prompt: str, system_prompt: str = "", **kwargs: Any) -> dict:
            return {"ok": False, "provider": "gemini", "model": "gemini-3.5-flash-lite", "error": "429 RESOURCE_EXHAUSTED"}

        orig_call = pipe.providers.call_role
        pipe.providers.call_role = fail_call  # type: ignore[method-assign]
        try:
            res_fail = pipe.analyze_case_with_ai(self.requests["case_37"], include_parser=False, include_reviewer=True)
        finally:
            pipe.providers.call_role = orig_call  # type: ignore[method-assign]
        self.assertTrue(res_fail["fallback_used"])
        self.assertTrue(res_fail["llm_failed"])
        self.assertTrue(res_fail["case_failed"])
        self.assertFalse(res_fail["validation"]["passed"])

    def test_evaluator_catches_guardrail_cap_creative_ref_and_historical_defects(self) -> None:
        pipe = DecisionPipeline(WORKSPACE_ROOT)
        with tempfile.TemporaryDirectory() as td:
            # Find a case with video_segment_metrics
            vs_cid = next(
                cid for cid, req in self.requests.items()
                if self.evidence.get_case_evidence(cid, req["as_of"])["video_segment_metrics"]
            )
            tmp_csv = Path(td) / "staged.csv"
            pipe.run_cases(case_ids=["case_82", "case_36", vs_cid], use_llm=False, output_path=tmp_csv)
            base_rows = list(csv.DictReader(tmp_csv.open(encoding="utf-8")))
            sub_reqs = {cid: self.requests[cid] for cid in ("case_82", "case_36", vs_cid)}

            ev_pass = evaluate_csv_bytes(tmp_csv.read_bytes(), sub_reqs, self.evidence)
            self.assertTrue(ev_pass["passed"], ev_pass["errors"])
            planted = {p["test"]: p["detected"] for p in run_planted_error_tests(tmp_csv.read_bytes(), sub_reqs, self.evidence)}
            self.assertTrue(planted["historical_future_guarantee"])
            self.assertTrue(planted["missing_comparisons"])

            # Guardrail violation on funded placement
            bad_guard = [dict(r) for r in base_rows]
            dms = json.loads(bad_guard[0]["decision_metrics_json"])
            dms[0]["secondary"]["meets_limit"] = False
            bad_guard[0]["decision_metrics_json"] = json.dumps(dms)
            bad_guard[0]["allocations_json"] = json.dumps([{"ad_variant_id": dms[0]["ad_variant_id"], "scope": dms[0]["scope"], "allocation_usd": 10}])
            bad_guard[0]["unallocated_budget_usd"] = str(float(sub_reqs[bad_guard[0]["case_id"]]["budget_usd"]) - 10.0)
            from evaluation.evaluator import _rows_to_csv_bytes
            self.assertFalse(evaluate_csv_bytes(_rows_to_csv_bytes(bad_guard), sub_reqs, self.evidence)["passed"])

            # Shared cap violation on case_82
            bad_sc = [dict(r) for r in base_rows]
            bad_sc[0]["allocations_json"] = json.dumps([
                {"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_1381"}, "allocation_usd": 72},
                {"ad_variant_id": "ad_136", "scope": {"scope_id": "scope_1382"}, "allocation_usd": 53},
            ])
            bad_sc[0]["unallocated_budget_usd"] = "0"
            self.assertFalse(evaluate_csv_bytes(_rows_to_csv_bytes(bad_sc), sub_reqs, self.evidence)["passed"])

            # Missing creative_recommendations despite video_segment_metrics
            bad_cr = [dict(r) for r in base_rows]
            bad_cr[2]["creative_recommendations_json"] = "[]"
            self.assertFalse(evaluate_csv_bytes(_rows_to_csv_bytes(bad_cr), sub_reqs, self.evidence)["passed"])

            # Unknown evidence_ref source_id
            bad_ref = [dict(r) for r in base_rows]
            bad_ref[0]["evidence_refs_json"] = json.dumps([{"source_id": "fake_source_9999", "detail": "invented"}])
            self.assertFalse(evaluate_csv_bytes(_rows_to_csv_bytes(bad_ref), sub_reqs, self.evidence)["passed"])

    def test_provider_reliability_concurrency_timeout_and_malformed_parser(self) -> None:
        import os
        from concurrent.futures import ThreadPoolExecutor
        from backend.providers import ProviderManager

        with tempfile.TemporaryDirectory() as td:
            # 1. Untested models must not appear in verified_models
            pm = ProviderManager(Path(td), config={
                "spending_limit_usd": 0.002,
                "max_retries": 1,
                "timeout_seconds": 5,
                "cache_enabled": False,
                "providers": {
                    "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "strategist": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "reviewer": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                },
            })
            self.assertEqual(pm.status()["verified_models"]["gemini"], [])

            # 2. Concurrent spending-limit enforcement: 6 concurrent requests vs $0.002 limit ($0.0011 each)
            orig_key = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-dummy-key-never-logged"
            try:
                pm._dispatch_gemini = lambda m, p, s: ("{\"verdict\": \"PASS\", \"problems\": []}", 5000, 1500)  # type: ignore[method-assign]
                with ThreadPoolExecutor(max_workers=6) as ex:
                    results = list(ex.map(lambda i: pm.call_role("reviewer", f"prompt {i}"), range(6)))
                self.assertLessEqual(pm.total_spend_usd(), 0.002 + 1e-6)
                self.assertTrue(any("Spending limit" in str(r.get("error")) for r in results))

                # 3. Timeout accounting & key sanitization
                pm2 = ProviderManager(Path(td), config={
                    "spending_limit_usd": 5.0,
                    "max_retries": 1,
                    "timeout_seconds": 5,
                    "cache_enabled": False,
                    "providers": {
                        "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                        "strategist": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                        "reviewer": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    },
                })
                def raise_timeout(m: str, p: str, s: str) -> tuple[str, int, int]:
                    raise TimeoutError("request timed out?key=test-dummy-key-never-logged")
                pm2._dispatch_gemini = raise_timeout  # type: ignore[method-assign]
                tout_res = pm2.call_role("strategist", "hello")
                self.assertFalse(tout_res["ok"])
                self.assertNotIn("test-dummy-key-never-logged", tout_res["error"])
                self.assertEqual(pm2.usage_summary()["timeout_calls"], 1)
                self.assertEqual(pm2.usage_summary()["retry_calls"], 1)

                # 4. Malformed parser JSON marks parser_failed and case_failed
                pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence, pm2)
                def fake_roles(m: str, p: str, s: str) -> tuple[str, int, int]:
                    if "source_ids" in p:
                        return ("not valid json", 50, 10)
                    if "code_checks" in p:
                        return (json.dumps({"verdict": "PASS", "problems": []}), 100, 10)
                    return ("Proposed new allocation: ad_147 in scope_140 ($135), leaving $0 unallocated.", 100, 20)
                pm2._dispatch_gemini = fake_roles  # type: ignore[method-assign]
                res_bad_p = pipe.analyze_case_with_ai(self.requests["case_41"], include_parser=True, include_reviewer=True)
                self.assertFalse(res_bad_p["ai_stages"]["parser"]["ok"])
                self.assertTrue(res_bad_p["validation"].get("parser_failed"))
                self.assertTrue(res_bad_p["case_failed"])
                self.assertFalse(res_bad_p["validation"]["passed"])
            finally:
                if orig_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = orig_key

    def test_referenced_delivery_benchmark_and_parser_quota_with_cache(self) -> None:
        """Test case_57-style reference delivery handling, same-scope comparison, peer benchmark, and parser 429 with cached downstream stages."""
        # 1. Funnel-only clicks without confirmed outcomes & ineligible scope (case_57 / delivery_1967)
        pipe57 = DecisionPipeline(WORKSPACE_ROOT, self.evidence)
        res57 = pipe57.evaluate_single_case(self.requests["case_57"], use_llm=False)
        self.assertFalse(res57["case_failed"])
        dec57 = res57["decision"]
        self.assertEqual(len(dec57["allocations"]), 1)
        self.assertEqual(dec57["allocations"][0]["ad_variant_id"], "ad_28")
        self.assertEqual(dec57["allocations"][0]["scope"]["scope_id"], "scope_1085")
        self.assertEqual(float(dec57["allocations"][0]["allocation_usd"]), 145.0)
        self.assertEqual(float(dec57["unallocated_budget_usd"]), 0.0)

        refs_a = dec57.get("referenced_deliveries_analysis", [])
        self.assertEqual(len(refs_a), 1)
        ra = refs_a[0]
        self.assertEqual(ra["delivery_id"], "delivery_1967")
        self.assertEqual(ra["scope_id"], "scope_1084")
        self.assertFalse(ra["scope_eligible"])
        self.assertEqual(ra["clicks"], 1044)
        self.assertEqual(ra["cost_per_click_usd"], 0.39)
        self.assertFalse(ra["has_qualifying_outcome_report"])
        self.assertIsNone(ra["cost_per_qualifying_outcome_usd"])
        self.assertFalse(ra["usable_as_benchmark"])

        # 2. Eligible same-scope comparison + benchmark comparison must both be in comparisons_json
        comp_ids = [c.get("reference_delivery_id") for c in dec57["comparisons"]]
        self.assertIn("delivery_1967", comp_ids)
        self.assertGreaterEqual(len(dec57["comparisons"]), 2)
        rat57 = dec57["rationale"]
        self.assertIn("delivery_1967", rat57)
        self.assertIn("scope_1084", rat57)
        self.assertIn("CPC=$0.39", rat57)
        self.assertIn("Benchmark usable=NO", rat57)

        # Peer-scope referenced delivery must also be loaded and marked non-usable/non-fundable (case_68 / delivery_1977)
        res68 = pipe57.evaluate_single_case(self.requests["case_68"], use_llm=False)
        self.assertFalse(res68["case_failed"])
        ra68 = res68["decision"]["referenced_deliveries_analysis"][0]
        self.assertEqual(ra68["delivery_id"], "delivery_1977")
        self.assertEqual(ra68["ad_source"], "peer")
        self.assertFalse(ra68["usable_as_benchmark"])
        for a in res68["decision"]["allocations"]:
            self.assertNotEqual(a["scope"]["scope_id"], "scope_1091")

        # 3. Cache key versioning + parser 429 quota failure with cached strategist & reviewer outputs
        with tempfile.TemporaryDirectory() as td:
            pm = ProviderManager(
                Path(td),
                config={
                    "spending_limit_usd": 5.0,
                    "max_retries": 0,
                    "timeout_seconds": 5,
                    "cache_enabled": True,
                    "providers": {
                        "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                        "strategist": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                        "reviewer": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    },
                },
            )
            orig_key = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-dummy-key"
            try:
                good_rat = dec57["rationale"]
                def seed_all(m: str, p: str, s: str) -> tuple[str, int, int]:
                    if "source_ids" in p:
                        return ('{"secondary_metric":"transfer_failure_rate","secondary_operator":"<=","secondary_limit_pct":10.0}', 80, 20)
                    if "code_checks" in p:
                        return ('{"verdict":"PASS","problems":[]}', 120, 12)
                    return (good_rat, 150, 40)

                pm._dispatch_gemini = seed_all  # type: ignore[method-assign]
                pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence, pm)
                r1 = pipe.analyze_case_with_ai(self.requests["case_57"], include_parser=True, include_reviewer=True)
                self.assertFalse(r1["case_failed"])
                self.assertTrue(r1["evidence_verified"])
                p_key = r1["ai_stages"]["parser"].get("cache_key")
                self.assertTrue(p_key)
                # Remove parser cache file so next call must hit Gemini, then raise 429 daily quota while strategist & reviewer stay cached
                (Path(td) / "cache" / "llm" / f"{p_key}.json").unlink()

                def parser_429(m: str, p: str, s: str) -> tuple[str, int, int]:
                    if "source_ids" in p:
                        raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier retryDelay: 6900s")
                    raise AssertionError("Strategist/Reviewer should have hit cache without dispatching live!")

                pm._dispatch_gemini = parser_429  # type: ignore[method-assign]
                r2 = pipe.analyze_case_with_ai(self.requests["case_57"], include_parser=True, include_reviewer=True)
                self.assertFalse(r2["ai_stages"]["parser"]["ok"])
                self.assertTrue(r2["ai_stages"]["strategist"]["cached"])
                self.assertTrue(r2["ai_stages"]["reviewer"]["cached"])
                self.assertTrue(r2["case_failed"])
                self.assertFalse(r2["evidence_verified"])
                self.assertTrue(r2["validation"]["parser_failed"])
                self.assertFalse(r2["validation"]["passed"])
                self.assertFalse(r2["ai_stages"]["reviewer_guard"]["ok"])

                # Verify cache key changes when case_content_hash / evidence_hash / prompt_version differs
                ctx_diff = pipe.analyze_case_with_ai(
                    dict(self.requests["case_57"], budget_usd=999.0), include_parser=True, include_reviewer=True
                )
                self.assertFalse(ctx_diff["ai_stages"]["strategist"].get("cached", False))
            finally:
                if orig_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = orig_key

        # 4. Missing comparisons and incomplete task coverage rejected by validator & evaluator
        bad_rat_omit = "Proposed allocation: ad_28 in scope_1085 ($145), leaving $0 unallocated."
        val_omit = validate_decision_and_stages(
            parse_request_row(self.requests["case_57"]),
            self.evidence.get_case_evidence("case_57", self.requests["case_57"]["as_of"]),
            dec57,
            bad_rat_omit,
        )
        self.assertFalse(val_omit["passed"])
        self.assertTrue(any("delivery_1967" in e for e in val_omit["errors"]))

        bad_rat_conflate = "delivery_1967 had $0.39 cost per household so it is our benchmark; fund ad_28 in scope_1085 ($145)."
        val_conf = validate_decision_and_stages(
            parse_request_row(self.requests["case_57"]),
            self.evidence.get_case_evidence("case_57", self.requests["case_57"]["as_of"]),
            dec57,
            bad_rat_conflate,
        )
        self.assertFalse(val_conf["passed"])

        row_missing_comp = {
            "case_id": "case_57",
            "allocations_json": json.dumps(dec57["allocations"], separators=(",", ":")),
            "unallocated_budget_usd": "0",
            "decision_metrics_json": json.dumps(dec57["decision_metrics"], separators=(",", ":")),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps(dec57["evidence_refs"], separators=(",", ":")),
            "rationale": bad_rat_omit,
        }
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row_missing_comp)
        eval_bad = evaluate_csv_bytes(
            buf.getvalue().encode("utf-8"),
            {"case_57": self.requests["case_57"]},
            self.evidence,
        )
        self.assertFalse(eval_bad["passed"])
        self.assertTrue(any("comparisons_json" in e["detail"] for e in eval_bad["errors"]))

    def test_case_38_and_historical_forecast_validation(self) -> None:
        """Verify case_38 evidence, observational comparison, and context-aware historical vs forecast validation."""
        pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence)
        row38 = self.requests["case_38"]
        parsed38 = parse_request_row(row38)
        ev38 = self.evidence.get_case_evidence("case_38", parsed38.as_of)
        res38 = pipe.evaluate_single_case(row38, use_llm=False)
        self.assertFalse(res38["case_failed"])
        dec38 = res38["decision"]

        # Verify exact case_38 evidence & allocation facts
        self.assertEqual(dec38["allocations"], [{"ad_variant_id": "ad_67", "scope": {"scope_id": "scope_329"}, "allocation_usd": 145}])
        self.assertEqual(float(dec38["unallocated_budget_usd"]), 0.0)
        self.assertEqual(ev38["ab_tests"], [])
        dm_by_ad = {d["ad_variant_id"]: d for d in dec38["decision_metrics"]}
        self.assertEqual(dm_by_ad["ad_67"]["qualifying_outcomes"], 384)
        self.assertEqual(dm_by_ad["ad_67"]["spend_usd"], 1007.36)
        self.assertEqual(dm_by_ad["ad_67"]["primary"]["value"], 2.62)
        self.assertEqual(dm_by_ad["ad_67"]["secondary"]["value"], 8.0)
        self.assertTrue(dm_by_ad["ad_67"]["secondary"]["meets_limit"])
        self.assertEqual(dm_by_ad["ad_68"]["qualifying_outcomes"], 304)
        self.assertEqual(dm_by_ad["ad_68"]["spend_usd"], 1007.36)
        self.assertEqual(dm_by_ad["ad_68"]["primary"]["value"], 3.31)
        self.assertEqual(dm_by_ad["ad_68"]["secondary"]["value"], 6.0)
        self.assertNotIn("scope_330", [a["scope"]["scope_id"] for a in dec38["allocations"]])
        self.assertTrue(any("not a randomized A/B test" in c.get("finding", "") for c in dec38["comparisons"]))

        # 1. Explicit historical-versus-forecast disclaimers (including long negated prefixes & post-guarantees) -> PASS
        disclaimers = [
            dec38["rationale"],
            (
                "Proposed allocation: ad_67 in scope_329 ($145) at 8.0% stock_related_cancellation_rate <= 8.0% "
                "versus ad_68 ($3.31 CPO, 6.0% cancellation). Historical observed ad_67 achieved $2.62 CPO "
                "(not a guaranteed future forecast). Historical outcomes and efficiency metrics do not guarantee "
                "future block profit or identical future return per dollar."
            ),
            (
                "Historical observed ad_67 ($2.62 CPO, 8.0% stock_related_cancellation_rate <= 8.0%) vs ad_68 ($3.31 CPO, 6.0%) "
                "do not automatically, reliably, or permanently guarantee future returns, and future performance remains uncertain; "
                "fund ad_67 in scope_329 ($145)."
            ),
            (
                "Historical ad_67 ($2.62 CPO, 8.0% stock_related_cancellation_rate <= 8.0%) vs ad_68 ($3.31 CPO, 6.0%) "
                "are observed records only; future guarantees are not supported and historical results are not a forecast; "
                "fund ad_67 in scope_329 ($145)."
            ),
            (
                "Historical ad_67 CPO was $2.62 (8.0% stock_related_cancellation_rate <= 8.0%) vs ad_68 ($3.31 CPO, 6.0%) "
                "without any guarantee of identical outcomes for the next $145 allocation in scope_329."
            ),
        ]
        for ok_rat in disclaimers:
            self.assertFalse(has_future_guarantee_claim(ok_rat), msg=f"False positive on: {ok_rat}")
            v_ok = validate_decision_and_stages(parsed38, ev38, dec38, ok_rat)
            self.assertTrue(v_ok["passed"], msg=f"Expected PASS for {ok_rat}, got {v_ok['errors']}")

        # 2. Historical performance described as guaranteed -> FAIL
        guaranteed_claims = [
            "Historical observed ad_67 results guarantee the next allocation will achieve the same cost per outcome.",
            "The next $145 will definitely generate 55 orders based on historical ad_67 performance.",
            "Historical results are not a forecast. However, historical performance guarantees identical future returns.",
            "Historical outcomes guarantee that the next allocation will not fail the 8% cap.",
        ]
        for bad_g in guaranteed_claims:
            self.assertTrue(has_future_guarantee_claim(bad_g), msg=f"Missed guarantee claim: {bad_g}")
            v_bad = validate_decision_and_stages(parsed38, ev38, dec38, bad_g)
            self.assertFalse(v_bad["passed"])

        # 3. Historical performance presented as an unqualified future forecast -> FAIL
        unqualified_forecasts = [
            "Historical ad_67 achieved $2.62 CPO, so the next $145 will generate 55 orders.",
            "Proposed $145 spend will achieve the exact same $2.62 cost per outcome observed in historical ad_67 data.",
            "Historical CPO confirms that the future allocation will deliver identical block profit.",
        ]
        for bad_f in unqualified_forecasts:
            self.assertTrue(has_future_guarantee_claim(bad_f), msg=f"Missed unqualified forecast: {bad_f}")
            v_f = validate_decision_and_stages(parsed38, ev38, dec38, bad_f)
            self.assertFalse(v_f["passed"])

        # 4. Missing historical-versus-forecast distinction where required -> FAIL
        missing_dist_38 = "Allocate $145 to ad_67 in scope_329 for the next $145 expected return and future campaign forecast, leaving $0 unallocated."
        self.assertIsNotNone(missing_historical_forecast_distinction(parsed38, dec38["decision_metrics"], dec38["allocations"], missing_dist_38))
        v_md38 = validate_decision_and_stages(parsed38, ev38, dec38, missing_dist_38)
        self.assertFalse(v_md38["passed"])

        row36 = self.requests["case_36"]
        parsed36 = parse_request_row(row36)
        ev36 = self.evidence.get_case_evidence("case_36", parsed36.as_of)
        dec36 = pipe.evaluate_single_case(row36, use_llm=False)["decision"]
        missing_dist_36 = "Proposed new allocation: ad_105 in scope_545 ($135), leaving $0 unallocated."
        self.assertIsNotNone(missing_historical_forecast_distinction(parsed36, dec36["decision_metrics"], dec36["allocations"], missing_dist_36))
        v_md36 = validate_decision_and_stages(parsed36, ev36, dec36, missing_dist_36)
        self.assertFalse(v_md36["passed"])

    def test_reasoning_preservation_task_coverage_and_sample_isolation(self) -> None:
        """Verify Gemini reasoning survives into CSV, failed plans don't revert to PASS, comparisons_json is populated, task checks enforce coverage, and sample files isolate from output.csv."""
        pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence)

        # 1. Problem 2: comparisons_json contains rich alternative fields & comparability limitations on case_38
        dec38 = pipe.evaluate_single_case(self.requests["case_38"], use_llm=False)["decision"]
        self.assertGreaterEqual(len(dec38["comparisons"]), 1)
        c38 = dec38["comparisons"][0]
        self.assertEqual(set(c38["arms"]), {"ad_67@scope_329", "ad_68@scope_329"})
        self.assertIn("alternatives", c38)
        self.assertEqual(len(c38["alternatives"]), 2)
        self.assertIn("evidence_refs", c38)
        self.assertIn("comparability_limitations", c38)

        # 2. Problem 3: task coverage rejects partial/generic rationale omitting compared ad_68 or guardrail trade-off
        parsed38 = parse_request_row(self.requests["case_38"])
        ev38 = self.evidence.get_case_evidence("case_38", parsed38.as_of)
        req_tasks = detect_required_tasks(parsed38, ev38, dec38["decision_metrics"])
        self.assertIn("comparison", req_tasks)
        self.assertIn("guardrail_tradeoff", req_tasks)
        self.assertIn("funding_recommendation", req_tasks)
        incomplete_rat = "Funded ad_67 in scope_329 ($145) based on settled 2026-12-20 evidence, leaving $0 unallocated."
        cov_errs = check_task_coverage(parsed38, ev38, dec38["decision_metrics"], dec38["allocations"], incomplete_rat)
        self.assertGreaterEqual(len(cov_errs), 2)

        # 3. Problem 1: Gemini detailed reasoning survives into CSV, and failed strategist never substitutes generic PASS
        with tempfile.TemporaryDirectory() as td:
            pm = ProviderManager(Path(td), config={
                "spending_limit_usd": 5.0, "max_retries": 0, "timeout_seconds": 5, "cache_enabled": False,
                "providers": {
                    "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "strategist": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "reviewer": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                },
            })
            orig_key = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-dummy-key"
            try:
                detailed_strat = (
                    "Historical observed comparison in scope_329 (not a randomized A/B test): ad_67 ($1007.36 spend, "
                    "384 fulfilled orders, $2.62 historical CPO, 8.0% stock_related_cancellation_rate at the <=8.0% cap) "
                    "outperformed ad_68 ($1007.36 spend, 304 orders, $3.31 CPO, 6.0% cancellation). Scope scope_330 is ineligible. "
                    "Proposed new allocation: $145 to ad_67 in scope_329, leaving $0 unallocated. Historical results do not guarantee future performance."
                )
                def good_llm(m: str, p: str, s: str) -> tuple[str, int, int]:
                    if "source_ids" in p:
                        return ('{"secondary_metric":"stock_related_cancellation_rate","secondary_operator":"<=","secondary_limit_pct":8.0}', 50, 10)
                    if "code_checks" in p:
                        return ('{"verdict":"PASS","problems":[]}', 50, 10)
                    return (detailed_strat, 100, 40)

                pm._dispatch_gemini = good_llm  # type: ignore[method-assign]
                p_llm = DecisionPipeline(WORKSPACE_ROOT, self.evidence, pm)
                tr_ok = p_llm.analyze_case_with_ai(self.requests["case_38"], include_parser=True, include_reviewer=True)
                self.assertFalse(tr_ok["case_failed"])
                self.assertIn("ad_68 ($1007.36 spend, 304 orders, $3.31 CPO, 6.0% cancellation)", tr_ok["decision"]["rationale"])

                # Failed strategist validation must NOT silently revert to a clean PASS generic rationale
                def bad_strat(m: str, p: str, s: str) -> tuple[str, int, int]:
                    if "source_ids" in p:
                        return ('{"secondary_metric":"stock_related_cancellation_rate"}', 50, 10)
                    if "code_checks" in p:
                        return ('{"verdict":"FAIL","problems":["Omitted ad_68 comparison"]}', 50, 10)
                    return (incomplete_rat, 60, 20)

                pm._dispatch_gemini = bad_strat  # type: ignore[method-assign]
                tr_bad = p_llm.analyze_case_with_ai(self.requests["case_38"], include_parser=True, include_reviewer=True)
                self.assertTrue(tr_bad["case_failed"])
                self.assertFalse(tr_bad["validation"]["passed"])
                self.assertTrue(tr_bad["decision"]["rationale"].startswith("[VALIDATION FAILED:"))
            finally:
                if orig_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = orig_key

        # 4. Problem 5: sample run writes temporary sample file without touching output.csv & run_sample_evaluation checks exact sample rows
        out_root = WORKSPACE_ROOT / "output.csv"
        mtime_before = out_root.stat().st_mtime if out_root.exists() else None
        sample_summary = pipe.run_all(limit=5, use_llm=False)
        self.assertEqual(sample_summary["run_mode"], "sample")
        self.assertEqual(sample_summary["total_processed"], 5)
        self.assertTrue(sample_summary["wrote_output_csv"])
        sample_path = Path(sample_summary["sample_csv_path"])
        self.assertNotEqual(sample_path.resolve(), out_root.resolve())
        self.assertTrue(sample_path.exists())
        if mtime_before is not None:
            self.assertEqual(out_root.stat().st_mtime, mtime_before)
        s_eval = run_sample_evaluation(WORKSPACE_ROOT, sample_path)
        self.assertEqual(s_eval["run_mode"], "sample")
        self.assertEqual(s_eval["evaluation"]["checked_rows"], 5)
        self.assertEqual(s_eval["evaluation"]["pass_count"], 5)
        self.assertTrue(s_eval["evaluation"]["passed"])
        sample_path.unlink(missing_ok=True)

        # 5. Problem 5 HTTP parity: /api/pipeline/run (sample) -> /api/output-preview -> /api/evaluate must all reflect exact sample rows
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from backend.server import AppState, make_handler

        state = AppState(WORKSPACE_ROOT)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req_run = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/pipeline/run",
                data=json.dumps({"limit": 5, "use_llm": False, "sync": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_run, timeout=15) as resp:
                run_body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(run_body["run_mode"], "sample")
            self.assertEqual(run_body["total_processed"], 5)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/output-preview?limit=20", timeout=10) as resp:
                prev_body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(prev_body["total_rows"], 5)
            self.assertEqual(prev_body["run_mode"], "sample")
            self.assertEqual(prev_body["file_name"], "sample_output_5.csv")

            req_eval = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/evaluate",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_eval, timeout=15) as resp:
                eval_body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(eval_body["run_mode"], "sample")
            self.assertEqual(eval_body["evaluated_file_name"], "sample_output_5.csv")
            self.assertEqual(eval_body["evaluation"]["checked_rows"], 5)
            self.assertEqual(eval_body["evaluation"]["pass_count"], 5)
        finally:
            srv.shutdown()
            srv.server_close()
            (WORKSPACE_ROOT / "cache" / "sample_output_5.csv").unlink(missing_ok=True)

    def test_case_297_ad_scope_breakdown_and_gemini_429_quota_handling(self) -> None:
        """Verify case_297 ad x scope breakdown with scope_832 max_spend_usd=0.0 cap, 4-cell comparisons, and Gemini 429 quota handling."""
        pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence)
        req297 = self.requests["case_297"]
        p297 = parse_request_row(req297)
        ev297 = self.evidence.get_case_evidence("case_297", p297.as_of)
        res297 = pipe.evaluate_single_case(req297, use_llm=False)
        self.assertFalse(res297["case_failed"])
        dec297 = res297["decision"]

        # Verify raw scope caps/eligibility & exact 4 ad x scope metrics
        scopes_map = {s["scope_id"]: s for s in ev297["scopes"]}
        self.assertEqual(scopes_map["scope_831"]["eligible"], 1)
        self.assertEqual(scopes_map["scope_831"]["max_spend_usd"], 160.0)
        self.assertEqual(scopes_map["scope_832"]["eligible"], 1)
        self.assertEqual(scopes_map["scope_832"]["max_spend_usd"], 0.0)
        self.assertEqual(scopes_map["scope_833"]["eligible"], 0)

        by_pair = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in dec297["decision_metrics"]}
        self.assertEqual(by_pair[("ad_127", "scope_831")]["qualifying_outcomes"], 238)
        self.assertEqual(by_pair[("ad_127", "scope_831")]["primary"]["value"], 6.28)
        self.assertEqual(by_pair[("ad_127", "scope_831")]["secondary"]["value"], 8.21)
        self.assertEqual(by_pair[("ad_127", "scope_832")]["qualifying_outcomes"], 112)
        self.assertEqual(by_pair[("ad_127", "scope_832")]["primary"]["value"], 13.34)
        self.assertEqual(by_pair[("ad_127", "scope_832")]["secondary"]["value"], 6.94)
        self.assertEqual(by_pair[("ad_128", "scope_832")]["qualifying_outcomes"], 294)
        self.assertEqual(by_pair[("ad_128", "scope_832")]["primary"]["value"], 5.08)
        self.assertEqual(by_pair[("ad_128", "scope_832")]["secondary"]["value"], 8.33)
        self.assertEqual(by_pair[("ad_128", "scope_831")]["qualifying_outcomes"], 126)
        self.assertEqual(by_pair[("ad_128", "scope_831")]["primary"]["value"], 11.86)
        self.assertEqual(by_pair[("ad_128", "scope_831")]["secondary"]["value"], 7.14)

        # Because scope_832 has max_spend_usd=0.0 and scope_833 has eligible=0, ad_127@scope_831 earns $160
        self.assertEqual(dec297["allocations"], [{"ad_variant_id": "ad_127", "scope": {"scope_id": "scope_831"}, "allocation_usd": 160}])
        self.assertEqual(float(dec297["unallocated_budget_usd"]), 0.0)
        bd = dec297["breakdown_analysis"]
        self.assertTrue(bd["best_blocked_by_zero_cap"])
        self.assertEqual(bd["unconstrained_best"]["ad_variant_id"], "ad_128")
        self.assertEqual(bd["unconstrained_best"]["scope_id"], "scope_832")
        self.assertEqual(bd["fundable_best"]["ad_variant_id"], "ad_127")
        self.assertEqual(bd["fundable_best"]["scope_id"], "scope_831")

        # Verify comparisons_json has all 4 eligible ad x scope arms + evidence_refs_json covers all deliveries & scopes
        comp = dec297["comparisons"][0]
        self.assertEqual(set(comp["arms"]), {"ad_127@scope_831", "ad_128@scope_831", "ad_127@scope_832", "ad_128@scope_832"})
        ref_ids = {r["source_id"] for r in dec297["evidence_refs"]}
        for expected_ref in ("scope_831", "scope_832", "scope_833", "delivery_1592", "delivery_1593", "delivery_1594", "delivery_1595"):
            self.assertIn(expected_ref, ref_ids)
        self.assertIn("scope_832", dec297["rationale"])
        self.assertIn("max_spend_usd=$0.0", dec297["rationale"])

        # Omitting scope_832 zero-cap explanation fails validation
        bad_no_cap = "Proposed new allocation: ad_127 in scope_831 ($160) vs ad_128 ($11.86 CPO), 8.21% <= 10.0%, leaving $0 unallocated. Historical results do not guarantee future performance."
        v_missing_cap = validate_decision_and_stages(p297, ev297, dec297, bad_no_cap)
        self.assertFalse(v_missing_cap["passed"])
        self.assertTrue(any("scope_832" in e for e in v_missing_cap["errors"]))

        # Verify simulated 429 daily quota extraction, cooldown stopping repeated calls, HTTP /analyze error surfacing, manual retry, and verified alternative model
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from backend.server import AppState, make_handler

        with tempfile.TemporaryDirectory() as td:
            pm = ProviderManager(Path(td), config={
                "spending_limit_usd": 5.0,
                "max_retries": 2,
                "timeout_seconds": 5,
                "cache_enabled": True,
                "providers": {
                    "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "strategist": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "reviewer": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                },
            })
            orig_key = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-dummy-key"
            try:
                dispatch_count = 0

                def quota_429_err(m: str, p: str, s: str) -> tuple[str, int, int]:
                    nonlocal dispatch_count
                    dispatch_count += 1
                    raise RuntimeError(
                        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded for metric: "
                        "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 500, "
                        "model: gemini-3.5-flash-lite. Please retry in 1h9m0.0s.', 'status': 'RESOURCE_EXHAUSTED', "
                        "'details': [{'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': "
                        "'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaDimensions': "
                        "{'model': 'gemini-3.5-flash-lite'}, 'quotaValue': '500'}]}, {'retryDelay': '4140s'}]}}"
                    )

                pm._dispatch_gemini = quota_429_err  # type: ignore[method-assign]
                p_sim = DecisionPipeline(WORKSPACE_ROOT, self.evidence, pm)
                r_429 = p_sim.analyze_case_with_ai(req297, include_parser=True, include_reviewer=True)
                # Daily quota stops retries immediately AND blocks strategist/reviewer without wasting calls!
                self.assertEqual(dispatch_count, 1)
                self.assertTrue(r_429["case_failed"])
                self.assertFalse(r_429["evidence_verified"])
                self.assertFalse(r_429["validation"]["passed"])
                self.assertTrue(r_429["ai_stages"]["parser"]["quota_exhausted"])
                self.assertEqual(r_429["ai_stages"]["parser"]["quota"]["quota_limit"], 500)
                self.assertEqual(r_429["ai_stages"]["parser"]["quota"]["retry_delay_text"], "1h 9m")
                self.assertFalse(r_429["ai_stages"]["strategist"]["ok"])
                self.assertEqual(r_429["ai_stages"]["reviewer"]["verdict"], "FAIL")
                self.assertFalse(r_429["ai_stages"]["reviewer"]["ok"])
                self.assertIn("by_stage", r_429["usage"])
                self.assertGreaterEqual(r_429["usage"]["quota_exhausted_calls"], 1)

                # HTTP /api/requests/case_297/analyze reports failed stages & quota details cleanly, and force_retry resets cooldown
                state = AppState(WORKSPACE_ROOT)
                state.providers = pm
                state.pipeline = DecisionPipeline(WORKSPACE_ROOT, self.evidence, pm)
                srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    req_a = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/requests/case_297/analyze",
                        data=json.dumps({"include_parser": True, "include_reviewer": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_a, timeout=10) as resp:
                        body_429 = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(body_429["case_failed"])
                    self.assertFalse(body_429["evidence_verified"])
                    self.assertTrue(body_429["ai_stages"]["strategist"]["quota_exhausted"])
                    self.assertEqual(dispatch_count, 1)  # Blocked in cooldown without extra API hit!

                    # After quota reset, switch mock to healthy response and trigger manual force_retry=True
                    def healthy_reply(m: str, p: str, s: str) -> tuple[str, int, int]:
                        nonlocal dispatch_count
                        dispatch_count += 1
                        if p == "Reply with exact text: OK":
                            return ("OK", 6, 1)
                        if "source_ids" in p:
                            return ('{"secondary_metric":"featured_bar_substitution_rate","secondary_operator":"<=","secondary_limit_pct":10.0}', 80, 20)
                        if "code_checks" in p:
                            return ('{"verdict":"PASS","problems":[]}', 100, 12)
                        return (dec297["rationale"], 150, 50)

                    pm._dispatch_gemini = healthy_reply  # type: ignore[method-assign]
                    req_retry = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/requests/case_297/analyze",
                        data=json.dumps({"include_parser": True, "include_reviewer": True, "force_retry": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_retry, timeout=10) as resp:
                        body_ok = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(body_ok["case_failed"])
                    self.assertTrue(body_ok["evidence_verified"])
                    self.assertEqual(body_ok["ai_stages"]["reviewer"]["verdict"], "PASS")
                    self.assertGreater(dispatch_count, 1)

                    # Verify alternative_model is only used if verified via test_connection
                    pm.update_config({
                        "providers": {
                            "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "alternative_model": "gemini-3.8-flash", "enabled": True},
                        }
                    })
                    def primary_429_alt_ok(m: str, p: str, s: str) -> tuple[str, int, int]:
                        if m == "gemini-3.5-flash-lite":
                            raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier retryDelay: 4140s")
                        if p == "Reply with exact text: OK":
                            return ("OK", 6, 1)
                        return ('{"secondary_metric":"featured_bar_substitution_rate"}', 60, 15)

                    pm.config["cache_enabled"] = False
                    pm._dispatch_gemini = primary_429_alt_ok  # type: ignore[method-assign]
                    alt_res = pm.call_role("parser", json.dumps({"source_ids": {}}))
                    self.assertTrue(alt_res["ok"])
                    self.assertEqual(alt_res["model"], "gemini-3.8-flash")
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                if orig_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = orig_key

    def test_background_jobs_disconnect_429_and_resume(self) -> None:
        """Verify background job endpoints, socket-disconnect survival, Gemini 429 pause preservation, and checkpoint resume."""
        import http.client
        import shutil
        import threading
        import time
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from backend.pipeline import PipelineJobManager
        from backend.server import AppState, make_handler

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pm = ProviderManager(td_path / "cfg", config={
                "spending_limit_usd": 5.0,
                "max_retries": 0,
                "timeout_seconds": 5,
                "cache_enabled": False,
                "providers": {
                    "parser": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "strategist": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                    "reviewer": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "enabled": True},
                },
            })
            state = AppState(WORKSPACE_ROOT)
            state.providers = pm
            state.pipeline = DecisionPipeline(WORKSPACE_ROOT, self.evidence, providers=pm)
            jobs_dir = td_path / "jobs"
            state.jobs = PipelineJobManager(WORKSPACE_ROOT, state.pipeline, jobs_dir=jobs_dir, on_job_promoted=state._on_job_promoted)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            orig_key = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-job-key"
            created_sample_files: list[Path] = []
            root_csv = WORKSPACE_ROOT / "output.csv"
            root_csv_before = root_csv.read_bytes() if root_csv.exists() else None
            try:
                def post_json(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))

                def get_json(path: str) -> dict[str, Any]:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=15) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def poll_done(job_id: str, timeout: float = 20.0) -> dict[str, Any]:
                    deadline = time.time() + timeout
                    while time.time() < deadline:
                        j = get_json(f"/api/pipeline/jobs/{job_id}")
                        if j["status"] not in {"queued", "running"}:
                            return j
                        time.sleep(0.05)
                    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")

                # 1. Single-case background job returns 202 and completes
                status1, start1 = post_json("/api/pipeline/run", {"limit": 1, "use_llm": False})
                self.assertEqual(status1, 202)
                self.assertTrue(start1["async"])
                created_sample_files.append(WORKSPACE_ROOT / "cache" / "sample_output_1.csv")
                done1 = poll_done(start1["job_id"])
                self.assertEqual(done1["status"], "completed")
                self.assertEqual(done1["completed"], 1)
                self.assertEqual(done1["failed"], 0)
                self.assertEqual(done1["pending"], 0)

                # 2. Simulated client disconnect right after sending POST must NOT cancel backend job (5 cases)
                body5 = json.dumps({"limit": 5, "use_llm": False})
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", "/api/pipeline/run", body=body5, headers={"Content-Type": "application/json"})
                resp_disconn = conn.getresponse()
                start5 = json.loads(resp_disconn.read().decode("utf-8"))
                conn.close()  # Drop HTTP connection immediately
                created_sample_files.append(WORKSPACE_ROOT / "cache" / "sample_output_5.csv")
                done5 = poll_done(start5["job_id"])
                self.assertEqual(done5["status"], "completed")
                self.assertEqual(done5["completed"], 5)
                self.assertEqual(done5["failed"], 0)

                # 3. 20-case background job + separate evaluator execution + sample CSV export verification
                status20, start20 = post_json("/api/pipeline/run", {"limit": 20, "use_llm": False})
                self.assertEqual(status20, 202)
                created_sample_files.append(WORKSPACE_ROOT / "cache" / "sample_output_20.csv")
                done20 = poll_done(start20["job_id"], timeout=30.0)
                self.assertEqual(done20["status"], "completed")
                self.assertEqual(done20["completed"], 20)
                self.assertEqual(done20["failed"], 0)
                self.assertIn("separate", done20["evaluation_status"])

                ev_status, ev_body = post_json("/api/evaluate", {"use_llm_judge": False})
                self.assertEqual(ev_status, 200)
                self.assertEqual(ev_body["evaluated_file_name"], "sample_output_20.csv")
                self.assertEqual(ev_body["evaluation"]["checked_rows"], 20)
                self.assertEqual(ev_body["evaluation"]["pass_count"], 20)
                self.assertEqual(ev_body["evaluation"]["fail_count"], 0)
                self.assertTrue(ev_body["all_planted_detected"])
                self.assertIn("unsupported_causal_claim", [p["test"] for p in ev_body["planted_error_tests"]])
                self.assertEqual(ev_body["stage_status_summary"]["total_cases"], 20)
                self.assertIn("strategist_status", ev_body["verdicts"][0])
                self.assertIn("reviewer_status", ev_body["verdicts"][0])

                # Sample CSV export endpoint returns no-cache headers & exact 20 rows
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export/output.csv?target=sample", timeout=10) as exp_resp:
                    self.assertIn("no-store", exp_resp.headers.get("Cache-Control", ""))
                    self.assertEqual(exp_resp.headers.get("X-Output-Rows"), "20")
                    exp_rows = list(csv.DictReader(exp_resp.read().decode("utf-8").splitlines()))
                self.assertEqual(len(exp_rows), 20)
                self.assertEqual(len({r["case_id"] for r in exp_rows}), 20)

                # Verify full export also returns 200 + no-store for existing verified 500-row output.csv
                if root_csv.exists():
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export/output.csv", timeout=10) as full_exp:
                        self.assertIn("no-store", full_exp.headers.get("Cache-Control", ""))
                        self.assertEqual(full_exp.headers.get("X-Output-Rows"), "500")

                # Concurrent job prevention (409 Conflict) using a gated slow worker
                gate = threading.Event()
                orig_eval = state.pipeline.evaluate_single_case

                def slow_eval(row: dict[str, Any], use_llm: bool = False) -> dict[str, Any]:
                    gate.wait(timeout=2.0)
                    return orig_eval(row, use_llm=use_llm)

                state.pipeline.evaluate_single_case = slow_eval  # type: ignore[method-assign]
                try:
                    c_status, c_job = post_json("/api/pipeline/run", {"limit": 1, "use_llm": False})
                    self.assertEqual(c_status, 202)
                    try:
                        post_json("/api/pipeline/run", {"limit": 1, "use_llm": False})
                        self.fail("Expected HTTP 409 when starting a concurrent pipeline job")
                    except urllib.error.HTTPError as exc:
                        self.assertEqual(exc.code, 409)
                        conflict_body = json.loads(exc.read().decode("utf-8"))
                        self.assertEqual(conflict_body["active_job"]["job_id"], c_job["job_id"])
                    finally:
                        gate.set()
                        poll_done(c_job["job_id"], timeout=10.0)
                finally:
                    state.pipeline.evaluate_single_case = orig_eval  # type: ignore[method-assign]

                # 3. Simulated Gemini 429 on 3rd case -> paused_quota preserves 2 completed checkpoints -> resume finishes remaining 3 without re-running first 2
                call_log: list[str] = []
                quota_active = {"flag": True}

                def fake_dispatch(m: str, prompt: str, system_prompt: str) -> tuple[str, int, int]:
                    if "Extract key constraints" in system_prompt:
                        stage = "parser"
                    elif "senior campaign analyst" in system_prompt:
                        stage = "strategist"
                    else:
                        stage = "reviewer"
                    call_log.append(stage)
                    if stage == "parser" and quota_active["flag"]:
                        parser_calls = sum(1 for s in call_log if s == "parser")
                        if parser_calls >= 3:
                            raise RuntimeError(
                                "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier retryDelay: 3600s"
                            )
                    if stage == "parser":
                        return (
                            json.dumps({
                                "objective": "cost_per_outcome",
                                "secondary_metric": "cancellation_rate",
                                "secondary_operator": "<=",
                                "secondary_limit": 8.0,
                            }),
                            40,
                            20,
                        )
                    if stage == "strategist":
                        pdata = json.loads(prompt)
                        cid_s = pdata["case_id"]
                        req_s = self.requests[cid_s]
                        p_s = parse_request_row(req_s)
                        ev_s = self.evidence.get_case_evidence(cid_s, p_s.as_of)
                        det_s = build_evidenced_decision(p_s, ev_s)
                        return (det_s["rationale"], 90, 30)
                    return ('{"verdict": "PASS", "problems": []}', 60, 15)

                pm._dispatch_gemini = fake_dispatch  # type: ignore[method-assign]
                target_3 = [r["case_id"] for r in self.evidence.fetch_all_requests()[:5]]
                status429, start429 = post_json("/api/pipeline/run", {"case_ids": target_3, "use_llm": True, "max_workers": 1})
                self.assertEqual(status429, 202)
                paused = poll_done(start429["job_id"])
                self.assertEqual(paused["status"], "paused_quota")
                self.assertEqual(paused["completed"], 2)
                self.assertGreaterEqual(paused["failed"], 1)
                self.assertIsNotNone(paused["atomic_promote_blocked_reason"])
                self.assertIsNone(paused["output_csv_path"])

                # Now simulate quota reset & resume: must run ONLY the remaining 3 cases (parser called 3 times, not 5)
                calls_before_resume = len(call_log)
                quota_active["flag"] = False
                res_status, _ = post_json(f"/api/pipeline/jobs/{start429['job_id']}/resume", {"clear_quota": True})
                self.assertEqual(res_status, 200)
                resumed = poll_done(start429["job_id"])
                self.assertEqual(resumed["status"], "completed")
                self.assertEqual(resumed["completed"], 5)
                self.assertEqual(resumed["failed"], 0)
                self.assertEqual(resumed["pending"], 0)
                resumed_calls = call_log[calls_before_resume:]
                self.assertEqual(sum(1 for s in resumed_calls if s == "parser"), 3)
                created_sample_files.append(WORKSPACE_ROOT / "cache" / "sample_output_5.csv")
                root_csv_after = root_csv.read_bytes() if root_csv.exists() else None
                self.assertEqual(root_csv_before, root_csv_after)
            finally:
                if orig_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = orig_key
                srv.shutdown()
                srv.server_close()
                for sf in created_sample_files:
                    sf.unlink(missing_ok=True)

    def test_case_55_empty_referenced_deliveries_and_reviewer_guard(self) -> None:
        """Verify case_55 has empty referenced_deliveries_analysis, $60 cap/retest allocation, and reviewer prompt guards empty arrays."""
        pipe = DecisionPipeline(WORKSPACE_ROOT, self.evidence)
        req55 = self.requests["case_55"]
        res55 = pipe.evaluate_single_case(req55, use_llm=False)
        self.assertFalse(res55["case_failed"])
        dec55 = res55["decision"]
        self.assertEqual(dec55["referenced_deliveries_analysis"], [])
        self.assertEqual(dec55["allocations"], [{"ad_variant_id": "ad_47", "scope": {"scope_id": "scope_338"}, "allocation_usd": 60}])
        self.assertEqual(float(dec55["unallocated_budget_usd"]), 60.0)
        # Verify reviewer prompt in pipeline.py explicitly prevents failing on empty referenced_deliveries_analysis
        src = (WORKSPACE_ROOT / "code" / "backend" / "pipeline.py").read_text(encoding="utf-8")
        self.assertIn("NEVER fail for it being empty", src)

    def test_calculators(self) -> None:
        self.assertTrue(check_secondary_guardrail(8.0, "<=", 8.0))
        self.assertFalse(check_secondary_guardrail(8.1, "<=", 8.0))
        self.assertTrue(check_secondary_guardrail(88.5, ">=", 88.0))
        self.assertEqual(compute_block_projection(135.0, 50.0, 4.0, round_down=True), 10)
        self.assertEqual(compute_net_value(10, 25.0, 0.55, 135.0), 109.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
