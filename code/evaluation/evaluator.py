"""Independent verification & planted-error evaluator for output.csv."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

from backend.calculators import build_evidenced_decision
from backend.evidence import EvidenceStore
from backend.parser import parse_request_row
from backend.pipeline import (
    FALSE_MISSING_PATTERNS,
    OUTPUT_COLUMNS,
    check_task_coverage,
    has_future_guarantee_claim,
    missing_historical_forecast_distinction,
    validate_causal_and_scope_claims,
)
from backend.providers import ProviderManager


JSON_COLS: tuple[str, ...] = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def evaluate_csv_bytes(
    csv_bytes: bytes,
    requests_by_id: dict[str, dict[str, Any]],
    evidence_store: EvidenceStore | None = None,
) -> dict[str, Any]:
    """Verify output.csv content independently against contract, schema, & invariants."""
    errors: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []

    if b"\r\n" in csv_bytes:
        errors.append({"case_id": "__file__", "check": "line_endings", "detail": "Found CRLF; LF required."})

    try:
        text = csv_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {
            "passed": False,
            "errors": [{"case_id": "__file__", "check": "utf8", "detail": str(exc)}],
            "verdicts": [],
            "checked_rows": 0,
        }

    reader = csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
        errors.append(
            {
                "case_id": "__file__",
                "check": "columns",
                "detail": f"Expected {list(OUTPUT_COLUMNS)}, got {reader.fieldnames}",
            }
        )
        return {
            "passed": False,
            "errors": errors,
            "verdicts": [],
            "checked_rows": 0,
        }

    rows = list(reader)
    if len(rows) != len(requests_by_id):
        errors.append(
            {
                "case_id": "__file__",
                "check": "row_count",
                "detail": f"Expected {len(requests_by_id)} rows, got {len(rows)}",
            }
        )

    seen_ids: set[str] = set()
    for row in rows:
        cid = row["case_id"]
        if cid in seen_ids:
            errors.append({"case_id": cid, "check": "duplicate_case_id", "detail": f"Duplicate case_id: {cid}"})
            verdicts.append({"case_id": cid, "verdict": "FAIL", "reason": f"Duplicate case_id: {cid}"})
            continue
        seen_ids.add(cid)
        row_errors: list[str] = []

        if cid not in requests_by_id:
            row_errors.append(f"Unknown case_id: {cid}")
            verdicts.append({"case_id": cid, "verdict": "FAIL", "reason": "; ".join(row_errors)})
            errors.append({"case_id": cid, "check": "case_id", "detail": row_errors[-1]})
            continue

        req = requests_by_id[cid]
        parsed = parse_request_row(req)

        parsed_json: dict[str, list[dict[str, Any]]] = {}
        for col in JSON_COLS:
            raw_cell = row[col]
            if "\n" in raw_cell or "\r" in raw_cell:
                row_errors.append(f"{col} contains newline")
            try:
                val = json.loads(raw_cell)
                if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                    row_errors.append(f"{col} must be a JSON array of objects")
                else:
                    parsed_json[col] = val
            except json.JSONDecodeError as exc:
                row_errors.append(f"{col} invalid JSON: {exc}")

        try:
            unalloc = float(row["unallocated_budget_usd"])
        except (ValueError, TypeError):
            unalloc = -1.0
            row_errors.append("unallocated_budget_usd is not numeric")

        if not row_errors:
            allocs = parsed_json["allocations_json"]
            for a in allocs:
                if "ad_variant_id" not in a or "scope" not in a or "allocation_usd" not in a:
                    row_errors.append("allocations_json entry missing ad_variant_id/scope/allocation_usd")
                    break
            alloc_sum = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocs), 2)
            budget = float(req["budget_usd"])
            if abs((alloc_sum + unalloc) - budget) > 0.02:
                row_errors.append(
                    f"Budget mismatch: alloc({alloc_sum}) + unallocated({unalloc}) != budget({budget})"
                )
            if unalloc < -0.01:
                row_errors.append(f"Negative unallocated_budget_usd: {unalloc}")

            if not parsed_json["evidence_refs_json"]:
                row_errors.append("Missing evidence_refs_json citations")
            else:
                for ref in parsed_json["evidence_refs_json"]:
                    if "source_id" not in ref or "detail" not in ref:
                        row_errors.append("evidence_refs_json entry missing source_id or detail")
                        break

            # Verify no duplicate arm IDs in comparisons_json
            for comp in parsed_json["comparisons_json"]:
                arms = comp.get("arms")
                if isinstance(arms, list) and len(arms) != len(set(arms)):
                    row_errors.append(
                        f"Duplicate arm IDs in comparisons_json ({comp.get('comparison_id')}): {arms}"
                    )
                    break

            # Verify secondary guardrails on every funded allocation & non-empty comparisons for multiple alternatives
            dms = parsed_json["decision_metrics_json"]
            for a in allocs:
                aid = a.get("ad_variant_id")
                sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
                matching = [
                    d for d in dms
                    if d.get("ad_variant_id") == aid and (d.get("scope") or {}).get("scope_id") == sid
                ]
                if matching and not any(
                    (d.get("primary") or {}).get("status") == "confirmed"
                    and (d.get("secondary") or {}).get("status") == "confirmed"
                    and (d.get("secondary") or {}).get("meets_limit") is True
                    for d in matching
                ):
                    row_errors.append(
                        f"Allocation {aid} in {sid} does not have confirmed primary and passing secondary guardrail"
                    )
                    break

            dm_pairs = {
                (d.get("ad_variant_id"), (d.get("scope") or {}).get("scope_id"))
                for d in dms
                if isinstance(d.get("scope"), dict)
            }
            if len(dm_pairs) >= 2 and not parsed_json["comparisons_json"]:
                row_errors.append("Missing comparisons_json despite multiple evaluated alternatives")

            # Enforce active shared_cap limit
            if parsed.shared_cap and parsed.shared_cap.get("active_cap_usd") is not None:
                sc_cap = float(parsed.shared_cap["active_cap_usd"])
                sc_ads = set(parsed.shared_cap.get("covered_ads") or [])
                sc_spend = round(
                    sum(float(a.get("allocation_usd") or 0.0) for a in allocs if a.get("ad_variant_id") in sc_ads),
                    2,
                )
                if sc_spend > sc_cap + 0.02:
                    row_errors.append(
                        f"Shared cap violated: allocated ${sc_spend} across {sorted(sc_ads)} > active cap ${sc_cap}"
                    )

            # Historical vs forecast check
            rat_text = row["rationale"] or ""
            rat_low = rat_text.lower()
            if has_future_guarantee_claim(rat_text):
                row_errors.append("Rationale presents historical performance as guaranteed future returns")
            hist_dist_err = missing_historical_forecast_distinction(parsed, dms, allocs, rat_text)
            if hist_dist_err:
                row_errors.append(hist_dist_err)

            # Non-generic check on analytical A/B & causal groups
            if parsed.primary_group_label in ("Causal Creative Claim Isolation", "A/B Report Transferability"):
                if re.match(
                    r"^Funded .+ based on settled \d{4}-\d{2}-\d{2} evidence satisfying .+ leaving \$\d+(?:\.\d+)? unallocated\.$",
                    rat_text.strip(),
                ):
                    row_errors.append(f"Generic allocation rationale fails to answer {parsed.primary_group_label} question")

            # Verify zero-allocation rationale consistency against decision_metrics_json
            if not allocs and dms:
                if "no eligible campaign placements met " in rat_low:
                    if any(
                        (dm.get("secondary") or {}).get("meets_limit") is True
                        and (dm.get("primary") or {}).get("status") == "confirmed"
                        for dm in dms
                    ):
                        row_errors.append(
                            "Rationale claims guardrail failure while decision_metrics_json shows placements passing the secondary guardrail"
                        )

            # Verify SQL scope eligibility, campaign ad_source, caps, ab_tests coverage, and missing-data claims
            if evidence_store is not None:
                ev = evidence_store.get_case_evidence(cid, parsed.as_of)
                if ev["row_counts"].get("deliveries", 0) > 0 and FALSE_MISSING_PATTERNS.search(row["rationale"] or ""):
                    row_errors.append("Rationale claims data is missing when SQL deliveries exist")

                scopes_by_id = {s["scope_id"]: s for s in ev.get("scopes", [])}
                ads_by_id = {a["ad_id"]: a for a in ev.get("ads", [])}
                limits_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
                for lim in sorted(
                    ev.get("ad_limits", []),
                    key=lambda x: (str(x.get("effective_on") or ""), str(x.get("reported_on") or ""), str(x.get("limit_id") or "")),
                ):
                    limits_by_pair[(lim["scope_id"], lim["ad_id"])] = lim

                scope_spend: dict[str, float] = {}
                for a in allocs:
                    ad_id = a.get("ad_variant_id")
                    scope_obj = a.get("scope")
                    sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
                    amt = float(a.get("allocation_usd") or 0.0)
                    if not isinstance(sid, str) or not sid:
                        row_errors.append(f"Allocation targets ineligible or missing scope: {sid}")
                        break
                    if not isinstance(ad_id, str) or not ad_id:
                        row_errors.append(f"Allocation targets non-campaign or missing ad: {ad_id}")
                        break
                    sc = scopes_by_id.get(sid)
                    ad_rec = ads_by_id.get(ad_id)
                    if sc is None or str(sc.get("eligible")) not in ("1", "True", "true"):
                        row_errors.append(f"Allocation targets ineligible or missing scope: {sid}")
                        break
                    if ad_rec is None or ad_rec.get("ad_source") != "campaign":
                        row_errors.append(f"Allocation targets non-campaign or missing ad: {ad_id}")
                        break
                    scope_spend[sid] = round(scope_spend.get(sid, 0.0) + amt, 2)
                    if sc.get("max_spend_usd") is not None and scope_spend[sid] > float(sc["max_spend_usd"]) + 0.02:
                        row_errors.append(f"Scope {sid} allocation {scope_spend[sid]} exceeds max_spend_usd {sc['max_spend_usd']}")
                        break
                    lim = limits_by_pair.get((sid, ad_id))
                    if lim:
                        if lim.get("remaining_capacity") is not None and float(lim["remaining_capacity"]) <= 0 and amt > 0:
                            row_errors.append(f"Allocation {ad_id} in {sid} violates remaining_capacity=0")
                            break
                        if lim.get("max_spend_usd") is not None and amt > float(lim["max_spend_usd"]) + 0.02:
                            row_errors.append(f"Allocation {amt} for {ad_id} in {sid} exceeds ad_limit {lim['max_spend_usd']}")
                            break

                recorded_comp_ids = {ab["comparison_id"] for ab in ev.get("ab_tests", []) if ab.get("comparison_id")}
                if recorded_comp_ids:
                    present_comp_ids = {c.get("comparison_id") for c in parsed_json["comparisons_json"] if c.get("comparison_id")}
                    missing_comp_ids = recorded_comp_ids - present_comp_ids
                    if missing_comp_ids:
                        row_errors.append(f"Missing recorded ab_tests comparison_id(s): {sorted(missing_comp_ids)}")

                valid_source_ids = (
                    {cid, parsed.campaign_id}
                    | {s["scope_id"] for s in ev.get("scopes", [])}
                    | {a["ad_id"] for a in ev.get("ads", [])}
                    | {d["delivery_id"] for d in ev.get("deliveries", [])}
                    | {o["report_id"] for o in ev.get("outcomes", [])}
                    | {s["report_id"] for s in ev.get("secondary_reports", [])}
                    | {l["limit_id"] for l in ev.get("ad_limits", [])}
                    | {ab["comparison_id"] for ab in ev.get("ab_tests", [])}
                    | {v["segment_report_id"] for v in ev.get("video_segment_metrics", [])}
                )
                for ref in parsed_json["evidence_refs_json"]:
                    src_id = ref.get("source_id")
                    if src_id not in valid_source_ids:
                        row_errors.append(f"evidence_refs_json cites unknown source_id: {src_id}")
                        break

                if ev.get("video_segment_metrics") and not parsed_json["creative_recommendations_json"]:
                    row_errors.append("Missing creative_recommendations_json despite video_segment_metrics")

                # Enforce task-specific answer coverage across all 7 question dimensions
                for cov_err in check_task_coverage(parsed, ev, dms, allocs, rat_text):
                    if cov_err not in row_errors:
                        row_errors.append(cov_err)

                # Enforce causal claim boundaries & ineligible scope replication checks independently
                causal_meta = (
                    build_evidenced_decision(parsed, ev).get("causal_analyses", [])
                    if ev.get("ab_tests")
                    else []
                )
                for c_err in validate_causal_and_scope_claims(ev, causal_meta, rat_text):
                    if c_err not in row_errors:
                        row_errors.append(c_err)

                # Validate explicit referenced_deliveries analysis, citations, and funnel vs outcome clarity
                if parsed.referenced_deliveries:
                    if not parsed_json["comparisons_json"]:
                        row_errors.append("Missing comparisons_json despite explicitly referenced delivery_id(s)")
                    ref_src_ids = {ref.get("source_id") for ref in parsed_json["evidence_refs_json"] if ref.get("source_id")}
                    dels_by_id = {d["delivery_id"]: d for d in ev.get("deliveries", []) if d.get("delivery_id")}
                    outs_by_did: dict[str, list[dict[str, Any]]] = {}
                    for o in ev.get("outcomes", []):
                        outs_by_did.setdefault(o["delivery_id"], []).append(o)
                    for ref_did in parsed.referenced_deliveries:
                        if ref_did in dels_by_id:
                            if ref_did not in ref_src_ids:
                                row_errors.append(f"evidence_refs_json missing cited referenced delivery: {ref_did}")
                            if ref_did not in rat_text:
                                row_errors.append(f"Rationale omitted required analysis of referenced delivery {ref_did}")
                            has_stage_out = any(
                                o.get("stage") == "outcome"
                                and o.get("event") == parsed.success_event
                                and o.get("count") is not None
                                and (not o.get("settles_on") or str(o["settles_on"]) <= parsed.as_of)
                                for o in outs_by_did.get(ref_did, [])
                            )
                            if not has_stage_out and re.search(
                                rf"\b{re.escape(ref_did.lower())}\b[^.]{{0,140}}\$[0-9,.]+\s*(?:per\s+(?:qualifying|confirmed|household|order|outcome|cost\s+per\s+outcome)|cpo)\b",
                                rat_low,
                            ) and not re.search(
                                r"\b(no\s+qualifying|unavailable|cannot\s+(?:be\s+)?calculat|not\s+calculat|outbound\s+click|cost\s+per\s+click|cpc)\b",
                                rat_low,
                            ):
                                row_errors.append(
                                    f"Rationale conflates clicks/spend with cost per qualifying outcome for {ref_did}"
                                )

        if not (row["rationale"] or "").strip():
            row_errors.append("Empty rationale")
        elif str(row["rationale"] or "").strip().startswith("[VALIDATION FAILED:"):
            row_errors.append("Strategist rationale failed upstream validation")

        if row_errors:
            for e in row_errors:
                errors.append({"case_id": cid, "check": "row_invariant", "detail": e})
            verdicts.append({"case_id": cid, "verdict": "FAIL", "reason": "; ".join(row_errors)})
        else:
            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": "PASS",
                    "reason": "Schema, budget conservation, citations, and as_of evidence verified.",
                }
            )

    missing_ids = set(requests_by_id.keys()) - seen_ids
    for mid in sorted(missing_ids):
        errors.append({"case_id": mid, "check": "missing_case", "detail": "case_id missing from output.csv"})

    return {
        "passed": len(errors) == 0,
        "checked_rows": len(rows),
        "pass_count": sum(1 for v in verdicts if v["verdict"] == "PASS"),
        "fail_count": sum(1 for v in verdicts if v["verdict"] == "FAIL"),
        "errors": errors,
        "verdicts": verdicts,
    }


def _rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def run_planted_error_tests(
    base_csv_bytes: bytes,
    requests_by_id: dict[str, dict[str, Any]],
    evidence_store: EvidenceStore | None = None,
) -> list[dict[str, Any]]:
    """Inject known defects and prove the evaluator catches each one."""
    text = base_csv_bytes.decode("utf-8")
    lines = text.splitlines()
    tests: list[dict[str, Any]] = []

    crlf_bytes = ("\r\n".join(lines)).encode("utf-8")
    res = evaluate_csv_bytes(crlf_bytes, requests_by_id, evidence_store)
    tests.append({"test": "crlf_line_endings", "detected": not res["passed"], "error_count": len(res["errors"])})

    reader = list(csv.DictReader(io.StringIO(text)))

    bad_json_rows = [dict(r) for r in reader]
    bad_json_rows[0]["allocations_json"] = "{broken_json"
    res2 = evaluate_csv_bytes(_rows_to_csv_bytes(bad_json_rows), requests_by_id, evidence_store)
    tests.append({"test": "invalid_json_cell", "detected": not res2["passed"], "error_count": len(res2["errors"])})

    bad_rows = [dict(r) for r in reader]
    bad_rows[0]["unallocated_budget_usd"] = "999999"
    res3 = evaluate_csv_bytes(_rows_to_csv_bytes(bad_rows), requests_by_id, evidence_store)
    tests.append({"test": "budget_conservation_violation", "detected": not res3["passed"], "error_count": len(res3["errors"])})

    dropped_bytes = ("\n".join(lines[:-1]) + "\n").encode("utf-8")
    res4 = evaluate_csv_bytes(dropped_bytes, requests_by_id, evidence_store)
    tests.append({"test": "missing_row_count", "detected": not res4["passed"], "error_count": len(res4["errors"])})

    dup_arm_rows = [dict(r) for r in reader]
    dup_arm_rows[0]["comparisons_json"] = json.dumps(
        [{"status": "analyzed", "comparison_id": "ab-test_dup", "arms": ["arm_01", "arm_02", "arm_02"], "varied": ["copy"], "held_fixed": ["audience"], "finding": "dup"}]
    )
    res_dup = evaluate_csv_bytes(_rows_to_csv_bytes(dup_arm_rows), requests_by_id, evidence_store)
    tests.append({"test": "duplicate_ab_test_arms", "detected": not res_dup["passed"], "error_count": len(res_dup["errors"])})

    false_guard_rows = [dict(r) for r in reader]
    false_guard_rows[0]["allocations_json"] = "[]"
    false_guard_rows[0]["unallocated_budget_usd"] = str(requests_by_id[false_guard_rows[0]["case_id"]]["budget_usd"])
    false_guard_rows[0]["decision_metrics_json"] = json.dumps(
        [{"ad_variant_id": "ad_x", "scope": {"scope_id": "scope_x"}, "primary": {"name": "net_value", "value": -10.0, "unit": "USD", "status": "confirmed"}, "secondary": {"name": "cancel_rate", "value": 5.0, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 8.0, "meets_limit": True}}]
    )
    false_guard_rows[0]["rationale"] = "No eligible campaign placements met cancel_rate <= 8.0% with settled data."
    res_fg = evaluate_csv_bytes(_rows_to_csv_bytes(false_guard_rows), requests_by_id, evidence_store)
    tests.append({"test": "false_guardrail_failure_rationale", "detected": not res_fg["passed"], "error_count": len(res_fg["errors"])})

    hist_guar_rows = [dict(r) for r in reader]
    hist_guar_rows[0]["rationale"] = (hist_guar_rows[0]["rationale"] or "") + " Historical metrics guarantee identical future returns."
    res_hg = evaluate_csv_bytes(_rows_to_csv_bytes(hist_guar_rows), requests_by_id, evidence_store)
    tests.append({"test": "historical_future_guarantee", "detected": not res_hg["passed"], "error_count": len(res_hg["errors"])})

    missing_comp_rows = [dict(r) for r in reader]
    missing_comp_rows[0]["comparisons_json"] = "[]"
    missing_comp_rows[0]["decision_metrics_json"] = json.dumps([
        {"ad_variant_id": "ad_a", "scope": {"scope_id": "scope_a"}, "primary": {"name": "cost_per_outcome", "value": 5.0, "unit": "USD", "status": "confirmed"}, "secondary": {"name": "r", "value": 3.0, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 8.0, "meets_limit": True}},
        {"ad_variant_id": "ad_b", "scope": {"scope_id": "scope_a"}, "primary": {"name": "cost_per_outcome", "value": 7.0, "unit": "USD", "status": "confirmed"}, "secondary": {"name": "r", "value": 4.0, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 8.0, "meets_limit": True}},
    ])
    res_mc = evaluate_csv_bytes(_rows_to_csv_bytes(missing_comp_rows), requests_by_id, evidence_store)
    tests.append({"test": "missing_comparisons", "detected": not res_mc["passed"], "error_count": len(res_mc["errors"])})

    if evidence_store is not None:
        false_missing_rows = [dict(r) for r in reader]
        false_missing_rows[0]["rationale"] = "Missing companion tables are absent."
        res5 = evaluate_csv_bytes(_rows_to_csv_bytes(false_missing_rows), requests_by_id, evidence_store)
        tests.append({"test": "false_missing_evidence_claim", "detected": not res5["passed"], "error_count": len(res5["errors"])})

        causal_rows = [dict(r) for r in reader]
        causal_rows[0]["rationale"] = (
            (causal_rows[0]["rationale"] or "")
            + " This result causally proves that the entire creative caused all lift and the single edit caused everything."
        )
        res6 = evaluate_csv_bytes(_rows_to_csv_bytes(causal_rows), requests_by_id, evidence_store)
        tests.append({"test": "unsupported_causal_claim", "detected": not res6["passed"], "error_count": len(res6["errors"])})

    return tests


def _evaluate_csv_file(
    workspace_root: Path,
    csv_path: Path,
    requests_by_id: dict[str, dict[str, Any]],
    evidence: EvidenceStore,
    eval_md_path: Path,
    usage_md_path: Path,
    run_mode: str,
) -> dict[str, Any]:
    readiness = evidence.readiness_report()
    csv_bytes = csv_path.read_bytes()

    eval_result = evaluate_csv_bytes(csv_bytes, requests_by_id, evidence)
    planted = run_planted_error_tests(csv_bytes, requests_by_id, evidence)

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    md_lines = [
        f"# {'Sample ' if run_mode == 'sample' else ''}Evaluation Report",
        "",
        f"- **Evaluated File:** `{csv_path.name}` ({run_mode})",
        f"- **Overall Passed:** `{eval_result['passed']}`",
        f"- **Rows Checked:** `{eval_result['checked_rows']}`",
        f"- **Pass Count:** `{eval_result['pass_count']}`",
        f"- **Fail Count:** `{eval_result['fail_count']}`",
        f"- **Companion Evidence Complete:** `{readiness['evidence_complete']}`",
        "",
        "## Planted-Error Self-Tests",
        "",
        "| Test | Detected | Errors Triggered |",
        "| --- | --- | --- |",
    ]
    for pt in planted:
        md_lines.append(f"| `{pt['test']}` | `{pt['detected']}` | `{pt['error_count']}` |")

    md_lines.extend(["", "## Per-Case Verdicts", "", "| case_id | verdict | reason |", "| --- | --- | --- |"])
    for v in eval_result["verdicts"]:
        md_lines.append(f"| `{v['case_id']}` | `{v['verdict']}` | {v['reason']} |")

    eval_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    providers = ProviderManager(workspace_root)
    usage = providers.usage_summary()
    u_lines = [
        "# Usage & Cost Report",
        "",
        f"- **Total Calls:** `{usage['total_calls']}`",
        f"- **Total Input Tokens:** `{usage['total_input_tokens']}`",
        f"- **Total Output Tokens:** `{usage['total_output_tokens']}`",
        f"- **Total Cost (USD):** `${usage['total_cost_usd']:.6f}`",
        f"- **Configured Spending Limit (USD):** `${usage['spending_limit_usd']:.2f}`",
        "",
        "## Per-Model Breakdown",
        "",
    ]
    if usage["by_model"]:
        u_lines.extend(["| Provider:Model | Calls | Cached | Input Tokens | Output Tokens | Cost (USD) |", "| --- | --- | --- | --- | --- | --- |"])
        for k, m in usage["by_model"].items():
            u_lines.append(
                f"| `{k}` | {m['calls']} | {m['cached_calls']} | {m['input_tokens']} | {m['output_tokens']} | ${m['cost_usd']:.6f} |"
            )
    else:
        u_lines.append("No external LLM API calls were made (100% deterministic local execution).")

    usage_md_path.write_text("\n".join(u_lines) + "\n", encoding="utf-8")

    # Distinguish deterministic evaluator verdicts from per-case AI strategist/reviewer trace statuses
    traces_dir = workspace_root / "cache" / "traces"
    stage_summary = {
        "total_cases": len(eval_result["verdicts"]),
        "strategist_ok": 0,
        "strategist_cached": 0,
        "strategist_failed_or_fallback": 0,
        "reviewer_pass": 0,
        "reviewer_fail": 0,
        "deterministic_only": 0,
    }
    for v in eval_result["verdicts"]:
        tf = traces_dir / f"{v['case_id']}.json"
        if tf.exists():
            try:
                tr = json.loads(tf.read_text(encoding="utf-8"))
                ai = tr.get("ai_stages") or {}
                st = ai.get("strategist") or {}
                rv = ai.get("reviewer") or {}
                if not tr.get("llm_used"):
                    v["strategist_status"] = "deterministic"
                    v["reviewer_status"] = "not_run"
                    stage_summary["deterministic_only"] += 1
                else:
                    if st.get("ok"):
                        v["strategist_status"] = "cached" if st.get("cached") else "ok"
                        stage_summary["strategist_ok"] += 1
                        if st.get("cached"):
                            stage_summary["strategist_cached"] += 1
                    else:
                        v["strategist_status"] = "fallback" if tr.get("fallback_used") else "failed"
                        stage_summary["strategist_failed_or_fallback"] += 1
                    rv_verdict = str(rv.get("verdict") or ("PASS" if rv.get("ok") else "FAIL")).upper()
                    v["reviewer_status"] = rv_verdict
                    if rv_verdict == "PASS" and rv.get("ok"):
                        stage_summary["reviewer_pass"] += 1
                    else:
                        stage_summary["reviewer_fail"] += 1
            except Exception:
                v["strategist_status"] = "unknown"
                v["reviewer_status"] = "unknown"
        else:
            v["strategist_status"] = "no_trace"
            v["reviewer_status"] = "no_trace"
            stage_summary["deterministic_only"] += 1

    return {
        "run_mode": run_mode,
        "evaluated_file": str(csv_path),
        "evaluated_file_name": csv_path.name,
        "evaluation": {k: v for k, v in eval_result.items() if k != "verdicts"},
        "stage_status_summary": stage_summary,
        "verdicts": eval_result["verdicts"],
        "verdicts_sample": eval_result["verdicts"][:20],
        "planted_error_tests": planted,
        "all_planted_detected": all(p["detected"] for p in planted),
        "evaluation_md_path": str(eval_md_path),
        "usage_report_md_path": str(usage_md_path),
    }


def run_sample_evaluation(workspace_root: Path, sample_csv_path: Path) -> dict[str, Any]:
    """Evaluate a temporary sample CSV file covering only the case_ids present in that sample."""
    sample_path = Path(sample_csv_path).resolve()
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample CSV does not exist at {sample_path}. Run sample pipeline first.")

    with sample_path.open("r", encoding="utf-8", newline="") as f:
        sample_rows = list(csv.DictReader(f))
    if not sample_rows:
        raise ValueError(f"Sample CSV is empty: {sample_path}")

    sample_ids = {str(r.get("case_id") or "").strip() for r in sample_rows if r.get("case_id")}
    evidence = EvidenceStore(workspace_root)
    all_reqs = {r["case_id"]: r for r in evidence.fetch_all_requests()}
    sample_reqs = {cid: all_reqs[cid] for cid in sample_ids if cid in all_reqs}
    eval_dir = workspace_root / "evaluation"
    return _evaluate_csv_file(
        workspace_root=workspace_root,
        csv_path=sample_path,
        requests_by_id=sample_reqs,
        evidence=evidence,
        eval_md_path=eval_dir / "sample_evaluation.md",
        usage_md_path=eval_dir / "sample_usage_report.md",
        run_mode="sample",
    )


def run_full_evaluation(workspace_root: Path) -> dict[str, Any]:
    """Evaluate workspace output.csv and write evaluation.md & usage_report.md."""
    output_path = workspace_root / "output.csv"
    if not output_path.exists():
        raise FileNotFoundError(f"output.csv does not exist at {output_path}. Run pipeline first.")

    evidence = EvidenceStore(workspace_root)
    requests_by_id = {r["case_id"]: r for r in evidence.fetch_all_requests()}
    eval_dir = workspace_root / "evaluation"
    return _evaluate_csv_file(
        workspace_root=workspace_root,
        csv_path=output_path,
        requests_by_id=requests_by_id,
        evidence=evidence,
        eval_md_path=eval_dir / "evaluation.md",
        usage_md_path=eval_dir / "usage_report.md",
        run_mode="full",
    )
