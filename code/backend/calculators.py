"""Deterministic calculators and evidence-backed allocation engine."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from .parser import ParsedRequest


def check_secondary_guardrail(
    rate_pct: float | None, operator: str, limit_pct: float
) -> bool | None:
    if rate_pct is None:
        return None
    if operator == "<=":
        return rate_pct <= limit_pct + 1e-9
    if operator == ">=":
        return rate_pct >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_cost_per_outcome(spend_usd: float, outcomes: float) -> float | None:
    if outcomes <= 0:
        return None
    return round(spend_usd / outcomes, 2)


def compute_block_projection(
    reservation_price_usd: float,
    historical_spend_usd: float,
    historical_outcomes: float,
    round_down: bool = True,
) -> int | float | None:
    if historical_spend_usd <= 0:
        return None
    raw = reservation_price_usd * (historical_outcomes / historical_spend_usd)
    return math.floor(raw + 1e-9) if round_down else round(raw, 4)


def compute_net_value(
    projected_outcomes: float,
    unit_contribution_usd: float,
    incentive_cost_usd: float | None,
    spend_usd: float,
) -> float:
    net_per_unit = unit_contribution_usd - (incentive_cost_usd or 0.0)
    return round(projected_outcomes * net_per_unit - spend_usd, 2)


def _clean_usd(val: float) -> int | float:
    r = round(float(val), 2)
    return int(r) if abs(r - round(r)) < 1e-9 else r


def _format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        s = max(0, round(ms / 1000))
        return f"{s // 60:02d}:{s % 60:02d}"
    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


def evaluate_inline_fixed_bundles(parsed: ParsedRequest) -> list[dict[str, Any]]:
    """Compute exact option-level metrics for fixed bundle cases (e.g. case_293, case_442)."""
    results: list[dict[str, Any]] = []
    for opt in parsed.fixed_bundle_options:
        legs = opt["legs"]
        total_spend = sum(l["spend_usd"] for l in legs)
        total_orders = sum(l["qualifying_orders"] for l in legs)
        total_installs = sum(l["installs"] for l in legs)
        total_uninstalls = sum(l["uninstalls"] for l in legs)
        combined_rate_pct = (
            round((total_uninstalls / total_installs) * 100.0, 2)
            if total_installs > 0
            else None
        )
        per_market_checks = []
        per_market_ok = True
        for l in legs:
            m_rate = (
                round((l["uninstalls"] / l["installs"]) * 100.0, 2)
                if l["installs"] > 0
                else None
            )
            m_ok = (
                check_secondary_guardrail(
                    m_rate, "<=", parsed.per_market_secondary_cap_pct
                )
                if parsed.per_market_secondary_cap_pct is not None
                else True
            )
            if m_ok is False:
                per_market_ok = False
            per_market_checks.append(
                {
                    "market": l["market"],
                    "ad_id": l["ad_id"],
                    "spend_usd": l["spend_usd"],
                    "qualifying_orders": l["qualifying_orders"],
                    "installs": l["installs"],
                    "uninstalls": l["uninstalls"],
                    "uninstall_rate_pct": m_rate,
                    "per_market_cap_ok": m_ok,
                }
            )

        combined_ok = check_secondary_guardrail(
            combined_rate_pct, parsed.secondary_operator, parsed.secondary_limit_pct
        )
        budget_ok = total_spend <= parsed.budget_usd + 1e-9
        results.append(
            {
                "option_name": opt["option_name"],
                "total_spend_usd": round(total_spend, 2),
                "total_qualifying_orders": total_orders,
                "total_installs": total_installs,
                "total_uninstalls": total_uninstalls,
                "combined_secondary_rate_pct": combined_rate_pct,
                "combined_guardrail_ok": combined_ok,
                "per_market_guardrail_ok": per_market_ok,
                "within_budget": budget_ok,
                "eligible_before_sqlite_caps": bool(
                    combined_ok and per_market_ok and budget_ok
                ),
                "legs": per_market_checks,
            }
        )
    return results


_POSITIVE_RAND_MARKERS = (
    "at random",
    "randomiz",
    "mutually exclusive",
    "disjoint subjects",
    "eligible assignment per subject",
    "preassigned on the same roster",
)

_NON_RAND_OR_CONFOUND_MARKERS = (
    "within each delivery only",
    "no cross-list",
    "overlap",
    "cannot be joined back",
    "never used the first-install",
    "publisher check",
    "is still open",
    "repeat shoppers",
    "unlinked roster",
    "not randomized",
    "non-random",
    "observational",
    "self-selected",
)

_MULTI_CHANGE_RE = re.compile(
    r"\b(both\s+[\w\s,-]+\s+and\s+[\w\s,-]+\s+changed|changed\s+in\s+both|also\s+changed|"
    r"multiple\s+\w+\s+changed|two\s+elements)\b",
    re.IGNORECASE,
)

_REPLICATION_Q_RE = re.compile(
    r"\b(repeat|where could we|carry forward|transfer|other market|other region|"
    r"replicate|another audience|expand)\b",
    re.IGNORECASE,
)


def analyze_ab_comparison_causality(
    comp_id: str,
    arm_summaries: list[dict[str, Any]],
    arms_rows: list[dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    parsed: ParsedRequest,
) -> dict[str, Any]:
    """Derive deterministic causal vs associational boundaries for an A/B comparison."""
    assign_blob = " ".join(str(a.get("assignment_method") or "") for a in arms_rows).lower()
    has_pos_rand = any(m in assign_blob for m in _POSITIVE_RAND_MARKERS)
    has_confounder = any(m in assign_blob for m in _NON_RAND_OR_CONFOUND_MARKERS)
    randomization_documented = has_pos_rand and not has_confounder

    arm_ad_ids = [str(s["ad_id"]) for s in arm_summaries if s.get("ad_id")]
    arm_ads = [ads_by_id[aid] for aid in arm_ad_ids if aid in ads_by_id]
    changed_dims: list[str] = []
    if len({str(a.get("ad_copy") or "").strip() for a in arm_ads}) > 1:
        changed_dims.append("ad copy")
    if len({str(a.get("cta") or "").strip() for a in arm_ads}) > 1:
        changed_dims.append("CTA")
    if len({str(a.get("media_path") or "").strip() for a in arm_ads}) > 1:
        changed_dims.append("creative media")

    changed_texts = [str(a.get("changed_element") or "").strip() for a in arms_rows if a.get("changed_element")]
    changed_blob = " ".join(changed_texts)
    multi_text_match = bool(_MULTI_CHANGE_RE.search(changed_blob))
    multiple_elements_changed = (len(changed_dims) > 1) or multi_text_match

    low_changed = changed_blob.lower()
    if multiple_elements_changed:
        isolated_element = None
        changed_summary = (
            f"multiple elements ({', '.join(changed_dims)})"
            if len(changed_dims) > 1
            else "multiple creative elements"
        )
    elif "opening line" in low_changed or "first sentence" in low_changed:
        isolated_element = "opening line of ad copy"
        changed_summary = "opening line of the ad copy"
    elif "language" in low_changed:
        isolated_element = "ad copy language"
        changed_summary = "ad copy language"
    elif changed_dims == ["CTA"]:
        isolated_element = "call to action (CTA)"
        changed_summary = "call to action (CTA)"
    elif changed_dims == ["creative media"]:
        isolated_element = "creative media"
        changed_summary = "creative media"
    elif changed_dims == ["ad copy"]:
        isolated_element = "ad copy edit"
        changed_summary = "ad copy edit"
    elif "presentation" in low_changed or "playback" in low_changed:
        isolated_element = "creative presentation / playback"
        changed_summary = "creative presentation / playback"
    else:
        isolated_element = changed_texts[-1][:120] if changed_texts else "variant assignment"
        changed_summary = isolated_element

    held_fixed_list = sorted({str(a.get("held_fixed") or "").strip() for a in arms_rows if a.get("held_fixed")})
    any_pending = any(
        s.get("primary_value") is None or s.get("meets_limit") is None or s.get("non_poolable")
        for s in arm_summaries
    )
    all_passed_guardrail = (
        bool(arm_summaries)
        and all(s.get("meets_limit") is True for s in arm_summaries)
    )
    failed_arms = [s["arm_id"] for s in arm_summaries if s.get("meets_limit") is False]
    pending_arms = [s["arm_id"] for s in arm_summaries if s.get("meets_limit") is None or s.get("primary_value") is None]

    control = arm_summaries[0] if len(arm_summaries) >= 1 else None
    treatment = arm_summaries[-1] if len(arm_summaries) >= 2 else None
    improvement: dict[str, Any] | None = None
    if (
        control
        and treatment
        and control.get("primary_value") is not None
        and treatment.get("primary_value") is not None
    ):
        c_out = control.get("qualifying_outcomes") or 0
        t_out = treatment.get("qualifying_outcomes") or 0
        out_delta = t_out - c_out
        out_lift_pct = round((out_delta / c_out) * 100.0, 1) if c_out > 0 else None
        c_prim = float(control["primary_value"])
        t_prim = float(treatment["primary_value"])
        prim_delta = round(t_prim - c_prim, 2)
        prim_pct = round((prim_delta / c_prim) * 100.0, 1) if c_prim else None
        better_arm = control["arm_id"]
        if parsed.objective == "cost_per_outcome":
            better_arm = treatment["arm_id"] if t_prim < c_prim else control["arm_id"]
        else:
            better_arm = treatment["arm_id"] if t_prim > c_prim else control["arm_id"]
        improvement = {
            "control_arm": control["arm_id"],
            "control_ad_id": control.get("ad_id"),
            "treatment_arm": treatment["arm_id"],
            "treatment_ad_id": treatment.get("ad_id"),
            "winning_arm": better_arm,
            "outcomes_delta": out_delta,
            "outcomes_lift_pct": out_lift_pct,
            "primary_delta": prim_delta,
            "primary_change_pct": prim_pct,
        }

    if any_pending:
        evidence_tier = "incomplete_or_pending"
        supports_causal = False
        what_establishes = (
            f"Comparison {comp_id} has incomplete, pending, or unreconciled arm data ({', '.join(pending_arms) or 'refill mismatch'}), "
            f"so it does not establish a causal effect across all arms."
        )
        what_not = (
            "Does not establish causal lift from the pending/unreconciled treatment delivery or transfer to untested scopes."
        )
    elif not randomization_documented:
        evidence_tier = "associational_non_randomized"
        supports_causal = False
        what_establishes = (
            f"Comparison {comp_id} documents an observational/non-randomized association between "
            f"{control['ad_id'] if control else 'control'} and {treatment['ad_id'] if treatment else 'treatment'} "
            f"(randomization is not cleanly documented)."
        )
        what_not = (
            "Does NOT establish a causal effect of the creative edit because random assignment is not cleanly documented; "
            "external validity to other audiences or regions is also unestablished."
        )
    elif multiple_elements_changed:
        evidence_tier = "causal_bundled_variants"
        supports_causal = True
        what_establishes = (
            f"Randomized comparison {comp_id} establishes an overall variant difference between the tested arms "
            f"changing {changed_summary} in the tested scope."
        )
        what_not = (
            f"Does NOT isolate credit to any single creative element because {changed_summary} changed together; "
            "also does not prove automatic transfer to untested scopes or audiences."
        )
    else:
        evidence_tier = "causal_isolated_element"
        supports_causal = True
        what_establishes = (
            f"Randomized comparison {comp_id} isolates the {changed_summary} as responsible for the observed difference "
            f"within the tested scope while holding other creative, audience, placement, and spend factors fixed."
        )
        what_not = (
            f"Does NOT establish superiority for the entire creative beyond the isolated {changed_summary}, "
            "and does NOT prove the same effect transfers automatically to untested regions, audiences, or devices."
        )

    return {
        "comparison_id": comp_id,
        "arms": arm_summaries,
        "changed_element": changed_summary,
        "isolated_element": isolated_element,
        "multiple_elements_changed": multiple_elements_changed,
        "held_fixed": held_fixed_list,
        "randomization_documented": randomization_documented,
        "all_arms_passed_guardrail": all_passed_guardrail,
        "failed_guardrail_arms": failed_arms,
        "pending_arms": pending_arms,
        "improvement": improvement,
        "evidence_tier": evidence_tier,
        "supports_causal_claim": supports_causal,
        "what_it_establishes": what_establishes,
        "what_it_does_not_establish": what_not,
    }


def analyze_replication_scopes(
    parsed: ParsedRequest,
    evidence: dict[str, Any],
    allocations: list[dict[str, Any]],
    causal_analyses: list[dict[str, Any]],
    _add_ref: Any,
) -> dict[str, Any]:
    """Identify eligible vs ineligible replication scopes from case-specific evidence."""
    question = str((evidence.get("request") or {}).get("question") or "")
    requested = bool(_REPLICATION_Q_RE.search(question)) or parsed.primary_group_label in (
        "Causal Creative Claim Isolation",
        "A/B Report Transferability",
    )

    tested_scope_ids = {d["scope_id"] for d in evidence.get("deliveries", []) if d.get("scope_id")}
    scopes = evidence.get("scopes", [])
    tested_scopes = []
    other_eligible_scopes = []
    ineligible_scopes = []

    for s in scopes:
        sid = s["scope_id"]
        is_elig = str(s.get("eligible")) in ("1", "True", "true")
        info = {
            "scope_id": sid,
            "region": s.get("region") or sid,
            "country": s.get("country"),
            "audience": s.get("audience"),
            "platform": s.get("platform"),
            "channel": s.get("channel"),
            "device": s.get("device"),
            "os": s.get("os"),
            "language": s.get("language"),
            "eligible": is_elig,
            "max_spend_usd": s.get("max_spend_usd"),
        }
        if sid in tested_scope_ids:
            tested_scopes.append(info)
        if not is_elig:
            ineligible_scopes.append(info)
            if requested:
                _add_ref(
                    sid,
                    f"Ineligible scope {info['region']} ({sid}, eligible=0): must NOT be funded or used for replication.",
                )
        elif sid not in tested_scope_ids:
            other_eligible_scopes.append(info)
            if requested:
                _add_ref(
                    sid,
                    f"Untested eligible scope {info['region']} ({sid}, eligible=1, max_spend_usd={info['max_spend_usd']}): "
                    "candidate for a controlled follow-up replication test.",
                )

    for ts in tested_scopes:
        if requested:
            _add_ref(
                ts["scope_id"],
                f"Tested scope {ts['region']} ({ts['scope_id']}, eligible={int(ts['eligible'])}): source of observed evidence.",
            )

    if other_eligible_scopes:
        elig_desc = ", ".join(f"{s['scope_id']} ({s['region']})" for s in other_eligible_scopes)
        inelig_desc = (
            ", ".join(f"{s['scope_id']} ({s['region']})" for s in ineligible_scopes)
            if ineligible_scopes
            else "none"
        )
        recommendation = (
            f"Do not assume automatic transfer; run a controlled follow-up A/B test of the winning variant/edit "
            f"in eligible scope(s) {elig_desc}. Ineligible scope(s) [{inelig_desc}] cannot be funded."
        )
    else:
        inelig_desc = (
            ", ".join(f"{s['scope_id']} ({s['region']})" for s in ineligible_scopes)
            if ineligible_scopes
            else "none"
        )
        tested_elig_desc = ", ".join(f"{s['scope_id']} ({s['region']})" for s in tested_scopes if s["eligible"]) or "none"
        recommendation = (
            f"No other eligible replication scope exists in the case evidence: only {tested_elig_desc} is eligible, "
            f"while {inelig_desc} is ineligible (eligible=0) and must not be funded. External transfer to other "
            "regions or devices remains unestablished without a new eligible controlled test."
        )

    return {
        "requested": requested,
        "tested_scopes": tested_scopes,
        "eligible_replication_scopes": other_eligible_scopes,
        "ineligible_scopes": ineligible_scopes,
        "automatic_transfer_supported": False,
        "recommended_action": recommendation,
    }


def analyze_referenced_deliveries(
    parsed: ParsedRequest,
    evidence: dict[str, Any],
    scopes_by_id: dict[str, dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    outcomes_by_del: dict[str, dict[str, Any]],
    secondary_by_del: dict[str, dict[str, Any]],
    add_ref_fn: Any,
) -> list[dict[str, Any]]:
    """Inspect every explicitly referenced delivery_id to determine benchmark validity without inventing outcomes."""
    ref_dids = parsed.referenced_deliveries or []
    if not ref_dids:
        return []

    deliveries_by_id = {d["delivery_id"]: d for d in evidence.get("deliveries", []) if d.get("delivery_id")}
    outcomes_for_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in evidence.get("outcomes", []):
        if o.get("delivery_id"):
            outcomes_for_del[o["delivery_id"]].append(o)
    sec_for_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in evidence.get("secondary_reports", []):
        if s.get("delivery_id"):
            sec_for_del[s["delivery_id"]].append(s)

    as_of = parsed.as_of
    analyses: list[dict[str, Any]] = []
    for did in ref_dids:
        d = deliveries_by_id.get(did)
        if not d:
            analyses.append(
                {
                    "delivery_id": did,
                    "found_by_as_of": False,
                    "usable_as_benchmark": False,
                    "unusable_reasons": [f"{did} has no delivery_report record on or before as_of {as_of}."],
                    "verdict_text": f"Reference {did}: no delivery record available on or before {as_of}; not a usable benchmark.",
                }
            )
            continue

        sid = d.get("scope_id")
        ad_id = d.get("ad_id")
        scope = scopes_by_id.get(sid or "", {})
        ad = ads_by_id.get(ad_id or "", {})
        ad_source = ad.get("ad_source")
        eligible_raw = scope.get("eligible")
        is_scope_eligible = str(eligible_raw) in ("1", "True", "true")
        spend_usd = float(d.get("spend_usd") or 0.0)
        clicks = int(d["clicks"]) if d.get("clicks") is not None else None
        impressions = int(d["impressions"]) if d.get("impressions") is not None else None
        cpc_usd = round(spend_usd / clicks, 2) if (clicks and clicks > 0) else None

        del_outcomes = outcomes_for_del.get(did, [])
        funnel_reports = [o for o in del_outcomes if o.get("stage") == "funnel"]
        stage_outcome_reports = [o for o in del_outcomes if o.get("stage") == "outcome"]
        qual_out = outcomes_by_del.get(did)
        has_confirmed_qualifying_outcome = bool(
            qual_out
            and qual_out.get("count") is not None
            and (not qual_out.get("settles_on") or str(qual_out["settles_on"]) <= as_of)
        )
        qualifying_count = int(qual_out["count"]) if (has_confirmed_qualifying_outcome and qual_out) else None

        sec_rec = secondary_by_del.get(did)
        sec_confirmed = bool(
            sec_rec
            and sec_rec.get("numerator") is not None
            and sec_rec.get("denominator")
            and float(sec_rec["denominator"]) > 0
            and (not sec_rec.get("settles_on") or str(sec_rec["settles_on"]) <= as_of)
        )
        sec_rate = (
            round((float(sec_rec["numerator"]) / float(sec_rec["denominator"])) * 100.0, 2)
            if sec_confirmed and sec_rec
            else None
        )

        reasons: list[str] = []
        if not is_scope_eligible:
            reasons.append(f"scope {sid} is not an eligible client placement (eligible={eligible_raw}, case_id={scope.get('case_id')})")
        if ad_source == "peer":
            reasons.append(f"ad {ad_id} has ad_source=peer (external non-fundable brand/goal mismatch)")
        if not has_confirmed_qualifying_outcome:
            f_ev = [o.get("event") for o in funnel_reports] or ["none"]
            reasons.append(
                f"no qualifying stage='outcome' report for {parsed.success_event} (only funnel event(s): {', '.join(str(x) for x in f_ev)})"
            )
        if not sec_confirmed:
            reasons.append(f"no confirmed secondary guardrail report for {parsed.secondary_metric}")

        usable = len(reasons) == 0
        windows = [
            str(o.get("measurement_definition") or "")
            for o in del_outcomes
            if o.get("measurement_definition")
        ]

        click_desc = f"{clicks} clicks (CPC=${cpc_usd:.2f})" if (clicks is not None and cpc_usd is not None) else f"clicks={clicks}"
        funnel_str = ", ".join(f"{o['report_id']}:{o['event']}={o['count']}" for o in funnel_reports) or "none"
        if not (has_confirmed_qualifying_outcome and qual_out):
            outcome_desc = (
                f"NO qualifying {parsed.success_event} outcome report (funnel only: {funnel_str}); "
                f"cost per confirmed outcome is unavailable and must NOT be inferred from clicks"
            )
        else:
            outcome_desc = f"{qualifying_count} {qual_out['event']} outcomes ({qual_out['report_id']})"
        sec_desc = f"{parsed.secondary_metric}={sec_rate}% ({sec_rec['report_id']})" if sec_confirmed and sec_rec else f"no {parsed.secondary_metric} report"

        verdict_text = (
            f"Reference {did} ({ad_id} in {sid}, eligible={eligible_raw}, ad_source={ad_source}, "
            f"delivery_date={d.get('delivery_date')}): spend=${spend_usd:.2f}, {click_desc}, "
            f"{outcome_desc}, {sec_desc}. Benchmark usable={'YES' if usable else 'NO'} "
            f"because {'; '.join(reasons) if reasons else 'all eligibility and outcome criteria match'}."
        )

        add_ref_fn(did, f"Referenced extract {did}: {ad_id} in {sid}, spend=${spend_usd:.2f}, clicks={clicks}.")
        if sid:
            add_ref_fn(sid, f"Referenced scope {sid}: eligible={eligible_raw}, case_id={scope.get('case_id')}.")
        if ad_id:
            add_ref_fn(ad_id, f"Referenced ad {ad_id} (ad_source={ad_source}).")
        for o in del_outcomes:
            add_ref_fn(
                o["report_id"],
                f"Referenced report {o['report_id']} for {did}: stage={o.get('stage')}, event={o.get('event')}, count={o.get('count')}, def={o.get('measurement_definition')}.",
            )
        for s_rep in sec_for_del.get(did, []):
            add_ref_fn(s_rep["report_id"], f"Referenced secondary report {s_rep['report_id']} for {did}.")

        analyses.append(
            {
                "delivery_id": did,
                "found_by_as_of": True,
                "scope_id": sid,
                "scope_eligible": is_scope_eligible,
                "scope_eligible_raw": eligible_raw,
                "ad_id": ad_id,
                "ad_source": ad_source,
                "delivery_date": d.get("delivery_date"),
                "spend_usd": round(spend_usd, 2),
                "impressions": impressions,
                "clicks": clicks,
                "cost_per_click_usd": cpc_usd,
                "funnel_reports": [
                    {
                        "report_id": o["report_id"],
                        "event": o.get("event"),
                        "stage": o.get("stage"),
                        "count": o.get("count"),
                        "reported_on": o.get("reported_on"),
                        "measurement_definition": o.get("measurement_definition"),
                    }
                    for o in funnel_reports
                ],
                "has_qualifying_outcome_report": has_confirmed_qualifying_outcome,
                "qualifying_outcomes": qualifying_count,
                "cost_per_qualifying_outcome_usd": (
                    compute_cost_per_outcome(spend_usd, qualifying_count)
                    if (has_confirmed_qualifying_outcome and qualifying_count is not None)
                    else None
                ),
                "secondary_confirmed": sec_confirmed,
                "secondary_value_pct": sec_rate,
                "measurement_definitions": windows,
                "usable_as_benchmark": usable,
                "unusable_reasons": reasons,
                "verdict_text": verdict_text,
            }
        )
    return analyses


def analyze_ad_scope_breakdown(
    parsed: ParsedRequest,
    evidence: dict[str, Any],
    decision_metrics: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    del_stats_by_id: dict[str, dict[str, Any]],
    add_ref_fn: Any,
) -> dict[str, Any]:
    """Compare ad x scope combinations against aggregate ad totals and surface zero-cap / eligibility blocks."""
    scopes_by_id = {s["scope_id"]: s for s in evidence.get("scopes", []) if s.get("scope_id")}
    case_scopes = [s for s in evidence.get("scopes", []) if s.get("case_id") == parsed.case_id]
    zero_cap_scopes: list[dict[str, Any]] = []
    ineligible_scopes: list[dict[str, Any]] = []
    for s in case_scopes:
        sid = s["scope_id"]
        is_elig = str(s.get("eligible")) in ("1", "True", "true")
        cap_raw = s.get("max_spend_usd")
        if not is_elig:
            ineligible_scopes.append({"scope_id": sid, "region": s.get("region"), "device": s.get("device"), "os": s.get("os")})
            add_ref_fn(sid, f"Ineligible scope {sid} ({s.get('region')}, {s.get('device')}/{s.get('os')}, eligible=0): excluded from funding.")
        elif cap_raw is not None and float(cap_raw) <= 0.0:
            zero_cap_scopes.append({"scope_id": sid, "region": s.get("region"), "device": s.get("device"), "os": s.get("os"), "max_spend_usd": float(cap_raw)})
            add_ref_fn(sid, f"Eligible scope {sid} ({s.get('region')}, {s.get('device')}/{s.get('os')}) has max_spend_usd={float(cap_raw)}; $0 spend permitted.")

    ad_totals: dict[str, dict[str, Any]] = {}
    cells: list[dict[str, Any]] = []
    confirmed_dms = [dm for dm in decision_metrics if (dm.get("primary") or {}).get("status") == "confirmed"]
    for dm in confirmed_dms:
        aid = dm["ad_variant_id"]
        sid = dm["scope"]["scope_id"]
        did = dm["delivery_id"]
        sc = scopes_by_id.get(sid, {})
        cap_val = sc.get("max_spend_usd")
        is_zero_cap = cap_val is not None and float(cap_val) <= 0.0
        st_d = del_stats_by_id.get(did, {})
        if len(confirmed_dms) >= 2:
            add_ref_fn(
                did,
                f"Evaluated ad x scope cell {aid}@{sid} ({did}, {sc.get('device')}/{sc.get('os')}, cap={cap_val}): "
                f"spend=${dm['spend_usd']}, out={dm['qualifying_outcomes']}, {dm['primary']['name']}={dm['primary']['value']}, "
                f"{dm['secondary']['name']}={dm['secondary']['value']}%.",
            )
            if st_d.get("out_report_id"):
                add_ref_fn(st_d["out_report_id"], f"{aid} in {sid} ({did}): qualifying outcome report.")
            if st_d.get("sec_report_id"):
                add_ref_fn(st_d["sec_report_id"], f"{aid} in {sid} ({did}): secondary report.")

        cells.append(
            {
                "ad_variant_id": aid,
                "scope_id": sid,
                "delivery_id": did,
                "region": sc.get("region"),
                "device": sc.get("device"),
                "os": sc.get("os"),
                "max_spend_usd": float(cap_val) if cap_val is not None else None,
                "blocked_by_zero_cap": is_zero_cap,
                "spend_usd": dm["spend_usd"],
                "qualifying_outcomes": dm["qualifying_outcomes"],
                "primary_value": dm["primary"]["value"],
                "secondary_value_pct": dm["secondary"]["value"],
                "meets_limit": dm["secondary"]["meets_limit"],
            }
        )
        agg = ad_totals.setdefault(aid, {"ad_variant_id": aid, "total_spend_usd": 0.0, "total_qualifying_outcomes": 0, "cells": 0})
        agg["total_spend_usd"] = round(agg["total_spend_usd"] + float(dm["spend_usd"] or 0.0), 2)
        agg["total_qualifying_outcomes"] += int(dm["qualifying_outcomes"] or 0)
        agg["cells"] += 1

    for aid, agg in ad_totals.items():
        if parsed.objective == "cost_per_outcome" and agg["total_qualifying_outcomes"] > 0:
            agg["blended_cost_per_outcome_usd"] = round(agg["total_spend_usd"] / agg["total_qualifying_outcomes"], 2)
        else:
            agg["blended_cost_per_outcome_usd"] = None

    passing_cells = [c for c in cells if c.get("meets_limit") is True and c.get("primary_value") is not None]
    unconstrained_best = None
    fundable_best = None
    if passing_cells:
        if parsed.objective == "cost_per_outcome":
            unconstrained_best = min(passing_cells, key=lambda c: (float(c["primary_value"]), -(c["qualifying_outcomes"] or 0)))
            fundable_cells = [c for c in passing_cells if not c["blocked_by_zero_cap"]]
            if fundable_cells:
                fundable_best = min(fundable_cells, key=lambda c: (float(c["primary_value"]), -(c["qualifying_outcomes"] or 0)))
        else:
            unconstrained_best = max(passing_cells, key=lambda c: float(c["primary_value"]))
            fundable_cells = [c for c in passing_cells if not c["blocked_by_zero_cap"]]
            if fundable_cells:
                fundable_best = max(fundable_cells, key=lambda c: float(c["primary_value"]))

    q_low = str((evidence.get("request") or {}).get("question") or "").lower()
    distinct_ads = {c["ad_variant_id"] for c in cells}
    distinct_scopes = {c["scope_id"] for c in cells}
    is_ad_x_scope = len(distinct_ads) >= 2 and len(distinct_scopes) >= 2
    best_blocked_by_cap = bool(
        unconstrained_best
        and unconstrained_best.get("blocked_by_zero_cap")
        and fundable_best
        and (unconstrained_best["scope_id"] != fundable_best["scope_id"] or unconstrained_best["ad_variant_id"] != fundable_best["ad_variant_id"])
    )

    summary_parts: list[str] = []
    if is_ad_x_scope or "breakdown" in q_low or zero_cap_scopes:
        if best_blocked_by_cap and unconstrained_best and fundable_best:
            summary_parts.append(
                f"ad x scope breakdown governs over aggregate ad totals: {unconstrained_best['ad_variant_id']}@{unconstrained_best['scope_id']} "
                f"({unconstrained_best['device']}/{unconstrained_best['os']}) had the lowest historical {parsed.objective}={unconstrained_best['primary_value']} "
                f"({unconstrained_best['qualifying_outcomes']} outcomes, {unconstrained_best['secondary_value_pct']}% <= {parsed.secondary_limit_pct}%), "
                f"but {unconstrained_best['scope_id']} is blocked by max_spend_usd=${unconstrained_best['max_spend_usd']}; "
                f"within positive-cap eligible {fundable_best['scope_id']} ({fundable_best['device']}/{fundable_best['os']}, cap=${fundable_best['max_spend_usd']}), "
                f"{fundable_best['ad_variant_id']} ({fundable_best['primary_value']}, {fundable_best['qualifying_outcomes']} outcomes, {fundable_best['secondary_value_pct']}%) is strongest."
            )
        elif zero_cap_scopes and fundable_best:
            z_desc = ", ".join(f"{z['scope_id']} (max_spend_usd=${z['max_spend_usd']})" for z in zero_cap_scopes)
            summary_parts.append(
                f"ad x scope breakdown excludes zero-cap scope(s) {z_desc}; "
                f"{fundable_best['ad_variant_id']}@{fundable_best['scope_id']} leads among fundable placements."
            )
        elif is_ad_x_scope and fundable_best:
            summary_parts.append(
                f"ad x scope breakdown shows per-placement efficiency differs across scopes, with "
                f"{fundable_best['ad_variant_id']}@{fundable_best['scope_id']} leading at {fundable_best['primary_value']}."
            )

    return {
        "has_ad_scope_matrix": is_ad_x_scope,
        "breakdown_requested": "breakdown" in q_low,
        "zero_cap_scopes": zero_cap_scopes,
        "ineligible_scopes": ineligible_scopes,
        "ad_totals": list(ad_totals.values()),
        "cells": cells,
        "unconstrained_best": unconstrained_best,
        "fundable_best": fundable_best,
        "best_blocked_by_zero_cap": best_blocked_by_cap,
        "summary": " ".join(summary_parts),
    }


def _latest_report_by_delivery(
    rows: list[dict[str, Any]], key_filter_col: str, key_filter_val: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get(key_filter_col) == key_filter_val:
            grouped[r["delivery_id"]].append(r)
    out: dict[str, dict[str, Any]] = {}
    for did, items in grouped.items():
        items.sort(key=lambda x: (str(x.get("reported_on") or ""), str(x.get("report_id") or "")))
        out[did] = items[-1]
    return out


def build_evidenced_decision(
    parsed: ParsedRequest,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Compute schema-valid allocations, metrics, comparisons, and citations from SQL evidence."""
    missing_tables = evidence.get("missing_tables", [])
    if missing_tables:
        raise RuntimeError(
            f"Cannot evaluate {parsed.case_id}: missing required tables {missing_tables}"
        )

    as_of = parsed.as_of
    scopes_by_id = {s["scope_id"]: s for s in evidence.get("scopes", [])}
    ads_by_id = {a["ad_id"]: a for a in evidence.get("ads", [])}

    # Latest ad_limit per (scope_id, ad_id) effective/reported by as_of
    limits_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for lim in sorted(
        evidence.get("ad_limits", []),
        key=lambda x: (str(x.get("effective_on") or ""), str(x.get("reported_on") or ""), str(x.get("limit_id") or "")),
    ):
        limits_by_pair[(lim["scope_id"], lim["ad_id"])] = lim

    # Outcome & secondary latest reports per delivery_id
    outcome_rows = [
        o for o in evidence.get("outcomes", []) if o.get("stage") == "outcome"
    ]
    outcomes_by_del = _latest_report_by_delivery(
        outcome_rows, "event", parsed.success_event
    )
    secondary_by_del = _latest_report_by_delivery(
        evidence.get("secondary_reports", []), "metric", parsed.secondary_metric
    )

    decision_metrics: list[dict[str, Any]] = []
    evidence_refs: list[dict[str, Any]] = [
        {
            "source_id": parsed.case_id,
            "detail": (
                f"Objective={parsed.objective}, budget=${_clean_usd(parsed.budget_usd)}, "
                f"guardrail={parsed.secondary_metric} {parsed.secondary_operator} "
                f"{parsed.secondary_limit_pct}%, cutoff={as_of}."
            ),
        }
    ]
    seen_ref_ids: set[str] = {parsed.case_id}

    def _add_ref(source_id: str, detail: str) -> None:
        if source_id not in seen_ref_ids:
            seen_ref_ids.add(source_id)
            evidence_refs.append({"source_id": source_id, "detail": detail})

    candidates: list[dict[str, Any]] = []
    del_stats_by_id: dict[str, dict[str, Any]] = {}
    excl_unsettled = 0
    excl_guardrail = 0
    excl_min_outcomes = 0
    excl_nonpositive_net_value = 0
    excl_zero_cap = 0
    nonpositive_net_notes: list[str] = []

    for d in evidence.get("deliveries", []):
        sid = d["scope_id"]
        ad_id = d["ad_id"]
        did = d["delivery_id"]
        scope = scopes_by_id.get(sid)
        ad = ads_by_id.get(ad_id)
        if not scope or not ad:
            continue

        is_scope_eligible = str(scope.get("eligible")) in ("1", "True", "true")
        is_campaign_ad = ad.get("ad_source") == "campaign"
        spend_usd = float(d.get("spend_usd") or 0.0)

        out_rec = outcomes_by_del.get(did)
        sec_rec = secondary_by_del.get(did)

        # Evaluate primary metric
        if out_rec is None:
            out_status = "unavailable"
            qualifying_outcomes = None
        elif out_rec.get("settles_on") and str(out_rec["settles_on"]) > as_of:
            out_status = "pending"
            qualifying_outcomes = None
        elif out_rec.get("count") is None:
            out_status = "pending"
            qualifying_outcomes = None
        else:
            out_status = "confirmed"
            qualifying_outcomes = int(out_rec["count"])

        unit_val: float | None = None
        total_contrib_usd: float | None = None
        proj_outcomes_for_val: int | float | None = None

        if parsed.objective == "cost_per_outcome":
            prim_unit = "USD"
            prim_val = (
                compute_cost_per_outcome(spend_usd, qualifying_outcomes)
                if qualifying_outcomes is not None
                else None
            )
            if prim_val is None and out_status == "confirmed":
                out_status = "unavailable"
        elif parsed.objective == "max_confirmed_outcomes":
            prim_unit = "count"
            prim_val = qualifying_outcomes
        else:  # net_value
            prim_unit = "USD"
            unit_val = parsed.outcome_value_usd
            if parsed.signed_contributions:
                if (
                    parsed.signed_contributions.get("eligible_by_as_of")
                    and ad_id in parsed.signed_contributions.get("per_ad_usd", {})
                ):
                    unit_val = parsed.signed_contributions["per_ad_usd"][ad_id]
                elif not parsed.signed_contributions.get("eligible_by_as_of"):
                    unit_val = None
            ad_lim_for_val = limits_by_pair.get((sid, ad_id))
            if unit_val is None and not parsed.signed_contributions and ad_lim_for_val and ad_lim_for_val.get("reason"):
                m_contrib = re.search(
                    r"Contribution is \$(\d+(?:\.\d+)?) per qualifying",
                    str(ad_lim_for_val["reason"]),
                    re.IGNORECASE,
                )
                if m_contrib:
                    unit_val = float(m_contrib.group(1))
            if qualifying_outcomes is not None and unit_val is not None:
                if parsed.full_budget_alternatives_mode:
                    res_price = (
                        float(ad_lim_for_val["max_spend_usd"])
                        if ad_lim_for_val and ad_lim_for_val.get("max_spend_usd") is not None
                        else parsed.budget_usd
                    )
                    proj_out = compute_block_projection(
                        res_price, spend_usd, qualifying_outcomes, round_down=True
                    )
                    proj_outcomes_for_val = proj_out
                    if proj_out is not None:
                        net_per_unit = unit_val - (parsed.incentive_cost_usd or 0.0)
                        total_contrib_usd = round(proj_out * net_per_unit, 2)
                        prim_val = compute_net_value(
                            proj_out, unit_val, parsed.incentive_cost_usd, res_price
                        )
                    else:
                        prim_val = None
                else:
                    total_contrib_usd = round(qualifying_outcomes * unit_val, 2)
                    prim_val = compute_net_value(
                        qualifying_outcomes, unit_val, parsed.incentive_cost_usd, spend_usd
                    )
            else:
                prim_val = None

        # Evaluate secondary metric
        if sec_rec is None:
            sec_status = "unavailable"
            sec_val = None
            meets_limit = None
        elif sec_rec.get("settles_on") and str(sec_rec["settles_on"]) > as_of:
            sec_status = "pending"
            sec_val = None
            meets_limit = None
        elif sec_rec.get("numerator") is None:
            sec_status = "pending"
            sec_val = None
            meets_limit = None
        elif not sec_rec.get("denominator") or float(sec_rec["denominator"]) <= 0:
            sec_status = "unavailable"
            sec_val = None
            meets_limit = None
        else:
            sec_status = "confirmed"
            sec_val = round(
                (float(sec_rec["numerator"]) / float(sec_rec["denominator"])) * 100.0, 2
            )
            meets_limit = check_secondary_guardrail(
                sec_val, parsed.secondary_operator, parsed.secondary_limit_pct
            )

        if is_scope_eligible and is_campaign_ad:
            dm_entry: dict[str, Any] = {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": sid},
                "delivery_id": did,
                "spend_usd": spend_usd,
                "qualifying_outcomes": qualifying_outcomes,
                "primary": {
                    "name": parsed.objective,
                    "value": prim_val,
                    "unit": prim_unit,
                    "status": out_status,
                },
                "secondary": {
                    "name": parsed.secondary_metric,
                    "value": sec_val,
                    "unit": "percent",
                    "status": sec_status,
                    "operator": parsed.secondary_operator,
                    "limit": parsed.secondary_limit_pct,
                    "meets_limit": meets_limit,
                },
            }
            if unit_val is not None:
                dm_entry["signed_contribution_per_unit_usd"] = unit_val
                dm_entry["total_contribution_usd"] = total_contrib_usd
            if proj_outcomes_for_val is not None:
                dm_entry["projected_qualifying_outcomes"] = proj_outcomes_for_val
            decision_metrics.append(dm_entry)

        if out_rec and is_scope_eligible and is_campaign_ad:
            _add_ref(
                out_rec["report_id"],
                f"{ad_id} in {sid} ({did}): {qualifying_outcomes} {parsed.success_event} from ${spend_usd} spend.",
            )
        if sec_rec and is_scope_eligible and is_campaign_ad:
            _add_ref(
                sec_rec["report_id"],
                f"{ad_id} in {sid} ({did}): {parsed.secondary_metric} status={sec_status}, value={sec_val}.",
            )

        del_stats_by_id[did] = {
            "delivery_id": did,
            "ad_id": ad_id,
            "scope_id": sid,
            "is_scope_eligible": is_scope_eligible,
            "is_campaign_ad": is_campaign_ad,
            "spend_usd": spend_usd,
            "qualifying_outcomes": qualifying_outcomes,
            "out_status": out_status,
            "prim_val": prim_val,
            "prim_unit": prim_unit,
            "sec_num": int(sec_rec["numerator"]) if sec_rec and sec_rec.get("numerator") is not None else None,
            "sec_den": int(sec_rec["denominator"]) if sec_rec and sec_rec.get("denominator") is not None else None,
            "sec_val": sec_val,
            "sec_status": sec_status,
            "meets_limit": meets_limit,
            "out_report_id": out_rec["report_id"] if out_rec else None,
            "sec_report_id": sec_rec["report_id"] if sec_rec else None,
        }

        if not (is_scope_eligible and is_campaign_ad):
            continue
        if out_status != "confirmed" or sec_status != "confirmed":
            excl_unsettled += 1
            continue
        if meets_limit is not True:
            excl_guardrail += 1
            continue
        if prim_val is None:
            excl_unsettled += 1
            continue
        if (
            parsed.min_confirmed_outcomes is not None
            and (qualifying_outcomes or 0) < parsed.min_confirmed_outcomes
        ):
            excl_min_outcomes += 1
            continue
        if parsed.objective == "net_value" and prim_val <= 0:
            excl_nonpositive_net_value += 1
            nonpositive_net_notes.append(f"{ad_id} (${prim_val:.2f})")
            continue

        scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else parsed.budget_usd
        ad_lim = limits_by_pair.get((sid, ad_id))
        if ad_lim:
            _add_ref(
                ad_lim["limit_id"],
                f"Ad limit for {ad_id} in {sid}: max_spend_usd={ad_lim.get('max_spend_usd')}, remaining_capacity={ad_lim.get('remaining_capacity')}.",
            )
            if ad_lim.get("remaining_capacity") is not None and float(ad_lim["remaining_capacity"]) <= 0:
                excl_zero_cap += 1
                continue
            ad_cap = float(ad_lim["max_spend_usd"]) if ad_lim.get("max_spend_usd") is not None else parsed.budget_usd
        else:
            ad_cap = parsed.budget_usd

        effective_cap = min(scope_cap, ad_cap)
        if effective_cap <= 0:
            excl_zero_cap += 1
            continue

        candidates.append(
            {
                "ad_id": ad_id,
                "scope_id": sid,
                "region": scope.get("region") or sid,
                "delivery_id": did,
                "primary_value": prim_val,
                "secondary_value": sec_val,
                "qualifying_outcomes": qualifying_outcomes,
                "spend_usd": spend_usd,
                "scope_cap": scope_cap,
                "effective_cap": effective_cap,
            }
        )

    # Product Contribution Comparison completeness check (when multiple products have signed contributions)
    product_comparison_incomplete_reason: str | None = None
    product_comparison_rows: list[dict[str, Any]] = []
    if parsed.signed_contributions and len(parsed.signed_contributions.get("per_ad_usd", {})) >= 2:
        expected_ads = list(parsed.signed_contributions["per_ad_usd"].keys())
        if not parsed.signed_contributions.get("eligible_by_as_of"):
            product_comparison_incomplete_reason = (
                f"Signed contribution terms effective {parsed.signed_contributions.get('effective_on')} "
                f"are not active by as_of {as_of}."
            )
        else:
            dm_by_ad = {dm["ad_variant_id"]: dm for dm in decision_metrics if dm["ad_variant_id"] in expected_ads}
            missing_or_unsettled = []
            for ad_k in expected_ads:
                dm_k = dm_by_ad.get(ad_k)
                if (
                    dm_k is None
                    or dm_k["primary"]["status"] != "confirmed"
                    or dm_k["secondary"]["status"] != "confirmed"
                    or dm_k.get("total_contribution_usd") is None
                ):
                    missing_or_unsettled.append(ad_k)
                else:
                    product_comparison_rows.append(dm_k)
            if missing_or_unsettled:
                product_comparison_incomplete_reason = (
                    f"Missing or unsettled delivery/outcome/secondary evidence for product(s): {', '.join(missing_or_unsettled)}."
                )

    if product_comparison_incomplete_reason:
        candidates = []

    # Rank candidates by efficiency per dollar for the client's objective
    if parsed.objective == "cost_per_outcome":
        candidates.sort(key=lambda c: (c["primary_value"], -c["qualifying_outcomes"]))
    elif parsed.full_budget_alternatives_mode or product_comparison_rows:
        candidates.sort(key=lambda c: (-c["primary_value"], c["effective_cap"]))
    else:
        candidates.sort(
            key=lambda c: (
                -(c["primary_value"] / c["spend_usd"]) if c["spend_usd"] > 0 else 0.0,
                -c["primary_value"],
            )
        )

    allocations: list[dict[str, Any]] = []
    remaining_budget = round(parsed.budget_usd, 2)
    scope_remaining: dict[str, float] = {
        s["scope_id"]: float(s["max_spend_usd"])
        for s in evidence.get("scopes", [])
        if s.get("max_spend_usd") is not None
    }

    # Shared cap tracking (active_cap_usd effective on or before as_of)
    shared_cap_info = parsed.shared_cap
    shared_cap_remaining: float | None = None
    shared_cap_ads: set[str] = set()
    if shared_cap_info and shared_cap_info.get("active_cap_usd") is not None:
        shared_cap_remaining = float(shared_cap_info["active_cap_usd"])
        shared_cap_ads = {str(a) for a in (shared_cap_info.get("covered_ads") or [])}
        _add_ref(
            parsed.case_id,
            f"Active shared cap ${shared_cap_remaining} (effective {shared_cap_info.get('active_effective_on')}) across {sorted(shared_cap_ads)}.",
        )

    # Fixed Bundle Optimization (evaluate signed fixed booking options against SQLite caps)
    fixed_bundle_evals: list[dict[str, Any]] = []
    chosen_fixed_bundle: dict[str, Any] | None = None
    if parsed.fixed_bundle_options:
        fixed_bundle_evals = evaluate_inline_fixed_bundles(parsed)
        eligible_scopes_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in evidence.get("scopes", []):
            if str(s.get("eligible")) in ("1", "True", "true"):
                eligible_scopes_by_region[str(s.get("region") or "").strip().lower()].append(s)
        eligible_bundle_candidates: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for b_eval in fixed_bundle_evals:
            if not b_eval.get("eligible_before_sqlite_caps"):
                continue
            leg_allocs: list[dict[str, Any]] = []
            bundle_ok = True
            for leg in b_eval["legs"]:
                mkt_key = str(leg["market"]).strip().lower()
                ad_k = str(leg["ad_id"])
                spend_k = float(leg["spend_usd"])
                matching_scopes = eligible_scopes_by_region.get(mkt_key, [])
                ad_rec = ads_by_id.get(ad_k)
                if not matching_scopes or not ad_rec or ad_rec.get("ad_source") != "campaign":
                    bundle_ok = False
                    break
                sc_rec = matching_scopes[0]
                sid_k = sc_rec["scope_id"]
                sc_cap = float(sc_rec["max_spend_usd"]) if sc_rec.get("max_spend_usd") is not None else parsed.budget_usd
                lim_k = limits_by_pair.get((sid_k, ad_k))
                ad_cap_k = float(lim_k["max_spend_usd"]) if lim_k and lim_k.get("max_spend_usd") is not None else parsed.budget_usd
                rem_cap_k = lim_k.get("remaining_capacity") if lim_k else None
                if (rem_cap_k is not None and float(rem_cap_k) <= 0) or spend_k > min(sc_cap, ad_cap_k) + 0.02:
                    bundle_ok = False
                    break
                leg_allocs.append(
                    {
                        "ad_variant_id": ad_k,
                        "scope": {"scope_id": sid_k},
                        "allocation_usd": _clean_usd(spend_k),
                        "region": sc_rec.get("region") or sid_k,
                        "scope_cap": sc_cap,
                    }
                )
            if bundle_ok and leg_allocs:
                eligible_bundle_candidates.append((b_eval, leg_allocs))

        if eligible_bundle_candidates:
            eligible_bundle_candidates.sort(
                key=lambda x: (-int(x[0]["total_qualifying_orders"]), float(x[0]["total_spend_usd"]))
            )
            chosen_fixed_bundle, chosen_legs = eligible_bundle_candidates[0]
            for leg_a in chosen_legs:
                allocations.append(
                    {
                        "ad_variant_id": leg_a["ad_variant_id"],
                        "scope": leg_a["scope"],
                        "allocation_usd": leg_a["allocation_usd"],
                    }
                )
                remaining_budget = round(remaining_budget - float(leg_a["allocation_usd"]), 2)
                _add_ref(
                    leg_a["scope"]["scope_id"],
                    f"Fixed bundle '{chosen_fixed_bundle['option_name']}' funded {leg_a['ad_variant_id']} in {leg_a['region']} ({leg_a['scope']['scope_id']}) for ${leg_a['allocation_usd']} (cap=${_clean_usd(leg_a['scope_cap'])}).",
                )

    if not parsed.fixed_bundle_options:
        for c in candidates:
            if remaining_budget <= 0:
                break
            sid = c["scope_id"]
            rem_scope = scope_remaining.get(sid, parsed.budget_usd)
            if rem_scope <= 0:
                continue
            alloc_amt = min(remaining_budget, rem_scope, c["effective_cap"])
            if shared_cap_remaining is not None and c["ad_id"] in shared_cap_ads:
                alloc_amt = min(alloc_amt, shared_cap_remaining)
            if alloc_amt <= 0:
                continue
            alloc_clean = _clean_usd(alloc_amt)
            allocations.append(
                {
                    "ad_variant_id": c["ad_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": alloc_clean,
                }
            )
            scope_remaining[sid] = round(rem_scope - float(alloc_clean), 2)
            remaining_budget = round(remaining_budget - float(alloc_clean), 2)
            if shared_cap_remaining is not None and c["ad_id"] in shared_cap_ads:
                shared_cap_remaining = round(shared_cap_remaining - float(alloc_clean), 2)
            _add_ref(
                sid,
                f"Eligible scope {c['region']} ({sid}) funded {c['ad_id']} for ${alloc_clean} (cap=${_clean_usd(c['scope_cap'])}).",
            )
            _add_ref(
                c["delivery_id"],
                f"Delivery {c['delivery_id']} for {c['ad_id']} in {sid}: {c['qualifying_outcomes']} {parsed.success_event}, ${c['spend_usd']} spend.",
            )
            if parsed.full_budget_alternatives_mode:
                break

    allocated_sum = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
    unallocated_budget_usd = _clean_usd(max(0.0, parsed.budget_usd - allocated_sum))

    # Build comparisons_json from ab_tests and multi-product contribution comparisons
    comparisons: list[dict[str, Any]] = []
    causal_analyses: list[dict[str, Any]] = []
    if product_comparison_incomplete_reason:
        comparisons.append(
            {
                "status": "unavailable",
                "comparison_id": None,
                "arms": list((parsed.signed_contributions or {}).get("per_ad_usd", {}).keys()),
                "varied": ["product / ad variant", "signed contribution per qualifying unit"],
                "held_fixed": [f"as_of={as_of}", f"{parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%"],
                "finding": product_comparison_incomplete_reason,
            }
        )
    elif product_comparison_rows:
        parts = []
        for dm_k in product_comparison_rows:
            _add_ref(
                dm_k["delivery_id"],
                f"Product {dm_k['ad_variant_id']} ({dm_k['delivery_id']}): {dm_k['qualifying_outcomes']} qualifying units x ${dm_k['signed_contribution_per_unit_usd']:.2f} = ${dm_k['total_contribution_usd']:.2f} total contribution (net ${dm_k['primary']['value']:.2f}).",
            )
            parts.append(
                f"{dm_k['ad_variant_id']}: {dm_k['qualifying_outcomes']} qualifying units x "
                f"${dm_k['signed_contribution_per_unit_usd']:.2f} = ${dm_k['total_contribution_usd']:.2f} total contribution "
                f"(net ${dm_k['primary']['value']:.2f} after ${dm_k['spend_usd']:.2f} spend; "
                f"{dm_k['secondary']['name']}={dm_k['secondary']['value']}%)"
            )
        leader = allocations[0]["ad_variant_id"] if allocations else "none (guardrail/cap failed)"
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": None,
                "arms": [dm_k["ad_variant_id"] for dm_k in product_comparison_rows],
                "varied": ["product / ad variant", "signed contribution per qualifying unit"],
                "held_fixed": [
                    f"scope={product_comparison_rows[0]['scope']['scope_id']}",
                    f"budget=${_clean_usd(parsed.budget_usd)}",
                    f"{parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%",
                ],
                "finding": "; ".join(parts) + f". Leading product: {leader}.",
            }
        )
    ab_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence.get("ab_tests", []):
        ab_by_comp[row["comparison_id"]].append(row)

    _NON_POOLABLE_MARKERS = (
        "within each delivery only",
        "no cross-list",
        "cannot clear household overlap",
        "cannot be joined back",
        "never used the first-install",
        "publisher check",
        "is still open",
    )

    for comp_id, arms_rows in sorted(ab_by_comp.items()):
        arms_rows.sort(key=lambda x: (str(x.get("arm_id") or ""), str(x.get("delivery_id") or "")))
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for a in arms_rows:
            by_arm[str(a["arm_id"])].append(a)
        arm_names = list(by_arm.keys())
        changed = sorted({str(a.get("changed_element") or "").strip() for a in arms_rows if a.get("changed_element")})
        fixed = sorted({str(a.get("held_fixed") or "").strip() for a in arms_rows if a.get("held_fixed")})
        arm_findings: list[str] = []
        arm_summaries: list[dict[str, Any]] = []

        for arm_id, a_rows in by_arm.items():
            del_ids = [str(a["delivery_id"]) for a in a_rows]
            stats_list = [del_stats_by_id[did] for did in del_ids if did in del_stats_by_id]
            for a_row in a_rows:
                did = str(a_row["delivery_id"])
                st = del_stats_by_id.get(did)
                if st:
                    _add_ref(
                        did,
                        f"A/B {comp_id} {arm_id} ({did}, ad={st['ad_id']}, scope={st['scope_id']}): "
                        f"spend=${st['spend_usd']}, outcomes={st['qualifying_outcomes']}, "
                        f"{parsed.secondary_metric}={st['sec_val']}%.",
                    )
                    if st.get("out_report_id"):
                        _add_ref(
                            st["out_report_id"],
                            f"A/B {comp_id} {arm_id} ({did}): {st['qualifying_outcomes']} {parsed.success_event} (status={st['out_status']}).",
                        )
                    if st.get("sec_report_id"):
                        _add_ref(
                            st["sec_report_id"],
                            f"A/B {comp_id} {arm_id} ({did}): {parsed.secondary_metric}={st['sec_val']}% (status={st['sec_status']}).",
                        )

            if len(a_rows) == 1:
                st = stats_list[0] if stats_list else None
                if st:
                    arm_findings.append(
                        f"{arm_id} ({del_ids[0]}): {parsed.objective}={st['prim_val']}, "
                        f"{parsed.secondary_metric}={st['sec_val']}% (meets_limit={st['meets_limit']})"
                    )
                    arm_summaries.append(
                        {
                            "arm_id": arm_id,
                            "ad_id": st["ad_id"],
                            "delivery_ids": del_ids,
                            "spend_usd": st["spend_usd"],
                            "qualifying_outcomes": st["qualifying_outcomes"],
                            "primary_value": st["prim_val"],
                            "secondary_value": st["sec_val"],
                            "meets_limit": st["meets_limit"],
                            "non_poolable": False,
                        }
                    )
                continue

            assign_blob = " ".join(str(a.get("assignment_method") or "") for a in a_rows).lower()
            has_ineligible_scope = any(not st["is_scope_eligible"] for st in stats_list) or len(stats_list) < len(del_ids)
            has_non_poolable_notice = any(m in assign_blob for m in _NON_POOLABLE_MARKERS)
            all_confirmed = (
                len(stats_list) == len(del_ids)
                and all(st["out_status"] == "confirmed" and st["qualifying_outcomes"] is not None for st in stats_list)
                and all(st["sec_status"] == "confirmed" and st["sec_num"] is not None and st["sec_den"] for st in stats_list)
            )

            if not has_ineligible_scope and not has_non_poolable_notice and all_confirmed:
                pooled_spend = round(sum(float(st["spend_usd"]) for st in stats_list), 2)
                pooled_out = sum(int(st["qualifying_outcomes"]) for st in stats_list)
                pooled_num = sum(int(st["sec_num"]) for st in stats_list)
                pooled_den = sum(int(st["sec_den"]) for st in stats_list)
                pooled_sec = round((pooled_num / pooled_den) * 100.0, 2) if pooled_den > 0 else None
                pooled_meets = (
                    check_secondary_guardrail(pooled_sec, parsed.secondary_operator, parsed.secondary_limit_pct)
                    if pooled_sec is not None
                    else None
                )
                if parsed.objective == "cost_per_outcome":
                    pooled_prim = compute_cost_per_outcome(pooled_spend, pooled_out)
                elif parsed.objective == "max_confirmed_outcomes":
                    pooled_prim = pooled_out
                else:
                    pooled_prim = None
                block_desc = ", ".join(f"{st['delivery_id']}={st['prim_val']}" for st in stats_list)
                arm_findings.append(
                    f"{arm_id} ({' + '.join(del_ids)}, pooled): {parsed.objective}={pooled_prim} "
                    f"(spend=${pooled_spend}, outcomes={pooled_out}; blocks: {block_desc}), "
                    f"{parsed.secondary_metric}={pooled_sec}% ({pooled_num}/{pooled_den}, meets_limit={pooled_meets})"
                )
                arm_summaries.append(
                    {
                        "arm_id": arm_id,
                        "ad_id": stats_list[0]["ad_id"],
                        "delivery_ids": del_ids,
                        "spend_usd": pooled_spend,
                        "qualifying_outcomes": pooled_out,
                        "primary_value": pooled_prim,
                        "secondary_value": pooled_sec,
                        "meets_limit": pooled_meets,
                        "non_poolable": False,
                    }
                )
            else:
                reason_tag = (
                    "ineligible scope / unreconciled roster"
                    if has_ineligible_scope or has_non_poolable_notice
                    else "pending/unsettled delivery metrics"
                )
                parts = []
                for st in stats_list:
                    scope_note = "" if st["is_scope_eligible"] else ", ineligible scope"
                    parts.append(
                        f"{st['delivery_id']}: {parsed.objective}={st['prim_val']}, "
                        f"{parsed.secondary_metric}={st['sec_val']}% (meets_limit={st['meets_limit']}{scope_note})"
                    )
                arm_findings.append(
                    f"{arm_id} ({', '.join(del_ids)}; not pooled - {reason_tag}): " + "; ".join(parts)
                )
                first_elig = next((st for st in stats_list if st["is_scope_eligible"]), stats_list[0] if stats_list else None)
                arm_summaries.append(
                    {
                        "arm_id": arm_id,
                        "ad_id": first_elig["ad_id"] if first_elig else None,
                        "delivery_ids": del_ids,
                        "spend_usd": first_elig["spend_usd"] if first_elig else None,
                        "qualifying_outcomes": first_elig["qualifying_outcomes"] if first_elig else None,
                        "primary_value": first_elig["prim_val"] if first_elig else None,
                        "secondary_value": first_elig["sec_val"] if first_elig else None,
                        "meets_limit": first_elig["meets_limit"] if first_elig else None,
                        "non_poolable": True,
                    }
                )

        causal_info = analyze_ab_comparison_causality(comp_id, arm_summaries, arms_rows, ads_by_id, parsed)
        causal_analyses.append(causal_info)
        causal_note = (
            f" Scope: {causal_info['what_it_establishes']} Limitation: {causal_info['what_it_does_not_establish']}"
        )
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arm_names,
                "varied": changed[:2] if changed else ["variant assignment"],
                "held_fixed": fixed[:2] if fixed else ["audience", "placement"],
                "finding": ("; ".join(arm_findings) or "Completed comparison recorded.") + causal_note,
            }
        )
        _add_ref(comp_id, f"Completed A/B comparison across {', '.join(arm_names)} ({len(arms_rows)} delivery assignments).")

    replication_analysis = analyze_replication_scopes(parsed, evidence, allocations, causal_analyses, _add_ref)
    if replication_analysis["requested"] and replication_analysis["eligible_replication_scopes"] and parsed.test_pricing is None:
        rep_scopes = replication_analysis["eligible_replication_scopes"]
        winner_ad = allocations[0]["ad_variant_id"] if allocations else (causal_analyses[0]["improvement"]["treatment_ad_id"] if causal_analyses and causal_analyses[0].get("improvement") else "winning_variant")
        changed_el = causal_analyses[0]["changed_element"] if causal_analyses else "isolated creative element"
        comparisons.append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["incumbent_control", f"replicate_{winner_ad}_edit"],
                "varied": [changed_el],
                "held_fixed": [
                    f"target_scope={', '.join(s['scope_id'] for s in rep_scopes)}",
                    "audience",
                    "placement",
                    "offer",
                    "CTA",
                ],
                "decision_rule": (
                    f"Repeat {winner_ad} in {', '.join(s['scope_id'] for s in rep_scopes)} only via a controlled test; "
                    f"roll out if {parsed.objective} improves and {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%."
                ),
            }
        )

    if parsed.test_pricing is not None:
        min_test_cost = parsed.test_pricing["min_total_test_cost_usd"]
        comparisons.append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current_creative", "proposed_variant"],
                "varied": [parsed.draft_creative_question or "single isolated creative element"],
                "held_fixed": ["audience", "placement", "offer", "CTA"],
                "estimated_cost_usd": min_test_cost,
                "available_for_test_usd": unallocated_budget_usd,
                "fits_budget": float(unallocated_budget_usd) >= min_test_cost,
                "decision_rule": (
                    f"Switch if the variant improves {parsed.objective} while keeping "
                    f"{parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}% after settling."
                ),
            }
        )

    # Fixed bundle comparisons
    if fixed_bundle_evals:
        b_parts = []
        for b_ev in fixed_bundle_evals:
            b_parts.append(
                f"{b_ev['option_name']}: ${b_ev['total_spend_usd']} -> {b_ev['total_qualifying_orders']} orders, "
                f"combined_rate={b_ev['combined_secondary_rate_pct']}% "
                f"(combined_ok={b_ev['combined_guardrail_ok']}, per_market_ok={b_ev['per_market_guardrail_ok']})"
            )
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": None,
                "arms": [b_ev["option_name"] for b_ev in fixed_bundle_evals],
                "varied": ["fixed booking option and spend split"],
                "held_fixed": [f"budget=${_clean_usd(parsed.budget_usd)}", f"{parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%"],
                "finding": "; ".join(b_parts) + (f". Selected: {chosen_fixed_bundle['option_name']}." if chosen_fixed_bundle else ". No eligible bundle met guardrails."),
            }
        )

    # Retest decision comparison when conditional retest rule applies (e.g. only if settled == 0)
    retest_note = ""
    if parsed.retest_only_if_zero_settled_for_ad:
        target_ad = parsed.retest_only_if_zero_settled_for_ad
        target_dms = [d for d in decision_metrics if d["ad_variant_id"] == target_ad]
        settled_counts = [d.get("qualifying_outcomes") for d in target_dms if d["primary"]["status"] == "confirmed"]
        has_nonzero_settled = any(c is not None and c > 0 for c in settled_counts)
        if has_nonzero_settled:
            retest_note = (
                f" Retest for {target_ad} is NOT triggered because settled outcomes already exceed zero ({settled_counts})."
            )
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": None,
                    "arms": [f"{target_ad}_settled_check"],
                    "varied": ["follow-up creative retest gate"],
                    "held_fixed": [f"as_of={as_of}", "retest only if settled count == 0"],
                    "finding": f"{target_ad} has confirmed non-zero outcomes ({settled_counts}), so no follow-up retest is proposed.",
                }
            )
        else:
            retest_note = f" Follow-up retest for {target_ad} is supported because settled outcomes are 0/unconfirmed by {as_of}."
            comparisons.append(
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": [f"{target_ad}_control", f"{target_ad}_revised_creative"],
                    "varied": ["single creative revision"],
                    "held_fixed": ["audience", "placement", "offer"],
                    "available_for_test_usd": unallocated_budget_usd,
                    "decision_rule": f"Retest {target_ad} only if settled count remains 0; switch if {parsed.objective} improves and {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%.",
                }
            )

    ref_analyses = analyze_referenced_deliveries(
        parsed,
        evidence,
        scopes_by_id,
        ads_by_id,
        outcomes_by_del,
        secondary_by_del,
        _add_ref,
    )

    for ra in ref_analyses:
        if ra.get("found_by_as_of"):
            ref_arm = f"{ra['ad_id']}@{ra['scope_id']} ({ra['delivery_id']})"
            alt_arms = [f"{dm['ad_variant_id']}@{dm['scope']['scope_id']}" for dm in decision_metrics[:2]]
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": None,
                    "reference_delivery_id": ra["delivery_id"],
                    "arms": [ref_arm] + [a for a in alt_arms if a != ref_arm],
                    "varied": [
                        "reference benchmark validity vs eligible client placement(s)",
                        "funnel event vs confirmed qualifying outcome stage",
                    ],
                    "held_fixed": [f"as_of={as_of}", f"client_success_event={parsed.success_event}"],
                    "finding": ra["verdict_text"],
                }
            )
        else:
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": None,
                    "reference_delivery_id": ra["delivery_id"],
                    "arms": [ra["delivery_id"]],
                    "varied": ["reference delivery availability"],
                    "held_fixed": [f"as_of={as_of}"],
                    "finding": ra["verdict_text"],
                }
            )

    breakdown_analysis = analyze_ad_scope_breakdown(
        parsed,
        evidence,
        decision_metrics,
        allocations,
        del_stats_by_id,
        _add_ref,
    )

    # Ensure multiple evaluated alternatives always have a grounded historical comparison
    has_alt_comparison = any(
        (c.get("comparison_id") is not None or not c.get("reference_delivery_id"))
        and c.get("status") == "analyzed"
        for c in comparisons
    )
    if not has_alt_comparison and len(decision_metrics) >= 2:
        alt_arms: list[str] = []
        alt_parts: list[str] = []
        alt_structured: list[dict[str, Any]] = []
        comp_refs: list[str] = []
        for dm in decision_metrics:
            lbl = f"{dm['ad_variant_id']}@{dm['scope']['scope_id']}"
            if lbl not in alt_arms:
                alt_arms.append(lbl)
            did = dm["delivery_id"]
            st_d = del_stats_by_id.get(did, {})
            sc_obj = scopes_by_id.get(dm["scope"]["scope_id"], {})
            cap_val = sc_obj.get("max_spend_usd")
            for rid in (dm["scope"]["scope_id"], did, st_d.get("out_report_id"), st_d.get("sec_report_id")):
                if rid and rid not in comp_refs:
                    comp_refs.append(rid)
            alt_structured.append(
                {
                    "ad_variant_id": dm["ad_variant_id"],
                    "scope_id": dm["scope"]["scope_id"],
                    "delivery_id": did,
                    "scope_eligible": str(sc_obj.get("eligible")) in ("1", "True", "true"),
                    "scope_max_spend_usd": float(cap_val) if cap_val is not None else None,
                    "spend_usd": dm["spend_usd"],
                    "confirmed_outcomes": dm["qualifying_outcomes"],
                    "primary_metric": dm["primary"]["name"],
                    "historical_primary_value": dm["primary"]["value"],
                    "secondary_metric": dm["secondary"]["name"],
                    "secondary_value_pct": dm["secondary"]["value"],
                    "guardrail_operator": dm["secondary"]["operator"],
                    "guardrail_limit_pct": dm["secondary"]["limit"],
                    "meets_limit": dm["secondary"]["meets_limit"],
                }
            )
            cap_note = f", scope_max_spend_usd=${float(cap_val)}" if cap_val is not None else ""
            alt_parts.append(
                f"{lbl} ({did}{cap_note}): historical spend=${dm['spend_usd']}, "
                f"outcomes={dm['qualifying_outcomes']}, {dm['primary']['name']}={dm['primary']['value']} "
                f"({dm['primary']['status']}), {dm['secondary']['name']}={dm['secondary']['value']}% "
                f"(meets_limit={dm['secondary']['meets_limit']})"
            )
        if len(alt_arms) >= 2:
            finding_text = "Historical observed comparison (not a randomized A/B test or guaranteed future projection): " + "; ".join(alt_parts)
            if breakdown_analysis.get("summary"):
                finding_text += f". Breakdown note: {breakdown_analysis['summary']}"
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": None,
                    "arms": alt_arms,
                    "alternatives": alt_structured,
                    "varied": ["ad variant and/or eligible scope"],
                    "held_fixed": [f"as_of={as_of}", f"{parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%"],
                    "evidence_refs": comp_refs,
                    "comparability_limitations": (
                        "Historical observed comparison without documented randomized A/B assignment; "
                        "does not isolate single creative elements or guarantee identical future returns."
                    ),
                    "finding": finding_text,
                }
            )

    # Ensure Test Design & Budget Split / follow-up test questions emit a proposed test when unallocated or requested
    q_low_full = str((evidence.get("request") or {}).get("question") or "").lower()
    if (
        not any(c.get("status") == "proposed" for c in comparisons)
        and (
            parsed.primary_group_label == "Test Design & Budget Split"
            or any(k in q_low_full for k in ("what to test", "propose", "follow-up test", "next test", "split the budget"))
        )
        and not parsed.retest_only_if_zero_settled_for_ad
    ):
        top_ad = allocations[0]["ad_variant_id"] if allocations else (decision_metrics[0]["ad_variant_id"] if decision_metrics else "incumbent_ad")
        comparisons.append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": [f"{top_ad}_control", f"{top_ad}_single_edit_variant"],
                "varied": [parsed.draft_creative_question or "single isolated creative element"],
                "held_fixed": ["eligible audience", "placement", "offer", "CTA"],
                "available_for_test_usd": unallocated_budget_usd,
                "decision_rule": (
                    f"Run a controlled A/B test using available unallocated room (${unallocated_budget_usd}); "
                    f"adopt only if {parsed.objective} improves and {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}% after settling."
                ),
            }
        )

    # Creative recommendations from video_segment_metrics, A/B isolated edits, peer benchmarks, & placement requirements
    creative_recs: list[dict[str, Any]] = []
    funded_ad_ids = {a["ad_variant_id"] for a in allocations}
    vsegs_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for vs in evidence.get("video_segment_metrics", []):
        vsegs_by_del[vs["delivery_id"]].append(vs)

    for pass_funded_only in (True, False):
        if creative_recs:
            break
        for d in evidence.get("deliveries", []):
            if pass_funded_only and d["ad_id"] not in funded_ad_ids:
                continue
            if d["delivery_id"] in vsegs_by_del:
                segs = sorted(
                    vsegs_by_del[d["delivery_id"]],
                    key=lambda s: int(s.get("cta_clicks") or 0),
                    reverse=True,
                )
                best_seg = segs[0]
                ref_range = _format_ms_range(
                    int(best_seg["segment_start_ms"]), int(best_seg["segment_end_ms"])
                )
                creative_recs.append(
                    {
                        "ad_variant_id": d["ad_id"],
                        "element": "video opening",
                        "reference": ref_range,
                        "proposed_change": (
                            f"Test moving the high-engagement segment ({ref_range}, "
                            f"{best_seg['cta_clicks']} CTA clicks) to the opening frame."
                        ),
                    }
                )
                _add_ref(
                    best_seg["segment_report_id"],
                    f"Video segment {ref_range} for {d['ad_id']} ({d['delivery_id']}) recorded {best_seg['cta_clicks']} CTA clicks.",
                )
                break

    if not creative_recs and causal_analyses:
        ca0 = causal_analyses[0]
        win_ad = allocations[0]["ad_variant_id"] if allocations else (ca0.get("improvement", {}) or {}).get("treatment_ad_id")
        if ca0.get("isolated_element"):
            creative_recs.append(
                {
                    "ad_variant_id": win_ad,
                    "element": ca0["isolated_element"],
                    "reference": ca0["comparison_id"],
                    "proposed_change": (
                        f"Retain the tested {ca0['isolated_element']} in eligible scope(s); "
                        "test via controlled A/B comparison before expanding to other audiences or regions."
                    ),
                }
            )
        elif ca0.get("multiple_elements_changed"):
            creative_recs.append(
                {
                    "ad_variant_id": win_ad,
                    "element": ca0["changed_element"],
                    "reference": ca0["comparison_id"],
                    "proposed_change": (
                        f"Test one creative variable at a time because {ca0['comparison_id']} changed {ca0['changed_element']} together."
                    ),
                }
            )

    if not creative_recs and (parsed.placement_requirement or parsed.draft_creative_question):
        creative_recs.append(
            {
                "ad_variant_id": allocations[0]["ad_variant_id"] if allocations else None,
                "element": "creative placement cue",
                "reference": parsed.placement_requirement or "campaign creative",
                "proposed_change": parsed.draft_creative_question
                or f"Retain required element: {parsed.placement_requirement}.",
            }
        )

    peer_ads = [a for a in evidence.get("ads", []) if a.get("ad_source") == "peer"]
    if not creative_recs and peer_ads and (
        parsed.primary_group_label == "Peer Benchmark & Idea Transfer"
        or any(k in q_low_full for k in ("peer", "competitor", "creative test", "new creative", "draft", "brief for", "opening"))
    ):
        p_ad = peer_ads[0]
        creative_recs.append(
            {
                "ad_variant_id": None,
                "element": "peer creative benchmark idea",
                "reference": f"{p_ad['ad_id']} ({p_ad.get('media_path') or p_ad.get('cta') or 'peer ad'})",
                "proposed_change": (
                    f"Use peer {p_ad['ad_id']} only as an unvalidated creative hypothesis for an isolated client test; "
                    "do not fund peer ads or assume peer engagement transfers without testing."
                ),
            }
        )
        _add_ref(
            p_ad["ad_id"],
            f"Peer ad {p_ad['ad_id']} (ad_source=peer, non-fundable) referenced as creative benchmark/hypothesis only.",
        )

    # Extra question-specific facts (planning deck misattribution, min outcome gate, shared cap, unallocated reason)
    deck_rows = [o for o in evidence.get("outcomes", []) if "planning_deck" in str(o.get("event") or "").lower()]
    deck_note = ""
    if deck_rows:
        dr = deck_rows[0]
        d_match = next((d for d in evidence.get("deliveries", []) if d["delivery_id"] == dr["delivery_id"]), None)
        deck_note = (
            f" Deck audit ({dr['report_id']}): planning deck credited {dr['count']} to {d_match['ad_id'] if d_match else dr['delivery_id']}, "
            f"whereas delivery-level settled reports govern eligibility and ranking."
        )
        _add_ref(dr["report_id"], f"Planning deck attribution row {dr['report_id']} verified against delivery-level outcome_reports.")

    min_gate_note = ""
    if parsed.min_confirmed_outcomes is not None:
        gate_parts = [
            f"{dm['ad_variant_id']}={dm['qualifying_outcomes']}{'>=' if (dm['qualifying_outcomes'] or 0) >= parsed.min_confirmed_outcomes else '<'}{parsed.min_confirmed_outcomes}"
            for dm in decision_metrics
            if dm["primary"]["status"] == "confirmed"
        ]
        if gate_parts:
            min_gate_note = f" Minimum confirmed outcome gate (>= {parsed.min_confirmed_outcomes}): {', '.join(gate_parts)}."

    shared_cap_note = ""
    if shared_cap_info and shared_cap_info.get("active_cap_usd") is not None:
        shared_cap_note = (
            f" Shared cap constraint: active limit ${shared_cap_info['active_cap_usd']} "
            f"(effective {shared_cap_info['active_effective_on']} <= {as_of}) across {', '.join(shared_cap_ads)}."
        )

    unalloc_reason_note = ""
    if float(unallocated_budget_usd) > 0.01 and allocations:
        unalloc_reasons: list[str] = []
        if shared_cap_info and shared_cap_info.get("active_cap_usd") is not None:
            unalloc_reasons.append(f"shared cap ${shared_cap_info['active_cap_usd']}")
        if any(s.get("max_spend_usd") is not None for s in evidence.get("scopes", [])) or evidence.get("ad_limits"):
            unalloc_reasons.append("eligible scope/ad spend caps")
        if excl_unsettled > 0:
            unalloc_reasons.append("pending/unsettled metrics")
        if excl_guardrail > 0:
            unalloc_reasons.append("guardrail exclusions")
        if chosen_fixed_bundle:
            unalloc_reasons.append(f"fixed bundle spend (${chosen_fixed_bundle['total_spend_usd']})")
        why_str = ", ".join(unalloc_reasons) if unalloc_reasons else "eligible placement limits"
        unalloc_reason_note = f" Remaining ${unallocated_budget_usd} stays unallocated due to {why_str}."

    peer_note = ""
    if peer_ads and ("peer" in q_low_full or "competitor" in q_low_full or parsed.primary_group_label == "Peer Benchmark & Idea Transfer"):
        peer_note = (
            f" Peer ad(s) {', '.join(a['ad_id'] for a in peer_ads)} are non-fundable reference ideas only; "
            "compare only when goal, audience, and measurement window match."
        )

    ref_note = ""
    if ref_analyses:
        ref_note = " " + " ".join(ra["verdict_text"] for ra in ref_analyses)

    if product_comparison_incomplete_reason:
        rationale = (
            f"Cannot select a leading product by {as_of}: {product_comparison_incomplete_reason} "
            f"${unallocated_budget_usd} remains unallocated.{ref_note}{unalloc_reason_note}"
        )
    elif chosen_fixed_bundle and allocations:
        alloc_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in allocations
        )
        rationale = (
            f"Selected fixed option '{chosen_fixed_bundle['option_name']}' ({alloc_desc}; total ${chosen_fixed_bundle['total_spend_usd']}, "
            f"projected {chosen_fixed_bundle['total_qualifying_orders']} qualifying orders from historical observed rates at {chosen_fixed_bundle['combined_secondary_rate_pct']}% combined rate <= {parsed.secondary_limit_pct}%), "
            f"leaving ${unallocated_budget_usd} unallocated because fixed bundle spend is ${chosen_fixed_bundle['total_spend_usd']} of ${parsed.budget_usd}.{unalloc_reason_note}"
        )
    elif product_comparison_rows and allocations:
        summary_parts = [
            f"{dm_k['ad_variant_id']}: {dm_k['qualifying_outcomes']} historical units from ${dm_k['spend_usd']} spend x ${dm_k['signed_contribution_per_unit_usd']:.2f} = ${dm_k['total_contribution_usd']:.2f} historical contribution (historical net ${dm_k['primary']['value']:.2f}, {dm_k['secondary']['value']}%)"
            for dm_k in product_comparison_rows
        ]
        alloc_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in allocations
        )
        rationale = (
            f"Historical observed product contribution ({'; '.join(summary_parts)}). "
            f"Proposed new allocation: {alloc_desc} satisfying {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%, "
            f"leaving ${unallocated_budget_usd} unallocated. Historical contribution totals do not guarantee identical future block returns."
            f"{shared_cap_note}{unalloc_reason_note}"
        )
    elif allocations:
        alloc_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in allocations
        )
        if causal_analyses:
            ca = causal_analyses[0]
            imp = ca.get("improvement") or {}
            lift_text = ""
            if imp:
                lift_text = (
                    f" Historical observed {parsed.objective}: {imp['treatment_ad_id']} ({imp['treatment_arm']}) achieved "
                    f"{ca['arms'][-1]['primary_value']} vs {imp['control_ad_id']} ({imp['control_arm']}) at "
                    f"{ca['arms'][0]['primary_value']} ({imp['outcomes_delta']:+d} qualifying outcomes)."
                )
            arm_sec_parts = [
                f"{arm['ad_id']} ({arm['arm_id']})={arm['secondary_value']}%"
                if arm.get("secondary_value") is not None
                else f"{arm['ad_id']} ({arm['arm_id']})={arm.get('secondary_status', 'pending')}"
                for arm in ca.get("arms", [])
            ]
            sec_detail = f" ({'; '.join(arm_sec_parts)})" if arm_sec_parts else ""
            if ca["all_arms_passed_guardrail"]:
                guard_text = f" Both arms passed {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%{sec_detail}."
            elif ca["failed_guardrail_arms"]:
                guard_text = f" Guardrail {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}% failed in {ca['failed_guardrail_arms']}{sec_detail}."
            else:
                guard_text = f" Guardrail {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}% settlement pending in {ca['pending_arms']}{sec_detail}."
            rep_text = f" Replication: {replication_analysis['recommended_action']}" if replication_analysis["requested"] else ""
            rationale = (
                f"Proposed allocation: {alloc_desc} (leaving ${unallocated_budget_usd} unallocated). "
                f"{ca['what_it_establishes']}{lift_text}{guard_text}{rep_text}"
                f"{deck_note}{min_gate_note}{shared_cap_note}{retest_note}{peer_note}{unalloc_reason_note} "
                f"Uncertainty: {ca['what_it_does_not_establish']}"
            )
        else:
            rep_text = f" Replication: {replication_analysis['recommended_action']}" if replication_analysis["requested"] else ""
            hist_parts = [
                f"{dm['ad_variant_id']}@{dm['scope']['scope_id']} (hist spend=${dm['spend_usd']}, out={dm['qualifying_outcomes']}, {dm['primary']['name']}={dm['primary']['value']}, {dm['secondary']['name']}={dm['secondary']['value']}%)"
                for dm in sorted(
                    decision_metrics,
                    key=lambda x: (x["ad_variant_id"] not in funded_ad_ids, -(x["qualifying_outcomes"] or 0)),
                )
                if dm["primary"]["status"] == "confirmed"
            ]
            inelig_sids = [
                s["scope_id"]
                for s in evidence.get("scopes", [])
                if s.get("case_id") == parsed.case_id and str(s.get("eligible")) not in ("1", "True", "true")
            ]
            inelig_note = f" Excluded ineligible scope(s) {', '.join(inelig_sids)}." if inelig_sids else ""
            bd_note = f" {breakdown_analysis['summary']}" if breakdown_analysis.get("summary") else ""
            obs_note = " Observational comparison without documented randomized A/B assignment; no single-element causal claim." if (len(hist_parts) >= 2 and not evidence.get("ab_tests")) else ""
            hist_summary = f" Historical observed: {'; '.join(hist_parts[:4])} (not a guaranteed future forecast)." if hist_parts else ""
            rationale = (
                f"{ref_note.strip() + ' ' if ref_note else ''}Proposed new allocation: {alloc_desc} based on settled {as_of} evidence satisfying "
                f"{parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%, "
                f"leaving ${unallocated_budget_usd} unallocated.{hist_summary}{bd_note}{obs_note}{inelig_note}{deck_note}{min_gate_note}{shared_cap_note}{retest_note}{peer_note}{rep_text}{unalloc_reason_note}"
            )
    else:
        if excl_nonpositive_net_value > 0 and excl_guardrail == 0 and excl_unsettled == 0 and excl_min_outcomes == 0:
            rationale = (
                f"Eligible campaign placements met {parsed.secondary_metric} "
                f"{parsed.secondary_operator} {parsed.secondary_limit_pct}% by {as_of}, "
                f"but all projected non-positive net_value ({', '.join(nonpositive_net_notes)}); "
                f"${unallocated_budget_usd} remains unallocated."
            )
        elif excl_guardrail > 0 and excl_nonpositive_net_value == 0:
            rationale = (
                f"No eligible campaign placements met {parsed.secondary_metric} "
                f"{parsed.secondary_operator} {parsed.secondary_limit_pct}% with settled data and positive cap by {as_of}; "
                f"${unallocated_budget_usd} remains unallocated.{min_gate_note}"
            )
        else:
            reasons: list[str] = []
            if excl_guardrail > 0:
                reasons.append(
                    f"failed {parsed.secondary_metric} {parsed.secondary_operator} {parsed.secondary_limit_pct}%"
                )
            if excl_nonpositive_net_value > 0:
                reasons.append(f"non-positive net_value ({', '.join(nonpositive_net_notes)})")
            if excl_min_outcomes > 0:
                reasons.append(f"below min_confirmed_outcomes={parsed.min_confirmed_outcomes}")
            if excl_unsettled > 0:
                reasons.append(f"pending/unsettled metrics by {as_of}")
            if excl_zero_cap > 0:
                reasons.append("zero remaining cap/capacity")
            reason_text = "; ".join(reasons) if reasons else f"no eligible settled placements with positive cap by {as_of}"
            rationale = (
                f"No eligible campaign placements qualified ({reason_text}); "
                f"${unallocated_budget_usd} remains unallocated.{min_gate_note}"
            )

    return {
        "case_id": parsed.case_id,
        "allocations": allocations,
        "unallocated_budget_usd": unallocated_budget_usd,
        "decision_metrics": decision_metrics,
        "creative_recommendations": creative_recs,
        "comparisons": comparisons,
        "evidence_refs": evidence_refs,
        "rationale": rationale,
        "causal_analyses": causal_analyses,
        "replication_analysis": replication_analysis,
        "referenced_deliveries_analysis": ref_analyses,
        "breakdown_analysis": breakdown_analysis,
    }
