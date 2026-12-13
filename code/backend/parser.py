"""Deterministic parser for marketing_requests.csv with optional LLM augmentation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any


GROUP_LABELS: dict[str, str] = {
    "direct_efficiency_allocation": "Direct Efficiency Allocation",
    "peer_benchmark": "Peer Benchmark & Idea Transfer",
    "versioning_settlement_and_cutoff": "Versioning, Settlement & Cutoff",
    "min_outcome_threshold": "Minimum Outcome Gate",
    "deck_verification_and_rollout": "Deck Verification & Rollout",
    "test_design_and_budgeting": "Test Design & Budget Split",
    "causal_creative_claim": "Causal Creative Claim Isolation",
    "block_booking_or_reservation": "Block Booking / Reservation",
    "creative_media_and_compliance_review": "Creative Media & Compliance",
    "disappointing_launch_retest": "Disappointing Launch Retest",
    "shared_cap_rollout_and_test": "Shared Cap Rollout & Test",
    "ab_report_transferability": "A/B Report Transferability",
    "audit_and_reconciliation": "Audit & Reconciliation",
    "fixed_bundle_optimization": "Fixed Bundle Optimization",
    "placement_and_brief_review": "Placement & Brief Review",
}


def _parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def classify_reasoning_groups(question: str) -> tuple[str, list[str]]:
    """Classify a request question into primary and secondary reasoning tags."""
    ql = question.lower()
    tags: list[str] = []

    if "fixed booking options" in ql or "two-market bundle" in ql:
        tags.append("fixed_bundle_optimization")
    if "reference extract" in ql or "usable benchmark" in ql or "engagement target" in ql:
        tags.append("peer_benchmark")
    if (
        "book at most one complete block" in ql
        or "reservations are full-budget alternatives" in ql
        or "one more $" in ql
        or "one activation block" in ql
        or "reserved one" in ql
    ):
        tags.append("block_booking_or_reservation")
    if "shared cap" in ql:
        tags.append("shared_cap_rollout_and_test")
    if "at least" in ql and "before funding an unproven option" in ql:
        tags.append("min_outcome_threshold")
    if "settled count of zero" in ql or "disappointing launch" in ql:
        tags.append("disappointing_launch_retest")
    if (
        "propose one follow-up a/b test" in ql
        or "design a test" in ql
        or "recommend a text-only a/b test" in ql
        or "design a comparison" in ql
        or "price the" in ql
        or "separate test slot" in ql
        or "whether the balance can buy" in ql
    ):
        tags.append("test_design_and_budgeting")
    if "credits a single creative edit" in ql or "what can we claim" in ql:
        tags.append("causal_creative_claim")
    if (
        "placement approval requires" in ql
        or "placement review" in ql
        or "actual art" in ql
        or "actual shoe" in ql
        or "actual clips" in ql
        or "actual product image" in ql
        or "delivered opening" in ql
        or "storefront artwork" in ql
        or "sign-off" in ql
        or "works without sound" in ql
    ):
        tags.append("creative_media_and_compliance_review")
    if "audited" in ql or "audit" in ql or "reconcile" in ql:
        tags.append("audit_and_reconciliation")
    if (
        "disagree" in ql
        or "operating cutoff" in ql
        or "seven-day reconciliation" in ql
        or "settles" in ql
        or "operational" in ql
    ):
        tags.append("versioning_settlement_and_cutoff")
    if (
        "which creative earns the next" in ql
        or "most efficient qualified delivery" in ql
        or "which breakdown matters" in ql
    ):
        tags.append("direct_efficiency_allocation")
    if "latest performance deck credits" in ql:
        tags.append("deck_verification_and_rollout")
    if "review the a/b report" in ql:
        tags.append("ab_report_transferability")
    if not tags:
        tags.append("placement_and_brief_review")

    return tags[0], tags


def _extract_shared_caps(question: str, as_of: str) -> dict[str, Any] | None:
    ads_match = re.search(
        r"shared cap covers (ad_\d+) and (ad_\d+) together", question, re.IGNORECASE
    )
    versions = re.findall(
        r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)",
        question,
        re.IGNORECASE,
    )
    if not ads_match and not versions:
        return None

    as_of_d = _parse_iso_date(as_of)
    parsed_versions = []
    for eff_str, amt_str in versions:
        eff_d = _parse_iso_date(eff_str)
        eligible = bool(eff_d and as_of_d and eff_d <= as_of_d)
        parsed_versions.append(
            {
                "effective_on": eff_str,
                "cap_usd": float(amt_str),
                "eligible_by_as_of": eligible,
            }
        )
    parsed_versions.sort(key=lambda v: v["effective_on"])
    eligible_versions = [v for v in parsed_versions if v["eligible_by_as_of"]]
    active = eligible_versions[-1] if eligible_versions else None

    return {
        "covered_ads": [ads_match.group(1), ads_match.group(2)] if ads_match else [],
        "versions": parsed_versions,
        "active_cap_usd": active["cap_usd"] if active else None,
        "active_effective_on": active["effective_on"] if active else None,
    }


def _extract_signed_contributions(question: str, as_of: str) -> dict[str, Any] | None:
    m = re.search(
        r"signed contribution terms published and effective on (\d{4}-\d{2}-\d{2}) are "
        r"\$(\d+(?:\.\d+)?) per qualifying unit for (ad_\d+) and \$(\d+(?:\.\d+)?) for (ad_\d+)",
        question,
        re.IGNORECASE,
    )
    if not m:
        return None
    eff_str = m.group(1)
    as_of_d = _parse_iso_date(as_of)
    eff_d = _parse_iso_date(eff_str)
    return {
        "effective_on": eff_str,
        "eligible_by_as_of": bool(eff_d and as_of_d and eff_d <= as_of_d),
        "per_ad_usd": {
            m.group(3): float(m.group(2)),
            m.group(5): float(m.group(4)),
        },
        "already_reflects_returns_and_credits": "already reflect returns" in question.lower(),
    }


def _extract_test_pricing(question: str) -> dict[str, Any] | None:
    per_arm = re.search(
        r"requires at least \$(\d+(?:\.\d+)?) of media per arm", question, re.IGNORECASE
    )
    setup_fee = re.search(
        r"one-time \$(\d+(?:\.\d+)?) setup fee", question, re.IGNORECASE
    )
    if not per_arm and not setup_fee:
        return None
    media_per_arm = float(per_arm.group(1)) if per_arm else 0.0
    setup = float(setup_fee.group(1)) if setup_fee else 0.0
    return {
        "media_per_arm_usd": media_per_arm,
        "arms": 2,
        "setup_fee_usd": setup,
        "min_total_test_cost_usd": round(media_per_arm * 2 + setup, 2),
    }


def _extract_fixed_bundle_options(question: str) -> list[dict[str, Any]]:
    """Extract inline fixed booking options (e.g. case_293, case_442)."""
    if "fixed booking options" not in question.lower():
        return []
    options: list[dict[str, Any]] = []

    m1 = re.search(
        r"([A-Za-z ]+? video): spend \$(\d+(?:\.\d+)?) on (ad_\d+) in ([A-Za-z ]+?) for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls",
        question,
        re.IGNORECASE,
    )
    if m1:
        options.append(
            {
                "option_name": m1.group(1).strip(),
                "legs": [
                    {
                        "market": m1.group(4).strip(),
                        "ad_id": m1.group(3),
                        "spend_usd": float(m1.group(2)),
                        "qualifying_orders": int(m1.group(5)),
                        "installs": int(m1.group(6)),
                        "uninstalls": int(m1.group(7)),
                    }
                ],
                "overlaps_with": ["Two-market bundle"],
            }
        )

    m2 = re.search(
        r"([A-Za-z ]+? text): spend \$(\d+(?:\.\d+)?) on (ad_\d+) in ([A-Za-z ]+?) for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls?",
        question,
        re.IGNORECASE,
    )
    if m2:
        options.append(
            {
                "option_name": m2.group(1).strip(),
                "legs": [
                    {
                        "market": m2.group(4).strip(),
                        "ad_id": m2.group(3),
                        "spend_usd": float(m2.group(2)),
                        "qualifying_orders": int(m2.group(5)),
                        "installs": int(m2.group(6)),
                        "uninstalls": int(m2.group(7)),
                    }
                ],
                "overlaps_with": ["Two-market bundle"],
            }
        )

    m3 = re.search(
        r"(Two-market bundle): spend \$(\d+(?:\.\d+)?) on ([A-Za-z ]+?) (ad_\d+) for (\d+) qualifying orders and \$(\d+(?:\.\d+)?) on ([A-Za-z ]+?) (ad_\d+) for (\d+)\.\s*"
        r"The bundle projects (\d+) uninstalls? from (\d+) ([A-Za-z ]+?) installs and (\d+) from (\d+) ([A-Za-z ]+?) installs",
        question,
        re.IGNORECASE,
    )
    if m3:
        options.append(
            {
                "option_name": m3.group(1).strip(),
                "legs": [
                    {
                        "market": m3.group(3).strip(),
                        "ad_id": m3.group(4),
                        "spend_usd": float(m3.group(2)),
                        "qualifying_orders": int(m3.group(5)),
                        "installs": int(m3.group(11)),
                        "uninstalls": int(m3.group(10)),
                    },
                    {
                        "market": m3.group(7).strip(),
                        "ad_id": m3.group(8),
                        "spend_usd": float(m3.group(6)),
                        "qualifying_orders": int(m3.group(9)),
                        "installs": int(m3.group(14)),
                        "uninstalls": int(m3.group(13)),
                    },
                ],
                "overlaps_with": [
                    o["option_name"] for o in options
                ],
            }
        )
    return options


@dataclass
class ParsedRequest:
    case_id: str
    campaign_id: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    primary_group: str
    primary_group_label: str
    reasoning_groups: list[str]
    referenced_ads: list[str]
    referenced_deliveries: list[str]
    shared_cap: dict[str, Any] | None
    signed_contributions: dict[str, Any] | None
    min_confirmed_outcomes: int | None
    retest_only_if_zero_settled_for_ad: str | None
    block_booking_mode: bool
    full_budget_alternatives_mode: bool
    round_projected_outcomes_down: bool
    test_pricing: dict[str, Any] | None
    fixed_bundle_options: list[dict[str, Any]]
    per_market_secondary_cap_pct: float | None
    draft_creative_question: str | None
    placement_requirement: str | None
    requires_sqlite_scope_and_delivery: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_request_row(row: dict[str, Any]) -> ParsedRequest:
    """Parse a single row from marketing_requests.csv into structured rules."""
    question = str(row["question"])
    as_of = str(row["as_of"])
    primary_group, groups = classify_reasoning_groups(question)

    ads = sorted(set(re.findall(r"\bad_\d+\b", question)))
    deliveries = sorted(set(re.findall(r"\bdelivery_\d+\b", question)))

    shared_cap = _extract_shared_caps(question, as_of)
    signed_contributions = _extract_signed_contributions(question, as_of)
    test_pricing = _extract_test_pricing(question)
    fixed_bundles = _extract_fixed_bundle_options(question)

    min_out_m = re.search(
        r"Require at least (\d+) confirmed outcomes before funding an unproven option",
        question,
        re.IGNORECASE,
    )
    min_confirmed_outcomes = int(min_out_m.group(1)) if min_out_m else None

    zero_retest_m = re.search(
        r"Recommend a follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero",
        question,
        re.IGNORECASE,
    )
    retest_ad = zero_retest_m.group(1) if zero_retest_m else None

    draft_q_m = re.search(
        r"draft creative question is [‘'\"]([^’'\"]+)[’'\"]",
        question,
        re.IGNORECASE,
    )
    draft_creative_question = draft_q_m.group(1).strip() if draft_q_m else None

    placement_m = re.search(
        r"Placement approval requires the shipped creative to use ([^.]+)\.",
        question,
        re.IGNORECASE,
    )
    placement_req = placement_m.group(1).strip() if placement_m else None

    per_mkt_cap_m = re.search(
        r"(\d+(?:\.\d+)?)% uninstall cap in every funded market",
        question,
        re.IGNORECASE,
    )
    per_market_secondary_cap_pct = float(per_mkt_cap_m.group(1)) if per_mkt_cap_m else None

    ov_raw = row.get("outcome_value_usd")
    ic_raw = row.get("incentive_cost_usd")
    outcome_val = None if ov_raw is None or str(ov_raw).strip() == "" or str(ov_raw).lower() == "nan" else float(ov_raw)
    incentive_cost = None if ic_raw is None or str(ic_raw).strip() == "" or str(ic_raw).lower() == "nan" else float(ic_raw)

    warnings: list[str] = []
    if shared_cap and any(not v["eligible_by_as_of"] for v in shared_cap["versions"]):
        warnings.append("Contains shared cap version dated after as_of; excluded by cutoff.")
    if signed_contributions and not signed_contributions["eligible_by_as_of"]:
        warnings.append("Signed contribution terms are effective after as_of; cannot apply.")

    return ParsedRequest(
        case_id=str(row["case_id"]),
        campaign_id=str(row["campaign_id"]),
        as_of=as_of,
        decision_deadline=str(row["decision_deadline"]),
        budget_usd=float(row["budget_usd"]),
        objective=str(row["objective"]),
        success_event=str(row["success_event"]),
        outcome_value_usd=outcome_val,
        incentive_cost_usd=incentive_cost,
        secondary_metric=str(row["secondary_metric"]),
        secondary_operator=str(row["secondary_operator"]),
        secondary_limit_pct=float(row["secondary_limit_pct"]),
        primary_group=primary_group,
        primary_group_label=GROUP_LABELS.get(primary_group, primary_group),
        reasoning_groups=groups,
        referenced_ads=ads,
        referenced_deliveries=deliveries,
        shared_cap=shared_cap,
        signed_contributions=signed_contributions,
        min_confirmed_outcomes=min_confirmed_outcomes,
        retest_only_if_zero_settled_for_ad=retest_ad,
        block_booking_mode="book at most one complete block" in question.lower(),
        full_budget_alternatives_mode="reservations are full-budget alternatives" in question.lower(),
        round_projected_outcomes_down="round" in question.lower() and "down" in question.lower(),
        test_pricing=test_pricing,
        fixed_bundle_options=fixed_bundles,
        per_market_secondary_cap_pct=per_market_secondary_cap_pct,
        draft_creative_question=draft_creative_question,
        placement_requirement=placement_req,
        requires_sqlite_scope_and_delivery=True,
        warnings=warnings,
    )
