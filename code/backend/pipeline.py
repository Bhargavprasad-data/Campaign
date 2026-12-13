"""End-to-end decision pipeline and strict output.csv writer."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .calculators import build_evidenced_decision
from .evidence import EvidenceLoadError, EvidenceStore
from .parser import ParsedRequest, parse_request_row
from .providers import CODE_VERSION, ProviderManager


PROMPT_VERSION: str = "2026-12-13.p5"


OUTPUT_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

FALSE_MISSING_PATTERNS = re.compile(
    r"(missing companion|companion tables are absent|tables are not present|no companion tables|pending_companion_evidence)",
    re.IGNORECASE,
)


CLAUSE_SPLIT_RE = re.compile(
    r"[.!?\n;]+|,\s*(?=(?:but|however|yet|whereas|while)\b)|\b(?:however|therefore|consequently)\b",
    re.IGNORECASE,
)
GUARANTEE_CLAIM_RE = re.compile(
    r"\b(guarantee[ds]?|guaranty|will\s+definitely|will\s+certainly|"
    r"certain\s+to\s+(?:repeat|achieve|deliver|generate|produce|hold|continue)|"
    r"proven\s+across\s+all|always\s+achieve[ds]?)\b",
    re.IGNORECASE,
)
NEGATION_OR_DISCLAIMER_RE = re.compile(
    r"\b(not|no|never|neither|nor|none|nothing|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|shouldn't|wouldn't|couldn't|without|lack(?:s|ing)?|"
    r"absence\s+of|fail(?:s|ed|ing)?\s+to|unable\s+to|unlikely\s+to|avoid(?:s|ing)?|"
    r"reject(?:s|ed|ing)?|refuse(?:s|d)?\s+to|unsupported|unproven)\b",
    re.IGNORECASE,
)
POST_GUARANTEE_NEG_RE = re.compile(
    r"^\s*(?:is|are|was|were)\s+(?:not|never|absent|unsupported|unproven)\b|"
    r"^\s*(?:of|for)\s+(?:future|identical)[^.]{0,35}\b(?:not|never|absent|unsupported)\b",
    re.IGNORECASE,
)
UNQUALIFIED_FORECAST_RE = re.compile(
    r"\b(?:next|new|proposed|future)\s+(?:\$[0-9,.]+|\w+\s+(?:allocation|spend|budget|campaign))\s+will\s+"
    r"(?:definitely\s+|certainly\s+)?(?:achieve|deliver|generate|produce|yield|maintain|repeat|replicate)\b|"
    r"\bwill\s+(?:achieve|deliver|generate|produce|yield|maintain|repeat|replicate)\s+(?:the\s+)?(?:same|identical|exact)\b|"
    r"\bhistorical\s+(?:cost\s+per\s+outcome|cpo|net\s+value|results?|performance|metrics?)\s+"
    r"(?:proves?|confirms?|means?|ensures?)\s+(?:that\s+)?(?:the\s+)?(?:next|future)\b",
    re.IGNORECASE,
)
HEDGE_OR_QUALIFIER_RE = re.compile(
    r"\b(may|might|could|uncertain|conditional|only\s+if|assuming|subject\s+to|estimated|projected)\b",
    re.IGNORECASE,
)


def has_future_guarantee_claim(text: str) -> bool:
    """Context-aware check: fail only unhedged/unnegated guarantee or forecast claims."""
    raw = (text or "").lower()
    if not raw.strip():
        return False

    for clause in CLAUSE_SPLIT_RE.split(raw):
        cl = clause.strip()
        if not cl:
            continue
        for m in GUARANTEE_CLAIM_RE.finditer(cl):
            before = cl[: m.start()]
            after = cl[m.end() : m.end() + 50]
            if NEGATION_OR_DISCLAIMER_RE.search(before) or POST_GUARANTEE_NEG_RE.search(after):
                continue
            return True

        if UNQUALIFIED_FORECAST_RE.search(cl):
            if NEGATION_OR_DISCLAIMER_RE.search(cl) or HEDGE_OR_QUALIFIER_RE.search(cl):
                continue
            return True

    return False


def missing_historical_forecast_distinction(
    parsed: ParsedRequest,
    decision_metrics: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    rationale: str,
) -> str | None:
    """Verify historical observed performance is distinguished from future/proposed allocations where required."""
    rat_low = (rationale or "").lower()
    if (
        parsed.signed_contributions
        and not parsed.full_budget_alternatives_mode
        and allocations
        and any(dm.get("total_contribution_usd") is not None for dm in decision_metrics)
    ):
        if "historical" not in rat_low:
            return (
                "Signed contribution rationale must distinguish historical observed metrics from the new proposed allocation."
            )

    has_confirmed_hist = any(
        (dm.get("primary") or {}).get("status") == "confirmed"
        and (dm.get("spend_usd") or 0) > 0
        for dm in decision_metrics
    )
    if allocations and has_confirmed_hist and not (parsed.fixed_bundle_options or parsed.round_projected_outcomes_down):
        discusses_future = bool(
            re.search(r"\b(forecast|future|next\s+\$|expected\s+return|will\s+generate|projected)\b", rat_low)
        )
        has_hist_label = bool(re.search(r"\b(historical|observed|past|prior|settled)\b", rat_low))
        if discusses_future and not has_hist_label:
            return (
                "Rationale discusses future or forecast outcomes without distinguishing historical observed evidence."
            )
    return None


def detect_required_tasks(
    parsed: ParsedRequest,
    ev: dict[str, Any],
    decision_metrics: list[dict[str, Any]],
) -> list[str]:
    """Identify which reasoning tasks the request and its evidence require."""
    q_low = str((ev.get("request") or {}).get("question") or "").lower()
    tasks: list[str] = []

    distinct_ads = {dm.get("ad_variant_id") for dm in decision_metrics if dm.get("ad_variant_id")}
    distinct_scopes = {
        (dm.get("scope") or {}).get("scope_id")
        for dm in decision_metrics
        if isinstance(dm.get("scope"), dict) and (dm.get("scope") or {}).get("scope_id")
    }
    if (
        len(distinct_ads) >= 2
        or len(distinct_scopes) >= 2
        or bool(ev.get("ab_tests"))
        or re.search(r"\b(compare|versus|vs\.?|which creative|which ad|which product)\b", q_low)
    ):
        tasks.append("comparison")

    if (
        bool(ev.get("ab_tests"))
        or parsed.primary_group_label in ("Causal Creative Claim Isolation", "A/B Report Transferability")
        or re.search(r"\b(what can we claim|creative element|which element|isolated|caused|cause)\b", q_low)
    ):
        tasks.append("causal_creative")

    has_peer_ad = any(a.get("ad_source") == "peer" for a in ev.get("ads", []))
    if (
        bool(parsed.referenced_deliveries)
        or (has_peer_ad and re.search(r"\b(peer|competitor|benchmark)\b", q_low))
        or re.search(r"\b(benchmark|reference extract|past campaign report)\b", q_low)
    ):
        tasks.append("peer_benchmarking")

    if re.search(r"\b(repeat|replicate|replication|where could we|expand|transfer|other market)\b", q_low):
        tasks.append("replication")

    if (
        bool(parsed.signed_contributions)
        or parsed.objective == "net_value"
        or re.search(r"\b(signed contribution|net value|contribution)\b", q_low)
    ):
        tasks.append("signed_contribution")

    sec_vals = {
        (dm.get("secondary") or {}).get("value")
        for dm in decision_metrics
        if (dm.get("secondary") or {}).get("value") is not None
    }
    has_guard_fail_or_boundary = any(
        (sec := (dm.get("secondary") or {})).get("meets_limit") is False
        or ((sec_val := sec.get("value")) is not None and abs(float(sec_val) - parsed.secondary_limit_pct) < 1e-6)
        for dm in decision_metrics
    )
    if parsed.secondary_metric and (has_guard_fail_or_boundary or len(sec_vals) >= 2):
        tasks.append("guardrail_tradeoff")

    if parsed.budget_usd > 0 and re.search(
        r"\b(spend|allocate|fund|which creative|which ad|budget|where should|book|reserve)\b", q_low
    ):
        tasks.append("funding_recommendation")

    return tasks


def check_task_coverage(
    parsed: ParsedRequest,
    ev: dict[str, Any],
    decision_metrics: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    rationale: str,
) -> list[str]:
    """Verify the rationale actually answers each task required by the question and evidence."""
    tasks = detect_required_tasks(parsed, ev, decision_metrics)
    rat_low = (rationale or "").lower()
    errors: list[str] = []

    if "comparison" in tasks:
        distinct_ads = sorted({str(dm.get("ad_variant_id")) for dm in decision_metrics if dm.get("ad_variant_id")})
        distinct_scopes = sorted(
            {
                str((dm.get("scope") or {}).get("scope_id"))
                for dm in decision_metrics
                if isinstance(dm.get("scope"), dict) and (dm.get("scope") or {}).get("scope_id")
            }
        )
        # Skip strict multi-ad presence if decision is blocked due to incomplete/unsettled alternatives
        if len(distinct_ads) >= 2 and allocations:
            mentioned_ads = [aid for aid in distinct_ads if aid.lower() in rat_low]
            if len(mentioned_ads) < 2 and not re.search(r"\b(cannot select|incomplete|missing|unsettled|pending)\b", rat_low):
                errors.append(
                    f"Incomplete comparison coverage: rationale mentions only {mentioned_ads} out of evaluated ads {distinct_ads}."
                )
        elif len(distinct_scopes) >= 2 and allocations:
            mentioned_scopes = [sid for sid in distinct_scopes if sid.lower() in rat_low]
            if len(mentioned_scopes) < 2 and not re.search(r"\b(cannot select|incomplete|missing|unsettled|pending)\b", rat_low):
                errors.append(
                    f"Incomplete comparison coverage: rationale mentions only {mentioned_scopes} out of evaluated scopes {distinct_scopes}."
                )

    if "causal_creative" in tasks:
        if not re.search(
            r"\b(creative|element|opening|headline|copy|cta|variant|randomiz|causal|observational|association|isolat|single)\b",
            rat_low,
        ):
            errors.append("Incomplete causal/creative coverage: rationale omits creative element or causal vs association analysis.")

    if "peer_benchmarking" in tasks:
        if not re.search(
            r"\b(benchmark|usable|unusable|clicks|funnel|peer|ineligible|non-fundable|cannot serve)\b",
            rat_low,
        ):
            errors.append("Incomplete peer/benchmark coverage: rationale omits benchmark usability/limitation verdict.")

    if "replication" in tasks:
        if not re.search(r"\b(eligible|ineligible|scope_\d+|transfer|repeat|replicat|follow-up|controlled test)\b", rat_low):
            errors.append("Incomplete replication coverage: rationale omits eligible vs ineligible scope transfer analysis.")

    if "signed_contribution" in tasks:
        if not re.search(r"\b(net_value|net value|contribution|margin|profit|non-positive|unit|bundle)\b", rat_low):
            errors.append("Incomplete net_value/contribution coverage: rationale omits net value or unit contribution explanation.")

    if "guardrail_tradeoff" in tasks:
        metric_tok = re.escape(parsed.secondary_metric.lower())
        has_metric_ref = bool(
            re.search(
                rf"(?:{metric_tok}|guardrail|limit|cap|rate|cancel\w*|uninstall\w*|failure\w*|share|return\w*)",
                rat_low,
            )
        )
        has_pct_val = ("%" in rat_low) or bool(re.search(r"\bpercent\b", rat_low))
        if not (has_metric_ref and has_pct_val):
            errors.append(f"Incomplete guardrail coverage: rationale omits {parsed.secondary_metric} rate/limit trade-off details.")

    if "funding_recommendation" in tasks:
        if not re.search(r"(\$[0-9,.]+|usd\s*[0-9,.]+|unallocated)", rat_low):
            errors.append("Incomplete funding recommendation: rationale omits allocation dollar amount or unallocated status.")
        elif allocations and not any(
            str(a.get("ad_variant_id") or "").lower() in rat_low
            or str((a.get("scope") or {}).get("scope_id") or "").lower() in rat_low
            for a in allocations
        ):
            errors.append("Incomplete funding recommendation: rationale omits funded ad_variant_id/scope_id.")

    # When breakdown is explicitly asked or a zero-cap eligible scope blocked a better historical cell, require scope & cap coverage
    q_low = str((ev.get("request") or {}).get("question") or "").lower()
    zero_cap_scopes = [
        s["scope_id"]
        for s in ev.get("scopes", [])
        if s.get("case_id") == parsed.case_id
        and str(s.get("eligible")) in ("1", "True", "true")
        and s.get("max_spend_usd") is not None
        and float(s["max_spend_usd"]) <= 0.0
    ]
    if ("breakdown" in q_low or zero_cap_scopes) and allocations:
        for z_sid in zero_cap_scopes:
            if z_sid.lower() not in rat_low or not re.search(r"\b(cap|max_spend|0\.0|zero|limit|blocked|cannot|exclude)\b", rat_low):
                errors.append(
                    f"Incomplete breakdown/cap coverage: rationale omits zero-cap scope {z_sid} (max_spend_usd=0) explanation."
                )

    return errors


def _compact_json_array(items: list[dict[str, Any]]) -> str:
    if not isinstance(items, list):
        raise ValueError("JSON column value must be a list of objects.")
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _clean_single_line(text: str) -> str:
    return " ".join(text.splitlines()).strip()


class PromptBuildError(EvidenceLoadError):
    """Raised when the strategist prompt cannot be built or serialized."""


def build_strategist_payload(
    parsed: ParsedRequest, ev: dict[str, Any], decision: dict[str, Any]
) -> dict[str, Any]:
    """Assemble the exact evidence payload sent to the strategist and reviewer LLMs."""
    row_counts = ev.get("row_counts", {})
    has_rows = any(
        row_counts.get(k, 0) > 0
        for k in ("scopes", "deliveries", "outcomes", "secondary_reports", "ads")
    )
    if not has_rows and row_counts.get("scopes", 0) == 0:
        raise EvidenceLoadError(
            f"Refusing to call strategist with empty SQL evidence for {parsed.case_id}: {row_counts}"
        )

    question = str((ev.get("request") or {}).get("question") or "").strip()
    if not question:
        raise PromptBuildError(f"Missing request question for {parsed.case_id}.")

    briefs = ev.get("campaign_briefs") or []
    brief_text = "\n\n".join(str(b.get("content") or "").strip() for b in briefs if b.get("content")).strip()
    if not brief_text:
        raise PromptBuildError(f"Missing campaign brief content for {parsed.case_id}.")

    return {
        "case_id": parsed.case_id,
        "campaign_id": parsed.campaign_id,
        "question": question,
        "as_of": parsed.as_of,
        "decision_deadline": parsed.decision_deadline,
        "objective": parsed.objective,
        "limits": {
            "budget_usd": parsed.budget_usd,
            "unallocated_budget_usd": decision["unallocated_budget_usd"],
            "secondary_metric": parsed.secondary_metric,
            "secondary_operator": parsed.secondary_operator,
            "secondary_limit_pct": parsed.secondary_limit_pct,
            "min_confirmed_outcomes": parsed.min_confirmed_outcomes,
            "scope_caps": [
                {"scope_id": s["scope_id"], "eligible": s.get("eligible"), "max_spend_usd": s.get("max_spend_usd")}
                for s in ev.get("scopes", [])
            ],
            "ad_limits": ev.get("ad_limits", []),
        },
        "evidence": {
            "scopes": [
                {
                    "scope_id": s["scope_id"],
                    "region": s.get("region"),
                    "audience": s.get("audience"),
                    "platform": s.get("platform"),
                    "channel": s.get("channel"),
                    "language": s.get("language"),
                    "eligible": s.get("eligible"),
                    "max_spend_usd": s.get("max_spend_usd"),
                }
                for s in ev.get("scopes", [])
            ],
            "ads": [
                {
                    "ad_id": a["ad_id"],
                    "ad_source": a.get("ad_source"),
                    "cta": a.get("cta"),
                    "media_path": a.get("media_path"),
                    "headline": a.get("headline"),
                    "body_copy": a.get("body_copy"),
                }
                for a in ev.get("ads", [])
            ],
            "ad_limits": ev.get("ad_limits", []),
            "deliveries": [
                {
                    "delivery_id": d["delivery_id"],
                    "scope_id": d["scope_id"],
                    "ad_id": d["ad_id"],
                    "spend_usd": d["spend_usd"],
                    "delivery_date": d["delivery_date"],
                    "impressions": d.get("impressions"),
                    "clicks": d.get("clicks"),
                }
                for d in ev.get("deliveries", [])
            ],
            "outcomes": ev.get("outcomes", []),
            "secondary_reports": ev.get("secondary_reports", []),
            "ab_tests": ev.get("ab_tests", []),
            "video_segment_metrics": ev.get("video_segment_metrics", []),
            "campaign_brief": brief_text,
        },
        "decision_metrics": decision["decision_metrics"],
        "allocations": decision["allocations"],
        "unallocated_budget_usd": decision["unallocated_budget_usd"],
        "comparisons": decision["comparisons"],
        "creative_recommendations": decision["creative_recommendations"],
        "evidence_refs": decision["evidence_refs"],
        "causal_analyses": decision.get("causal_analyses", []),
        "replication_analysis": decision.get("replication_analysis", {}),
        "referenced_deliveries_analysis": decision.get("referenced_deliveries_analysis", []),
        "breakdown_analysis": decision.get("breakdown_analysis", {}),
        "output_rules": [
            "Use only evidence reported/settled/effective on or before as_of.",
            "Cite exact record IDs (scope_id, ad_id, delivery_id, report_id, limit_id, comparison_id).",
            "Do not change deterministic allocations, unallocated_budget_usd, or decision_metrics values.",
            "Answer every sub-question or task in the client question directly and completely.",
            "When breakdown_analysis shows an ad x scope matrix or zero-cap scope (max_spend_usd=0), explicitly compare all evaluated ad x scope cells, explain why the ad x scope breakdown differs from overall ad totals and why zero-cap/ineligible scopes cannot receive funding.",
            "When referenced_deliveries_analysis is present, analyze every referenced delivery_id (its scope eligibility, ad_source, spend, funnel clicks/CPC vs whether a qualifying outcome report exists, reporting window, and secondary report), never calculate cost per qualifying outcome without a qualifying outcome report, distinguish CPC from cost per qualifying outcome, and state whether it is a usable benchmark.",
            "When an A/B test exists, separately cover: (1) what the experiment establishes (causal vs association, held-fixed factors, randomization), (2) which specific creative element changed without over-crediting the whole creative, (3) size of improvement, (4) both arms' guardrail compliance, (5) eligible vs ineligible replication scopes (never fund ineligible scopes or claim automatic transfer), and (6) what remains uncertain.",
            "Write plain text only without Markdown formatting or LaTeX math symbols.",
        ],
    }


def build_strategist_prompt(
    parsed: ParsedRequest, ev: dict[str, Any], decision: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    """Build and serialize the strategist prompt once; raise PromptBuildError if invalid."""
    payload = build_strategist_payload(parsed, ev, decision)
    try:
        prompt_text = json.dumps(payload, ensure_ascii=False, indent=2)
    except (TypeError, ValueError) as exc:
        raise PromptBuildError(f"Failed to serialize strategist prompt for {parsed.case_id}: {exc}") from exc
    if not prompt_text.strip():
        raise PromptBuildError(f"Serialized strategist prompt is empty for {parsed.case_id}.")
    return payload, prompt_text


def build_reviewer_payload(
    strat_payload: dict[str, Any],
    code_checks: dict[str, Any],
    rationale: str,
) -> dict[str, Any]:
    """Build the reviewer input from the exact evidence records and computed metrics (never row_counts)."""
    return {
        "case_id": strat_payload["case_id"],
        "campaign_id": strat_payload["campaign_id"],
        "question": strat_payload["question"],
        "as_of": strat_payload["as_of"],
        "decision_deadline": strat_payload["decision_deadline"],
        "objective": strat_payload["objective"],
        "limits": strat_payload["limits"],
        "evidence": strat_payload["evidence"],
        "decision_metrics": strat_payload["decision_metrics"],
        "allocations": strat_payload["allocations"],
        "unallocated_budget_usd": strat_payload["unallocated_budget_usd"],
        "comparisons": strat_payload["comparisons"],
        "creative_recommendations": strat_payload["creative_recommendations"],
        "evidence_refs": strat_payload["evidence_refs"],
        "causal_analyses": strat_payload.get("causal_analyses", []),
        "replication_analysis": strat_payload.get("replication_analysis", {}),
        "referenced_deliveries_analysis": strat_payload.get("referenced_deliveries_analysis", []),
        "breakdown_analysis": strat_payload.get("breakdown_analysis", {}),
        "code_checks": code_checks,
        "rationale": rationale,
    }


def parse_reviewer_verdict(text: str) -> dict[str, Any]:
    """Parse strict reviewer JSON {\"verdict\": \"PASS\"|\"FAIL\", \"problems\": [...]}."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    data: Any = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict):
        return {
            "verdict": "FAIL",
            "problems": ["Reviewer output was not valid JSON matching {\"verdict\": \"PASS\"|\"FAIL\", \"problems\": [...]}."],
            "parse_error": True,
        }
    verdict = str(data.get("verdict") or "").strip().upper()
    if verdict not in ("PASS", "FAIL"):
        return {
            "verdict": "FAIL",
            "problems": [f"Reviewer returned invalid verdict '{data.get('verdict')}'; expected PASS or FAIL."],
            "parse_error": True,
        }
    raw_problems = data.get("problems", [])
    if not isinstance(raw_problems, list):
        raw_problems = [str(raw_problems)] if raw_problems else []
    problems = [str(p).strip() for p in raw_problems if str(p).strip()]
    if verdict == "FAIL" and not problems:
        problems = ["Reviewer returned FAIL without listing specific problems."]
    return {
        "verdict": verdict,
        "problems": [] if verdict == "PASS" else problems,
        "parse_error": False,
    }


def validate_causal_and_scope_claims(
    ev: dict[str, Any],
    causal_analyses: list[dict[str, Any]],
    rationale: str,
) -> list[str]:
    """Validate replication scope eligibility and causal-claim boundaries against evidence."""
    errors: list[str] = []
    rat_text = rationale or ""
    rat_low = rat_text.lower()
    scopes_list = ev.get("scopes", [])
    for s in scopes_list:
        if str(s.get("eligible")) not in ("1", "True", "true"):
            sid = s["scope_id"]
            region = str(s.get("region") or "").strip()
            for target_tok in [t for t in (sid, region) if t]:
                for m in re.finditer(
                    rf"(?:repeat|replicate|fund|allocate|expand|run|launch)\b[^.;]{{0,80}}\b{re.escape(target_tok.lower())}\b",
                    rat_low,
                ):
                    window = rat_low[max(0, m.start() - 30) : m.end() + 45]
                    if not re.search(r"\b(not|never|cannot|ineligible|exclude|must not|blocked|eligible=0)\b", window):
                        errors.append(
                            f"Rationale recommends repeating or funding in ineligible scope {sid} ({region})."
                        )
                        break

    def _has_affirmative_causal_claim(pattern: str) -> bool:
        for clause in CLAUSE_SPLIT_RE.split(rat_text):
            c = clause.strip()
            if not c:
                continue
            m = re.search(pattern, c, re.IGNORECASE)
            if m and not NEGATION_OR_DISCLAIMER_RE.search(c[: m.end() + 20]):
                return True
        return False

    causal_proof_re = r"\b(proves?\s+caus|causally\s+proves?|causal\s+effect\s+is\s+established|solely\s+caused|proves?\s+that\s+the\s+edit\s+caused)\b"
    single_elem_re = r"\b(single\s+edit\s+caused|isolates?\s+the\s+single|solely\s+responsible)\b"
    whole_ad_re = r"\b(entire\s+creative|whole\s+creative|whole\s+ad|full\s+creative)\s+(?:caused|is\s+responsible|drove|explains)\b"

    if causal_analyses:
        for ca in causal_analyses:
            if not ca.get("randomization_documented") or ca.get("evidence_tier") in (
                "associational_non_randomized",
                "incomplete_or_pending",
            ):
                if _has_affirmative_causal_claim(causal_proof_re):
                    errors.append(
                        f"Unsupported causal claim for {ca.get('comparison_id')}: randomization/settlement is incomplete or missing."
                    )
            elif ca.get("multiple_elements_changed"):
                if _has_affirmative_causal_claim(single_elem_re):
                    errors.append(
                        f"Unsupported single-element attribution for {ca.get('comparison_id')}: multiple elements changed."
                    )
            elif ca.get("isolated_element"):
                if _has_affirmative_causal_claim(whole_ad_re):
                    errors.append(
                        f"Over-attribution to entire creative for {ca.get('comparison_id')}: only {ca.get('isolated_element')} changed."
                    )
    elif not ev.get("ab_tests"):
        if _has_affirmative_causal_claim(causal_proof_re) or _has_affirmative_causal_claim(single_elem_re):
            errors.append(
                "Unsupported causal claim: no randomized A/B test record exists in case evidence."
            )
    return errors


class JobConflictError(RuntimeError):
    """Raised when starting/resuming a job while another pipeline job is already active."""

    def __init__(self, active_job: dict[str, Any]) -> None:
        self.active_job = active_job
        super().__init__(
            f"Pipeline job '{active_job.get('job_id')}' is already running "
            f"({active_job.get('completed', 0)}/{active_job.get('total', 0)}). Wait or cancel it first."
        )


def review_plan_against_evidence(
    ev: dict[str, Any], decision: dict[str, Any], rationale: str
) -> tuple[bool, str]:
    """Deterministic reviewer check: fail any plan claiming data is missing when rows exist."""
    rc = ev.get("row_counts", {})
    total_sql_rows = sum(
        rc.get(k, 0)
        for k in ("scopes", "deliveries", "outcomes", "secondary_reports", "ads", "ad_limits", "ab_tests")
    )
    if total_sql_rows > 0 and FALSE_MISSING_PATTERNS.search(rationale):
        return (
            False,
            f"FAIL: Rationale falsely claims data/tables are missing despite {total_sql_rows} SQL evidence rows ({rc}).",
        )
    return True, f"PASS: Verified {total_sql_rows} SQL evidence rows and budget conservation."


def validate_decision_and_stages(
    parsed: ParsedRequest,
    ev: dict[str, Any],
    decision: dict[str, Any],
    rationale: str,
    strategist_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate calculations, product comparisons, citations, and strategist execution."""
    errors: list[str] = []
    strategist_failed = False

    if strategist_res is not None and not strategist_res.get("ok"):
        strategist_failed = True
        errors.append(
            f"Strategist stage failed: {strategist_res.get('error') or strategist_res.get('reason') or 'unknown error'}"
        )

    ev_ok, ev_reason = review_plan_against_evidence(ev, decision, rationale)
    if not ev_ok:
        errors.append(ev_reason)

    alloc_sum = round(sum(float(a.get("allocation_usd", 0.0)) for a in decision.get("allocations", [])), 2)
    unalloc = float(decision.get("unallocated_budget_usd", 0.0))
    if abs((alloc_sum + unalloc) - parsed.budget_usd) > 0.02:
        errors.append(
            f"Budget mismatch: allocated ({alloc_sum}) + unallocated ({unalloc}) != budget ({parsed.budget_usd})"
        )

    if not decision.get("evidence_refs"):
        errors.append("Missing evidence_refs citations.")

    if ev.get("ab_tests") and not decision.get("comparisons"):
        errors.append("Missing comparisons_json entries despite recorded ab_tests.")

    # Verify scope IDs, ineligible replication protection, and causal boundaries
    scopes_list = ev.get("scopes", [])
    known_scope_ids = {s["scope_id"] for s in scopes_list}
    for mentioned_sid in set(re.findall(r"\bscope_\d+\b", rationale or "")):
        if mentioned_sid not in known_scope_ids:
            errors.append(f"Rationale cites unknown/invented scope ID: {mentioned_sid}")

    rat_low = (rationale or "").lower()
    errors.extend(validate_causal_and_scope_claims(ev, decision.get("causal_analyses", []), rationale))

    if parsed.signed_contributions and len(parsed.signed_contributions.get("per_ad_usd", {})) >= 2:
        expected_ads = set(parsed.signed_contributions["per_ad_usd"].keys())
        dms = decision.get("decision_metrics", [])
        dm_ads = {dm.get("ad_variant_id") for dm in dms}
        missing_dm = expected_ads - dm_ads
        if missing_dm and decision.get("allocations"):
            errors.append(f"Selected winner despite missing product calculations for {sorted(missing_dm)}")
        for dm in dms:
            if dm.get("ad_variant_id") in expected_ads and dm.get("primary", {}).get("status") == "confirmed":
                if dm.get("total_contribution_usd") is None or dm.get("qualifying_outcomes") is None:
                    errors.append(
                        f"Product {dm.get('ad_variant_id')} missing qualifying_outcomes or total_contribution_usd calculation."
                    )
        if not decision.get("comparisons"):
            errors.append("Product contribution comparison missing entry in comparisons_json.")

    # Enforce active shared_cap limit
    if parsed.shared_cap and parsed.shared_cap.get("active_cap_usd") is not None:
        cap = float(parsed.shared_cap["active_cap_usd"])
        covered = set(parsed.shared_cap.get("covered_ads") or [])
        shared_spend = round(
            sum(float(a.get("allocation_usd", 0.0)) for a in decision.get("allocations", []) if a.get("ad_variant_id") in covered),
            2,
        )
        if shared_spend > cap + 0.02:
            errors.append(
                f"Shared cap violated: allocated ${shared_spend} across {sorted(covered)} exceeds active cap ${cap}."
            )

    # Historical vs forecast labeling check
    if has_future_guarantee_claim(rationale):
        errors.append("Rationale presents historical performance as guaranteed future results.")
    hist_dist_err = missing_historical_forecast_distinction(
        parsed,
        decision.get("decision_metrics", []),
        decision.get("allocations", []),
        rationale,
    )
    if hist_dist_err:
        errors.append(hist_dist_err)

    # Require non-empty comparisons when multiple campaign alternatives were evaluated
    dm_pairs = {(dm.get("ad_variant_id"), (dm.get("scope") or {}).get("scope_id")) for dm in decision.get("decision_metrics", [])}
    if len(dm_pairs) >= 2 and not decision.get("comparisons"):
        errors.append("Missing comparisons_json entry despite multiple evaluated alternatives.")

    # Validate explicit referenced_deliveries benchmark analysis & question coverage
    ref_ids_present = {r.get("source_id") for r in decision.get("evidence_refs", []) if r.get("source_id")}
    for ra in decision.get("referenced_deliveries_analysis", []):
        did = ra["delivery_id"]
        if did not in (rationale or ""):
            errors.append(f"Rationale omitted required analysis of explicitly referenced {did}.")
        if ra.get("found_by_as_of") and did not in ref_ids_present:
            errors.append(f"evidence_refs missing citation for referenced {did}.")
        if ra.get("found_by_as_of") and not ra.get("usable_as_benchmark"):
            if not re.search(
                r"\b(not\s+(?:a\s+)?usable|unusable|cannot\s+serve|ineligible|funnel|no\s+qualifying|clicks?\s+only|peer)\b",
                rat_low,
            ):
                errors.append(
                    f"Rationale fails to state clearly that referenced {did} is not a usable benchmark."
                )
        if ra.get("found_by_as_of") and not ra.get("has_qualifying_outcome_report"):
            if re.search(
                rf"\b{re.escape(did.lower())}\b[^.]{{0,140}}\$[0-9,.]+\s*(?:per\s+(?:qualifying|confirmed|household|order|outcome|cost\s+per\s+outcome)|cpo)\b",
                rat_low,
            ) and not re.search(
                r"\b(no\s+qualifying|unavailable|cannot\s+(?:be\s+)?calculat|not\s+calculat|outbound\s+click|cost\s+per\s+click|cpc)\b",
                rat_low,
            ):
                errors.append(
                    f"Rationale invents or conflates cost per qualifying outcome for funnel-only {did}."
                )

    # Task coverage check against the client's actual question
    for cov_err in check_task_coverage(
        parsed,
        ev,
        decision.get("decision_metrics", []),
        decision.get("allocations", []),
        rationale,
    ):
        if cov_err not in errors:
            errors.append(cov_err)

    return {
        "passed": len(errors) == 0,
        "strategist_failed": strategist_failed,
        "errors": errors,
    }


class DecisionPipeline:
    """Runs parser -> evidence SQL -> calculators -> optional Gemini stages -> output.csv."""

    def __init__(
        self,
        workspace_root: Path | None = None,
        evidence: EvidenceStore | None = None,
        providers: ProviderManager | None = None,
    ) -> None:
        self.workspace_root = (
            Path(workspace_root).resolve()
            if workspace_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.evidence = evidence or EvidenceStore(self.workspace_root)
        self.providers = providers or ProviderManager(self.workspace_root)
        self.traces_dir = self.workspace_root / "cache" / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.output_csv_path = self.workspace_root / "output.csv"

    def analyze_case_with_ai(
        self,
        row: dict[str, Any],
        include_parser: bool = True,
        include_reviewer: bool = True,
        force_retry: bool = False,
    ) -> dict[str, Any]:
        """Run deterministic pipeline plus configured Gemini parser, strategist, and reviewer stages."""
        if force_retry:
            self.providers.clear_quota_block()
        parsed: ParsedRequest = parse_request_row(row)
        ev: dict[str, Any] = self.evidence.get_case_evidence(parsed.case_id, parsed.as_of)
        if row:
            ev = {**ev, "request": {**(ev.get("request") or {}), **row}}
        decision = build_evidenced_decision(parsed, ev)
        stages: dict[str, Any] = {}

        # Build the strategist prompt once; fail the case cleanly if it cannot be built
        try:
            strat_payload, strat_prompt_text = build_strategist_prompt(parsed, ev, decision)
        except (EvidenceLoadError, TypeError, ValueError) as exc:
            err_msg = str(exc)
            stages["strategist_prompt"] = {
                "ok": False,
                "model": "prompt-builder",
                "text": "",
                "error": err_msg,
            }
            val = {
                "passed": False,
                "prompt_failed": True,
                "strategist_failed": True,
                "reviewer_failed": True,
                "errors": [f"Strategist prompt could not be built: {err_msg}"],
            }
            return {
                "case_id": parsed.case_id,
                "case_failed": True,
                "parsed": parsed.to_dict(),
                "evidence_summary": {
                    "db_paths_opened": ev["db_paths_opened"],
                    "row_counts": ev["row_counts"],
                    "missing_tables": ev["missing_tables"],
                    "sql_queries_executed": ev["sql_queries_executed"],
                },
                "decision": decision,
                "validation": val,
                "strategist_prompt": "",
                "ai_stages": stages,
                "usage": self.providers.usage_summary(),
            }

        stages["strategist_prompt"] = {
            "ok": True,
            "model": "prompt-builder",
            "text": strat_prompt_text,
        }

        case_content_hash = hashlib.sha256(
            json.dumps(
                {
                    "case_id": parsed.case_id,
                    "campaign_id": parsed.campaign_id,
                    "as_of": parsed.as_of,
                    "decision_deadline": parsed.decision_deadline,
                    "budget_usd": parsed.budget_usd,
                    "objective": parsed.objective,
                    "success_event": parsed.success_event,
                    "secondary_metric": parsed.secondary_metric,
                    "secondary_operator": parsed.secondary_operator,
                    "secondary_limit_pct": parsed.secondary_limit_pct,
                    "question": (ev.get("request") or {}).get("question"),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:16]
        evidence_hash = hashlib.sha256(
            json.dumps(
                {
                    "scopes": ev.get("scopes", []),
                    "ads": ev.get("ads", []),
                    "deliveries": ev.get("deliveries", []),
                    "outcomes": ev.get("outcomes", []),
                    "secondary_reports": ev.get("secondary_reports", []),
                    "ab_tests": ev.get("ab_tests", []),
                    "ad_limits": ev.get("ad_limits", []),
                    "video_segment_metrics": ev.get("video_segment_metrics", []),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:16]
        base_cache_ctx = {
            "case_id": parsed.case_id,
            "case_content_hash": case_content_hash,
            "evidence_hash": evidence_hash,
            "prompt_version": PROMPT_VERSION,
            "code_version": CODE_VERSION,
        }

        if include_parser:
            brief_files = [b.get("brief_file") for b in ev.get("campaign_briefs", []) if b.get("brief_file")]
            parser_res = self.providers.call_role(
                role="parser",
                system_prompt=(
                    "Extract key constraints, dates, thresholds, qualifying rules, secondary_metric, "
                    "secondary_operator, secondary_limit_pct, and source_refs (matching the provided record IDs and brief_files) "
                    "as strict JSON only (no markdown). Do not invent metrics or claim tables are missing."
                ),
                prompt=json.dumps(
                    {
                        "case_id": parsed.case_id,
                        "campaign_id": parsed.campaign_id,
                        "as_of": parsed.as_of,
                        "decision_deadline": parsed.decision_deadline,
                        "objective": parsed.objective,
                        "budget_usd": parsed.budget_usd,
                        "success_event": parsed.success_event,
                        "secondary_metric": parsed.secondary_metric,
                        "secondary_operator": parsed.secondary_operator,
                        "secondary_limit_pct": parsed.secondary_limit_pct,
                        "source_ids": {
                            "brief_files": brief_files,
                            "scope_ids": [s["scope_id"] for s in ev.get("scopes", [])],
                            "ad_ids": [a["ad_id"] for a in ev.get("ads", [])],
                            "delivery_ids": [d["delivery_id"] for d in ev.get("deliveries", [])],
                            "comparison_ids": sorted({ab["comparison_id"] for ab in ev.get("ab_tests", []) if ab.get("comparison_id")}),
                        },
                        "question": ev["request"]["question"],
                    },
                    ensure_ascii=False,
                ),
                cache_context=base_cache_ctx,
            )
            if parser_res.get("ok"):
                raw_p = str(parser_res.get("text") or "").strip()
                if raw_p.startswith("```"):
                    raw_p = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_p, flags=re.IGNORECASE | re.DOTALL).strip()
                try:
                    parsed_json_p = json.loads(raw_p)
                    if not isinstance(parsed_json_p, dict):
                        raise ValueError("Parser JSON root must be an object")
                    parser_res["parsed_json"] = parsed_json_p
                except Exception as exc:
                    parser_res["ok"] = False
                    parser_res["error"] = f"Parser output was not valid JSON: {exc}"
            parser_res["deterministic_fields"] = {
                "secondary_metric": parsed.secondary_metric,
                "secondary_operator": parsed.secondary_operator,
                "secondary_limit_pct": parsed.secondary_limit_pct,
            }
            stages["parser"] = parser_res

        strategist_sys_prompt = (
            "You are a senior campaign analyst. Write a clear plain-text response using ONLY the retrieved "
            "evidence records, limits, campaign brief, deterministic decision_metrics/allocations, "
            "referenced_deliveries_analysis, breakdown_analysis, and causal_analyses/replication_analysis provided. Clearly separate "
            "(a) historical observed spend, outcomes, and historical CPO/net value, (b) the proposed new allocation "
            "and unallocated budget reason, and (c) forecast outcomes ONLY when a projection method exists — never "
            "present historical totals as guaranteed future block profit. When breakdown_analysis has multiple ad x scope cells "
            "or a zero-cap scope (max_spend_usd=0.0), explain why ad x scope breakdown (not overall ad total) determines the decision, "
            "list every ad x scope cell (spend, qualifying outcomes, CPO, secondary rate & guardrail, scope cap/eligibility), and state explicitly why zero-cap or eligible=0 scopes cannot receive funding. ONLY when referenced_deliveries_analysis is non-empty, "
            "analyze every referenced delivery_id (its scope_id, eligibility, ad_source, spend, funnel clicks/CPC vs "
            "whether a qualifying outcome report exists, reporting window, and secondary report), NEVER compute a cost per "
            "qualifying outcome from clicks alone, and state clearly whether it is a usable benchmark (when referenced_deliveries_analysis "
            "is empty, do not emit meta-commentary about empty internal arrays). "
            "Answer every part of the user's actual question directly, and when an A/B test or creative/replication "
            "question is present, separately address: (1) what the experiment establishes (causal vs associational, "
            "randomization, held-fixed factors), (2) which creative element changed without attributing lift to the whole "
            "creative when only one element changed (or to one element when multiple changed), (3) size of improvement, "
            "(4) both arms' guardrail compliance, (5) eligible vs ineligible=0 replication scopes (never fund ineligible "
            "or invented scopes; note controlled follow-up test when transfer is uncertain), and (6) what remains "
            "uncertain. Cite exact record IDs and write plain text only (no Markdown or LaTeX symbols)."
        )
        strategist_res = self.providers.call_role(
            role="strategist",
            system_prompt=strategist_sys_prompt,
            prompt=strat_prompt_text,
            cache_context=base_cache_ctx,
        )
        stages["strategist"] = strategist_res

        candidate_rationale = decision["rationale"]
        if strategist_res.get("ok") and strategist_res.get("text"):
            candidate_rationale = _clean_single_line(strategist_res["text"])

        val = validate_decision_and_stages(
            parsed, ev, decision, candidate_rationale, strategist_res=strategist_res
        )
        det_ok, det_reason = review_plan_against_evidence(ev, decision, candidate_rationale)

        reviewer_sys_prompt = (
            "You are an independent QA reviewer. Deterministic code has already verified arithmetic, budget conservation, "
            "caps, scope eligibility, and guardrails (see code_checks). Note that SQL arrays like outcomes or deliveries "
            "contain report rows whose count/numerator fields hold order or event totals; NEVER compare report row counts "
            "with qualifying outcome counts. Verify ONLY that: (1) when ab_tests or causal_analyses is non-empty, changed creative element matches the ab_tests record, "
            "(2) when an A/B test is present, held-fixed factors are accurately represented, (3) primary metrics come from qualifying outcome records, "
            "(4) all evaluated arms' secondary guardrails are checked independently, (5) any replication locations are eligible=1 "
            "scopes in evidence.scopes (FAIL invented or ineligible scopes), (6) causal language does not exceed evidence "
            "(FAIL causal proof without randomization, single-element claims when multiple changed, or whole-ad attribution "
            "when one element changed), (7) historical observed spend/outcomes are clearly distinguished from new "
            "allocations and forecasts (FAIL presenting historical performance as guaranteed future returns), "
            "(8) ONLY when referenced_deliveries_analysis is non-empty, every explicitly referenced delivery in referenced_deliveries_analysis was evaluated (scope eligibility, "
            "metric stage/definition, reporting window, CPC vs missing qualifying outcomes, benchmark usability verdict) "
            "and benchmark comparisons are supported (when referenced_deliveries_analysis is empty [] because no specific delivery_id was referenced, NEVER fail for it being empty), and (9) every recommendation has traceable evidence references "
            "and answers every task in the question. "
            'Return strict JSON only (no markdown): {"verdict": "PASS" or "FAIL", "problems": ["..."]}.'
        )

        if include_reviewer:
            rev_payload_1 = build_reviewer_payload(strat_payload, val, candidate_rationale)
            rev_res = self.providers.call_role(
                role="reviewer",
                system_prompt=reviewer_sys_prompt,
                prompt=json.dumps(rev_payload_1, ensure_ascii=False, indent=2),
                cache_context=base_cache_ctx,
            )
            rev_parsed = (
                parse_reviewer_verdict(rev_res.get("text", ""))
                if rev_res.get("ok")
                else {"verdict": "FAIL", "problems": [rev_res.get("error") or "Reviewer call failed."], "parse_error": False}
            )

            # On FAIL, retry the strategist once with the problems, then re-review
            if (rev_parsed["verdict"] != "PASS" or not val["passed"]) and strategist_res.get("ok"):
                retry_problems = list(rev_parsed.get("problems", [])) + list(val.get("errors", []))
                retry_prompt = (
                    strat_prompt_text
                    + "\n\nREVIEW PROBLEMS TO FIX (Retry 1 of 1):\n"
                    + json.dumps(retry_problems, ensure_ascii=False, indent=2)
                )
                strategist_retry = self.providers.call_role(
                    role="strategist",
                    system_prompt=strategist_sys_prompt,
                    prompt=retry_prompt,
                    cache_context=base_cache_ctx,
                )
                stages["strategist_retry"] = strategist_retry
                if strategist_retry.get("ok") and strategist_retry.get("text"):
                    candidate_rationale = _clean_single_line(strategist_retry["text"])
                    strategist_res = strategist_retry
                    stages["strategist"] = strategist_retry

                val = validate_decision_and_stages(
                    parsed, ev, decision, candidate_rationale, strategist_res=strategist_res
                )
                det_ok, det_reason = review_plan_against_evidence(ev, decision, candidate_rationale)

                rev_payload_2 = build_reviewer_payload(strat_payload, val, candidate_rationale)
                rev_res = self.providers.call_role(
                    role="reviewer",
                    system_prompt=reviewer_sys_prompt,
                    prompt=json.dumps(rev_payload_2, ensure_ascii=False, indent=2),
                    cache_context=base_cache_ctx,
                )
                rev_parsed = (
                    parse_reviewer_verdict(rev_res.get("text", ""))
                    if rev_res.get("ok")
                    else {"verdict": "FAIL", "problems": [rev_res.get("error") or "Reviewer call failed."], "parse_error": False}
                )

            rev_res["verdict"] = rev_parsed["verdict"]
            rev_res["problems"] = rev_parsed["problems"]
            rev_res["text"] = json.dumps(
                {"verdict": rev_parsed["verdict"], "problems": rev_parsed["problems"]},
                ensure_ascii=False,
                indent=2,
            )

            if rev_parsed["verdict"] != "PASS":
                rev_res["ok"] = False
                val["reviewer_failed"] = True
                val["passed"] = False
                for prob in rev_parsed["problems"]:
                    msg = f"Reviewer FAIL: {prob}"
                    if msg not in val["errors"]:
                        val["errors"].append(msg)
            elif not val["passed"]:
                rev_res["ok"] = False
                rev_res["overridden_by_validation"] = True
                rev_res["text"] = json.dumps(
                    {"verdict": "FAIL", "problems": val["errors"]},
                    ensure_ascii=False,
                    indent=2,
                )
            else:
                rev_res["ok"] = True

            stages["reviewer"] = rev_res

        fallback_used = not bool(strategist_res.get("ok"))
        parser_failed = include_parser and not bool((stages.get("parser") or {}).get("ok"))
        if parser_failed:
            val["passed"] = False
            val["parser_failed"] = True
            p_err = (stages.get("parser") or {}).get("error") or "Parser stage failed."
            if p_err not in val["errors"]:
                val["errors"].append(p_err)
        llm_failed = fallback_used or parser_failed or (include_reviewer and not bool((stages.get("reviewer") or {}).get("ok")))
        if fallback_used:
            val["fallback_used"] = True
            decision["rationale"] = _clean_single_line(decision["rationale"])
        elif val["passed"] and det_ok:
            decision["rationale"] = candidate_rationale
        else:
            # Strategist responded, but validation or reviewer rejected it: preserve failure context instead of substituting a generic PASS rationale.
            val["passed"] = False
            fail_reason = "; ".join(val.get("errors") or [det_reason])
            decision["rationale"] = _clean_single_line(
                f"[VALIDATION FAILED: {fail_reason}] {candidate_rationale}"
            )

        stages["reviewer_guard"] = {
            "ok": val["passed"],
            "model": "code-guard",
            "text": det_reason if val["passed"] else "FAIL: " + "; ".join(val["errors"]),
        }

        case_failed = not val["passed"]
        return {
            "case_id": parsed.case_id,
            "case_failed": case_failed,
            "evidence_verified": not case_failed,
            "fallback_used": fallback_used,
            "llm_failed": llm_failed,
            "parsed": parsed.to_dict(),
            "evidence_summary": {
                "db_paths_opened": ev["db_paths_opened"],
                "row_counts": ev["row_counts"],
                "missing_tables": ev["missing_tables"],
                "sql_queries_executed": ev["sql_queries_executed"],
            },
            "decision": decision,
            "validation": val,
            "strategist_prompt": strat_prompt_text,
            "ai_stages": stages,
            "usage": self.providers.usage_summary(),
        }

    def evaluate_single_case(
        self, row: dict[str, Any], use_llm: bool = False, include_parser: bool = True
    ) -> dict[str, Any]:
        total_db_deliveries = self.evidence.table_row_count("delivery_report")
        if use_llm:
            trace = self.analyze_case_with_ai(
                row, include_parser=include_parser, include_reviewer=True
            )
            trace["llm_used"] = bool(trace["ai_stages"].get("strategist", {}).get("ok"))
        else:
            parsed: ParsedRequest = parse_request_row(row)
            ev: dict[str, Any] = self.evidence.get_case_evidence(parsed.case_id, parsed.as_of)
            if row:
                ev = {**ev, "request": {**(ev.get("request") or {}), **row}}
            if total_db_deliveries > 0 and ev["row_counts"]["deliveries"] == 0:
                raise EvidenceLoadError(
                    f"Case {parsed.case_id} retrieved 0 deliveries while delivery_report has {total_db_deliveries} rows."
                )
            decision = build_evidenced_decision(parsed, ev)
            val = validate_decision_and_stages(parsed, ev, decision, decision["rationale"])
            strat_prompt_text = ""
            try:
                _, strat_prompt_text = build_strategist_prompt(parsed, ev, decision)
            except (EvidenceLoadError, TypeError, ValueError) as exc:
                val["passed"] = False
                val["prompt_failed"] = True
                val["errors"].append(f"Strategist prompt could not be built: {exc}")
            trace = {
                "case_id": parsed.case_id,
                "case_failed": not val["passed"],
                "fallback_used": False,
                "llm_failed": False,
                "parsed": parsed.to_dict(),
                "evidence_summary": {
                    "db_paths_opened": ev["db_paths_opened"],
                    "row_counts": ev["row_counts"],
                    "missing_tables": ev["missing_tables"],
                    "sql_queries_executed": ev["sql_queries_executed"],
                },
                "decision": decision,
                "validation": val,
                "strategist_prompt": strat_prompt_text,
                "llm_used": False,
            }
        (self.traces_dir / f"{trace['case_id']}.json").write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return trace

    def run_cases(
        self,
        case_ids: list[str] | None = None,
        limit: int | None = None,
        use_llm: bool = False,
        write_output_csv: bool = False,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        rows = self.evidence.fetch_all_requests()
        if case_ids is not None:
            by_id = {r["case_id"]: r for r in rows}
            rows = [by_id[cid] for cid in case_ids if cid in by_id]
        elif limit is not None:
            rows = rows[:limit]

        results: list[dict[str, Any]] = []
        csv_rows: list[dict[str, Any]] = []

        for r in rows:
            trace = self.evaluate_single_case(r, use_llm=use_llm)
            d = trace["decision"]
            csv_row = {
                "case_id": d["case_id"],
                "allocations_json": _compact_json_array(d["allocations"]),
                "unallocated_budget_usd": d["unallocated_budget_usd"],
                "decision_metrics_json": _compact_json_array(d["decision_metrics"]),
                "creative_recommendations_json": _compact_json_array(
                    d["creative_recommendations"]
                ),
                "comparisons_json": _compact_json_array(d["comparisons"]),
                "evidence_refs_json": _compact_json_array(d["evidence_refs"]),
                "rationale": _clean_single_line(d["rationale"]),
            }
            csv_rows.append(csv_row)
            results.append(trace)

        target_csv = output_path or (self.output_csv_path if write_output_csv else None)
        if target_csv is not None:
            _atomic_write_csv(target_csv, csv_rows)

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "total_processed": len(results),
            "wrote_output_csv": target_csv is not None,
            "output_csv_path": str(target_csv) if target_csv is not None else None,
            "llm_enabled": use_llm,
            "llm_success_count": sum(1 for r in results if r.get("llm_used") and not r.get("llm_failed")),
            "llm_failed_count": sum(1 for r in results if r.get("llm_failed")),
            "fallback_count": sum(1 for r in results if r.get("fallback_used")),
            "case_failed_count": sum(1 for r in results if r.get("case_failed")),
            "elapsed_ms": elapsed_ms,
            "csv_rows": csv_rows,
            "traces": results,
            "usage": self.providers.usage_summary(),
        }

    def run_all(self, limit: int | None = None, use_llm: bool = False) -> dict[str, Any]:
        if limit is not None:
            sample_path = self.workspace_root / "cache" / f"sample_output_{limit}.csv"
            res = self.run_cases(
                limit=limit,
                use_llm=use_llm,
                write_output_csv=True,
                output_path=sample_path,
            )
            res["run_mode"] = "sample"
            res["sample_csv_path"] = str(sample_path)
            return res
        res = self.run_cases(
            limit=None,
            use_llm=use_llm,
            write_output_csv=True,
        )
        res["run_mode"] = "full"
        return res


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, csv_rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    os.replace(tmp, path)


class PipelineJobManager:
    """Thread-safe background job runner with per-case checkpoints, resume, cancellation, and atomic CSV promotion."""

    def __init__(
        self,
        workspace_root: Path,
        pipeline: DecisionPipeline,
        on_job_promoted: Any = None,
        jobs_dir: Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.pipeline = pipeline
        self.on_job_promoted = on_job_promoted
        self.jobs_dir = Path(jobs_dir).resolve() if jobs_dir else (self.workspace_root / "cache" / "jobs")
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._manifests: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._load_existing_manifests()

    def _load_existing_manifests(self) -> None:
        for mf in sorted(self.jobs_dir.glob("*/manifest.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                jid = data.get("job_id")
                if not jid:
                    continue
                if data.get("status") == "running":
                    data["status"] = "interrupted"
                    _atomic_write_text(mf, json.dumps(data, indent=2, ensure_ascii=False))
                self._manifests[jid] = data
                self._cancel_events[jid] = threading.Event()
            except Exception:
                continue

    def _save_manifest_locked(self, job_id: str) -> None:
        manifest = self._manifests[job_id]
        manifest["updated_at"] = time.time()
        _atomic_write_text(
            self.jobs_dir / job_id / "manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
        )

    def _snapshot(self, manifest: dict[str, Any]) -> dict[str, Any]:
        total = len(manifest.get("target_case_ids", []))
        completed_ids = list(manifest.get("completed_ids", []))
        failed_ids = list(manifest.get("failed_ids", []))
        completed = len(completed_ids)
        failed = len(failed_ids)
        pending = max(0, total - completed - failed)
        return {
            "job_id": manifest["job_id"],
            "status": manifest["status"],
            "run_mode": manifest["run_mode"],
            "limit": manifest.get("limit"),
            "use_llm": bool(manifest.get("use_llm", False)),
            "max_workers": manifest.get("max_workers", 1),
            "total": total,
            "completed": completed,
            "failed": failed,
            "pending": pending,
            "completed_ids": completed_ids,
            "failed_ids": failed_ids,
            "failed_details": dict(manifest.get("failed_details", {})),
            "cancel_requested": bool(manifest.get("cancel_requested", False)),
            "quota_paused": bool(manifest.get("quota_paused", False)),
            "output_csv_path": manifest.get("output_csv_path"),
            "output_csv_name": Path(manifest["output_csv_path"]).name if manifest.get("output_csv_path") else None,
            "staged_csv_path": manifest.get("staged_csv_path"),
            "atomic_promote_blocked_reason": manifest.get("atomic_promote_blocked_reason"),
            "evaluation_status": "separate — run /api/evaluate explicitly after generation",
            "created_at": manifest.get("created_at"),
            "updated_at": manifest.get("updated_at"),
            "elapsed_ms": manifest.get("elapsed_ms", 0),
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [self._snapshot(m) for m in self._manifests.values()]
        items.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return items

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            m = self._manifests.get(job_id)
            return self._snapshot(m) if m else None

    def _active_running_snapshot_locked(self, exclude_job_id: str | None = None) -> dict[str, Any] | None:
        for jid, m in self._manifests.items():
            if exclude_job_id and jid == exclude_job_id:
                continue
            th = self._threads.get(jid)
            if m.get("status") in ("queued", "running") and (th is None or th.is_alive()):
                return self._snapshot(m)
        return None

    def start_job(
        self,
        limit: int | None = None,
        use_llm: bool = False,
        case_ids: list[str] | None = None,
        max_workers: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            active = self._active_running_snapshot_locked()
            if active is not None:
                raise JobConflictError(active)

        rows = self.pipeline.evidence.fetch_all_requests()
        if case_ids is not None:
            by_id = {r["case_id"]: r for r in rows}
            selected = [by_id[cid] for cid in case_ids if cid in by_id]
        elif limit is not None:
            selected = rows[:limit]
        else:
            selected = rows

        target_ids = [r["case_id"] for r in selected]
        run_mode = "sample" if (limit is not None or case_ids is not None) else "full"
        cfg_conc = int(self.pipeline.providers.config.get("max_concurrency", 2) or 2)
        if max_workers is not None:
            eff_workers = max(1, max_workers)
        elif use_llm:
            eff_workers = max(1, min(cfg_conc, 2))
        else:
            eff_workers = max(1, min(cfg_conc, 4))

        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "job_id": job_id,
            "status": "running",
            "run_mode": run_mode,
            "limit": limit if limit is not None else (len(target_ids) if case_ids is not None else None),
            "use_llm": use_llm,
            "max_workers": eff_workers,
            "target_case_ids": target_ids,
            "completed_ids": [],
            "failed_ids": [],
            "failed_details": {},
            "cancel_requested": False,
            "quota_paused": False,
            "output_csv_path": None,
            "staged_csv_path": None,
            "atomic_promote_blocked_reason": None,
            "created_at": time.time(),
            "updated_at": time.time(),
            "elapsed_ms": 0,
        }
        cancel_ev = threading.Event()
        with self._lock:
            self._manifests[job_id] = manifest
            self._cancel_events[job_id] = cancel_ev
            self._save_manifest_locked(job_id)

        th = threading.Thread(target=self._run_worker, args=(job_id,), name=f"pipeline-{job_id}", daemon=True)
        with self._lock:
            self._threads[job_id] = th
        th.start()
        return self.get_job(job_id) or {}

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            m = self._manifests.get(job_id)
            if not m:
                return None
            m["cancel_requested"] = True
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if m["status"] in ("running", "paused_quota", "interrupted"):
                if m["status"] != "running":
                    m["status"] = "cancelled"
            self._save_manifest_locked(job_id)
            return self._snapshot(m)

    def resume_job(self, job_id: str, clear_quota: bool = True) -> dict[str, Any] | None:
        with self._lock:
            m = self._manifests.get(job_id)
            if not m:
                return None
            existing_th = self._threads.get(job_id)
            if existing_th and existing_th.is_alive() and m.get("status") == "running":
                return self._snapshot(m)
            other_active = self._active_running_snapshot_locked(exclude_job_id=job_id)
            if other_active is not None:
                raise JobConflictError(other_active)

            # Verify checkpoint integrity before resuming so missing/invalidated checkpoints are re-run
            job_dir = self.jobs_dir / job_id
            valid_completed: list[str] = []
            seen_completed: set[str] = set()
            for cid in m.get("completed_ids", []):
                if cid in seen_completed:
                    continue
                cf = job_dir / f"{cid}.json"
                if not cf.exists():
                    continue
                try:
                    ckpt = json.loads(cf.read_text(encoding="utf-8"))
                    if ckpt.get("succeeded") is True and isinstance(ckpt.get("csv_row"), dict) and ckpt["csv_row"].get("case_id") == cid:
                        valid_completed.append(cid)
                        seen_completed.add(cid)
                except Exception:
                    continue
            m["completed_ids"] = valid_completed

            target_set = list(m.get("target_case_ids", []))
            if (
                m.get("status") == "completed"
                and len(valid_completed) == len(target_set)
                and not m.get("failed_ids")
                and m.get("output_csv_path")
                and Path(m["output_csv_path"]).exists()
            ):
                self._save_manifest_locked(job_id)
                return self._snapshot(m)

            if clear_quota:
                self.pipeline.providers.clear_quota_block()
            m["status"] = "running"
            m["cancel_requested"] = False
            m["quota_paused"] = False
            m["failed_ids"] = []
            m["failed_details"] = {}
            m["atomic_promote_blocked_reason"] = None
            ev = self._cancel_events.setdefault(job_id, threading.Event())
            ev.clear()
            self._save_manifest_locked(job_id)

        th = threading.Thread(target=self._run_worker, args=(job_id,), name=f"pipeline-resume-{job_id}", daemon=True)
        with self._lock:
            self._threads[job_id] = th
        th.start()
        return self.get_job(job_id)

    def wait_for_job(self, job_id: str, timeout: float = 30.0) -> dict[str, Any] | None:
        with self._lock:
            th = self._threads.get(job_id)
        if th is not None:
            th.join(timeout=timeout)
        return self.get_job(job_id)

    def _run_worker(self, job_id: str) -> None:
        t0 = time.perf_counter()
        with self._lock:
            manifest = self._manifests[job_id]
            target_ids = list(manifest["target_case_ids"])
            completed_set = set(manifest["completed_ids"])
            use_llm = bool(manifest["use_llm"])
            eff_workers = int(manifest.get("max_workers") or 1)
            cancel_ev = self._cancel_events[job_id]
            base_elapsed = int(manifest.get("elapsed_ms") or 0)

        all_reqs = {r["case_id"]: r for r in self.pipeline.evidence.fetch_all_requests()}
        pending_ids = [cid for cid in target_ids if cid not in completed_set]
        job_dir = self.jobs_dir / job_id
        quota_halt_ev = threading.Event()

        def _process_one(cid: str) -> None:
            if cancel_ev.is_set() or quota_halt_ev.is_set():
                return
            row = all_reqs.get(cid)
            if not row:
                with self._lock:
                    m = self._manifests[job_id]
                    if cid not in m["failed_ids"]:
                        m["failed_ids"].append(cid)
                    m["failed_details"][cid] = f"Unknown case_id: {cid}"
                    self._save_manifest_locked(job_id)
                return

            try:
                trace = self.pipeline.evaluate_single_case(row, use_llm=use_llm)
                d = trace["decision"]
                csv_row = {
                    "case_id": d["case_id"],
                    "allocations_json": _compact_json_array(d["allocations"]),
                    "unallocated_budget_usd": d["unallocated_budget_usd"],
                    "decision_metrics_json": _compact_json_array(d["decision_metrics"]),
                    "creative_recommendations_json": _compact_json_array(d["creative_recommendations"]),
                    "comparisons_json": _compact_json_array(d["comparisons"]),
                    "evidence_refs_json": _compact_json_array(d["evidence_refs"]),
                    "rationale": _clean_single_line(d["rationale"]),
                }
                ai = trace.get("ai_stages") or {}
                hit_quota = any(
                    bool(((st or {}).get("quota") or {}).get("daily_quota_exhausted"))
                    for st in ai.values()
                    if isinstance(st, dict)
                )
                succeeded = (not trace.get("case_failed")) and (not use_llm or not trace.get("llm_failed"))
                errs = list((trace.get("validation") or {}).get("errors") or [])

                ckpt = {
                    "case_id": cid,
                    "succeeded": succeeded,
                    "case_failed": bool(trace.get("case_failed")),
                    "llm_failed": bool(trace.get("llm_failed")),
                    "fallback_used": bool(trace.get("fallback_used")),
                    "quota_exhausted": hit_quota,
                    "errors": errs,
                    "csv_row": csv_row,
                    "completed_at": time.time(),
                }
                _atomic_write_text(job_dir / f"{cid}.json", json.dumps(ckpt, ensure_ascii=False))

                with self._lock:
                    m = self._manifests[job_id]
                    if succeeded:
                        if cid not in m["completed_ids"]:
                            m["completed_ids"].append(cid)
                        if cid in m["failed_ids"]:
                            m["failed_ids"].remove(cid)
                        m["failed_details"].pop(cid, None)
                    else:
                        if cid not in m["failed_ids"]:
                            m["failed_ids"].append(cid)
                        m["failed_details"][cid] = "; ".join(errs) or "Validation or LLM stage failed."
                        if hit_quota:
                            m["quota_paused"] = True
                            quota_halt_ev.set()
                    m["elapsed_ms"] = base_elapsed + int((time.perf_counter() - t0) * 1000)
                    self._save_manifest_locked(job_id)
            except Exception as exc:
                with self._lock:
                    m = self._manifests[job_id]
                    if cid not in m["failed_ids"]:
                        m["failed_ids"].append(cid)
                    m["failed_details"][cid] = str(exc)
                    m["elapsed_ms"] = base_elapsed + int((time.perf_counter() - t0) * 1000)
                    self._save_manifest_locked(job_id)

        if eff_workers <= 1:
            for cid in pending_ids:
                if cancel_ev.is_set() or quota_halt_ev.is_set():
                    break
                _process_one(cid)
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                list(pool.map(_process_one, pending_ids))

        # Finalize state and atomically promote CSV ONLY when complete & valid
        with self._lock:
            m = self._manifests[job_id]
            m["elapsed_ms"] = base_elapsed + int((time.perf_counter() - t0) * 1000)
            total = len(target_ids)
            completed_n = len(m["completed_ids"])
            failed_n = len(m["failed_ids"])
            is_full = m["run_mode"] == "full"

            if cancel_ev.is_set():
                m["status"] = "cancelled"
                m["atomic_promote_blocked_reason"] = "Job was explicitly cancelled before completion; output.csv left unchanged."
                self._save_manifest_locked(job_id)
                return

            if m.get("quota_paused"):
                m["status"] = "paused_quota"
                m["atomic_promote_blocked_reason"] = (
                    "Paused on Gemini 429 daily quota exhaustion; completed checkpoints preserved for resume after reset."
                )
                self._save_manifest_locked(job_id)
                return

            # Collect rows for all available checkpoints in exact request order
            csv_rows: list[dict[str, Any]] = []
            for cid in target_ids:
                cf = job_dir / f"{cid}.json"
                if cf.exists():
                    ckpt = json.loads(cf.read_text(encoding="utf-8"))
                    if ckpt.get("csv_row"):
                        csv_rows.append(ckpt["csv_row"])

            unique_ids = {r.get("case_id") for r in csv_rows if r.get("case_id")}
            if failed_n > 0 or completed_n != total or len(unique_ids) != total or (is_full and total != 500):
                staged_path = job_dir / "staged_incomplete.csv"
                if csv_rows:
                    _atomic_write_csv(staged_path, csv_rows)
                    m["staged_csv_path"] = str(staged_path)
                m["status"] = "completed_with_failures"
                m["atomic_promote_blocked_reason"] = (
                    f"Completed={completed_n}/{total}, failed={failed_n}, unique_rows={len(unique_ids)}; "
                    f"refused to promote incomplete/failed output."
                )
                self._save_manifest_locked(job_id)
                return

            # All target cases completed with 0 failures and exact unique ID coverage -> verify invariants before atomic write
            final_target = (
                self.workspace_root / "output.csv"
                if is_full
                else self.workspace_root / "cache" / f"sample_output_{m.get('limit') or total}.csv"
            )
            try:
                for row_out in csv_rows:
                    parsed_r = parse_request_row(all_reqs[row_out["case_id"]])
                    allocs = json.loads(row_out["allocations_json"])
                    if not isinstance(allocs, list):
                        raise ValueError(f"allocations_json must be a JSON array on {row_out['case_id']}")
                    for jcol in ("decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
                        jval = json.loads(row_out[jcol])
                        if not isinstance(jval, list):
                            raise ValueError(f"{jcol} must be a JSON array on {row_out['case_id']}")
                    if str(row_out.get("rationale") or "").startswith("[VALIDATION FAILED:"):
                        raise ValueError(f"Failed validation rationale present on {row_out['case_id']}")
                    unalloc = float(row_out["unallocated_budget_usd"])
                    alloc_sum = round(sum(float(a.get("allocation_usd", 0.0)) for a in allocs), 2)
                    if abs((alloc_sum + unalloc) - parsed_r.budget_usd) > 0.02:
                        raise ValueError(f"Budget invariant failed on {row_out['case_id']}")
                    if not json.loads(row_out["evidence_refs_json"]):
                        raise ValueError(f"Missing evidence_refs_json on {row_out['case_id']}")
            except Exception as exc:
                staged_path = job_dir / "staged_failed_validation.csv"
                _atomic_write_csv(staged_path, csv_rows)
                m["staged_csv_path"] = str(staged_path)
                m["status"] = "failed"
                m["atomic_promote_blocked_reason"] = f"Atomic CSV promotion blocked by validation: {exc}"
                self._save_manifest_locked(job_id)
                return

            _atomic_write_csv(final_target, csv_rows)
            m["output_csv_path"] = str(final_target)
            m["status"] = "completed"
            m["atomic_promote_blocked_reason"] = None
            self._save_manifest_locked(job_id)
            if self.on_job_promoted:
                try:
                    self.on_job_promoted(m["run_mode"], final_target)
                except Exception:
                    pass
