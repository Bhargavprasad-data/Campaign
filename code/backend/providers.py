"""Google Gemini AI provider abstraction with caching, retries, spend guard, and usage logging."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


# Approximate per-1M token pricing (USD) for cost estimation & spending guardrails
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.20, 0.80),
    "gemini-3.8-flash": (0.25, 1.00),
    "gemini-4-carbon": (0.50, 2.00),
}

GEMINI_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-4-carbon",
]
DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
CODE_VERSION: str = "2026-12-13.v2"


@dataclass
class ProviderCallRecord:
    timestamp: float
    role: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    estimated_cost_usd: float
    cached: bool
    status: str
    error: str | None = None


def load_local_dotenv(workspace_root: Path) -> None:
    """Load gitignored .env into process env using setdefault (never overrides OS env)."""
    env_path = workspace_root / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


def detect_api_keys() -> dict[str, bool]:
    """Return boolean availability of Gemini API key without exposing secrets."""
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    }


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ImportError, ValueError):
        return False


def detect_sdks() -> dict[str, bool]:
    """Return whether the official Google GenAI SDK is importable."""
    return {
        "gemini": _has_module("google.genai"),
    }


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    return round((input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate, 6)


class ProviderManager:
    """Manages Gemini AI routing, caching, retries, spend limits, and usage logging."""

    def __init__(self, workspace_root: Path, config: dict[str, Any] | None = None) -> None:
        self.workspace_root = workspace_root
        load_local_dotenv(workspace_root)
        self.cache_dir = workspace_root / "cache" / "llm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log_path = workspace_root / "cache" / "usage_ledger.jsonl"
        self.config = config or self._load_default_config()
        self.records: list[ProviderCallRecord] = []
        self._lock = threading.Lock()
        self._reserved_spend_usd: float = 0.0
        self._last_live_call_ts: float = 0.0
        self._adaptive_min_interval_s: float = float(self.config.get("min_interval_seconds", 0.0) or 0.0)
        self._quota_blocked_models: dict[str, dict[str, Any]] = {}
        self._load_existing_ledger()

    def parse_quota_error_details(self, err_msg: str, default_model: str) -> dict[str, Any]:
        """Classify Gemini API errors and extract structured 429 quota metadata."""
        msg = str(err_msg or "")
        low = msg.lower()
        is_429 = ("429" in low) or ("resource_exhausted" in low)
        is_timeout = ("timeout" in low) or ("timed out" in low) or ("504" in low) or ("deadline_exceeded" in low)
        is_auth = any(tok in low for tok in ("api_key_invalid", "invalid api key", "401", "403"))

        m_metric = re.search(r"quotaMetric['\":\s]+([A-Za-z0-9_./-]+)", msg)
        m_limit = re.search(r"quotaValue['\":\s]+'?(\d+)", msg) or re.search(r"\blimit:\s*(\d+)", msg, re.IGNORECASE)
        m_model = re.search(r"['\"]model['\"]\s*:\s*['\"]([^'\"]+)['\"]", msg)
        m_delay = re.search(r"retryDelay['\":\s]+(\d+(?:\.\d+)?)s", msg)
        m_human_delay = re.search(r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)

        delay_sec: float | None = None
        if m_delay:
            delay_sec = float(m_delay.group(1))
        elif m_human_delay:
            h = float(m_human_delay.group(1) or 0)
            mi = float(m_human_delay.group(2) or 0)
            s = float(m_human_delay.group(3) or 0)
            delay_sec = h * 3600 + mi * 60 + s

        delay_text = None
        if delay_sec is not None:
            mins_total = int(round(delay_sec / 60))
            if mins_total >= 60:
                delay_text = f"{mins_total // 60}h {mins_total % 60}m"
            elif mins_total >= 1:
                delay_text = f"{mins_total}m"
            else:
                delay_text = f"{int(round(delay_sec))}s"

        daily_quota = is_429 and (
            "generaterequestsperday" in low
            or "requests per day" in low
            or "perday" in low
            or (delay_sec is not None and delay_sec > 120.0)
        )
        error_type = (
            "quota_exhausted" if is_429
            else ("timeout" if is_timeout else ("auth_error" if is_auth else "api_error"))
        )
        model_name = m_model.group(1) if m_model else default_model
        quota_metric = m_metric.group(1) if m_metric else ("generativelanguage.googleapis.com/generate_content_free_tier_requests" if is_429 else None)
        quota_limit = int(m_limit.group(1)) if m_limit else (500 if daily_quota else None)
        summary = (
            f"429 RESOURCE_EXHAUSTED on {model_name}"
            + (f" (limit {quota_limit} RPD)" if quota_limit else "")
            + (f", retry in ~{delay_text}" if delay_text else "")
            if is_429
            else msg[:240]
        )
        return {
            "error_type": error_type,
            "quota_exhausted": is_429,
            "daily_quota_exhausted": daily_quota,
            "model": model_name,
            "quota_metric": quota_metric,
            "quota_limit": quota_limit,
            "retry_delay_seconds": delay_sec,
            "retry_delay_text": delay_text,
            "summary": summary,
        }

    def clear_quota_block(self, model: str | None = None) -> dict[str, Any]:
        """Clear daily quota cooldown block for manual retry after quota reset."""
        with self._lock:
            if model:
                self._quota_blocked_models.pop(model, None)
            else:
                self._quota_blocked_models.clear()
        return {"cleared": model or "all", "quota_blocks": self.quota_status()}

    def quota_status(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            active: dict[str, Any] = {}
            for m, info in list(self._quota_blocked_models.items()):
                if now < float(info.get("blocked_until_ts", 0)):
                    active[m] = {k: v for k, v in info.items()}
                else:
                    self._quota_blocked_models.pop(m, None)
            return active

    def verify_alternative_model(self, model: str) -> dict[str, Any]:
        """Verify an explicitly configured alternative model before allowing fallback use."""
        if model not in GEMINI_MODELS:
            return {"ok": False, "model": model, "error": f"Model '{model}' is not in configured GEMINI_MODELS."}
        blocks = self.quota_status()
        if model in blocks:
            return {
                "ok": False,
                "model": model,
                "error_type": "quota_exhausted",
                "quota": blocks[model],
                "error": blocks[model].get("summary", "Quota exhausted."),
            }
        return self.test_connection("gemini", model=model)

    def _sanitize_error(self, msg: str) -> str:
        out = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", msg)
        return re.sub(r"\b(AIza[A-Za-z0-9_-]{20,}|AQ\.[A-Za-z0-9_-]{20,})", "[REDACTED]", out)

    def _try_reserve_budget(self, est_cost: float) -> tuple[bool, float]:
        """Thread-safely verify spend limit before dispatching an API request."""
        limit = float(self.config.get("spending_limit_usd", 5.0))
        with self._lock:
            committed = sum(r.estimated_cost_usd for r in self.records if not r.cached)
            projected = committed + self._reserved_spend_usd
            reserve = max(0.0, est_cost)
            if projected >= limit or projected + reserve > limit + 1e-9:
                return False, 0.0
            self._reserved_spend_usd += reserve
            return True, reserve

    def _release_reservation(self, reserve: float) -> None:
        with self._lock:
            self._reserved_spend_usd = max(0.0, round(self._reserved_spend_usd - reserve, 6))

    def _load_default_config(self) -> dict[str, Any]:
        cfg_path = self.workspace_root / "code" / "config.example.json"
        if cfg_path.exists():
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        return {
            "spending_limit_usd": 5.0,
            "max_concurrency": 4,
            "timeout_seconds": 30,
            "max_retries": 2,
            "cache_enabled": True,
            "mode": "gemini_ai",
            "providers": {
                "parser": {"provider": "gemini", "model": DEFAULT_GEMINI_MODEL, "enabled": True},
                "strategist": {"provider": "gemini", "model": DEFAULT_GEMINI_MODEL, "enabled": True},
                "reviewer": {"provider": "gemini", "model": DEFAULT_GEMINI_MODEL, "enabled": True},
            },
        }

    def _load_existing_ledger(self) -> None:
        if not self.usage_log_path.exists():
            return
        for line in self.usage_log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                self.records.append(ProviderCallRecord(**json.loads(line)))
            except Exception:
                continue

    def total_spend_usd(self) -> float:
        return round(sum(r.estimated_cost_usd for r in self.records if not r.cached), 6)

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        for k in (
            "spending_limit_usd",
            "max_concurrency",
            "timeout_seconds",
            "max_retries",
            "cache_enabled",
            "mode",
        ):
            if k in patch:
                self.config[k] = patch[k]
        if "providers" in patch and isinstance(patch["providers"], dict):
            cleaned: dict[str, Any] = {}
            for role, cfg in patch["providers"].items():
                if isinstance(cfg, dict):
                    cleaned[role] = {
                        "provider": "gemini",
                        "model": cfg.get("model", DEFAULT_GEMINI_MODEL),
                        "enabled": bool(cfg.get("enabled", True)),
                        **({"alternative_model": cfg["alternative_model"]} if cfg.get("alternative_model") else {}),
                    }
            self.config.setdefault("providers", {}).update(cleaned)
        return self.status()

    def status(self) -> dict[str, Any]:
        load_local_dotenv(self.workspace_root)
        verified_gemini = sorted(
            {
                r.model
                for r in self.records
                if r.provider == "gemini" and not r.cached and r.status == "ok"
            }
        )
        return {
            "api_keys_configured": detect_api_keys(),
            "sdks_installed": detect_sdks(),
            "configured_models": {"gemini": GEMINI_MODELS},
            "verified_models": {"gemini": verified_gemini},
            "available_models": {"gemini": verified_gemini},
            "quota_blocks": self.quota_status(),
            "config": self.config,
            "usage_summary": self.usage_summary(),
        }

    def usage_summary(self) -> dict[str, Any]:
        by_model: dict[str, dict[str, Any]] = {}
        by_stage: dict[str, dict[str, Any]] = {}
        by_stage_and_model: dict[str, dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_cost = 0.0
        fresh_calls = 0
        cached_calls = 0
        failed_calls = 0
        retry_calls = 0
        timeout_calls = 0
        quota_exhausted_calls = 0
        cached_tokens_saved = 0

        for r in self.records:
            def _ensure_bucket(dct: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
                return dct.setdefault(
                    key,
                    {
                        "calls": 0,
                        "fresh_calls": 0,
                        "cached_calls": 0,
                        "failed_calls": 0,
                        "retry_calls": 0,
                        "timeout_calls": 0,
                        "quota_exhausted_calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )

            entry = _ensure_bucket(by_model, f"{r.provider}:{r.model}")
            st_entry = _ensure_bucket(by_stage, r.role)
            stm_entry = _ensure_bucket(by_stage_and_model, f"{r.role}:{r.model}")
            if r.cached:
                cached_calls += 1
                cached_tokens_saved += r.input_tokens + r.output_tokens
                entry["cached_calls"] += 1
                st_entry["cached_calls"] += 1
                stm_entry["cached_calls"] += 1
            else:
                fresh_calls += 1
                for b in (entry, st_entry, stm_entry):
                    b["calls"] += 1
                    b["fresh_calls"] += 1
                    b["input_tokens"] += r.input_tokens
                    b["output_tokens"] += r.output_tokens
                    b["cost_usd"] = round(b["cost_usd"] + r.estimated_cost_usd, 6)
                if r.status == "retry_error":
                    retry_calls += 1
                    failed_calls += 1
                    for b in (entry, st_entry, stm_entry):
                        b["retry_calls"] += 1
                        b["failed_calls"] += 1
                elif r.status == "quota_exhausted":
                    quota_exhausted_calls += 1
                    failed_calls += 1
                    for b in (entry, st_entry, stm_entry):
                        b["quota_exhausted_calls"] += 1
                        b["failed_calls"] += 1
                elif r.status == "timeout":
                    timeout_calls += 1
                    failed_calls += 1
                    for b in (entry, st_entry, stm_entry):
                        b["timeout_calls"] += 1
                        b["failed_calls"] += 1
                elif r.status != "ok":
                    failed_calls += 1
                    for b in (entry, st_entry, stm_entry):
                        b["failed_calls"] += 1
                total_in += r.input_tokens
                total_out += r.output_tokens
                total_cost += r.estimated_cost_usd

        return {
            "total_calls": fresh_calls,
            "fresh_calls": fresh_calls,
            "cached_calls": cached_calls,
            "failed_calls": failed_calls,
            "retry_calls": retry_calls,
            "timeout_calls": timeout_calls,
            "quota_exhausted_calls": quota_exhausted_calls,
            "cached_tokens_saved": cached_tokens_saved,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cost_usd": round(total_cost, 6),
            "spending_limit_usd": float(self.config.get("spending_limit_usd", 5.0)),
            "remaining_budget_usd": round(
                max(0.0, float(self.config.get("spending_limit_usd", 5.0)) - total_cost), 6
            ),
            "by_model": by_model,
            "by_stage": by_stage,
            "by_stage_and_model": by_stage_and_model,
        }

    def _record(self, rec: ProviderCallRecord) -> None:
        with self._lock:
            self.records.append(rec)
            with self.usage_log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(asdict(rec)) + "\n")

    def test_connection(self, provider: str = "gemini", model: str | None = None) -> dict[str, Any]:
        """Perform a minimal 1-turn health ping against Gemini using env keys."""
        load_local_dotenv(self.workspace_root)
        chosen_model = model or DEFAULT_GEMINI_MODEL
        if not detect_sdks().get("gemini", False):
            return {"provider": "gemini", "model": chosen_model, "ok": False, "error": "google-genai SDK is not installed."}
        if not detect_api_keys().get("gemini", False):
            return {"provider": "gemini", "model": chosen_model, "ok": False, "error": "GEMINI_API_KEY / GOOGLE_API_KEY is missing."}

        est_ping = estimate_cost_usd(chosen_model, 20, 10)
        allowed, reserve = self._try_reserve_budget(est_ping)
        if not allowed:
            limit = float(self.config.get("spending_limit_usd", 5.0))
            return {"provider": "gemini", "model": chosen_model, "ok": False, "error": f"Spending limit ${limit:.2f} reached."}

        t0 = time.perf_counter()
        try:
            text, in_tok, out_tok = self._dispatch_gemini(
                chosen_model, "Reply with OK only.", ""
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            cost = estimate_cost_usd(chosen_model, in_tok, out_tok)
            self._record(
                ProviderCallRecord(
                    timestamp=time.time(),
                    role="connection_test",
                    provider="gemini",
                    model=chosen_model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    estimated_cost_usd=cost,
                    cached=False,
                    status="ok",
                )
            )
            return {
                "provider": "gemini",
                "model": chosen_model,
                "ok": True,
                "reply": text.strip()[:40],
                "latency_ms": latency_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": cost,
            }
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            clean_err = self._sanitize_error(str(exc))
            self._record(
                ProviderCallRecord(
                    timestamp=time.time(),
                    role="connection_test",
                    provider="gemini",
                    model=chosen_model,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=latency_ms,
                    estimated_cost_usd=0.0,
                    cached=False,
                    status="timeout" if "timeout" in clean_err.lower() else "error",
                    error=clean_err,
                )
            )
            return {
                "provider": "gemini",
                "model": chosen_model,
                "ok": False,
                "latency_ms": latency_ms,
                "error": clean_err,
            }
        finally:
            self._release_reservation(reserve)

    def call_role(
        self,
        role: str,
        prompt: str,
        system_prompt: str = "",
        cache_context: dict[str, Any] | None = None,
        bypass_quota_cooldown: bool = False,
        _model_override: str | None = None,
    ) -> dict[str, Any]:
        """Invoke Gemini for the configured role with cache, spend guard, and quota-aware retries."""
        load_local_dotenv(self.workspace_root)
        role_cfg = self.config.get("providers", {}).get(role, {})
        model = _model_override or role_cfg.get("model", DEFAULT_GEMINI_MODEL)
        alt_model = role_cfg.get("alternative_model")
        if bypass_quota_cooldown:
            self.clear_quota_block(model)
        if not role_cfg.get("enabled", False):
            return {"ok": False, "skipped": True, "reason": f"Gemini role '{role}' is disabled."}
        if not detect_sdks().get("gemini", False):
            return {"ok": False, "provider": "gemini", "model": model, "error": "google-genai SDK is not installed."}
        if not detect_api_keys().get("gemini", False):
            return {"ok": False, "provider": "gemini", "model": model, "error": "GEMINI_API_KEY / GOOGLE_API_KEY is not set in env."}

        limit = float(self.config.get("spending_limit_usd", 5.0))
        if self.total_spend_usd() >= limit:
            return {"ok": False, "provider": "gemini", "model": model, "error": f"Spending limit ${limit:.2f} reached."}

        cache_payload = {
            "role": role,
            "provider": "gemini",
            "model": model,
            "model_version": model,
            "code_version": CODE_VERSION,
            "system_prompt": system_prompt,
            "prompt": prompt,
            "cache_context": cache_context or {},
        }
        cache_key = hashlib.sha256(
            json.dumps(cache_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        cache_file = self.cache_dir / f"{cache_key}.json"
        if self.config.get("cache_enabled", True) and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            self._record(
                ProviderCallRecord(
                    timestamp=time.time(),
                    role=role,
                    provider="gemini",
                    model=model,
                    input_tokens=cached.get("input_tokens", 0),
                    output_tokens=cached.get("output_tokens", 0),
                    latency_ms=0,
                    estimated_cost_usd=0.0,
                    cached=True,
                    status="ok",
                )
            )
            return {
                "ok": True,
                "cached": True,
                "cache_key": cache_key,
                "provider": "gemini",
                "model": model,
                "text": cached["text"],
                "input_tokens": cached.get("input_tokens", 0),
                "output_tokens": cached.get("output_tokens", 0),
                "cost_usd": 0.0,
            }

        active_block = self.quota_status().get(model)
        if active_block:
            if alt_model and alt_model != model and _model_override is None:
                v_alt = self.verify_alternative_model(alt_model)
                if v_alt.get("ok"):
                    return self.call_role(
                        role,
                        prompt,
                        system_prompt=system_prompt,
                        cache_context=cache_context,
                        bypass_quota_cooldown=False,
                        _model_override=alt_model,
                    )
            self._record(
                ProviderCallRecord(
                    timestamp=time.time(),
                    role=role,
                    provider="gemini",
                    model=model,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0,
                    estimated_cost_usd=0.0,
                    cached=False,
                    status="quota_exhausted",
                    error=active_block.get("raw_error") or active_block.get("summary"),
                )
            )
            return {
                "ok": False,
                "provider": "gemini",
                "model": model,
                "status": "quota_exhausted",
                "error_type": "quota_exhausted",
                "quota_exhausted": True,
                "quota": active_block,
                "error": active_block.get("raw_error") or active_block.get("summary"),
            }

        retries = int(self.config.get("max_retries", 2))
        est_call_cost = estimate_cost_usd(model, max(5000, (len(prompt) + len(system_prompt)) // 4), 1500)
        last_err = None
        last_status = "error"
        for attempt in range(retries + 2):
            allowed, reserve = self._try_reserve_budget(est_call_cost)
            if not allowed:
                limit = float(self.config.get("spending_limit_usd", 5.0))
                last_err = f"Spending limit ${limit:.2f} reached."
                last_status = "error"
                break
            try:
                if self._adaptive_min_interval_s > 0 and self._last_live_call_ts > 0:
                    since = time.time() - self._last_live_call_ts
                    if since < self._adaptive_min_interval_s:
                        time.sleep(self._adaptive_min_interval_s - since)
                t0 = time.perf_counter()
                self._last_live_call_ts = time.time()
                try:
                    text, in_tok, out_tok = self._dispatch_gemini(model, prompt, system_prompt)
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    cost = estimate_cost_usd(model, in_tok, out_tok)
                    self._record(
                        ProviderCallRecord(
                            timestamp=time.time(),
                            role=role,
                            provider="gemini",
                            model=model,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            latency_ms=latency_ms,
                            estimated_cost_usd=cost,
                            cached=False,
                            status="ok",
                        )
                    )
                    if self.config.get("cache_enabled", True):
                        cache_file.write_text(
                            json.dumps({"text": text, "input_tokens": in_tok, "output_tokens": out_tok}),
                            encoding="utf-8",
                        )
                    return {
                        "ok": True,
                        "cached": False,
                        "cache_key": cache_key,
                        "provider": "gemini",
                        "model": model,
                        "text": text,
                        "latency_ms": latency_ms,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cost_usd": cost,
                    }
                except Exception as exc:
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    last_err = self._sanitize_error(str(exc))
                    low = last_err.lower()
                    q_info = self.parse_quota_error_details(last_err, model)
                    is_timeout = q_info["error_type"] == "timeout"
                    last_status = "quota_exhausted" if q_info["quota_exhausted"] else ("timeout" if is_timeout else "error")
                    if any(tok in low for tok in ("api_key_invalid", "invalid api key", "401", "403", "not_found")):
                        break
                    is_rate_limit = q_info["quota_exhausted"] or ("503" in low)
                    if q_info["daily_quota_exhausted"]:
                        delay_cap = min(float(q_info.get("retry_delay_seconds") or 3600.0), 86400.0)
                        with self._lock:
                            self._quota_blocked_models[model] = {
                                **q_info,
                                "blocked_until_ts": time.time() + delay_cap,
                                "raw_error": last_err,
                            }
                        break
                    max_attempts = retries + (1 if is_rate_limit else 0)
                    if attempt >= max_attempts:
                        break
                    self._record(
                        ProviderCallRecord(
                            timestamp=time.time(),
                            role=role,
                            provider="gemini",
                            model=model,
                            input_tokens=0,
                            output_tokens=0,
                            latency_ms=latency_ms,
                            estimated_cost_usd=0.0,
                            cached=False,
                            status="retry_error",
                            error=last_err,
                        )
                    )
                    if is_rate_limit:
                        self._adaptive_min_interval_s = max(self._adaptive_min_interval_s, 4.2)
                        delay_s = q_info.get("retry_delay_seconds")
                        sleep_s = min(float(delay_s) + 1.5, 65.0) if delay_s else min(15.0 * (attempt + 1), 50.0)
                        time.sleep(sleep_s)
                    else:
                        time.sleep(min(2 ** attempt, 4))
            finally:
                self._release_reservation(reserve)

        self._record(
            ProviderCallRecord(
                timestamp=time.time(),
                role=role,
                provider="gemini",
                model=model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                estimated_cost_usd=0.0,
                cached=False,
                status=last_status,
                error=last_err,
            )
        )
        final_q = self.parse_quota_error_details(last_err or "", model)
        if final_q.get("daily_quota_exhausted") and alt_model and alt_model != model and _model_override is None:
            v_alt = self.verify_alternative_model(alt_model)
            if v_alt.get("ok"):
                return self.call_role(
                    role,
                    prompt,
                    system_prompt=system_prompt,
                    cache_context=cache_context,
                    bypass_quota_cooldown=False,
                    _model_override=alt_model,
                )
        return {
            "ok": False,
            "provider": "gemini",
            "model": model,
            "status": last_status,
            "error_type": final_q["error_type"],
            "quota_exhausted": final_q["quota_exhausted"],
            "quota": final_q,
            "error": last_err,
        }

    def _dispatch_gemini(
        self, model: str, prompt: str, system_prompt: str
    ) -> tuple[str, int, int]:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        timeout_ms = max(1000, int(float(self.config.get("timeout_seconds", 30)) * 1000))
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        resp = client.models.generate_content(model=model, contents=full_prompt)
        text = (getattr(resp, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, in_tok, out_tok
