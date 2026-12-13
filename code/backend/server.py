"""Zero-dependency Python ThreadingHTTPServer API for the Campaign Decision Workbench."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import sys
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from evaluation.evaluator import run_full_evaluation, run_sample_evaluation
from backend.evidence import EvidenceStore
from backend.parser import GROUP_LABELS, parse_request_row
from backend.pipeline import DecisionPipeline, JobConflictError, PipelineJobManager, build_strategist_payload
from backend.providers import ProviderManager


class AppState:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.providers = ProviderManager(self.workspace_root)
        self.frontend_dist = self.workspace_root / "frontend" / "dist"
        self.load_error: str | None = None
        self.evidence: EvidenceStore | None = None
        self.pipeline: DecisionPipeline | None = None
        self.raw_requests: list[dict[str, Any]] = []
        self.parsed_requests: list[Any] = []
        self.by_case_id: dict[str, tuple[dict[str, Any], Any]] = {}
        self.latest_run_mode: str = "full"
        self.latest_output_path: Path | None = (
            self.workspace_root / "output.csv"
            if (self.workspace_root / "output.csv").exists()
            else None
        )
        self.jobs: PipelineJobManager | None = None
        self.refresh_dataset()

    def _on_job_promoted(self, run_mode: str, target_path: Path) -> None:
        self.latest_run_mode = run_mode
        self.latest_output_path = target_path

    def refresh_dataset(self) -> None:
        try:
            self.evidence = EvidenceStore(self.workspace_root)
            self.pipeline = DecisionPipeline(
                self.workspace_root, self.evidence, self.providers
            )
            self.jobs = PipelineJobManager(
                self.workspace_root,
                self.pipeline,
                on_job_promoted=self._on_job_promoted,
            )
            for j in self.jobs.list_jobs():
                op = j.get("output_csv_path")
                if j.get("status") == "completed" and op and Path(op).exists():
                    self.latest_run_mode = j.get("run_mode") or "sample"
                    self.latest_output_path = Path(op)
                    break
            self.raw_requests = self.evidence.fetch_all_requests()
            self.parsed_requests = [parse_request_row(r) for r in self.raw_requests]
            self.by_case_id = {
                p.case_id: (r, p) for r, p in zip(self.raw_requests, self.parsed_requests)
            }
            self.load_error = None
        except Exception as exc:
            self.load_error = str(exc)
            self.evidence = None
            self.pipeline = None
            self.jobs = None
            self.raw_requests = []
            self.parsed_requests = []
            self.by_case_id = {}


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class WorkbenchHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[api] {self.address_string()} - {format % args}\n")

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _require_loaded(self) -> tuple[EvidenceStore, DecisionPipeline] | None:
            if state.load_error or state.evidence is None or state.pipeline is None:
                self._send_json(
                    {"error": state.load_error or "Dataset failed to load."},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return None
            return state.evidence, state.pipeline

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed_url = urlparse(self.path)
            path = parsed_url.path
            qs = parse_qs(parsed_url.query)

            if path == "/api/health":
                if state.load_error or state.evidence is None:
                    self._send_json(
                        {
                            "status": "error",
                            "error": state.load_error,
                            "python_version": sys.version.split()[0],
                            "readiness": {"evidence_complete": False, "error": state.load_error},
                            "providers": state.providers.status(),
                            "output_csv_exists": (state.workspace_root / "output.csv").exists(),
                        }
                    )
                    return
                self._send_json(
                    {
                        "status": "ok",
                        "python_version": sys.version.split()[0],
                        "readiness": state.evidence.readiness_report(),
                        "providers": state.providers.status(),
                        "output_csv_exists": (state.workspace_root / "output.csv").exists(),
                    }
                )
                return

            if path == "/api/overview":
                loaded = self._require_loaded()
                if loaded is None:
                    return
                evidence, _pipeline = loaded
                obj_counts = Counter(p.objective for p in state.parsed_requests)
                op_counts = Counter(p.secondary_operator for p in state.parsed_requests)
                grp_counts = Counter(p.primary_group for p in state.parsed_requests)
                campaigns = sorted({p.campaign_id for p in state.parsed_requests})
                budgets = [p.budget_usd for p in state.parsed_requests]
                dates = sorted(p.as_of for p in state.parsed_requests)
                self._send_json(
                    {
                        "total_requests": len(state.parsed_requests),
                        "total_campaigns": len(campaigns),
                        "campaigns": campaigns,
                        "total_budget_usd": round(sum(budgets), 2),
                        "min_budget_usd": min(budgets) if budgets else 0,
                        "max_budget_usd": max(budgets) if budgets else 0,
                        "as_of_range": {"min": dates[0], "max": dates[-1]} if dates else None,
                        "objectives": dict(obj_counts),
                        "secondary_operators": dict(op_counts),
                        "reasoning_groups": [
                            {
                                "id": gid,
                                "label": GROUP_LABELS.get(gid, gid),
                                "count": cnt,
                            }
                            for gid, cnt in grp_counts.most_common()
                        ],
                        "readiness": evidence.readiness_report(),
                        "output_csv_exists": (state.workspace_root / "output.csv").exists(),
                        "latest_run_mode": state.latest_run_mode,
                        "latest_output_file": state.latest_output_path.name if (state.latest_output_path and state.latest_output_path.exists()) else None,
                    }
                )
                return

            if path == "/api/requests":
                if self._require_loaded() is None:
                    return
                q = (qs.get("q", [""])[0] or "").strip().lower()
                campaign = (qs.get("campaign", [""])[0] or "").strip()
                objective = (qs.get("objective", [""])[0] or "").strip()
                group = (qs.get("group", [""])[0] or "").strip()
                page = max(1, int(qs.get("page", ["1"])[0]))
                page_size = min(100, max(1, int(qs.get("page_size", ["25"])[0])))

                filtered = []
                for raw, p in zip(state.raw_requests, state.parsed_requests):
                    if campaign and p.campaign_id != campaign:
                        continue
                    if objective and p.objective != objective:
                        continue
                    if group and p.primary_group != group and group not in p.reasoning_groups:
                        continue
                    if q:
                        haystack = f"{p.case_id} {p.campaign_id} {p.success_event} {raw['question']}".lower()
                        if q not in haystack:
                            continue
                    filtered.append(
                        {
                            "case_id": p.case_id,
                            "campaign_id": p.campaign_id,
                            "as_of": p.as_of,
                            "decision_deadline": p.decision_deadline,
                            "budget_usd": p.budget_usd,
                            "objective": p.objective,
                            "secondary_metric": p.secondary_metric,
                            "secondary_operator": p.secondary_operator,
                            "secondary_limit_pct": p.secondary_limit_pct,
                            "primary_group": p.primary_group,
                            "primary_group_label": p.primary_group_label,
                            "referenced_ads": p.referenced_ads,
                            "referenced_deliveries": p.referenced_deliveries,
                            "has_inline_rules": bool(
                                p.shared_cap
                                or p.signed_contributions
                                or p.fixed_bundle_options
                                or p.test_pricing
                            ),
                            "question_preview": raw["question"][:180]
                            + ("..." if len(raw["question"]) > 180 else ""),
                        }
                    )

                total = len(filtered)
                start = (page - 1) * page_size
                items = filtered[start : start + page_size]
                self._send_json(
                    {
                        "total": total,
                        "page": page,
                        "page_size": page_size,
                        "total_pages": max(1, (total + page_size - 1) // page_size),
                        "items": items,
                    }
                )
                return

            if path.startswith("/api/requests/"):
                loaded = self._require_loaded()
                if loaded is None:
                    return
                evidence, pipeline = loaded
                case_id = path.split("/api/requests/", 1)[1].strip("/")
                pair = state.by_case_id.get(case_id)
                if not pair:
                    self._send_json({"error": f"Unknown case_id: {case_id}"}, HTTPStatus.NOT_FOUND)
                    return
                raw, parsed = pair
                # Use the exact same DecisionPipeline & EvidenceStore as the CLI
                trace = pipeline.evaluate_single_case(raw, use_llm=False)
                ev = evidence.get_case_evidence(case_id, parsed.as_of)
                strategist_payload = build_strategist_payload(parsed, ev, trace["decision"])
                self._send_json(
                    {
                        "raw": raw,
                        "parsed": trace["parsed"],
                        "evidence": ev,
                        "evidence_summary": trace["evidence_summary"],
                        "decision": trace["decision"],
                        "validation": trace["validation"],
                        "case_failed": trace.get("case_failed", False),
                        "strategist_prompt": trace.get("strategist_prompt", ""),
                        "strategist_payload": strategist_payload,
                    }
                )
                return

            if path == "/api/config":
                self._send_json(state.providers.status())
                return

            if path == "/api/pipeline/jobs":
                if self._require_loaded() is None or state.jobs is None:
                    return
                self._send_json({"jobs": state.jobs.list_jobs()})
                return

            if path.startswith("/api/pipeline/jobs/"):
                if self._require_loaded() is None or state.jobs is None:
                    return
                jid = path.split("/api/pipeline/jobs/", 1)[1].strip("/")
                job = state.jobs.get_job(jid)
                if not job:
                    self._send_json({"error": f"Unknown job_id: {jid}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(job)
                return

            if path == "/api/export/output.csv":
                target_kind = (qs.get("target", ["full"])[0] or "full").strip().lower()
                if target_kind == "sample":
                    out_path = state.latest_output_path if (state.latest_run_mode == "sample" and state.latest_output_path) else None
                else:
                    out_path = state.workspace_root / "output.csv"
                if out_path is None or not out_path.exists():
                    self._send_json(
                        {"error": f"{target_kind} CSV not generated yet. Run pipeline first."},
                        HTTPStatus.NOT_FOUND,
                    )
                    return
                data = out_path.read_bytes()
                try:
                    rows_chk = list(csv.DictReader(data.decode("utf-8").splitlines()))
                except Exception as exc:
                    self._send_json({"error": f"CSV unreadable: {exc}"}, HTTPStatus.CONFLICT)
                    return
                unique_ids = {r.get("case_id") for r in rows_chk if r.get("case_id")}
                if target_kind != "sample" and state.raw_requests and (
                    len(rows_chk) != len(state.raw_requests) or len(unique_ids) != len(state.raw_requests)
                ):
                    self._send_json(
                        {
                            "error": f"Refusing incomplete output.csv export ({len(unique_ids)}/{len(state.raw_requests)} unique cases). Complete the 500-case job first."
                        },
                        HTTPStatus.CONFLICT,
                    )
                    return
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{out_path.name}"')
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.send_header("X-Output-Rows", str(len(rows_chk)))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/output-preview":
                target = (qs.get("target", ["latest"])[0] or "latest").strip().lower()
                if target == "full":
                    out_path = state.workspace_root / "output.csv"
                    mode = "full"
                else:
                    out_path = state.latest_output_path or (state.workspace_root / "output.csv")
                    mode = state.latest_run_mode if state.latest_output_path else "full"
                if not out_path.exists():
                    self._send_json({"exists": False, "rows": [], "run_mode": mode, "file_name": out_path.name})
                    return
                limit = min(50, max(1, int(qs.get("limit", ["20"])[0])))
                with out_path.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self._send_json(
                    {
                        "exists": True,
                        "run_mode": mode,
                        "is_sample": mode == "sample",
                        "file_name": out_path.name,
                        "total_rows": len(rows),
                        "rows": rows[:limit],
                    }
                )
                return

            # Serve built frontend static files if present
            if state.frontend_dist.exists():
                rel = "index.html" if path in ("", "/") else path.lstrip("/")
                target = (state.frontend_dist / rel).resolve()
                if str(target).startswith(str(state.frontend_dist.resolve())) and target.is_file():
                    ctype, _ = mimetypes.guess_type(str(target))
                    data = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                index_file = state.frontend_dist / "index.html"
                if index_file.is_file() and not path.startswith("/api/"):
                    data = index_file.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path.startswith("/api/requests/") and path.endswith("/analyze"):
                loaded = self._require_loaded()
                if loaded is None:
                    return
                _evidence, pipeline = loaded
                case_id = path[len("/api/requests/") : -len("/analyze")].strip("/")
                pair = state.by_case_id.get(case_id)
                if not pair:
                    self._send_json({"error": f"Unknown case_id: {case_id}"}, HTTPStatus.NOT_FOUND)
                    return
                raw, _ = pair
                result = pipeline.analyze_case_with_ai(
                    raw,
                    include_parser=bool(body.get("include_parser", True)),
                    include_reviewer=bool(body.get("include_reviewer", True)),
                    force_retry=bool(body.get("force_retry", False)),
                )
                self._send_json(result)
                return

            if path == "/api/pipeline/run":
                loaded = self._require_loaded()
                if loaded is None or state.jobs is None:
                    return
                _evidence, pipeline = loaded
                use_llm = bool(body.get("use_llm", False))
                limit = body.get("limit")
                parsed_limit = int(limit) if limit is not None else None
                case_ids = body.get("case_ids")
                raw_workers = body.get("max_workers")
                parsed_workers = int(raw_workers) if raw_workers is not None else None
                if bool(body.get("sync", False)):
                    summary = pipeline.run_all(limit=parsed_limit, use_llm=use_llm)
                    state.latest_run_mode = summary.get("run_mode", "sample" if parsed_limit is not None else "full")
                    if summary.get("output_csv_path"):
                        state.latest_output_path = Path(summary["output_csv_path"])
                    elif parsed_limit is None:
                        state.latest_output_path = state.workspace_root / "output.csv"
                    self._send_json(summary)
                    return
                try:
                    job = state.jobs.start_job(
                        limit=parsed_limit,
                        use_llm=use_llm,
                        case_ids=case_ids,
                        max_workers=parsed_workers,
                    )
                except JobConflictError as exc:
                    self._send_json(
                        {"error": str(exc), "job_id": exc.active_job.get("job_id"), "active_job": exc.active_job},
                        HTTPStatus.CONFLICT,
                    )
                    return
                self._send_json({"async": True, "job_id": job["job_id"], "status": job["status"], "job": job}, HTTPStatus.ACCEPTED)
                return

            if path.startswith("/api/pipeline/jobs/") and path.endswith("/resume"):
                if self._require_loaded() is None or state.jobs is None:
                    return
                jid = path[len("/api/pipeline/jobs/") : -len("/resume")].strip("/")
                try:
                    job = state.jobs.resume_job(jid, clear_quota=bool(body.get("clear_quota", True)))
                except JobConflictError as exc:
                    self._send_json(
                        {"error": str(exc), "job_id": exc.active_job.get("job_id"), "active_job": exc.active_job},
                        HTTPStatus.CONFLICT,
                    )
                    return
                if not job:
                    self._send_json({"error": f"Unknown job_id: {jid}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"async": True, "job_id": job["job_id"], "status": job["status"], "job": job})
                return

            if path.startswith("/api/pipeline/jobs/") and path.endswith("/cancel"):
                if self._require_loaded() is None or state.jobs is None:
                    return
                jid = path[len("/api/pipeline/jobs/") : -len("/cancel")].strip("/")
                job = state.jobs.cancel_job(jid)
                if not job:
                    self._send_json({"error": f"Unknown job_id: {jid}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"job_id": job["job_id"], "status": job["status"], "job": job})
                return

            if path == "/api/evaluate":
                if self._require_loaded() is None:
                    return
                try:
                    target = str(body.get("target") or "latest").strip().lower()
                    if target == "sample" or (
                        target == "latest"
                        and state.latest_run_mode == "sample"
                        and state.latest_output_path is not None
                    ):
                        sample_path = state.latest_output_path
                        if sample_path is None or not sample_path.exists():
                            raise FileNotFoundError("Sample CSV not generated yet. Run a sample pipeline first.")
                        report = run_sample_evaluation(state.workspace_root, sample_path)
                    else:
                        report = run_full_evaluation(state.workspace_root)
                    self._send_json(report)
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/config":
                updated = state.providers.update_config(body)
                self._send_json(updated)
                return

            if path == "/api/providers/test":
                model = body.get("model")
                results = [state.providers.test_connection("gemini", model)]
                self._send_json({"results": results, "status": state.providers.status()})
                return

            if path == "/api/providers/verify-alternative":
                model = str(body.get("model") or "").strip()
                res = state.providers.verify_alternative_model(model)
                self._send_json({"result": res, "status": state.providers.status()})
                return

            if path == "/api/providers/reset-quota":
                model = body.get("model")
                res = state.providers.clear_quota_block(model)
                self._send_json({"result": res, "status": state.providers.status()})
                return

            if path == "/api/dataset/attach":
                kind = body.get("kind")
                raw_path = body.get("path", "")
                if not raw_path:
                    self._send_json({"error": "Missing 'path'"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw_path)
                if not target.is_absolute():
                    target = (state.workspace_root / target).resolve()
                try:
                    if not state.evidence:
                        state.refresh_dataset()
                    if not state.evidence:
                        self._send_json({"error": state.load_error or "Evidence store unavailable."}, HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    if kind == "sqlite":
                        readiness = state.evidence.attach_sqlite(target)
                    elif kind == "csv":
                        table_name = body.get("table_name", "")
                        if not table_name:
                            self._send_json({"error": "Missing 'table_name' for CSV"}, HTTPStatus.BAD_REQUEST)
                            return
                        readiness = state.evidence.attach_csv(table_name, target)
                    else:
                        self._send_json({"error": "kind must be 'sqlite' or 'csv'"}, HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json({"readiness": readiness})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    return WorkbenchHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Campaign Decision Workbench API Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args()

    state = AppState(Path(args.workspace))
    if sys.platform == "win32":
        ThreadingHTTPServer.allow_reuse_address = False
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    except OSError as exc:
        print(
            f"Cannot start server on http://{args.host}:{args.port} ({exc}). "
            f"Stop the process already using port {args.port} or pass --port <other>.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"Workbench API listening on http://{args.host}:{args.port} (workspace={state.workspace_root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Workbench API server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
