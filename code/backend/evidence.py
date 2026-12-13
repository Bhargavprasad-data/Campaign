"""Read-only SQLite evidence layer scoped to case_id and as_of."""

from __future__ import annotations

import csv
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any


REQUIRED_SQLITE_TABLES: tuple[str, ...] = (
    "ab_tests",
    "ad_limits",
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "video_segment_metrics",
)


class EvidenceLoadError(RuntimeError):
    """Raised when required dataset files or SQLite tables cannot be loaded."""


def _resolve_repo_root(workspace_root: Path | None = None) -> Path:
    if workspace_root is not None:
        return Path(workspace_root).resolve()
    return Path(__file__).resolve().parents[2]


def _load_campaign_briefs(briefs_dir: Path) -> dict[str, dict[str, str]]:
    if not briefs_dir.is_dir():
        raise EvidenceLoadError(f"Missing campaign briefs directory: {briefs_dir}")
    brief_files = sorted(briefs_dir.glob("*.md"))
    if not brief_files:
        raise EvidenceLoadError(f"No markdown brief files found in: {briefs_dir}")
    briefs: dict[str, dict[str, str]] = {}
    for bf in brief_files:
        text = bf.read_text(encoding="utf-8")
        m = re.search(r"\*\*Campaign ID\*\*\s+`(campaign_\d+)`", text)
        if not m:
            raise EvidenceLoadError(f"Campaign ID missing in brief file: {bf}")
        briefs[m.group(1)] = {
            "campaign_id": m.group(1),
            "brief_file": f"dataset/campaign_briefs/{bf.name}",
            "content": text,
        }
    return briefs


class EvidenceStore:
    """Manages marketing_requests and all 8 dataset/*.sqlite tables plus dataset/campaign_briefs/*.md."""

    def __init__(
        self,
        workspace_root: Path | None = None,
        requests_filename: str = "marketing_requests.csv",
    ) -> None:
        self.workspace_root = _resolve_repo_root(workspace_root)
        self.dataset_dir = self.workspace_root / "dataset"
        self.requests_filename = requests_filename
        self.requests_csv = self._resolve_requests_csv(requests_filename)
        self.attached_db_paths: list[Path] = []
        self.campaign_briefs: dict[str, dict[str, str]] = {}
        self._db_lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._load_requests_table()
        self._load_all_required_sources()

    def _resolve_requests_csv(self, filename: str) -> Path:
        ds_candidate = self.dataset_dir / filename
        if ds_candidate.is_file():
            return ds_candidate
        root_candidate = self.workspace_root / filename
        if root_candidate.is_file():
            return root_candidate
        raise EvidenceLoadError(
            f"Missing requests CSV '{filename}' in {self.dataset_dir} or {self.workspace_root}"
        )

    def _load_requests_table(self) -> None:
        with self.requests_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise EvidenceLoadError(f"Requests CSV is empty: {self.requests_csv}")

        self.conn.execute("DROP TABLE IF EXISTS marketing_requests")
        self.conn.execute(
            """
            CREATE TABLE marketing_requests (
                case_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                question TEXT NOT NULL,
                as_of TEXT NOT NULL,
                decision_deadline TEXT NOT NULL,
                budget_usd REAL NOT NULL,
                objective TEXT NOT NULL,
                success_event TEXT NOT NULL,
                outcome_value_usd REAL,
                incentive_cost_usd REAL,
                secondary_metric TEXT NOT NULL,
                secondary_operator TEXT NOT NULL,
                secondary_limit_pct REAL NOT NULL
            )
            """
        )
        for r in rows:
            ov = None if r["outcome_value_usd"] == "" else float(r["outcome_value_usd"])
            ic = None if r["incentive_cost_usd"] == "" else float(r["incentive_cost_usd"])
            self.conn.execute(
                "INSERT INTO marketing_requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    r["case_id"],
                    r["campaign_id"],
                    r["question"],
                    r["as_of"],
                    r["decision_deadline"],
                    float(r["budget_usd"]),
                    r["objective"],
                    r["success_event"],
                    ov,
                    ic,
                    r["secondary_metric"],
                    r["secondary_operator"],
                    float(r["secondary_limit_pct"]),
                ),
            )
        self.conn.commit()

    def _load_all_required_sources(self) -> None:
        if not self.dataset_dir.is_dir():
            raise EvidenceLoadError(f"Required dataset directory not found: {self.dataset_dir}")

        for table_name in REQUIRED_SQLITE_TABLES:
            db_path = self.dataset_dir / f"{table_name}.sqlite"
            if not db_path.is_file():
                raise EvidenceLoadError(f"Required SQLite database missing: {db_path}")
            self.attach_sqlite(db_path, expected_table=table_name)
            if self.table_row_count(table_name) <= 0:
                raise EvidenceLoadError(f"Required SQLite table '{table_name}' has 0 rows.")

        self.campaign_briefs = _load_campaign_briefs(self.dataset_dir / "campaign_briefs")

    def attach_sqlite(self, db_path: Path, expected_table: str | None = None) -> dict[str, Any]:
        """Load tables from an external read-only SQLite file, preserving column types."""
        db_path = Path(db_path).resolve()
        if not db_path.is_file():
            raise EvidenceLoadError(f"SQLite file not found: {db_path}")
        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        src.row_factory = sqlite3.Row
        try:
            tables = [
                row[0]
                for row in src.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            if expected_table and expected_table not in tables:
                raise EvidenceLoadError(
                    f"Expected table '{expected_table}' not found in {db_path}; found {tables}"
                )
            for tbl in tables:
                if tbl == "marketing_requests":
                    continue
                cols_info = src.execute(f'PRAGMA table_info("{tbl}")').fetchall()
                col_defs = ", ".join(
                    f'"{c["name"]}" {c["type"] or "TEXT"}' for c in cols_info
                )
                self.conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
                self.conn.execute(f'CREATE TABLE "{tbl}" ({col_defs})')
                rows = src.execute(f'SELECT * FROM "{tbl}"').fetchall()
                if rows:
                    placeholders = ", ".join("?" for _ in cols_info)
                    self.conn.executemany(
                        f'INSERT INTO "{tbl}" VALUES ({placeholders})',
                        [tuple(row) for row in rows],
                    )
            self.conn.commit()
            if db_path not in self.attached_db_paths:
                self.attached_db_paths.append(db_path)
        finally:
            src.close()
        return self.readiness_report()

    def attach_csv(self, table_name: str, csv_path: Path) -> dict[str, Any]:
        """Load a companion CSV table into the evidence SQLite mirror."""
        csv_path = Path(csv_path).resolve()
        if not csv_path.is_file():
            raise EvidenceLoadError(f"CSV file not found: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        if not fieldnames:
            raise EvidenceLoadError(f"CSV has no header columns: {csv_path}")
        col_defs = ", ".join(f'"{c}" TEXT' for c in fieldnames)
        self.conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        self.conn.execute(f'CREATE TABLE "{table_name}" ({col_defs})')
        if rows:
            placeholders = ", ".join("?" for _ in fieldnames)
            self.conn.executemany(
                f'INSERT INTO "{table_name}" VALUES ({placeholders})',
                [tuple(r.get(c) for c in fieldnames) for r in rows],
            )
        self.conn.commit()
        return self.readiness_report()

    def available_tables(self) -> list[str]:
        with self._db_lock:
            rows = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        return [r[0] for r in rows]

    def table_row_count(self, table_name: str) -> int:
        with self._db_lock:
            row = self.conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
        return int(row[0]) if row else 0

    def readiness_report(self) -> dict[str, Any]:
        present = set(self.available_tables())
        loaded_tables = {
            t: self.table_row_count(t) for t in REQUIRED_SQLITE_TABLES if t in present
        }
        missing_tables = [t for t in REQUIRED_SQLITE_TABLES if t not in present]
        return {
            "requests_loaded": "marketing_requests" in present,
            "requests_count": self.table_row_count("marketing_requests")
            if "marketing_requests" in present
            else 0,
            "requests_csv": str(self.requests_csv),
            "attached_db_paths": [str(p) for p in self.attached_db_paths],
            "loaded_companion_tables": loaded_tables,
            "missing_companion_tables": missing_tables,
            "campaign_briefs_count": len(self.campaign_briefs),
            "evidence_complete": len(missing_tables) == 0 and len(self.campaign_briefs) > 0,
        }

    def fetch_all_requests(self) -> list[dict[str, Any]]:
        with self._db_lock:
            rows = self.conn.execute(
                "SELECT * FROM marketing_requests ORDER BY rowid"
            ).fetchall()
        return [dict(r) for r in rows]

    def fetch_request(self, case_id: str) -> dict[str, Any] | None:
        with self._db_lock:
            row = self.conn.execute(
                "SELECT * FROM marketing_requests WHERE case_id = ?", (case_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_case_evidence(self, case_id: str, as_of: str) -> dict[str, Any]:
        """Collect all SQL evidence and campaign brief available for case_id on or before as_of."""
        with self._db_lock:
            return self._get_case_evidence_locked(case_id, as_of)

    def _get_case_evidence_locked(self, case_id: str, as_of: str) -> dict[str, Any]:
        present = set(self.available_tables())
        missing = [t for t in REQUIRED_SQLITE_TABLES if t not in present]
        if missing:
            raise EvidenceLoadError(f"Missing required SQLite tables: {missing}")

        req = self.fetch_request(case_id)
        if not req:
            raise KeyError(f"Unknown case_id: {case_id}")

        queries: list[str] = [
            f"SELECT * FROM marketing_requests WHERE case_id = '{case_id}'",
            f"SELECT * FROM case_scopes WHERE case_id = '{case_id}'",
            f"SELECT * FROM ads WHERE campaign_id = '{req['campaign_id']}'",
        ]

        scopes = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)
            ).fetchall()
        ]
        brief = self.campaign_briefs.get(req["campaign_id"])
        briefs = [brief] if brief else []

        ads = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ?", (req["campaign_id"],)
            ).fetchall()
        ]

        scope_ids = [s["scope_id"] for s in scopes if s.get("scope_id")]
        deliveries: list[dict[str, Any]] = []
        ad_limits: list[dict[str, Any]] = []
        if scope_ids:
            ph_s = ", ".join("?" for _ in scope_ids)
            deliveries = [
                dict(r)
                for r in self.conn.execute(
                    f"SELECT * FROM delivery_report WHERE scope_id IN ({ph_s}) AND delivery_date <= ?",
                    (*scope_ids, as_of),
                ).fetchall()
            ]
            queries.append(
                f"SELECT * FROM delivery_report WHERE scope_id IN (...) AND delivery_date <= '{as_of}'"
            )

            ad_limits = [
                dict(r)
                for r in self.conn.execute(
                    f"""
                    SELECT * FROM ad_limits
                    WHERE scope_id IN ({ph_s})
                      AND reported_on <= ?
                      AND (effective_on IS NULL OR effective_on <= ?)
                    """,
                    (*scope_ids, as_of, as_of),
                ).fetchall()
            ]
            queries.append(
                f"SELECT * FROM ad_limits WHERE scope_id IN (...) AND reported_on <= '{as_of}' AND effective_on <= '{as_of}'"
            )

        del_ids = [d["delivery_id"] for d in deliveries if d.get("delivery_id")]

        # Also load any delivery_id explicitly referenced in the request (e.g., peer benchmarks
        # whose scope_id has case_id IS NULL), strictly scoped to delivery_date <= as_of.
        q_text = str(req.get("question") or "")
        extra_ref_dids = sorted(set(re.findall(r"\bdelivery_\d+\b", q_text)) - set(del_ids))
        if extra_ref_dids:
            ph_ed = ", ".join("?" for _ in extra_ref_dids)
            extra_deliveries = [
                dict(r)
                for r in self.conn.execute(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph_ed}) AND delivery_date <= ?",
                    (*extra_ref_dids, as_of),
                ).fetchall()
            ]
            if extra_deliveries:
                deliveries.extend(extra_deliveries)
                del_ids = [d["delivery_id"] for d in deliveries if d.get("delivery_id")]
                known_sids = {s["scope_id"] for s in scopes if s.get("scope_id")}
                missing_sids = sorted({d["scope_id"] for d in extra_deliveries if d.get("scope_id")} - known_sids)
                if missing_sids:
                    ph_ms = ", ".join("?" for _ in missing_sids)
                    extra_scopes = [
                        dict(r)
                        for r in self.conn.execute(
                            f"SELECT * FROM case_scopes WHERE scope_id IN ({ph_ms})",
                            tuple(missing_sids),
                        ).fetchall()
                    ]
                    scopes.extend(extra_scopes)
                known_aids = {a["ad_id"] for a in ads if a.get("ad_id")}
                missing_aids = sorted({d["ad_id"] for d in extra_deliveries if d.get("ad_id")} - known_aids)
                if missing_aids:
                    ph_ma = ", ".join("?" for _ in missing_aids)
                    extra_ads = [
                        dict(r)
                        for r in self.conn.execute(
                            f"SELECT * FROM ads WHERE ad_id IN ({ph_ma})",
                            tuple(missing_aids),
                        ).fetchall()
                    ]
                    ads.extend(extra_ads)
                queries.append(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN (...) AND delivery_date <= '{as_of}' (referenced_deliveries)"
                )

        outcomes: list[dict[str, Any]] = []
        secondary_reports: list[dict[str, Any]] = []
        ab_tests: list[dict[str, Any]] = []
        video_segments: list[dict[str, Any]] = []
        if del_ids:
            ph_d = ", ".join("?" for _ in del_ids)
            outcomes = [
                dict(r)
                for r in self.conn.execute(
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                    (*del_ids, as_of),
                ).fetchall()
            ]
            secondary_reports = [
                dict(r)
                for r in self.conn.execute(
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                    (*del_ids, as_of),
                ).fetchall()
            ]
            ab_tests = [
                dict(r)
                for r in self.conn.execute(
                    f"SELECT * FROM ab_tests WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                    (*del_ids, as_of),
                ).fetchall()
            ]
            video_segments = [
                dict(r)
                for r in self.conn.execute(
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                    (*del_ids, as_of),
                ).fetchall()
            ]
            queries.extend(
                [
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN (...) AND reported_on <= '{as_of}'",
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN (...) AND reported_on <= '{as_of}'",
                    f"SELECT * FROM ab_tests WHERE delivery_id IN (...) AND reported_on <= '{as_of}'",
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN (...) AND reported_on <= '{as_of}'",
                ]
            )

        return {
            "case_id": case_id,
            "as_of": as_of,
            "request": req,
            "db_paths_opened": [str(p) for p in self.attached_db_paths],
            "missing_tables": [],
            "row_counts": {
                "scopes": len(scopes),
                "eligible_scopes": sum(1 for s in scopes if str(s.get("eligible")) in ("1", "True", "true")),
                "deliveries": len(deliveries),
                "outcomes": len(outcomes),
                "secondary_reports": len(secondary_reports),
                "ab_tests": len(ab_tests),
                "ads": len(ads),
                "ad_limits": len(ad_limits),
                "campaign_briefs": len(briefs),
                "video_segment_metrics": len(video_segments),
            },
            "scopes": scopes,
            "deliveries": deliveries,
            "outcomes": outcomes,
            "secondary_reports": secondary_reports,
            "ads": ads,
            "campaign_briefs": briefs,
            "ab_tests": ab_tests,
            "ad_limits": ad_limits,
            "video_segment_metrics": video_segments,
            "sql_queries_executed": queries,
        }
