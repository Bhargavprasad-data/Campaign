# Campaign Decision Workbench — HackerRank Orchestrate (December 2026)

Full-stack **React + Python** decision engineering workbench for **"Are the Campaigns Working?"** (`marketing_requests.csv`: **500 requests** across **30 campaigns**, **$70,136** total requested budget, plus **37 worked samples** and **8 companion SQLite databases** under `dataset/`).

---

## Core Design & Validation Principles

- **Deterministic Calculations First:** Primary metrics (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), secondary guardrails (`<=` and `>=`), `as_of` cutoff filtering (`reported_on`, `settles_on`, `effective_on`), fixed-bundle math, signed unit contribution comparisons, ad/scope spending caps, and budget conservation run deterministically in [calculators.py](file:///c:/Users/Bharg/OneDrive/Desktop/HR/code/backend/calculators.py). Gemini AI **never** performs arithmetic or overrides hard constraints.
- **No Silent Fallback on Missing Data:** Loading errors in any of the 8 required SQLite tables or companion campaign briefs raise `EvidenceLoadError` immediately with exact file/table diagnostics instead of producing fake allocations or generic fallbacks.
- **Strict Cutoff & Versioning (`as_of`):** All SQL reads, outcome settlements (`settles_on <= as_of`), `ad_limits` (`reported_on <= as_of`, `effective_on <= as_of`), and inline rule revisions are strictly bounded by each case's `as_of` date.
- **Causal & Replication Rigor:** Attribution distinguishes randomized A/B experiments (`ab_tests` with documented random assignment and isolated single-element edits) from multi-element tests or observational comparisons. Ineligible scopes (`eligible=0`) and zero-cap scopes (`max_spend_usd=0.0`) never receive funding or replication recommendations.
- **Historical vs. Forecast Separation:** Historical spend, confirmed outcomes, and efficiency metrics are explicitly labeled as observed history and never presented as guaranteed future returns.
- **Explicit Referenced Delivery & Breakdown Auditing:** Explicitly cited `delivery_id`s (including funnel/click-only deliveries lacking qualifying outcome reports) are audited individually without conflating CPC with cost per qualifying outcome. Ad-by-scope matrices evaluate exact `(ad_id, scope_id)` cells rather than blended ad totals.
- **Background Jobs, Checkpoints & Atomic CSV Promotion:** All sample and full runs execute asynchronously via `PipelineJobManager` with per-case checkpoints (`cache/jobs/<job_id>/<case_id>.json`), resume, explicit cancellation, `409 Conflict` job isolation, and `os.replace` atomic CSV writes. Failed (`429`/validation/exception) runs never overwrite verified `output.csv`.
- **Independent Verification & Secret Hygiene:** An independent evaluator validates CSV schema, JSON arrays, budget conservation, caps, guardrails, citations, causal bounds, task coverage, and 10 planted-error self-tests. `GEMINI_API_KEY` / `GOOGLE_API_KEY` live strictly in environment variables or gitignored `.env`.

---

## Project Structure

```text
HR/
├── AGENTS.md                         # Workspace instructions and append-only logging rules
├── problem_statement.md              # Challenge specification and output schema contract
├── SUBMISSION.md                     # Packaging and submission checklist
├── agent_trace_instructions.md       # Agent session trace export guide
├── README.md                         # Project documentation (this file)
├── README_official.md                # Official challenge starter README
├── marketing_requests.csv            # 500 campaign decision requests ($70,136 total budget)
├── output.csv                        # Promoted 500-row output (written only on complete valid full runs)
├── .env                              # Local gitignored environment variables (GEMINI_API_KEY)
├── .gitignore                        # Excludes .env, cache/, node_modules/, dist/, evaluation/, output.csv
├── dataset/                          # Authoritative challenge evidence (read-only)
│   ├── ab_tests.sqlite
│   ├── ad_limits.sqlite
│   ├── ads.sqlite
│   ├── case_scopes.sqlite
│   ├── delivery_report.sqlite
│   ├── outcome_reports.sqlite
│   ├── secondary_reports.sqlite
│   ├── video_segment_metrics.sqlite
│   ├── campaign_briefs/              # Per-campaign Markdown briefs
│   ├── media/                        # Creative assets (images/videos)
│   ├── marketing_requests.csv
│   ├── sample_marketing_requests.csv # 37 sample requests
│   ├── sample_output.csv             # 37 worked reference outputs
│   └── output_json.md                # JSON column field specifications
├── code/
│   ├── requirements.txt              # Python dependencies (pandas, google-genai)
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── parser.py                 # Reasoning group classification & inline rule extraction
│   │   ├── evidence.py               # Thread-safe SQLite loader scoped to case_id & as_of
│   │   ├── calculators.py            # Metrics, bundle math, breakdown, causal & allocation engine
│   │   ├── providers.py              # Google Gemini client, cache keys, quota/429 handling, ledger
│   │   ├── pipeline.py               # DecisionPipeline, validator, and PipelineJobManager
│   │   └── server.py                 # Python 3.13 ThreadingHTTPServer REST API + static UI host
│   └── evaluation/
│       ├── __init__.py
│       └── evaluator.py              # Independent validator, stage summary & 10 planted-error tests
├── evaluation/                       # Generated evaluation & usage reports (evaluation.md, sample_evaluation.md)
├── frontend/
│   ├── index.html
│   ├── package.json                  # React 19, Vite 6, Framer Motion, Lucide React
│   ├── vite.config.js                # Dev proxy (/api -> http://127.0.0.1:8000)
│   └── src/
│       ├── main.jsx
│       ├── App.jsx                   # Requests, Evidence, Pipeline & Evaluator, and Gemini AI views
│       ├── styles.css                # Custom CSS design system & shimmer skeletons
│       └── components/
│           ├── Sidebar.jsx           # Fixed 64px desktop icon rail expanding cleanly on hover
│           └── Skeletons.jsx         # Continuous shimmer skeletons during offline/loading states
└── tests/
    └── test_app.py                   # End-to-end unittest suite (28 tests)
```

---

## Architecture Overview

### 1. Evidence & Deterministic Decision Core (`code/backend/`)

- **`parser.py`:** Parses each request into structured objectives, secondary guardrails, deadlines, and reasoning groups (`direct_efficiency_allocation`, `peer_benchmark`, `versioning_and_cutoff`, `min_outcome_gate`, `fixed_bundle_optimization`, `shared_cap_rollout_and_test`, `causal_creative_claim`, `disappointing_launch_retest`, `signed_contribution_comparison`, etc.), plus inline caps, signed unit contributions, referenced ads/deliveries, and fixed-bundle legs.
- **`evidence.py`:** Thread-safe (`threading.RLock`) SQLite evidence layer loading all 8 companion `.sqlite` databases from `dataset/` plus `campaign_briefs/*.md`, enforcing strict `case_id` scoping and `as_of` date filtering (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`).
- **`calculators.py`:** Computes confirmed outcomes, primary metrics (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), secondary guardrail checks (`<=` / `>=`), ad-by-scope breakdown matrices, `comparisons_json`, `creative_recommendations_json`, `causal_analyses`, `replication_analysis`, `referenced_deliveries_analysis`, and cap-constrained allocations (`allocations_json`, `unallocated_budget_usd`).

### 2. Google Gemini AI Integration (`providers.py` & `pipeline.py`)

- **Configured Provider & Models:** Exclusively uses Google Gemini via the official `google-genai` SDK (`gemini-3.5-flash-lite` default, plus `gemini-3.5-flash`, `gemini-3.8-flash`, and `gemini-4-carbon`).
- **Three-Stage AI Flow (`parser` -> `strategist` -> `reviewer`):**
  1. **Parser:** Extracts structured constraints and cited source IDs as strict JSON.
  2. **Strategist:** Writes plain-text, question-specific analysis anchored strictly to retrieved evidence records, deterministic calculations, causal/replication boundaries, and historical-vs-forecast distinctions.
  3. **Reviewer:** Independently checks factual alignment, A/B element isolation, causal language, referenced deliveries, and task coverage (`{"verdict": "PASS" | "FAIL", "problems": [...]}`), triggering at most one strategist retry with explicit problems on failure.
- **Caching & Cost Controls:** Content-addressed disk caching (`cache/llm/<sha256>.json`) keyed on role, model, prompt/code version, case hash, evidence hash, and exact prompts. Cached hits log `$0.00` cost. Live requests enforce thread-safe reservation against `spending_limit_usd` (`$5.00` default) and log to `cache/usage_ledger.jsonl`.
- **Quota & Error Handling:** Separately parses daily RPD exhaustion (`daily_quota_exhausted` -> pauses multi-case jobs cleanly at `paused_quota` without busy-retrying) vs. transient RPM limits, timeouts, and API failures. Verified alternative models (`verify_alternative_model`) activate only when explicitly configured and connection-tested. Failed Gemini calls never silently mark a case `PASS` or `Evidence Verified`.

### 3. Background Job Manager (`PipelineJobManager`)

- **Asynchronous Execution:** `POST /api/pipeline/run` returns HTTP `202 Accepted` with a unique `job_id` immediately (optional `"sync": true` retained for synchronous parity callers).
- **Concurrency & Conflict Prevention:** Tracks `running`, `queued`, `paused_quota`, `cancelled`, `interrupted`, `completed_with_failures`, and `completed` states. Rejects overlapping active jobs with HTTP `409 Conflict` returning `active_job`.
- **Checkpoints & Resume:** Saves per-case checkpoints atomically under `cache/jobs/<job_id>/<case_id>.json` and manifests under `manifest.json`. `resume_job` validates existing succeeded checkpoints on disk and re-runs only incomplete/failed cases.
- **Atomic CSV Promotion:** Writes final CSVs via temp file + `os.replace` only when `failed == 0`, `completed == total`, all JSON arrays parse cleanly, no `[VALIDATION FAILED:` prefix exists, budget conservation holds for every row, and (for full runs) all `500` unique `case_id`s are present. Incomplete runs stage `staged_incomplete.csv` inside the job directory and never overwrite verified `output.csv`.

### 4. Independent Evaluator (`code/evaluation/evaluator.py`)

Separates **actual output validation**, **10 planted-error self-tests**, and **per-case AI trace statuses**:

- **Output Invariants:** UTF-8, LF-only (`\n`), exact 8-column header, exact row count & unique `case_id`s, single-line JSON arrays of objects, budget conservation (`allocations + unallocated == budget_usd`), shared/scope/ad caps, scope eligibility (`eligible=1`), `campaign` ad source, passing secondary guardrails on funded allocations, non-duplicate A/B arms, valid SQLite `evidence_refs_json`, non-empty `comparisons_json` when comparing alternatives, `video_segment_metrics` creative coverage, historical-vs-forecast framing, task coverage, and causal/ineligible-scope boundaries (`validate_causal_and_scope_claims`).
- **10 Planted-Error Self-Tests:** `crlf_line_endings`, `invalid_json_cell`, `budget_conservation_violation`, `missing_row_count`, `duplicate_ab_test_arms`, `false_guardrail_failure_rationale`, `historical_future_guarantee`, `missing_comparisons`, `false_missing_evidence_claim`, `unsupported_causal_claim`.
- **Reports:** Writes [evaluation.md](file:///c:/Users/Bharg/OneDrive/Desktop/HR/evaluation/evaluation.md) / [sample_evaluation.md](file:///c:/Users/Bharg/OneDrive/Desktop/HR/evaluation/sample_evaluation.md) and corresponding usage reports under `evaluation/`.

### 5. React Dashboard (`frontend/`)

Custom CSS UI with `framer-motion` navigation and `lucide-react` icons:

- **Requests View (`explorer`):** Filterable 500-case table, structured inline rules, SQLite evidence inspector, `[Run Gemini AI Analysis]`, and raw contract JSON modal.
- **Evidence View (`overview`):** Reasoning-group breakdown, SQLite table & brief readiness banner (`8` SQLite databases), and custom SQLite/CSV attachment form.
- **Pipeline & Evaluator View (`pipeline`):** Mode selector (`All 500 Rows`, `Sample 5 Rows`, `Sample 20 Rows`) paired with the **Run Sample / Generate 500 Rows** button, plus **Cancel Job**, **Resume Checkpointed Job**, **Run Independent Evaluator**, **Download `output.csv`**, and **Download sample CSV**, with live `Completed / Failed / Pending / Total` polling, `stage_status_summary`, 10 planted-error statuses, and per-case `Evaluator` / `Strategist` / `Reviewer` verdict columns.
- **Gemini AI & Spend View (`providers`):** Key/SDK readiness check, live connection test, per-stage model & alternative model selectors, `spending_limit_usd` budget guard, quota-block reset control, and token/cost breakdown.

---

## Setup & Running Locally

### Prerequisites

- **Python 3.13+** (`C:\Users\Bharg\AppData\Local\Programs\Python\Python313\python.exe`)
- **Node.js 24+ & npm** (for frontend builds/dev)

### 1. Install Dependencies & Build Frontend

```powershell
python -m pip install -r code/requirements.txt
cd frontend
npm install
npm run build
cd ..
```

### 2. Configure Gemini API Key

Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in your environment or gitignored root `.env`:

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
```

### 3. Start the Application Server

```powershell
# Single-server mode (REST API + built frontend/dist at http://127.0.0.1:8000)
python code/backend/server.py --port 8000
```

For Vite hot-reload during frontend development, run in a second terminal (`http://localhost:5173`, proxying `/api` to `127.0.0.1:8000`):

```powershell
cd frontend
npm run dev
```

*(Restart `server.py` whenever Python backend files or `frontend/dist` are updated so in-memory modules reload cleanly.)*

---

## REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health, Python version, evidence readiness, Gemini key/SDK status |
| `GET` | `/api/overview` | Dataset summary counts, budgets, campaigns, objectives, reasoning groups |
| `GET` | `/api/requests` | Paginated, searchable, filterable request list |
| `GET` | `/api/requests/<case_id>` | Parsed request, scoped SQLite evidence, deterministic decision & prompt |
| `POST` | `/api/requests/<case_id>/analyze` | Single-case live Gemini `parser`, `strategist`, and `reviewer` execution |
| `POST` | `/api/pipeline/run` | Starts async background job (`202`; optional `limit`, `use_llm`, `case_ids`, `max_workers`, `sync`) |
| `GET` | `/api/pipeline/jobs` | Lists persisted/running background job manifests |
| `GET` | `/api/pipeline/jobs/<job_id>` | Returns live job progress (`completed`, `failed`, `pending`, `total`, status, errors) |
| `POST` | `/api/pipeline/jobs/<job_id>/resume` | Resumes incomplete/paused/cancelled job using verified completed checkpoints |
| `POST` | `/api/pipeline/jobs/<job_id>/cancel` | Explicitly cancels an active or paused background job |
| `POST` | `/api/evaluate` | Independently evaluates `target="latest"|"sample"|"full"` + 10 planted-error tests |
| `POST` | `/api/dataset/attach` | Attaches a companion `.sqlite`/`.db` file or `.csv` table |
| `GET` / `POST` | `/api/config` | Reads or updates Gemini stage models, `alternative_model`, concurrency, and spend limit |
| `POST` | `/api/providers/test` | Runs minimal Gemini ping (`Reply with exact text: OK`) |
| `POST` | `/api/providers/verify-alternative` | Tests and verifies an alternative Gemini model before fallback |
| `POST` | `/api/providers/reset-quota` | Clears temporary in-memory daily quota cooldown blocks for manual retry |
| `GET` | `/api/output-preview` | Previews rows from latest sample CSV or full `output.csv` |
| `GET` | `/api/export/output.csv` | Exports verified `output.csv` (500 unique rows; `409` if incomplete) or `?target=sample` with `no-store` cache headers |

---

## `output.csv` Contract

Generated programmatically at the repository root with **500 rows**, **500 unique `case_id`s**, **UTF-8** encoding, **LF (`\n`)** line endings, and compact single-line JSON arrays of objects across these exact 8 columns:

`case_id, allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale`

---

## Testing & Verification

Run the complete Python test suite:

```powershell
python -m unittest discover -s tests -v
```

`tests/test_app.py` currently includes **28 tests** verifying:
- Companion loading across all 8 SQLite databases + 500 requests + `EvidenceLoadError` failure handling (no fake safe-plan fallback on missing datasets)
- `as_of` cutoff & shared-cap versioning (`case_82`), signed unit contribution math (`case_36`), fixed-bundle math (`case_293`, `case_442`), ad-by-scope matrices & `429` quota handling (`case_297`), reference delivery benchmarking (`case_57`), historical-vs-forecast negation safety (`case_38`), causal isolation & replication scopes (`case_41`), and empty `referenced_deliveries_analysis` non-failure guard (`case_55`)
- Background job endpoints (`202`, `409` conflict guard, `resume`, `cancel`), client socket-disconnect resilience, daily `429` pause + checkpoint resume, no-store CSV exports, and all 10 independent evaluator planted-error checks.
