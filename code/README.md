# Campaign Decision Workbench (React + Python)

Full-stack application for parsing, inspecting, evaluating, and generating schema-valid campaign budget decisions from `marketing_requests.csv` (and optional companion relational evidence tables).

## Architecture
- **Python Backend (`code/backend/`)**:
  - `parser.py`: Deterministic parser for request groups, `as_of` versioned shared caps, signed contribution terms, inline fixed-booking options, minimum outcome gates, and test pricing.
  - `evidence.py`: Read-only SQLite evidence layer scoped to `case_id` and `as_of`, with live attachment support for companion tables (`case_scopes`, `delivery_report`, `ads`, `campaign_brief`, `ab_tests`, `ad_limits`, `scope_caps`, etc.).
  - `calculators.py`: Deterministic arithmetic (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`, block projections, fixed-bundle combinatorial checks, secondary guardrails, and safe fallback plans).
  - `providers.py`: Google Gemini AI abstraction (`google-genai`) reading `GEMINI_API_KEY` / `GOOGLE_API_KEY` from environment variables, with retries, caching, spend limits, and token/cost ledger.
  - `pipeline.py`: Generates strict 500-row UTF-8 LF `output.csv` and per-case traces.
  - `server.py`: Zero-dependency `ThreadingHTTPServer` REST API + static UI host.
- **Independent Evaluator (`code/evaluation/evaluator.py`)**:
  - Verifies schema, encoding, LF line endings, budget conservation, `as_of` rule versions, and runs planted-error self-tests; writes `evaluation/evaluation.md` and `evaluation/usage_report.md`.
- **React Frontend (`frontend/`)**:
  - Vite + React 19 UI with Request Explorer & Inspector, Dataset & Evidence Readiness, Pipeline & Evaluator Console, and Gemini AI & Spend Control.

## Running Locally
1. **Start Python API Server**:
   ```powershell
   python code/backend/server.py --port 8000
   ```
   (Serves both `/api/*` and the built `frontend/dist` UI at `http://127.0.0.1:8000`.)
2. **Or run Vite Dev Server**:
   ```powershell
   cd frontend
   npm run dev
   ```
3. **Run Tests**:
   ```powershell
   python -m unittest discover -s tests -v
   ```
