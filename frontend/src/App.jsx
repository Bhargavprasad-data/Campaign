import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Code2,
  Cpu,
  Database,
  DollarSign,
  Download,
  FileSpreadsheet,
  FolderPlus,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Wifi,
  WifiOff,
  X,
  XCircle,
} from "lucide-react";
import Sidebar from "./components/Sidebar.jsx";
import {
  ExplorerSkeleton,
  OverviewSkeleton,
  PipelineSkeleton,
  ProvidersSkeleton,
} from "./components/Skeletons.jsx";

const PAGE_HEADERS = {
  explorer: {
    title: "Campaign Requests",
    subtitle: "Inspect rules, guardrails, and Gemini analysis per case",
  },
  overview: {
    title: "Evidence & Reasoning Groups",
    subtitle: "Dataset readiness and SQLite companion tables",
  },
  pipeline: {
    title: "Pipeline & Evaluator",
    subtitle: "Generate 500-row output.csv and verify invariants",
  },
  providers: {
    title: "Gemini AI & Spend",
    subtitle: "Manage Gemini models, connection status, and token limits",
  },
};

async function apiJson(url, options = {}) {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs ?? 8000;
  const timer = setTimeout(
    () => controller.abort(new DOMException(`Request timed out after ${Math.round(timeoutMs / 1000)}s`, "TimeoutError")),
    timeoutMs
  );
  try {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      signal: controller.signal,
      ...options,
    });
    const data = await res.json();
    if (!res.ok) {
      const err = new Error(data.error || `Request failed (${res.status})`);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  } catch (err) {
    if (err?.name === "AbortError" || err?.name === "TimeoutError" || String(err?.message || "").includes("aborted")) {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${url}). Background jobs continue running; reload or check job status.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export default function App() {
  const [tab, setTab] = useState("explorer");
  const [backendConnected, setBackendConnected] = useState(false);
  const [initialLoading, setInitialLoading] = useState(true);
  const [overview, setOverview] = useState(null);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");

  // Explorer state
  const [query, setQuery] = useState("");
  const [campaignFilter, setCampaignFilter] = useState("");
  const [objectiveFilter, setObjectiveFilter] = useState("");
  const [groupFilter, setGroupFilter] = useState("");
  const [page, setPage] = useState(1);
  const [requestsLoading, setRequestsLoading] = useState(true);
  const [listData, setListData] = useState({ total: 0, total_pages: 1, items: [] });
  const [selectedCaseId, setSelectedCaseId] = useState(null);
  const [caseDetail, setCaseDetail] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [analyzingAi, setAnalyzingAi] = useState(false);
  const [aiAnalysis, setAiAnalysis] = useState(null);
  const [showJsonModal, setShowJsonModal] = useState(false);

  // Pipeline & Evaluator state
  const [runningPipeline, setRunningPipeline] = useState(false);
  const [resumingJob, setResumingJob] = useState(false);
  const [pipelineResult, setPipelineResult] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [pipelineUseLlm, setPipelineUseLlm] = useState(false);
  const [pipelineLimit, setPipelineLimit] = useState("");
  const [runningEval, setRunningEval] = useState(false);
  const [evalResult, setEvalResult] = useState(null);
  const [outputPreview, setOutputPreview] = useState({ exists: false, rows: [] });

  // Evidence attach state
  const [attachKind, setAttachKind] = useState("sqlite");
  const [attachTable, setAttachTable] = useState("case_scopes");
  const [attachPath, setAttachPath] = useState("");
  const [attachMessage, setAttachMessage] = useState("");

  // Gemini config state
  const [providerStatus, setProviderStatus] = useState(null);
  const [savingConfig, setSavingConfig] = useState(false);
  const [testingProviders, setTestingProviders] = useState(false);
  const [providerTestResults, setProviderTestResults] = useState([]);

  const wasConnectedRef = useRef(false);
  const jobPollRef = useRef(null);

  const loadCore = useCallback(async () => {
    try {
      const [h, ov, cfg, prev, jobsResp] = await Promise.all([
        apiJson("/api/health", { timeoutMs: 4000 }),
        apiJson("/api/overview", { timeoutMs: 6000 }),
        apiJson("/api/config", { timeoutMs: 4000 }),
        apiJson("/api/output-preview?limit=20", { timeoutMs: 4000 }),
        apiJson("/api/pipeline/jobs", { timeoutMs: 4000 }).catch(() => ({ jobs: [] })),
      ]);
      setHealth(h);
      setOverview(ov);
      setProviderStatus(cfg);
      setOutputPreview(prev);
      const latestJob = jobsResp?.jobs?.[0];
      if (latestJob) {
        setJobStatus((cur) => cur || latestJob);
        if (latestJob.status === "running") {
          setRunningPipeline(true);
        }
      }
      setBackendConnected(true);
      wasConnectedRef.current = true;
      setError("");
    } catch (e) {
      setBackendConnected(false);
      wasConnectedRef.current = false;
      setError(e.name === "AbortError" ? "Backend API timed out." : e.message);
    } finally {
      setInitialLoading(false);
    }
  }, []);

  const loadRequests = useCallback(async () => {
    setRequestsLoading(true);
    try {
      const params = new URLSearchParams({
        page: String(page),
        page_size: "25",
      });
      if (query.trim()) params.set("q", query.trim());
      if (campaignFilter) params.set("campaign", campaignFilter);
      if (objectiveFilter) params.set("objective", objectiveFilter);
      if (groupFilter) params.set("group", groupFilter);
      const data = await apiJson(`/api/requests?${params.toString()}`, { timeoutMs: 5000 });
      setListData(data);
      setBackendConnected(true);
      if (data.items.length > 0 && !selectedCaseId) {
        setSelectedCaseId(data.items[0].case_id);
      }
    } catch (e) {
      setBackendConnected(false);
      setError(e.name === "AbortError" ? "Backend API timed out." : e.message);
    } finally {
      setRequestsLoading(false);
    }
  }, [page, query, campaignFilter, objectiveFilter, groupFilter, selectedCaseId]);

  useEffect(() => {
    loadCore();
  }, [loadCore]);

  useEffect(() => {
    loadRequests();
  }, [loadRequests]);

  // Continuous backend health polling
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        const h = await apiJson("/api/health", { timeoutMs: 2500 });
        setHealth(h);
        if (!wasConnectedRef.current) {
          wasConnectedRef.current = true;
          setBackendConnected(true);
          await Promise.all([loadCore(), loadRequests()]);
        } else {
          setBackendConnected(true);
        }
      } catch {
        wasConnectedRef.current = false;
        setBackendConnected(false);
      }
    }, 4000);
    return () => clearInterval(timer);
  }, [loadCore, loadRequests]);

  useEffect(() => {
    if (!selectedCaseId || !backendConnected) return;
    let cancelled = false;
    setLoadingDetail(true);
    setAiAnalysis(null);
    apiJson(`/api/requests/${encodeURIComponent(selectedCaseId)}`, { timeoutMs: 6000 })
      .then((d) => {
        if (!cancelled) setCaseDetail(d);
      })
      .catch((e) => {
        if (!cancelled) {
          setBackendConnected(false);
          setError(e.message);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCaseId, backendConnected]);

  // Escape closes raw JSON popup
  useEffect(() => {
    if (!showJsonModal) return;
    function onKeyDown(e) {
      if (e.key === "Escape") setShowJsonModal(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showJsonModal]);

  function resetFilters() {
    setQuery("");
    setCampaignFilter("");
    setObjectiveFilter("");
    setGroupFilter("");
    setPage(1);
  }

  async function handleAnalyzeWithAi(forceRetry = false) {
    if (!selectedCaseId) return;
    setAnalyzingAi(true);
    setError("");
    try {
      const res = await apiJson(`/api/requests/${encodeURIComponent(selectedCaseId)}/analyze`, {
        method: "POST",
        timeoutMs: 45000,
        body: JSON.stringify({
          include_parser: true,
          include_reviewer: true,
          force_retry: Boolean(forceRetry),
        }),
      });
      setAiAnalysis(res);
      await loadCore();
    } catch (e) {
      setError(e.message);
    } finally {
      setAnalyzingAi(false);
    }
  }

  // Poll active background job independently of UI tab or browser session; unmounting stops polling ONLY, never cancels backend job.
  useEffect(() => {
    if (!jobStatus || jobStatus.status !== "running") {
      if (jobPollRef.current) {
        clearInterval(jobPollRef.current);
        jobPollRef.current = null;
      }
      setRunningPipeline(false);
      return;
    }
    setRunningPipeline(true);
    const jid = jobStatus.job_id;
    let unmounted = false;
    jobPollRef.current = setInterval(async () => {
      try {
        const snap = await apiJson(`/api/pipeline/jobs/${encodeURIComponent(jid)}`, { timeoutMs: 6000 });
        if (unmounted) return;
        setJobStatus(snap);
        setPipelineResult(snap);
        if (snap.status !== "running") {
          clearInterval(jobPollRef.current);
          jobPollRef.current = null;
          setRunningPipeline(false);
          await loadCore();
        }
      } catch {
        // Transient poll miss does not abort backend job
      }
    }, 1500);
    return () => {
      unmounted = true;
      if (jobPollRef.current) {
        clearInterval(jobPollRef.current);
        jobPollRef.current = null;
      }
    };
  }, [jobStatus?.job_id, jobStatus?.status, loadCore]);

  async function handleRunPipeline(overrideLimit) {
    if (runningPipeline || resumingJob) return;
    const effLimit = overrideLimit !== undefined ? String(overrideLimit) : pipelineLimit;
    if (overrideLimit !== undefined) {
      setPipelineLimit(effLimit);
    }
    setRunningPipeline(true);
    setEvalResult(null);
    setError("");
    try {
      const payload = { use_llm: pipelineUseLlm };
      if (effLimit) payload.limit = Number(effLimit);
      const res = await apiJson("/api/pipeline/run", {
        method: "POST",
        timeoutMs: 12000,
        body: JSON.stringify(payload),
      });
      const snap = res.job || res;
      setJobStatus(snap);
      setPipelineResult(snap);
      if (snap.status !== "running") {
        setRunningPipeline(false);
        await loadCore();
      }
    } catch (e) {
      if (e?.status === 409 && e?.data?.active_job) {
        setJobStatus(e.data.active_job);
        setPipelineResult(e.data.active_job);
      } else {
        setRunningPipeline(false);
      }
      setError(e.message);
    }
  }

  async function handleResumeJob() {
    if (!jobStatus?.job_id || resumingJob || runningPipeline) return;
    setResumingJob(true);
    setEvalResult(null);
    setError("");
    try {
      const res = await apiJson(`/api/pipeline/jobs/${encodeURIComponent(jobStatus.job_id)}/resume`, {
        method: "POST",
        timeoutMs: 12000,
        body: JSON.stringify({ clear_quota: true }),
      });
      const snap = res.job || res;
      setJobStatus(snap);
      setPipelineResult(snap);
      if (snap.status === "running") {
        setRunningPipeline(true);
      } else {
        await loadCore();
      }
    } catch (e) {
      if (e?.status === 409 && e?.data?.active_job) {
        setJobStatus(e.data.active_job);
        setPipelineResult(e.data.active_job);
      }
      setError(e.message);
    } finally {
      setResumingJob(false);
    }
  }

  async function handleCancelJob() {
    if (!jobStatus?.job_id) return;
    setError("");
    try {
      const res = await apiJson(`/api/pipeline/jobs/${encodeURIComponent(jobStatus.job_id)}/cancel`, {
        method: "POST",
        timeoutMs: 8000,
        body: "{}",
      });
      setJobStatus(res.job || res);
      setPipelineResult(res.job || res);
    } catch (e) {
      setError(e.message);
    }
  }

  async function handleRunEvaluator() {
    if (runningEval || runningPipeline) return;
    setRunningEval(true);
    setError("");
    try {
      const res = await apiJson("/api/evaluate", {
        method: "POST",
        timeoutMs: 120000,
        body: JSON.stringify({ target: "latest" }),
      });
      setEvalResult(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setRunningEval(false);
    }
  }

  async function handleAttachDataset(e) {
    e.preventDefault();
    setAttachMessage("");
    setError("");
    try {
      const res = await apiJson("/api/dataset/attach", {
        method: "POST",
        timeoutMs: 15000,
        body: JSON.stringify({
          kind: attachKind,
          table_name: attachKind === "csv" ? attachTable : undefined,
          path: attachPath,
        }),
      });
      setAttachMessage(
        `Attached successfully. Evidence complete: ${res.readiness.evidence_complete}`
      );
      await loadCore();
      if (selectedCaseId) {
        const d = await apiJson(`/api/requests/${encodeURIComponent(selectedCaseId)}`);
        setCaseDetail(d);
      }
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleSaveProviderConfig(patch) {
    setSavingConfig(true);
    setError("");
    try {
      const updated = await apiJson("/api/config", {
        method: "POST",
        timeoutMs: 6000,
        body: JSON.stringify(patch),
      });
      setProviderStatus(updated);
    } catch (e) {
      setError(e.message);
    } finally {
      setSavingConfig(false);
    }
  }

  async function handleTestProviders() {
    setTestingProviders(true);
    setError("");
    try {
      const res = await apiJson("/api/providers/test", {
        method: "POST",
        timeoutMs: 25000,
        body: "{}",
      });
      setProviderTestResults(res.results || []);
      if (res.status) setProviderStatus(res.status);
    } catch (e) {
      setError(e.message);
    } finally {
      setTestingProviders(false);
    }
  }

  const readiness = overview?.readiness;
  const showSkeleton = !backendConnected || initialLoading || !overview;
  const headerInfo = PAGE_HEADERS[tab] || PAGE_HEADERS.explorer;
  const hasActiveFilter = Boolean(query.trim() || campaignFilter || objectiveFilter || groupFilter);

  const bundleRows = caseDetail
    ? caseDetail.decision.decision_metrics.filter(
        (m) => m.metric_scope === "inline_fixed_booking_option"
      )
    : [];

  const productContribRows = caseDetail
    ? caseDetail.decision.decision_metrics.filter(
        (m) => m.total_contribution_usd !== undefined && m.total_contribution_usd !== null
      )
    : [];

  return (
    <div className="layout-root">
      <Sidebar
        activeTab={tab}
        onSelectTab={setTab}
        backendConnected={backendConnected}
      />

      <main className="main-stage">
        <div className="container">
          <header className="topbar">
            <div>
              <h1 className="page-title">{headerInfo.title}</h1>
              <p className="page-subtitle">
                {headerInfo.subtitle}
                {overview
                  ? ` • ${overview.total_requests} requests • $${overview.total_budget_usd.toLocaleString()} total budget`
                  : ""}
              </p>
            </div>

            <div className="header-actions">
              <span className={`badge ${backendConnected ? "green" : "amber"}`}>
                {backendConnected ? <Wifi size={12} /> : <WifiOff size={12} />}
                {backendConnected
                  ? `API Online • Python ${health?.python_version || ""}`
                  : "Waiting for API..."}
              </span>
              <button
                type="button"
                className="btn secondary"
                onClick={() => {
                  loadCore();
                  loadRequests();
                }}
              >
                <RefreshCw size={14} />
                Sync
              </button>
            </div>
          </header>

          {!backendConnected && (
            <div className="banner danger" role="status">
              <div className="banner-left">
                <WifiOff size={16} />
                <span>
                  <strong>Backend API Unavailable:</strong> Showing loading skeletons until{" "}
                  <code>code/backend/server.py</code> responds. {error ? `(${error})` : ""}
                </span>
              </div>
              <button
                type="button"
                className="btn secondary sm"
                onClick={() => {
                  loadCore();
                  loadRequests();
                }}
              >
                Retry
              </button>
            </div>
          )}

          {backendConnected && error && (
            <div className="banner danger" role="alert">
              <div className="banner-left">
                <AlertTriangle size={16} />
                <span>
                  <strong>Error:</strong> {error}
                </span>
              </div>
              <button type="button" className="btn secondary sm" onClick={() => setError("")}>
                Dismiss
              </button>
            </div>
          )}

          {tab === "explorer" && (
            showSkeleton || requestsLoading ? (
              <ExplorerSkeleton />
            ) : (
              <div>
                <div className="filter-bar">
                  <div className="search-wrap">
                    <Search size={14} />
                    <input
                      className="input"
                      aria-label="Search requests"
                      placeholder="Search case ID, question, or event..."
                      value={query}
                      onChange={(e) => {
                        setPage(1);
                        setQuery(e.target.value);
                      }}
                    />
                  </div>
                  <select
                    className="select"
                    aria-label="Filter by campaign"
                    value={campaignFilter}
                    onChange={(e) => {
                      setPage(1);
                      setCampaignFilter(e.target.value);
                    }}
                  >
                    <option value="">All Campaigns ({overview?.total_campaigns || 0})</option>
                    {(overview?.campaigns || []).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <select
                    className="select"
                    aria-label="Filter by objective"
                    value={objectiveFilter}
                    onChange={(e) => {
                      setPage(1);
                      setObjectiveFilter(e.target.value);
                    }}
                  >
                    <option value="">All Objectives</option>
                    <option value="cost_per_outcome">cost_per_outcome</option>
                    <option value="net_value">net_value</option>
                    <option value="max_confirmed_outcomes">max_confirmed_outcomes</option>
                  </select>
                  <select
                    className="select"
                    aria-label="Filter by reasoning group"
                    value={groupFilter}
                    onChange={(e) => {
                      setPage(1);
                      setGroupFilter(e.target.value);
                    }}
                  >
                    <option value="">All Reasoning Groups</option>
                    {(overview?.reasoning_groups || []).map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.label} ({g.count})
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn secondary"
                    onClick={resetFilters}
                    disabled={!hasActiveFilter}
                  >
                    <RotateCcw size={14} />
                    Reset
                  </button>
                </div>

                <div className="explorer-grid">
                  {/* Left: Scannable Request List */}
                  <section className="panel list-panel" aria-label="Request list">
                    <div className="list-header">
                      <span>Requests ({listData.total})</span>
                      <span className="tabular">
                        Page {listData.page} / {listData.total_pages}
                      </span>
                    </div>

                    {listData.items.length === 0 ? (
                      <div className="empty-state">
                        <strong>No requests match these filters</strong>
                        <p>Try clearing your search query or switching campaign/objective filters.</p>
                        <button type="button" className="btn secondary" onClick={resetFilters}>
                          Clear all filters
                        </button>
                      </div>
                    ) : (
                      <div className="case-list">
                        {listData.items.map((item) => {
                          const isSelected = selectedCaseId === item.case_id;
                          return (
                            <button
                              key={item.case_id}
                              type="button"
                              className={`case-row ${isSelected ? "selected" : ""}`}
                              onClick={() => setSelectedCaseId(item.case_id)}
                            >
                              <div className="case-row-top">
                                <span className="case-row-id mono">
                                  {item.case_id} &middot; {item.campaign_id}
                                </span>
                                <span className="case-row-budget tabular">${item.budget_usd}</span>
                              </div>
                              <div className="case-row-meta">
                                {item.primary_group_label} &middot; {item.objective} &middot; as_of{" "}
                                <span className="tabular">{item.as_of}</span>
                              </div>
                              <div className="case-row-preview">{item.question_preview}</div>
                            </button>
                          );
                        })}
                      </div>
                    )}

                    <div className="pagination">
                      <button
                        type="button"
                        className="btn secondary sm"
                        disabled={page <= 1}
                        onClick={() => setPage((p) => p - 1)}
                      >
                        <ChevronLeft size={14} />
                        Prev
                      </button>
                      <span className="tabular">
                        Page {listData.page} of {listData.total_pages}
                      </span>
                      <button
                        type="button"
                        className="btn secondary sm"
                        disabled={page >= listData.total_pages}
                        onClick={() => setPage((p) => p + 1)}
                      >
                        Next
                        <ChevronRight size={14} />
                      </button>
                    </div>
                  </section>

                  {/* Right: Hero Decision Inspector */}
                  <section className="panel panel-pad" aria-label="Case inspector">
                    {loadingDetail || !caseDetail ? (
                      <div className="skeleton-stack">
                        <div className="skeleton" style={{ height: 24, width: "42%" }} />
                        <div className="skeleton" style={{ height: 96, width: "100%" }} />
                        <div className="skeleton" style={{ height: 16, width: "90%" }} />
                        <div className="skeleton" style={{ height: 140, width: "100%" }} />
                      </div>
                    ) : (
                      <div>
                        <div className="inspector-head">
                          <div>
                            <h2 className="inspector-title mono">
                              {caseDetail.raw.case_id} ({caseDetail.raw.campaign_id})
                            </h2>
                            <div className="inspector-meta">
                              <span>{caseDetail.parsed.primary_group_label}</span>
                              <span>
                                as_of <strong className="tabular">{caseDetail.parsed.as_of}</strong>
                              </span>
                              <span>
                                Deadline{" "}
                                <strong className="tabular">
                                  {caseDetail.parsed.decision_deadline}
                                </strong>
                              </span>
                            </div>
                          </div>
                          {(() => {
                            const hasFailed = Boolean(
                              aiAnalysis
                                ? aiAnalysis.case_failed ||
                                    aiAnalysis.validation?.passed === false ||
                                    aiAnalysis.ai_stages?.reviewer?.verdict === "FAIL" ||
                                    aiAnalysis.ai_stages?.strategist_prompt?.ok === false
                                : caseDetail.case_failed || caseDetail.validation?.passed === false
                            );
                            return hasFailed ? (
                              <span className="badge red">
                                <XCircle size={12} />
                                Validation / Review Failed
                              </span>
                            ) : (
                              <span className="badge green">
                                <CheckCircle2 size={12} />
                                Evidence Verified
                              </span>
                            );
                          })()}
                        </div>

                        {/* Hero Decision Callout */}
                        <div className="decision-hero">
                          <div className="decision-hero-top">
                            <div>
                              <div className="hero-caption">Unallocated Budget</div>
                              <div className="hero-figure tabular">
                                ${caseDetail.decision.unallocated_budget_usd.toFixed(2)}
                              </div>
                            </div>
                            <span className="badge primary tabular">
                              {caseDetail.decision.allocations.length} allocation(s) &middot; of $
                              {caseDetail.parsed.budget_usd.toFixed(2)}
                            </span>
                          </div>
                          <p className="decision-rationale">
                            {aiAnalysis?.decision?.rationale || caseDetail.decision.rationale}
                          </p>
                        </div>

                        {caseDetail.evidence_summary?.row_counts && (
                          <div className="inspector-section">
                            <div className="kicker">SQLite Evidence Loaded</div>
                            <div className="kv-grid">
                              <div>
                                <div className="kv-label">Scopes (Eligible)</div>
                                <div className="kv-value tabular">
                                  {caseDetail.evidence_summary.row_counts.scopes} (
                                  {caseDetail.evidence_summary.row_counts.eligible_scopes})
                                </div>
                              </div>
                              <div>
                                <div className="kv-label">Deliveries</div>
                                <div className="kv-value tabular">
                                  {caseDetail.evidence_summary.row_counts.deliveries}
                                </div>
                              </div>
                              <div>
                                <div className="kv-label">Outcome Reports</div>
                                <div className="kv-value tabular">
                                  {caseDetail.evidence_summary.row_counts.outcomes}
                                </div>
                              </div>
                              <div>
                                <div className="kv-label">Secondary Reports</div>
                                <div className="kv-value tabular">
                                  {caseDetail.evidence_summary.row_counts.secondary_reports}
                                </div>
                              </div>
                              <div>
                                <div className="kv-label">Ads / Limits / Briefs</div>
                                <div className="kv-value tabular">
                                  {caseDetail.evidence_summary.row_counts.ads} /{" "}
                                  {caseDetail.evidence_summary.row_counts.ad_limits} /{" "}
                                  {caseDetail.evidence_summary.row_counts.campaign_briefs}
                                </div>
                              </div>
                            </div>
                          </div>
                        )}

                        <div className="action-strip">
                          <button
                            type="button"
                            className="btn"
                            onClick={() => handleAnalyzeWithAi(false)}
                            disabled={analyzingAi}
                          >
                            <Play size={14} />
                            {analyzingAi
                              ? "Running Gemini AI..."
                              : "Run Gemini AI Analysis"}
                          </button>
                          {aiAnalysis?.ai_stages &&
                            Object.values(aiAnalysis.ai_stages).some((st) => st?.quota_exhausted || st?.ok === false) && (
                              <button
                                type="button"
                                className="btn secondary"
                                onClick={() => handleAnalyzeWithAi(true)}
                                disabled={analyzingAi}
                              >
                                <RefreshCw size={14} />
                                Manual Retry After Quota Reset
                              </button>
                            )}
                          <button
                            type="button"
                            className="btn secondary"
                            onClick={() => setShowJsonModal(true)}
                          >
                            <Code2 size={15} />
                            View Contract JSON
                          </button>
                        </div>

                        <div className="inspector-section">
                          <div className="kicker">Request Question</div>
                          <p style={{ margin: 0 }}>{caseDetail.raw.question}</p>
                        </div>

                        <div className="inspector-section">
                          <div className="kicker">Parsed Rules &amp; Guardrails</div>
                          <div className="kv-grid">
                            <div>
                              <div className="kv-label">Objective</div>
                              <div className="kv-value mono">{caseDetail.parsed.objective}</div>
                            </div>
                            <div>
                              <div className="kv-label">Secondary Guardrail</div>
                              <div className="kv-value tabular">
                                {caseDetail.parsed.secondary_metric}{" "}
                                {caseDetail.parsed.secondary_operator}{" "}
                                {caseDetail.parsed.secondary_limit_pct}%
                              </div>
                            </div>
                            <div>
                              <div className="kv-label">Referenced Ads</div>
                              <div className="kv-value mono">
                                {caseDetail.parsed.referenced_ads.length > 0
                                  ? caseDetail.parsed.referenced_ads.join(", ")
                                  : "None in prompt"}
                              </div>
                            </div>
                            <div>
                              <div className="kv-label">Referenced Deliveries</div>
                              <div className="kv-value mono">
                                {caseDetail.parsed.referenced_deliveries.length > 0
                                  ? caseDetail.parsed.referenced_deliveries.join(", ")
                                  : "None in prompt"}
                              </div>
                            </div>
                            {caseDetail.parsed.shared_cap && (
                              <div>
                                <div className="kv-label">Active Shared Cap (as_of)</div>
                                <div className="kv-value tabular">
                                  ${caseDetail.parsed.shared_cap.active_cap_usd} (eff.{" "}
                                  {caseDetail.parsed.shared_cap.active_effective_on})
                                </div>
                              </div>
                            )}
                            {caseDetail.parsed.signed_contributions && (
                              <div>
                                <div className="kv-label">Signed Contributions</div>
                                <div className="kv-value mono">
                                  {Object.entries(
                                    caseDetail.parsed.signed_contributions.per_ad_usd
                                  )
                                    .map(([k, v]) => `${k}=$${v}`)
                                    .join(", ")}
                                </div>
                              </div>
                            )}
                            {caseDetail.parsed.test_pricing && (
                              <div>
                                <div className="kv-label">Min Test Cost</div>
                                <div className="kv-value tabular">
                                  ${caseDetail.parsed.test_pricing.min_total_test_cost_usd}
                                </div>
                              </div>
                            )}
                          </div>

                          {caseDetail.parsed.warnings?.length > 0 && (
                            <div style={{ marginTop: 12, display: "flex", flexWrap: "wrap", gap: 6 }}>
                              {caseDetail.parsed.warnings.map((w, i) => (
                                <span key={i} className="badge amber">
                                  <AlertTriangle size={12} />
                                  {w}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>

                        {productContribRows.length > 0 && (
                          <div className="inspector-section">
                            <div className="kicker">Product Contribution Comparison</div>
                            <div className="table-wrap">
                              <table className="data-table">
                                <thead>
                                  <tr>
                                    <th>Product</th>
                                    <th>Qualifying Units</th>
                                    <th>Signed / Unit</th>
                                    <th>Total Contribution</th>
                                    <th>Net Value</th>
                                    <th>Guardrail</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {productContribRows.map((p) => (
                                    <tr key={`${p.ad_variant_id}-${p.scope?.scope_id}`}>
                                      <td className="mono">
                                        <strong>{p.ad_variant_id}</strong> ({p.scope?.scope_id})
                                      </td>
                                      <td className="tabular">{p.qualifying_outcomes}</td>
                                      <td className="tabular">
                                        ${Number(p.signed_contribution_per_unit_usd).toFixed(2)}
                                      </td>
                                      <td className="tabular">
                                        ${Number(p.total_contribution_usd).toFixed(2)}
                                      </td>
                                      <td className="tabular">
                                        ${Number(p.primary?.value ?? 0).toFixed(2)}
                                      </td>
                                      <td>
                                        <span
                                          className={`badge ${
                                            p.secondary?.meets_limit ? "green" : "red"
                                          }`}
                                        >
                                          {p.secondary?.value}% ({p.secondary?.meets_limit ? "Pass" : "Fail"})
                                        </span>
                                      </td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        )}

                        {aiAnalysis?.validation && !aiAnalysis.validation.passed && (
                          <div className="banner danger" style={{ marginTop: 12 }}>
                            <div className="banner-left" style={{ alignItems: "flex-start" }}>
                              <XCircle size={16} style={{ marginTop: 2 }} />
                              <div>
                                <div>
                                  <strong>Validation Failed:</strong>{" "}
                                  {aiAnalysis.validation.errors.join("; ")}
                                </div>
                                {Object.entries(aiAnalysis.ai_stages || {})
                                  .filter(([, st]) => st && (st.quota_exhausted || st.ok === false))
                                  .map(([sName, st]) => (
                                    <div key={sName} style={{ marginTop: 4, fontSize: 12 }}>
                                      <strong>Stage {sName}</strong> ({st.model || "gemini"}):{" "}
                                      {st.quota?.summary || st.error || st.reason}
                                      {st.quota?.quota_metric ? ` · metric: ${st.quota.quota_metric}` : ""}
                                    </div>
                                  ))}
                              </div>
                            </div>
                          </div>
                        )}

                        {bundleRows.length > 0 && (
                          <div className="inspector-section">
                            <div className="kicker">Inline Fixed Booking Options</div>
                            <div className="table-wrap">
                              <table className="data-table">
                                <thead>
                                  <tr>
                                    <th>Option</th>
                                    <th>Spend</th>
                                    <th>Orders</th>
                                    <th>Secondary Rate</th>
                                    <th>Guardrail</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {bundleRows.map((b) => (
                                    <tr key={b.option_name}>
                                      <td><strong>{b.option_name}</strong></td>
                                      <td className="tabular">${b.spend_usd}</td>
                                      <td className="tabular">{b.confirmed_outcomes}</td>
                                      <td className="tabular">{b.measured_secondary_rate_pct}%</td>
                                      <td>
                                        <span
                                          className={`badge ${
                                            b.eligible_before_sqlite_caps ? "green" : "red"
                                          }`}
                                        >
                                          {b.eligible_before_sqlite_caps
                                            ? "Pass (caps pending)"
                                            : "Blocked"}
                                        </span>
                                      </td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        )}

                        {aiAnalysis?.ai_stages && (
                          <div className="inspector-section">
                            <div className="kicker">Gemini AI Stage Outputs</div>
                            <div className="stage-list">
                              {Object.entries(aiAnalysis.ai_stages).map(([stageName, rawSt]) => {
                                const st =
                                  typeof rawSt === "string"
                                    ? { ok: true, model: "prompt", text: rawSt }
                                    : rawSt || {};
                                return (
                                  <div key={stageName} className="stage-row">
                                    <div className="stage-row-head">
                                      <strong style={{ textTransform: "capitalize" }}>
                                        {stageName.replace(/_/g, " ")}
                                      </strong>
                                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                                        <span className={`badge ${st.ok ? "green" : "red"}`}>
                                          {st.ok ? <CheckCircle2 size={12} /> : <XCircle size={12} />}
                                          {st.ok
                                            ? st.model || "OK"
                                            : st.quota_exhausted
                                            ? `Quota 429 (${st.model || "gemini"})`
                                            : st.verdict || "Failed"}
                                        </span>
                                        {st.cached && <span className="badge primary">cached</span>}
                                        {st.latency_ms !== undefined && (
                                          <span className="badge tabular">{st.latency_ms}ms</span>
                                        )}
                                      </div>
                                    </div>
                                    <pre className="code-box">
                                      {st.text || st.error || st.reason || ""}
                                    </pre>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </section>
                </div>
              </div>
            )
          )}

          {tab === "overview" && (
            showSkeleton ? (
              <OverviewSkeleton />
            ) : (
              <div>
                {readiness && (
                  <div className={`banner ${readiness.evidence_complete ? "ok" : "danger"}`}>
                    <div className="banner-left">
                      {readiness.evidence_complete ? (
                        <CheckCircle2 size={16} />
                      ) : (
                        <AlertTriangle size={16} />
                      )}
                      <div>
                        <strong>
                          {readiness.evidence_complete
                            ? "All SQLite Tables & Briefs Loaded"
                            : "Dataset Load Error"}
                        </strong>{" "}
                        &mdash;{" "}
                        {readiness.evidence_complete
                          ? `${Object.keys(readiness.loaded_companion_tables || {}).length} SQLite tables and ${readiness.campaign_briefs_count || 0} campaign briefs loaded.`
                          : readiness.error || `Missing SQLite tables: ${(readiness.missing_companion_tables || []).join(", ")}.`}
                      </div>
                    </div>
                  </div>
                )}

                <div className="two-col">
                  <div className="panel panel-pad">
                    <h2 className="section-title">
                      <BarChart3 size={17} />
                      Reasoning Groups Across 500 Requests
                    </h2>
                    {overview.reasoning_groups.map((g) => (
                      <div className="bar-row" key={g.id}>
                        <span>{g.label}</span>
                        <div className="bar-track">
                          <div
                            className="bar-fill"
                            style={{
                              width: `${Math.max(3, (g.count / overview.total_requests) * 100)}%`,
                            }}
                          />
                        </div>
                        <strong className="tabular" style={{ textAlign: "right" }}>
                          {g.count}
                        </strong>
                      </div>
                    ))}
                  </div>

                  <div className="panel panel-pad">
                    <h2 className="section-title">
                      <Database size={17} />
                      Attach SQLite / CSV Evidence
                    </h2>
                    <form onSubmit={handleAttachDataset} style={{ display: "grid", gap: 12 }}>
                      <label>
                        <div className="kicker">Source Type</div>
                        <select
                          className="select"
                          value={attachKind}
                          onChange={(e) => setAttachKind(e.target.value)}
                        >
                          <option value="sqlite">SQLite Database (.db / .sqlite)</option>
                          <option value="csv">Companion CSV Table</option>
                        </select>
                      </label>
                      {attachKind === "csv" && (
                        <label>
                          <div className="kicker">Table Name</div>
                          <input
                            className="input"
                            value={attachTable}
                            onChange={(e) => setAttachTable(e.target.value)}
                            placeholder="e.g. case_scopes"
                          />
                        </label>
                      )}
                      <label>
                        <div className="kicker">File Path</div>
                        <input
                          className="input"
                          value={attachPath}
                          onChange={(e) => setAttachPath(e.target.value)}
                          placeholder="dataset/evidence.sqlite"
                          required
                        />
                      </label>
                      <button className="btn" type="submit">
                        <FolderPlus size={15} />
                        Attach Evidence Source
                      </button>
                      {attachMessage && <div className="badge green">{attachMessage}</div>}
                    </form>
                  </div>
                </div>
              </div>
            )
          )}

          {tab === "pipeline" && (
            showSkeleton ? (
              <PipelineSkeleton />
            ) : (
              <div style={{ display: "grid", gap: 18 }}>
                <div className="panel panel-pad">
                  <h2 className="section-title">
                    <Cpu size={17} />
                    Generate 500-Row output.csv &amp; Run Evaluator
                  </h2>
                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 12,
                      alignItems: "center",
                      marginBottom: 14,
                    }}
                  >
                    <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <input
                        type="checkbox"
                        checked={pipelineUseLlm}
                        onChange={(e) => setPipelineUseLlm(e.target.checked)}
                      />
                      Use Gemini AI Strategist
                    </label>
                    <select
                      className="select"
                      style={{ width: "auto" }}
                      value={pipelineLimit}
                      onChange={(e) => setPipelineLimit(e.target.value)}
                    >
                      <option value="">All 500 Rows (writes output.csv)</option>
                      <option value="5">Sample 5 Rows (dry run)</option>
                      <option value="20">Sample 20 Rows (dry run)</option>
                    </select>
                  </div>

                  <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => handleRunPipeline()}
                      disabled={runningPipeline || resumingJob}
                    >
                      <Play size={14} />
                      {runningPipeline
                        ? `Running Job (${jobStatus?.completed ?? 0}/${jobStatus?.total ?? "..."})`
                        : pipelineLimit
                        ? `Run Sample (${pipelineLimit} Rows)`
                        : "Generate 500 Rows"}
                    </button>
                    {jobStatus?.status === "running" && (
                      <button
                        type="button"
                        className="btn secondary"
                        onClick={handleCancelJob}
                      >
                        <XCircle size={14} />
                        Cancel Job
                      </button>
                    )}
                    {jobStatus && ["paused_quota", "cancelled", "interrupted", "completed_with_failures"].includes(jobStatus.status) && (
                      <button
                        type="button"
                        className="btn secondary"
                        onClick={handleResumeJob}
                        disabled={runningPipeline || resumingJob}
                      >
                        <RefreshCw size={14} />
                        {resumingJob ? "Resuming..." : "Resume Checkpointed Job"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn secondary"
                      onClick={handleRunEvaluator}
                      disabled={runningEval || runningPipeline}
                    >
                      <ShieldCheck size={14} />
                      {runningEval ? "Evaluating..." : "Run Independent Evaluator"}
                    </button>
                    {overview?.output_csv_exists && (
                      <a
                        className="btn secondary"
                        href="/api/export/output.csv"
                        download="output.csv"
                      >
                        <Download size={14} />
                        Download output.csv
                      </a>
                    )}
                    {outputPreview?.exists && outputPreview?.is_sample && (
                      <a
                        className="btn secondary"
                        href="/api/export/output.csv?target=sample"
                        download={outputPreview.file_name || "sample_output.csv"}
                      >
                        <Download size={14} />
                        Download {outputPreview.file_name}
                      </a>
                    )}
                  </div>

                  {jobStatus && (
                    <div className="panel panel-pad" style={{ marginBottom: 12, background: "#F8FAFC" }}>
                      <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 8, marginBottom: 8 }}>
                        <div>
                          <strong>Generation Job:</strong> <span className="mono">{jobStatus.job_id}</span>{" "}
                          <span className={`badge ${jobStatus.status === "completed" ? "green" : jobStatus.status === "running" ? "primary" : "red"}`}>
                            {jobStatus.status}
                          </span>
                        </div>
                        <div className="tabular" style={{ fontSize: 13 }}>
                          Completed: <strong>{jobStatus.completed}</strong> &middot; Failed: <strong>{jobStatus.failed}</strong> &middot; Pending: <strong>{jobStatus.pending}</strong> &middot; Total: <strong>{jobStatus.total}</strong>
                        </div>
                      </div>
                      <div className="bar-track" style={{ marginBottom: 8 }}>
                        <div
                          className="bar-fill"
                          style={{ width: `${jobStatus.total > 0 ? Math.round(((jobStatus.completed + jobStatus.failed) / jobStatus.total) * 100) : 0}%` }}
                        />
                      </div>
                      <div style={{ fontSize: 12, color: "#475569" }}>
                        Evaluator Status: {jobStatus.evaluation_status || "Separate — click Run Independent Evaluator"} &middot; Browser disconnects do not stop running backend jobs.
                        {jobStatus.atomic_promote_blocked_reason ? ` Notice: ${jobStatus.atomic_promote_blocked_reason}` : ""}
                      </div>
                    </div>
                  )}

                  {pipelineResult && (
                    <pre className="code-box">{JSON.stringify(pipelineResult, null, 2)}</pre>
                  )}
                </div>

                {evalResult && (
                  <div className="two-col">
                    <div className="panel panel-pad">
                      <h2 className="section-title">
                        Evaluator Verdict ({evalResult.evaluated_file_name || (evalResult.run_mode === "sample" ? "sample" : "output.csv")}):{" "}
                        <span className={`badge ${evalResult.evaluation.passed ? "green" : "red"}`}>
                          {evalResult.evaluation.passed
                            ? `${evalResult.evaluation.pass_count} / ${evalResult.evaluation.checked_rows} PASS`
                            : `${evalResult.evaluation.fail_count} / ${evalResult.evaluation.checked_rows} FAILURES`}
                        </span>
                      </h2>
                      <div className="table-wrap">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Planted Error Test</th>
                              <th>Status</th>
                              <th>Errors</th>
                            </tr>
                          </thead>
                          <tbody>
                            {evalResult.planted_error_tests.map((t) => (
                              <tr key={t.test}>
                                <td className="mono">{t.test}</td>
                                <td>
                                  <span className={`badge ${t.detected ? "green" : "red"}`}>
                                    {t.detected ? "DETECTED" : "MISSED"}
                                  </span>
                                </td>
                                <td className="tabular">{t.error_count}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="panel panel-pad">
                      <h2 className="section-title">
                        Case Verdicts ({evalResult.verdicts_sample.length} of {evalResult.evaluation.checked_rows})
                      </h2>
                      {evalResult.stage_status_summary && (
                        <div style={{ fontSize: 12, color: "#475569", marginBottom: 10 }}>
                          Strategist: <strong>{evalResult.stage_status_summary.strategist_ok}</strong> OK ({evalResult.stage_status_summary.strategist_cached} cached),{" "}
                          <strong>{evalResult.stage_status_summary.strategist_failed_or_fallback}</strong> Failed/Fallback,{" "}
                          <strong>{evalResult.stage_status_summary.deterministic_only}</strong> Deterministic &middot; Reviewer:{" "}
                          <strong>{evalResult.stage_status_summary.reviewer_pass}</strong> PASS /{" "}
                          <strong>{evalResult.stage_status_summary.reviewer_fail}</strong> FAIL
                        </div>
                      )}
                      <div className="table-wrap" style={{ maxHeight: 320, overflowY: "auto" }}>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>case_id</th>
                              <th>Evaluator</th>
                              <th>Strategist</th>
                              <th>Reviewer</th>
                              <th>Reason</th>
                            </tr>
                          </thead>
                          <tbody>
                            {evalResult.verdicts_sample.map((v) => (
                              <tr key={v.case_id}>
                                <td className="mono">{v.case_id}</td>
                                <td>
                                  <span className={`badge ${v.verdict === "PASS" ? "green" : "red"}`}>
                                    {v.verdict}
                                  </span>
                                </td>
                                <td className="mono" style={{ fontSize: 12 }}>{v.strategist_status || "—"}</td>
                                <td className="mono" style={{ fontSize: 12 }}>{v.reviewer_status || "—"}</td>
                                <td>{v.reason}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                )}

                {outputPreview.exists && (
                  <div className="panel panel-pad">
                    <h2 className="section-title">
                      <FileSpreadsheet size={17} />
                      {outputPreview.file_name || "output.csv"} Preview ({outputPreview.total_rows} rows{outputPreview.is_sample ? " · Sample Mode" : ""})
                    </h2>
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>case_id</th>
                            <th>unallocated_budget_usd</th>
                            <th>allocations_json</th>
                            <th>rationale</th>
                          </tr>
                        </thead>
                        <tbody>
                          {outputPreview.rows.map((r) => (
                            <tr key={r.case_id}>
                              <td className="mono">{r.case_id}</td>
                              <td className="tabular">${r.unallocated_budget_usd}</td>
                              <td className="mono">{r.allocations_json}</td>
                              <td style={{ maxWidth: 500 }}>{r.rationale}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )
          )}

          {tab === "providers" && (
            showSkeleton || !providerStatus ? (
              <ProvidersSkeleton />
            ) : (
              <div className="two-col">
                <div className="panel panel-pad">
                  <h2 className="section-title">
                    <SlidersHorizontal size={17} />
                    Gemini AI Configuration
                  </h2>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
                    <span
                      className={`badge ${
                        providerStatus.api_keys_configured?.gemini ? "green" : "amber"
                      }`}
                    >
                      {providerStatus.api_keys_configured?.gemini ? "ENV KEY SET" : "NO KEY"} &middot;{" "}
                      {providerStatus.sdks_installed?.gemini ? "SDK OK" : "SDK MISSING"}
                    </span>
                    <button
                      type="button"
                      className="btn secondary sm"
                      onClick={handleTestProviders}
                      disabled={testingProviders}
                    >
                      <Activity size={13} />
                      {testingProviders ? "Testing..." : "Test Gemini Connection"}
                    </button>
                  </div>

                  {providerTestResults.length > 0 && (
                    <div className="table-wrap" style={{ marginBottom: 14 }}>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Model</th>
                            <th>Status</th>
                            <th>Detail</th>
                          </tr>
                        </thead>
                        <tbody>
                          {providerTestResults.map((r) => (
                            <tr key={r.provider}>
                              <td className="mono">{r.model}</td>
                              <td>
                                <span className={`badge ${r.ok ? "green" : "red"}`}>
                                  {r.ok ? `OK (${r.latency_ms}ms)` : "FAILED"}
                                </span>
                              </td>
                              <td>{r.ok ? `Reply: ${r.reply}` : r.error}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  <div style={{ display: "grid", gap: 12 }}>
                    <label>
                      <div className="kicker">Spending Limit (USD)</div>
                      <input
                        className="input"
                        type="number"
                        step="0.5"
                        min="0"
                        value={providerStatus.config.spending_limit_usd}
                        onChange={(e) =>
                          handleSaveProviderConfig({
                            spending_limit_usd: Number(e.target.value),
                          })
                        }
                        disabled={savingConfig}
                      />
                    </label>

                    <div className="stage-list">
                      {Object.entries(providerStatus.config.providers).map(([role, cfg]) => (
                        <div key={role} className="stage-row">
                          <div className="stage-row-head">
                            <strong style={{ textTransform: "capitalize" }}>
                              {role} Stage
                            </strong>
                            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
                              <input
                                type="checkbox"
                                checked={Boolean(cfg.enabled)}
                                onChange={(e) =>
                                  handleSaveProviderConfig({
                                    providers: {
                                      ...providerStatus.config.providers,
                                      [role]: { ...cfg, provider: "gemini", enabled: e.target.checked },
                                    },
                                  })
                                }
                              />
                              Enabled
                            </label>
                          </div>
                          <select
                            className="select"
                            value={cfg.model}
                            onChange={(e) =>
                              handleSaveProviderConfig({
                                providers: {
                                  ...providerStatus.config.providers,
                                  [role]: { ...cfg, provider: "gemini", model: e.target.value },
                                },
                              })
                            }
                          >
                            {(
                              providerStatus.available_models?.gemini || [
                                "gemini-3.5-flash-lite",
                                "gemini-3.5-flash",
                                "gemini-3.8-flash",
                                "gemini-4-carbon",
                              ]
                            ).map((m) => (
                              <option key={m} value={m}>
                                {m}
                              </option>
                            ))}
                          </select>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="panel panel-pad">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                    <h2 className="section-title" style={{ margin: 0 }}>
                      <DollarSign size={17} />
                      Token, Stage &amp; Model Usage Ledger
                    </h2>
                    {providerStatus.quota_blocks && Object.keys(providerStatus.quota_blocks).length > 0 && (
                      <button
                        type="button"
                        className="btn secondary"
                        onClick={async () => {
                          await apiJson("/api/providers/reset-quota", { method: "POST", body: "{}" });
                          await loadCore();
                        }}
                      >
                        <RefreshCw size={13} />
                        Reset Quota Cooldown
                      </button>
                    )}
                  </div>
                  <pre className="code-box" style={{ marginTop: 12 }}>
                    {JSON.stringify(
                      {
                        quota_blocks: providerStatus.quota_blocks || {},
                        usage_summary: providerStatus.usage_summary,
                      },
                      null,
                      2
                    )}
                  </pre>
                </div>
              </div>
            )
          )}
        </div>
      </main>

      {/* Contract JSON Popup Modal */}
      {showJsonModal && caseDetail && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="json-modal-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowJsonModal(false);
          }}
        >
          <div className="modal-dialog">
            <div className="modal-header">
              <strong id="json-modal-title" className="mono">
                {caseDetail.raw.case_id} &mdash; Contract JSON Output
              </strong>
              <button
                type="button"
                className="btn secondary sm"
                onClick={() => setShowJsonModal(false)}
                aria-label="Close modal"
              >
                <X size={14} />
                Close
              </button>
            </div>
            <div className="modal-body">
              <pre className="code-box">
                {JSON.stringify(
                  {
                    allocations_json: caseDetail.decision.allocations,
                    decision_metrics_json: caseDetail.decision.decision_metrics,
                    comparisons_json: caseDetail.decision.comparisons,
                    creative_recommendations_json:
                      caseDetail.decision.creative_recommendations,
                    evidence_refs_json: caseDetail.decision.evidence_refs,
                  },
                  null,
                  2
                )}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
