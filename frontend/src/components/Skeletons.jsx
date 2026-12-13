export function ExplorerSkeleton() {
  return (
    <div aria-label="Loading requests">
      <div className="filter-bar">
        {[0, 1, 2, 3, 4].map((i) => (
          <div className="skeleton" style={{ height: 36 }} key={i} />
        ))}
      </div>
      <div className="explorer-grid">
        <div className="panel panel-pad skeleton-stack">
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <div className="skeleton-stack" style={{ paddingBottom: 12, borderBottom: "1px solid var(--border)" }} key={i}>
              <div className="skeleton" style={{ height: 14, width: "52%" }} />
              <div className="skeleton" style={{ height: 11, width: "38%" }} />
              <div className="skeleton" style={{ height: 12, width: "92%" }} />
            </div>
          ))}
        </div>
        <div className="panel panel-pad skeleton-stack">
          <div className="skeleton" style={{ height: 22, width: "42%" }} />
          <div className="skeleton" style={{ height: 92, width: "100%" }} />
          <div className="skeleton" style={{ height: 14, width: "88%" }} />
          <div className="skeleton" style={{ height: 14, width: "74%" }} />
          <div className="skeleton" style={{ height: 120, width: "100%" }} />
        </div>
      </div>
    </div>
  );
}

export function OverviewSkeleton() {
  return (
    <div className="two-col" aria-label="Loading evidence overview">
      <div className="panel panel-pad skeleton-stack">
        <div className="skeleton" style={{ height: 18, width: "50%" }} />
        {[0, 1, 2, 3, 4, 5].map((i) => (
          <div className="skeleton" style={{ height: 14 }} key={i} />
        ))}
      </div>
      <div className="panel panel-pad skeleton-stack">
        <div className="skeleton" style={{ height: 18, width: "48%" }} />
        <div className="skeleton" style={{ height: 100 }} />
      </div>
    </div>
  );
}

export function PipelineSkeleton() {
  return (
    <div className="panel panel-pad skeleton-stack" aria-label="Loading pipeline">
      <div className="skeleton" style={{ height: 18, width: "44%" }} />
      <div className="skeleton" style={{ height: 36, width: 260 }} />
      <div className="skeleton" style={{ height: 180 }} />
    </div>
  );
}

export function ProvidersSkeleton() {
  return (
    <div className="two-col" aria-label="Loading Gemini settings">
      <div className="panel panel-pad skeleton-stack">
        <div className="skeleton" style={{ height: 18, width: "46%" }} />
        <div className="skeleton" style={{ height: 80 }} />
        <div className="skeleton" style={{ height: 80 }} />
      </div>
      <div className="panel panel-pad skeleton-stack">
        <div className="skeleton" style={{ height: 18, width: "46%" }} />
        <div className="skeleton" style={{ height: 200 }} />
      </div>
    </div>
  );
}
