import { useState } from "react";
import { motion } from "framer-motion";
import {
  Compass,
  Database,
  Layers,
  PlayCircle,
  SlidersHorizontal,
} from "lucide-react";

export const NAV_ITEMS = [
  { id: "explorer", label: "Requests", icon: Compass },
  { id: "overview", label: "Evidence", icon: Database },
  { id: "pipeline", label: "Pipeline", icon: PlayCircle },
  { id: "providers", label: "Gemini AI", icon: SlidersHorizontal },
];

export default function Sidebar({ activeTab, onSelectTab, backendConnected }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <>
      {/* Mobile / Touch Navigation Strip */}
      <nav className="mobile-nav" aria-label="Primary Navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`mobile-nav-btn ${isActive ? "active" : ""}`}
              onClick={() => onSelectTab(item.id)}
            >
              <Icon size={15} strokeWidth={1.85} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Desktop Fixed 64px Layout Anchor (no layout shift on hover/focus) */}
      <div className="sidebar-anchor">
        <motion.aside
          className={`sidebar-panel ${expanded ? "expanded" : ""}`}
          initial={false}
          animate={{ width: expanded ? 232 : 64 }}
          transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
          onMouseEnter={() => setExpanded(true)}
          onMouseLeave={() => setExpanded(false)}
          onFocus={() => setExpanded(true)}
          onBlur={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget)) {
              setExpanded(false);
            }
          }}
          aria-label="Primary Navigation"
        >
          <div>
            <div className="sidebar-brand">
              <div className="sidebar-logo" aria-hidden="true">
                <Layers size={17} strokeWidth={2} />
              </div>
              {expanded && (
                <div className="sidebar-brand-text">
                  <span className="sidebar-brand-title">Orchestrate</span>
                  <span className="sidebar-brand-sub">Workbench</span>
                </div>
              )}
            </div>

            <div className="sidebar-nav">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`nav-item ${isActive ? "active" : ""}`}
                    onClick={() => onSelectTab(item.id)}
                    title={!expanded ? item.label : undefined}
                    aria-current={isActive ? "page" : undefined}
                  >
                    <span className="nav-icon-wrap">
                      <Icon size={18} strokeWidth={1.85} />
                    </span>
                    {expanded && <span>{item.label}</span>}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="sidebar-footer">
            <span
              className={`status-dot ${backendConnected ? "online" : "offline"}`}
              aria-hidden="true"
            />
            {expanded && (
              <span>{backendConnected ? "API Online" : "Reconnecting..."}</span>
            )}
          </div>
        </motion.aside>
      </div>
    </>
  );
}
