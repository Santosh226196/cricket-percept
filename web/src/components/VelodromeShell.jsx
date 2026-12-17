import { createContext, useContext, useEffect, useState } from "react";

const DashboardTabContext = createContext({ tab: "overview", setTab: () => {} });
export function useDashboardTab() {
  return useContext(DashboardTabContext);
}

const TABS = [
  { id: "overview", label: "Overview", target: ".vd-kpi-row, .mc-head" },
  { id: "analysis", label: "Video analysis", target: ".mc-video, .mc-start" },
  { id: "vision", label: "AI vision", target: "#ai-vision, .mc-vision-wrap" },
  { id: "train", label: "Train model", target: ".tm" },
];

function greet() {
  const h = new Date().getHours();
  if (h < 12) return "Good morning";
  if (h < 17) return "Good afternoon";
  return "Good evening";
}

function analyseClip(setActiveTab) {
  setActiveTab?.("analysis");
  setTimeout(() => {
    const button = [...document.querySelectorAll("button")].find((b) =>
      /analy[sz]e selected section/i.test(b.textContent || "")
    );
    if (button) {
      button.scrollIntoView({ behavior: "smooth", block: "center" });
      button.click();
    } else {
      document.querySelector(".mc-start")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, 60);
}

/** Velodrome hero + light analytics canvas, wrapping every screen in the app. */
export default function VelodromeShell({ children, compact = false }) {
  const [health, setHealth] = useState(null);
  const [activeTab, setActiveTab] = useState("overview");

  useEffect(() => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 2000);
    fetch("/health", { signal: ctl.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then(setHealth)
      .catch(() => setHealth(null))
      .finally(() => clearTimeout(timer));
    return () => ctl.abort();
  }, []);

  const date = new Intl.DateTimeFormat(undefined, {
    weekday: "long", month: "long", day: "numeric", year: "numeric",
  }).format(new Date());

  return (
    <DashboardTabContext.Provider value={{ tab: activeTab, setTab: setActiveTab }}>
      <div className={`vd-app${compact ? " vd-compact" : ""}`}>
        <div className="vd-shell">
          <header className="vd-hero">
            <div className="vd-hero-inner">
              <div className="vd-hero-main">
                <p className="vd-date">{date}</p>
                <h1 className="vd-greeting">{greet()} <em>CricCross</em></h1>
                <div className="vd-status-pills">
                  <span className="vd-status-pill">
                    <i className="vd-status-dot lime" aria-hidden="true" />
                    <span>Engine</span>
                    <b>{health?.clipEngine ? "Local" : "Browser"}</b>
                  </span>
                  <span className="vd-status-pill">
                    <i className="vd-status-dot violet" aria-hidden="true" />
                    <span>Shot AI</span>
                    <b>{health?.shotModel?.available ? "Ready" : "Off"}</b>
                  </span>
                  <span className="vd-status-pill">
                    <i className="vd-status-dot lime" aria-hidden="true" />
                    <span>Bones</span>
                    <b>{health?.visionModel?.available ? "YOLO" : "Fallback"}</b>
                  </span>
                </div>
              </div>

              <div className="vd-hero-tools">
                <span className="vd-glass vd-pill-label">This session</span>
                <span className="vd-glass vd-pill-label">All models</span>
                <button type="button" className="vd-action-pill" onClick={() => analyseClip(setActiveTab)}>
                  Analyse clip <span aria-hidden="true">⌕</span>
                </button>
                <span className="vd-avatar" aria-label="Cricket Percept profile">CP</span>
              </div>
            </div>

            <nav className="vd-tabs" aria-label="Dashboard sections">
              {TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  className={`vd-tab${activeTab === tab.id ? " active" : ""}`}
                  aria-current={activeTab === tab.id ? "page" : undefined}
                  onClick={() => {
                    setActiveTab(tab.id);
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }}
                >
                  {tab.label}
                </button>
              ))}
            </nav>
          </header>

          <div className="vd-canvas">{children}</div>
        </div>
      </div>
    </DashboardTabContext.Provider>
  );
}
