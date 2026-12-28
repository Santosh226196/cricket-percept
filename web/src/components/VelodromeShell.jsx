import { createContext, useContext, useEffect, useRef, useState } from "react";

const DashboardTabContext = createContext({ tab: "overview", setTab: () => {}, engine: "checking", checkEngine: () => {} });
export function useDashboardTab() {
  return useContext(DashboardTabContext);
}

const TABS = [
  { id: "overview", label: "Match", hash: "" },
  { id: "analysis", label: "Video analysis", short: "Video", hash: "#video" },
  { id: "vision", label: "AI vision", hash: "#vision" },
  { id: "train", label: "Train model", short: "Train", hash: "#train" },
];
const tabOfAddress = () => TABS.find((t) => t.hash && t.hash === window.location.hash)?.id || "overview";

/** App header and page frame around every screen. */
export default function VelodromeShell({ children, compact = false }) {
  const [health, setHealth] = useState(undefined);
  const [activeTab, setActiveTab] = useState(tabOfAddress);
  const askRef = useRef(() => {});

  useEffect(() => {
    // Asked again and again: the engine can start, or stop, while the page is open.
    let dead = false, timer = 0, misses = 0;
    const ask = async () => {
      clearTimeout(timer);
      const ctl = new AbortController(), stop = setTimeout(() => ctl.abort(), 4000);
      const h = await fetch("/health", { signal: ctl.signal }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
      clearTimeout(stop);
      if (dead) return;
      misses = h ? 0 : misses + 1;
      // One slow answer while a clip is being read is not an engine that stopped.
      if (h || misses > 1) setHealth(h); else setHealth((was) => was || null);
      clearTimeout(timer); timer = setTimeout(ask, h ? 20000 : 5000);
    };
    askRef.current = ask;
    const back = () => { if (document.visibilityState === "visible") ask(); };
    ask(); document.addEventListener("visibilitychange", back);
    return () => { dead = true; clearTimeout(timer); document.removeEventListener("visibilitychange", back); };
  }, []);

  // Every page has its own address: reload stays on it, and Back goes to the page before.
  const go = (id) => {
    const { hash, label } = TABS.find((t) => t.id === id) || TABS[0];
    if (hash !== window.location.hash) window.history.pushState(null, "", hash || window.location.pathname);
    setActiveTab(id);
    window.scrollTo({ top: 0 });
    document.title = `${label} | CricCross`;
  };
  useEffect(() => {
    const back = () => setActiveTab(tabOfAddress());
    window.addEventListener("popstate", back);
    return () => window.removeEventListener("popstate", back);
  }, []);

  const engineOn = Boolean(health?.clipEngine);
  const engineText = engineOn
    ? `Python engine connected. Body tracking: ${health?.visionModel?.available ? "YOLO" : "basic"}. Shot model: ${health?.shotModel?.available ? "ready" : "not installed"}.`
    : "The Python engine is not connected, so clips are read in the browser with less detail.";

  return (
    <DashboardTabContext.Provider value={{ tab: activeTab, setTab: go, engine: engineOn ? "on" : health === undefined ? "checking" : "off", checkEngine: () => askRef.current() }}>
      <div className={`vd-app${compact ? " vd-compact" : ""}`}>
        <div className="vd-shell">
          <header className="ph">
            <a className="ph-brand" href="/" aria-label="CricCross home">
              <span>Cric</span><span>Cross</span>
            </a>
            {!compact && (
              <nav className="ph-tabs" aria-label="Sections">
                {TABS.map((tab) => (
                  <button key={tab.id} type="button" className={activeTab === tab.id ? "active" : ""} aria-current={activeTab === tab.id ? "page" : undefined}
                    aria-label={tab.label} onClick={() => go(tab.id)}>{tab.short ? <><span className="ph-long">{tab.label}</span><span className="ph-short">{tab.short}</span></> : tab.label}</button>
                ))}
              </nav>
            )}
            <div className="ph-tools">
              <span className={`ph-engine${engineOn ? " is-on" : ""}`} title={engineText}><i aria-hidden="true" />{engineOn ? "Engine on" : health === undefined ? "Checking engine" : "Engine off"}</span>
              {!compact && <button type="button" className="ph-cta" onClick={() => go("analysis")}>Analyse a clip</button>}
            </div>
          </header>

          <div className="vd-canvas">{children}</div>
        </div>
      </div>
    </DashboardTabContext.Provider>
  );
}
