import { useMemo } from "react";
import "./ZootaHome.css";

/**
 * Zoota-style home / session shell (web).
 *
 * Mirrors the flow scraped from the Zoota Android app:
 *   Home → pick mode (bowling / batting) → Record session → Session result
 *   → Analytics (pitch map, arrival map, shot mix) → 3D world.
 *
 * The heavy maths already live in the existing engine (MatchCentre + lib/*).
 * This screen is the mobile-first entry point that hands off to it, so the
 * web app and the React Native app share one feature set.
 */
const loadLog = () => {
  try {
    const log = JSON.parse(localStorage.getItem("cricket-match-log") || "[]");
    return Array.isArray(log) ? log : [];
  } catch {
    return [];
  }
};

const fmt = (n, d = 0) => (Number.isFinite(n) ? n.toFixed(d) : "–");

function Stat({ label, value, hint }) {
  return (
    <div className="zh-stat">
      <div className="zh-stat-value">{value}</div>
      <div className="zh-stat-label">{label}</div>
      {hint ? <div className="zh-stat-hint">{hint}</div> : null}
    </div>
  );
}

export default function ZootaHome({ onStart, onOpenMatchCentre }) {
  const log = useMemo(loadLog, []);
  const balls = log.length;
  const speeds = log
    .map((b) => Number(b?.bowl?.speed ?? b?.speed ?? b?.pace_kmh))
    .filter((n) => Number.isFinite(n) && n > 0);
  const fastest = speeds.length ? Math.max(...speeds) : NaN;
  const avg = speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : NaN;
  const wickets = log.filter((b) => /^w$/i.test(String(b?.runs ?? "")) || b?.wicket).length;
  const fours = log.filter((b) => String(b?.runs) === "4").length;
  const sixes = log.filter((b) => String(b?.runs) === "6").length;

  return (
    <div className="zh-root">
      <header className="zh-header">
        <div className="zh-brand">
          <span className="zh-logo">Z</span>
          <div>
            <div className="zh-title">Zoota <span>clone</span></div>
            <div className="zh-sub">Every ball, measured.</div>
          </div>
        </div>
        <button className="zh-ghost" onClick={onOpenMatchCentre}>
          Open Match Centre
        </button>
      </header>

      <section className="zh-hero">
        <p className="zh-kicker">One phone. No radar. No sensors.</p>
        <h1>Every ball tracked.<br />Every shot scored.</h1>
        <p className="zh-copy">
          Prop your phone behind the stumps and play. Speed, swing, spin, line and
          length are measured from the video — then every shot is played out to the
          rope and scored.
        </p>
        <div className="zh-actions">
          <button className="zh-primary" onClick={() => onStart("batting")}>
            Record a batting session
          </button>
          <button className="zh-secondary" onClick={() => onStart("bowling")}>
            Record a bowling session
          </button>
        </div>
      </section>

      <section className="zh-grid">
        <Stat label="Balls this session" value={fmt(balls)} hint="tracked" />
        <Stat label="Fastest" value={Number.isFinite(fastest) ? `${fmt(fastest)} km/h` : "–"} hint="top speed" />
        <Stat label="Average" value={Number.isFinite(avg) ? `${fmt(avg)} km/h` : "–"} hint="all deliveries" />
        <Stat label="Wickets" value={fmt(wickets)} hint={`${fours} fours · ${sixes} sixes`} />
      </section>

      <section className="zh-steps">
        <h2>Three steps. No extra hardware.</h2>
        <ol>
          <li><b>01 Set up</b><span>Tripod 4 m behind the bowler's stumps, lens 1.5–1.8 m, both sets of stumps in frame.</span></li>
          <li><b>02 Bowl</b><span>The engine finds release and tracks the ball; speed is called out seconds later.</span></li>
          <li><b>03 Review</b><span>Ball by ball: speed, swing, spin, length, line, pitch map, DRS and 3D.</span></li>
        </ol>
      </section>

      <section className="zh-measures">
        <h2>What every ball measures</h2>
        <div className="zh-chips">
          {["Speed", "Release", "Bowling style", "Swing", "Spin", "Length", "Line", "Bounce", "Arrival", "3D trajectory"].map((m) => (
            <span key={m} className="zh-chip">{m}</span>
          ))}
        </div>
      </section>

      <nav className="zh-nav">
        <span className="zh-nav-on">Home</span>
        <button onClick={onOpenMatchCentre}>Analytics</button>
        <button onClick={onOpenMatchCentre}>Sessions</button>
        <button onClick={onOpenMatchCentre}>Profile</button>
      </nav>
    </div>
  );
}
