import { useMemo, useRef, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { lengthZone, lineZone } from "../lib/pitch";
import { FIELD_PRESETS, getField } from "../lib/field";
import {
  EXTRA_NAMES, ballChip, ballTotalRuns, blankBall, normalizeBalls,
  overOf, reportFromBalls, runOutChance, shotZone, nearestFielderForBall,
} from "../lib/liveBall";
import PitchMapBoard from "./PitchMapBoard";
import "./LiveAnalyticsPanel.css";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const num = (v, d = 0) => (Number.isFinite(Number(v)) ? Number(v) : d);
const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");

const POWER_PRESETS = [
  { label: "Low", value: 38 },
  { label: "Medium", value: 62 },
  { label: "High", value: 86 },
];

function ScoreStrip({ balls, fieldKey }) {
  const last = balls[balls.length - 1];
  const over = last ? overOf(last, balls.length - 1) : 1;
  const chips = balls.filter((b) => overOf(b, balls.length - 1) === over).slice(-8);
  const legal = balls.filter((b) => b.extra !== "wide" && b.extra !== "noball");
  const runs = balls.reduce((a, b) => a + ballTotalRuns(b), 0);
  const wickets = balls.filter((b) => b.wicket).length;
  const rr = legal.length ? runs / (legal.length / 6) : 0;
  const bowler = last?.bowler || "Bowler TBD";
  const bowlerBalls = last?.bowler ? legal.filter((b) => b.bowler === last.bowler).length : legal.length;
  const bowlerRuns = last?.bowler ? balls.filter((b) => b.bowler === last.bowler).reduce((a, b) => a + ballTotalRuns(b), 0) : runs;
  return (
    <div className="lb-strip" aria-label="Live scoreboard strip">
      <div className="lb-strip-score"><b>{runs}/{wickets}</b><span>Score</span></div>
      <div className="lb-strip-over">
        <div><b>Over {over}</b><span>{legal.length} legal balls · {fmt(rr, 2)} rpo</span></div>
        <div className="lb-chips">
          {chips.length ? chips.map((b, i) => (
            <span key={b.id ?? i} className={`lb-chip${b.wicket ? " w" : ""}${EXTRA_NAMES[b.extra] ? " ex" : ""}`}
              title={`${b.bowler || "Bowler"} to ${b.batsman || "Batter"} · ${ballTotalRuns(b)} runs`}>
              {ballChip(b)}
            </span>
          )) : <span className="lb-empty">No deliveries yet</span>}
        </div>
      </div>
      <div className="lb-strip-bowler">
        <b>{bowler}</b>
        <span>{bowlerBalls ? `${fmt(bowlerRuns / Math.max(1, bowlerBalls / 6), 2)} econ` : "–"} · {bowlerBalls} balls · {getField(fieldKey).short} field</span>
      </div>
    </div>
  );
}

function Report({ balls, fieldKey, hand, ropeM }) {
  const report = useMemo(() => reportFromBalls(balls, { fieldKey, hand, ropeM }), [balls, fieldKey, hand, ropeM]);
  const maxZoneRuns = Math.max(1, ...report.zones.map((z) => z.runs));
  const top = report.runouts.slice(0, 4);
  return (
    <div className="lb-report">
      <div className="lb-report-cards">
        <div><b>{report.runs}/{report.wickets}</b><span>Runs / wickets</span></div>
        <div><b>{report.dotPct}%</b><span>Dot-ball rate</span></div>
        <div><b>{fmt(report.avgShotM, 0)} m</b><span>Avg shot distance</span></div>
        <div><b>{report.maxRunOut ? `${report.maxRunOut.pct}%` : "–"}</b><span>Peak run-out risk</span></div>
        <div><b>{(report.extras.wide || 0) + (report.extras.noball || 0)}</b><span>Wides + no-balls</span></div>
      </div>
      <div className="lb-report-grid">
        <div>
          <h4>Runs by shot zone</h4>
          <div className="lb-zone-bars">
            {report.zones.map((z) => (
              <div key={z.zone} className="lb-zone-row">
                <span>{z.zone}</span>
                <i><b style={{ width: `${Math.round((z.runs / maxZoneRuns) * 100)}%` }} /></i>
                <em>{z.runs}</em>
              </div>
            ))}
          </div>
        </div>
        <div>
          <h4>Run-out probability</h4>
          {top.length ? (
            <div className="lb-runouts">
              {top.map((r) => (
                <div key={r.ball.id}>
                  <b>Ball {r.ball.ball ?? "–"}</b>
                  <span>{r.nearest.name} · {fmt(r.nearest.d, 1)} m</span>
                  <em>{r.pct}%</em>
                </div>
              ))}
            </div>
          ) : <p className="lb-muted">Add scoring shots to model run-out risk.</p>}
        </div>
        <div>
          <h4>Extras</h4>
          <div className="lb-extras-report">
            {Object.entries(report.extras).map(([key, value]) => (
              <div key={key}><span>{EXTRA_NAMES[key] || key}</span><b>{value}</b></div>
            ))}
          </div>
          <p className="lb-muted">Boundary rope {ropeM} m · {FIELD_PRESETS[fieldKey]?.label || "Attacking"} field.</p>
        </div>
      </div>
    </div>
  );
}

/** Live broadcast lab: score strip, pitch maps, manual ball capture and report. */
export default function LiveAnalyticsPanel({
  balls = [], hand = "right", fieldKey = "attacking", onFieldKey, powerplay = false,
  onPowerplay, ropeM = 65, onAddBall, onImportBalls, onClearBalls,
}) {
  const [draft, setDraft] = useState(() => blankBall());
  const [showReport, setShowReport] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [notice, setNotice] = useState("");
  const fileRef = useRef(null);
  const next = balls.length + 1;

  const nearest = useMemo(() => nearestFielderForBall(draft, { fieldKey, hand }), [draft, fieldKey, hand]);
  const risk = useMemo(() => runOutChance({
    nearestM: nearest.d, runs: Math.max(1, draft.runs || 1), throwKmh: 110, runSpeed: 7.2,
  }), [nearest.d, draft.runs]);

  const update = (patch) => setDraft((d) => ({
    ...d, ...patch,
    release: { ...d.release, ...(patch.release || {}) },
    bounce: { ...d.bounce, ...(patch.bounce || {}) },
    shot: { ...d.shot, ...(patch.shot || {}) },
  }));

  const setResult = (result) => {
    if (result === "wide" || result === "noball") {
      update({ extra: result, extraRuns: 1, runs: 0, wicket: false, freeHit: result === "noball" });
      return;
    }
    if (result === "W") {
      update({ wicket: true, runs: 0, extra: "none", extraRuns: 0, freeHit: false });
      return;
    }
    const value = Number(result);
    update({
      runs: value, wicket: false, extra: "none", extraRuns: 0, freeHit: false,
      shot: {
        distance: value >= 6 ? Math.max(draft.shot.distance, 70) : value === 4 ? Math.max(draft.shot.distance, 60) : value > 0 && !draft.shot.distance ? 12 + value * 6 : draft.shot.distance,
        height: value >= 4 ? "air" : value > 0 ? "ground" : "ground",
      },
    });
  };

  const finalize = () => {
    const lengthM = clamp(num(draft.lengthM, 5), 0, PITCH_M);
    const bounceX = clamp(num(draft.bounce.x), -1.9, 1.9);
    const length = lengthZone(lengthM);
    const line = lineZone(bounceX);
    const angle = num(draft.bowlAngle);
    const releaseX = bounceX - Math.tan((angle * Math.PI) / 180) * Math.max(.5, PITCH_M - lengthM);
    const ball = {
      ...draft,
      id: draft.id || `manual-${Date.now()}`,
      ball: next,
      over: Math.floor((next - 1) / 6) + 1,
      release: { x: Number.isFinite(releaseX) ? releaseX : 0, z: PITCH_M },
      bounce: { x: bounceX, z: lengthM },
      lengthM,
      lengthLabel: length.label,
      lineLabel: line.label,
      lineSide: line.side,
      swingCm: num(draft.swingCm),
      shot: { ...draft.shot, angle: num(draft.shot.angle), distance: Math.max(0, num(draft.shot.distance)), power: clamp(num(draft.shot.power), 0, 100) },
      note: draft.note || "Manual input",
    };
    onAddBall?.(ball);
    setDraft((d) => blankBall({ bowler: d.bowler, batsman: d.batsman, lengthM: d.lengthM, bounce: { x: d.bounce.x, z: d.lengthM }, lineLabel: d.lineLabel, lineSide: d.lineSide }));
    setNotice(`Ball ${next} added — pitch map, wagon wheel and scorecard updated.`);
    window.setTimeout(() => setNotice(""), 2400);
  };

  const exportJson = () => {
    const blob = new Blob([JSON.stringify({ version: 1, balls }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `cricket-balls-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const importJson = async (file) => {
    if (!file) return;
    try {
      const rows = normalizeBalls(JSON.parse(await file.text()));
      if (!rows.length) throw new Error("No balls found");
      onImportBalls?.(rows);
      setNotice(`${rows.length} ball${rows.length === 1 ? "" : "s"} imported.`);
      window.setTimeout(() => setNotice(""), 2400);
    } catch (e) {
      setNotice(`Import failed: ${e?.message || "invalid JSON"}`);
    }
  };

  const zone = shotZone(draft.shot.angle);
  const over = overOf({ ball: next }, next - 1);

  return (
    <section className="lb">
      <header className="lb-head">
        <div>
          <h2>Broadcast ball lab <span>live</span></h2>
          <p>One log drives the pitch map, wagon wheel, scorecard and report. Manual entries sit beside the auto-analysed deliveries.</p>
        </div>
        <div className="lb-actions">
          <button onClick={() => setShowReport((v) => !v)} className={showReport ? "on" : ""}>{showReport ? "Hide report" : "Report"}</button>
          <button onClick={exportJson} disabled={!balls.length}>Export JSON</button>
          <button onClick={() => fileRef.current?.click()}>Import JSON</button>
          <button className="danger" onClick={() => onClearBalls?.()} disabled={!balls.length}>Clear log</button>
          <input ref={fileRef} type="file" accept="application/json,.json" hidden onChange={(e) => { importJson(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
      </header>

      <ScoreStrip balls={balls} fieldKey={fieldKey} />

      <div className="lb-top">
        <PitchMapBoard balls={balls} />
        <div className="lb-capture">
          <div className="lb-capture-head">
            <div><b>Ball {next}</b><span>Over {over} · {hand === "left" ? "left-hander" : "right-hander"}</span></div>
            <button className={`lb-pp${powerplay ? " on" : ""}`} onClick={() => onPowerplay?.(!powerplay)} aria-pressed={powerplay}>Powerplay</button>
          </div>

          <div className="lb-result" aria-label="Ball result">
            {[0, 1, 2, 3, 4, 6, "W", "wide", "noball"].map((r) => (
              <button key={r} type="button"
                className={`${draft.wicket && r === "W" ? "on w" : ""}${draft.extra === r ? " on ex" : ""}${!draft.wicket && draft.extra === "none" && String(draft.runs) === String(r) ? " on" : ""}`}
                onClick={() => setResult(r)}>
                {r === "wide" ? "Wd" : r === "noball" ? "Nb" : r === "W" ? "W" : r}
              </button>
            ))}
          </div>

          <div className="lb-fields">
            <label>Bowler<input value={draft.bowler} onChange={(e) => update({ bowler: e.target.value })} placeholder="e.g. Bumrah" /></label>
            <label>Batter<input value={draft.batsman} onChange={(e) => update({ batsman: e.target.value })} placeholder="e.g. Rohit" /></label>
            <label>Ball travel (m)<input type="number" step=".1" min="0" max={PITCH_M} value={fmt(draft.lengthM, 1)} onChange={(e) => update({ lengthM: clamp(+e.target.value || 0, 0, PITCH_M), bounce: { z: clamp(+e.target.value || 0, 0, PITCH_M) } })} /></label>
            <label>Hitting distance (m)<input type="number" step="1" min="0" max="120" value={draft.shot.distance} onChange={(e) => update({ shot: { distance: clamp(+e.target.value || 0, 0, 120) } })} /></label>
            <label>Power (km/h)<input type="number" step="1" min="0" max="180" value={draft.speed ?? ""} placeholder="–" onChange={(e) => {
              const v = e.target.value === "" ? null : clamp(+e.target.value, 0, 180);
              update({ speed: v, shot: { power: v ? clamp(Math.round(v * .66), 0, 100) : draft.shot.power } });
            }} /></label>
            <label>Shot angle<input type="number" step="1" min="-180" max="180" value={draft.shot.angle} onChange={(e) => update({ shot: { angle: clamp(+e.target.value || 0, -180, 180) } })} /></label>
          </div>

          <div className="lb-power-row">
            <span>Shot power</span>
            {POWER_PRESETS.map((p) => (
              <button key={p.label} className={Math.abs(draft.shot.power - p.value) < 5 ? "on" : ""} onClick={() => update({ shot: { power: p.value } })}>{p.label}</button>
            ))}
            <b>{draft.shot.power}/100</b>
            <button className={draft.shot.height === "air" ? "on" : ""} onClick={() => update({ shot: { height: draft.shot.height === "air" ? "ground" : "air" } })}>{draft.shot.height === "air" ? "Aerial" : "Ground"}</button>
          </div>

          <button className="lb-advanced-toggle" onClick={() => setShowAdvanced((v) => !v)}>{showAdvanced ? "Hide" : "Show"} ground + field inputs</button>
          {showAdvanced && (
            <div className="lb-advanced">
              <label>Bowling angle<input type="number" step="1" min="-45" max="45" value={draft.bowlAngle} onChange={(e) => update({ bowlAngle: clamp(+e.target.value || 0, -45, 45) })} /></label>
              <label>Line (m from middle)<input type="number" step=".1" min="-1.9" max="1.9" value={draft.bounce.x} onChange={(e) => update({ bounce: { x: clamp(+e.target.value || 0, -1.9, 1.9) } })} /></label>
              <label>Swing (cm)<input type="number" step="1" min="-40" max="40" value={draft.swingCm ?? 0} onChange={(e) => update({ swingCm: clamp(+e.target.value || 0, -40, 40) })} /></label>
              <label>Boundary<input type="number" min="45" max="90" value={ropeM} readOnly title="Set from the Match centre toolbar" /></label>
              <label>Pitch type<select value={draft.pitchType || "Hard"} onChange={(e) => update({ pitchType: e.target.value })}><option>Hard</option><option>Green</option><option>Dry</option><option>Damp</option></select></label>
              <label>Field setup<select value={fieldKey} onChange={(e) => onFieldKey?.(e.target.value)}>{Object.entries(FIELD_PRESETS).map(([key, f]) => <option key={key} value={key}>{f.label}</option>)}</select></label>
              <label>Bowler type<select value={draft.bowlType || "Pace"} onChange={(e) => update({ bowlType: e.target.value })}><option>Pace</option><option>Spin</option></select></label>
              <label className="lb-check"><input type="checkbox" checked={draft.freeHit || false} onChange={(e) => update({ freeHit: e.target.checked })} />Free hit</label>
            </div>
          )}

          <div className="lb-runout">
            <div>
              <span>Run-out probability</span>
              <b>{risk.pct}%</b>
            </div>
            <p>Nearest: <b>{nearest.name}</b> at {fmt(nearest.d, 1)} m · throw {fmt(risk.throwS, 2)} s · runner {fmt(risk.runS, 2)} s</p>
            <i><b style={{ width: `${risk.pct}%` }} /></i>
          </div>

          <div className="lb-draft-summary">
            <span>{zone}</span>
            <span>{draft.wicket ? "Wicket" : `${ballTotalRuns(draft)} runs`}</span>
            <span>{lengthZone(num(draft.lengthM, 5)).label}</span>
            <span>{lineZone(num(draft.bounce.x)).label}</span>
            <span>{draft.shot.height === "air" ? "Aerial" : "Ground"}</span>
          </div>

          <div className="lb-submit">
            <button className="lb-add" onClick={finalize}>Log delivery</button>
            <button onClick={() => setDraft(blankBall({ bowler: draft.bowler, batsman: draft.batsman }))}>Reset form</button>
          </div>
          {notice && <p className="lb-notice">{notice}</p>}
        </div>
      </div>

      {showReport && <Report balls={balls} fieldKey={fieldKey} hand={hand} ropeM={ropeM} />}
    </section>
  );
}
