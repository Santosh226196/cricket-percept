import { useMemo, useRef, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { lengthZone, lineZone } from "../lib/pitch";
import { FIELD_PRESETS, getField } from "../lib/field";
import {
  EXTRA_NAMES, ballChip, ballTotalRuns, blankBall, extraIsIllegal, manualResult, normalizeBalls,
  overNumbers, reportFromBalls, runOutForBall, shotZone,
} from "../lib/liveBall";
import { WAGON_ZONES } from "../lib/match";
import PitchMapBoard from "./PitchMapBoard";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const num = (v, d = 0) => (Number.isFinite(Number(v)) ? Number(v) : d);
const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");

/** Where a shot can go, as the middle of each scoring area. */
const DIRECTIONS = [...new Map(WAGON_ZONES.map((z) => [z.key, Math.round((z.lo + z.hi) / 2)]))];
const EXTRAS = [["wide", "Wide"], ["noball", "No-ball"], ["bye", "Byes"], ["legbye", "Leg-byes"]];
/** Nothing is filled in for you: a ball only shows what you entered. */
const emptyDraft = (keep = {}) => blankBall({
  lengthM: null, lengthLabel: null, lineLabel: null, lineSide: null, swingCm: null, ...keep,
  bounce: { x: null, z: null }, shot: { angle: null, distance: 0, height: null, power: 0 },
});
const asNumber = (text, lo, hi) => (text === "" || !Number.isFinite(+text) ? null : clamp(+text, lo, hi));

const POWER_PRESETS = [
  { label: "Low", value: 38 },
  { label: "Medium", value: 62 },
  { label: "High", value: 86 },
];

function ScoreStrip({ balls, fieldKey }) {
  const last = balls[balls.length - 1];
  const overs = overNumbers(balls);
  const over = overs[overs.length - 1] || 1;
  const chips = balls.filter((_, i) => overs[i] === over);
  const legal = balls.filter((b) => b.extra !== "wide" && b.extra !== "noball");
  const runs = balls.reduce((a, b) => a + ballTotalRuns(b), 0);
  const wickets = balls.filter((b) => b.wicket).length;
  const rr = legal.length ? runs / (legal.length / 6) : 0;
  const bowler = last?.bowler || "Bowler not named";
  const bowlerBalls = last?.bowler ? legal.filter((b) => b.bowler === last.bowler).length : legal.length;
  // Byes and leg-byes are not charged to the bowler.
  const bowlerRuns = balls.filter((b) => (!last?.bowler || b.bowler === last.bowler) && b.extra !== "bye" && b.extra !== "legbye").reduce((a, b) => a + ballTotalRuns(b), 0);
  return (
    <div className="lb-strip" aria-label="Live scoreboard strip">
      <div className="lb-strip-score"><b>{runs}/{wickets}</b><span>Score</span></div>
      <div className="lb-strip-over">
        <div><b>Over {over}</b><span>{legal.length} legal {legal.length === 1 ? "ball" : "balls"} · run rate {legal.length ? fmt(rr, 2) : "–"}</span></div>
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
        <span>Economy {bowlerBalls ? fmt(bowlerRuns / (bowlerBalls / 6), 2) : "–"} · {bowlerBalls} {bowlerBalls === 1 ? "ball" : "balls"} · {getField(fieldKey).short} field</span>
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
        <div><b>{report.avgShotM ? `${fmt(report.avgShotM, 0)} m` : "–"}</b><span>Avg shot distance</span></div>
        <div><b>{report.maxRunOut ? `${report.maxRunOut.pct}%` : "–"}</b><span>Highest run-out risk</span></div>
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
          <h4>Run-out risk</h4>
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
          ) : <p className="lb-muted">Appears for balls with 1 to 3 runs run, a direction and a distance.</p>}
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
  const [draft, setDraft] = useState(() => emptyDraft());
  const [showReport, setShowReport] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [notice, setNotice] = useState("");
  const fileRef = useRef(null);
  const next = balls.length + 1;

  const risk = useMemo(() => runOutForBall(draft, { fieldKey, hand }), [draft, fieldKey, hand]);

  const update = (patch) => setDraft((d) => ({
    ...d, ...patch,
    release: { ...d.release, ...(patch.release || {}) },
    bounce: { ...d.bounce, ...(patch.bounce || {}) },
    shot: { ...d.shot, ...(patch.shot || {}) },
  }));

  const batRuns = draft.extra === "none" ? draft.runs : draft.extra === "wide" ? draft.extraRuns - 1 : draft.extra === "noball" ? draft.runs : draft.extraRuns;
  const setRuns = (n) => update({ ...manualResult({ runs: n, extra: draft.extra }), ...(n === 6 && draft.extra === "none" ? { shot: { height: "air" } } : {}) });
  const setExtra = (kind) => update(manualResult({ runs: draft.extra === "none" || kind === "none" ? draft.runs : batRuns, extra: draft.extra === kind ? "none" : kind }));
  const setWicket = () => update(manualResult({ wicket: !draft.wicket }));

  const finalize = () => {
    const lengthM = draft.lengthM, bounceX = draft.bounce.x;
    const length = lengthM == null ? null : lengthZone(lengthM);
    const line = bounceX == null ? null : lineZone(bounceX);
    const releaseX = lengthM == null || bounceX == null ? 0
      : bounceX - Math.tan((num(draft.bowlAngle) * Math.PI) / 180) * Math.max(.5, PITCH_M - lengthM);
    const ball = {
      ...draft,
      id: `manual-${Date.now()}`,
      ball: next, over, hand,
      release: { x: releaseX, z: PITCH_M },
      bounce: { x: bounceX, z: lengthM },
      lengthLabel: length?.label ?? null,
      lineLabel: line?.label ?? null,
      lineSide: line?.side ?? null,
      note: draft.note || "Manual input",
    };
    onAddBall?.(ball);
    // The ball after a no-ball is the free hit, not the no-ball itself.
    setDraft((d) => emptyDraft({ bowler: d.bowler, batsman: d.batsman, bowlType: d.bowlType, freeHit: d.extra === "noball" || (d.freeHit && extraIsIllegal(d.extra)) }));
    setNotice(`Ball ${next} added. Every page now includes it.`);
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
      if (balls.length && !window.confirm(`Replace the ${balls.length} logged ${balls.length === 1 ? "ball" : "balls"} with the ${rows.length} in this file?`)) return;
      onImportBalls?.(rows);
      setNotice(`${rows.length} ball${rows.length === 1 ? "" : "s"} imported.`);
      window.setTimeout(() => setNotice(""), 2400);
    } catch (e) {
      setNotice(e instanceof SyntaxError ? "That file is not a match export. Choose a .json file saved with Export." : e?.message === "No balls found" ? "That file has no balls in it." : `The file could not be read: ${e?.message}`);
    }
  };

  const zone = shotZone(draft.shot.angle);
  const over = overNumbers([...balls, blankBall()]).pop();

  return (
    <section className="lb">
      <header className="lb-head">
        <div>
          <h2>Enter balls by hand</h2>
          <p>Balls you add here join the ones read from video, on every page.</p>
        </div>
        <div className="lb-actions">
          <button onClick={() => setShowReport((v) => !v)} className={showReport ? "on" : ""}>{showReport ? "Hide report" : "Show report"}</button>
          <button onClick={exportJson} disabled={!balls.length}>Export</button>
          <button onClick={() => fileRef.current?.click()}>Import</button>
          <button className="danger" onClick={() => onClearBalls?.()} disabled={!balls.length}>Clear log</button>
          <input ref={fileRef} type="file" accept="application/json,.json" hidden onChange={(e) => { importJson(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
      </header>

      <ScoreStrip balls={balls} fieldKey={fieldKey} />

      <div className="lb-top">
        <PitchMapBoard balls={balls} hand={hand} />
        <div className="lb-capture">
          <div className="lb-capture-head">
            <div><b>Ball {next}</b><span>Over {over} · {hand === "left" ? "left-hander" : "right-hander"}</span></div>
            <button className={`lb-pp${powerplay ? " on" : ""}`} onClick={() => onPowerplay?.(!powerplay)} aria-pressed={powerplay}>Powerplay</button>
          </div>

          <div className="lb-result" role="group" aria-label="Runs">
            {[0, 1, 2, 3, 4, 5, 6].map((n) => (
              <button key={n} type="button" aria-pressed={!draft.wicket && batRuns === n} className={!draft.wicket && batRuns === n ? "on" : ""} onClick={() => setRuns(n)}>{n}</button>
            ))}
            <button type="button" aria-pressed={draft.wicket} aria-label="Wicket" className={`w${draft.wicket ? " on" : ""}`} onClick={setWicket}>W</button>
          </div>
          <div className="lb-extras" role="group" aria-label="Extras">
            {EXTRAS.map(([key, label]) => (
              <button key={key} type="button" aria-pressed={draft.extra === key} className={`ex${draft.extra === key ? " on" : ""}`} onClick={() => setExtra(key)}>{label}</button>
            ))}
          </div>

          <div className="lb-fields">
            <label>Bowler<input value={draft.bowler} onChange={(e) => update({ bowler: e.target.value })} placeholder="Name" /></label>
            <label>Batter<input value={draft.batsman} onChange={(e) => update({ batsman: e.target.value })} placeholder="Name" /></label>
            <label>Shot direction<select value={draft.shot.angle ?? ""} onChange={(e) => update({ shot: { angle: asNumber(e.target.value, -180, 180) } })}>
              <option value="">Not set</option>{DIRECTIONS.map(([name, a]) => <option key={name} value={a}>{name}</option>)}
            </select></label>
            <label>Shot distance (m)<input type="number" inputMode="decimal" step="1" min="0" max="120" value={draft.shot.distance || ""} placeholder="–" onChange={(e) => update({ shot: { distance: asNumber(e.target.value, 0, 120) ?? 0 } })} /></label>
            <label>Bounce, from stumps (m)<input type="number" inputMode="decimal" step=".1" min="0" max={PITCH_M} value={draft.lengthM ?? ""} placeholder="–" onChange={(e) => { const v = asNumber(e.target.value, 0, PITCH_M); update({ lengthM: v, bounce: { z: v } }); }} /></label>
            <label>Ball speed (km/h)<input type="number" inputMode="numeric" step="1" min="0" max="180" value={draft.speed ?? ""} placeholder="–" onChange={(e) => update({ speed: asNumber(e.target.value, 0, 180) })} /></label>
          </div>

          <div className="lb-power-row" role="group" aria-label="How it was hit">
            <span>Shot power</span>
            {POWER_PRESETS.map((p) => (
              <button key={p.label} type="button" aria-pressed={draft.shot.power === p.value} className={draft.shot.power === p.value ? "on" : ""} onClick={() => update({ shot: { power: draft.shot.power === p.value ? 0 : p.value } })}>{p.label}</button>
            ))}
            <span>Height</span>
            {[["ground", "Ground"], ["air", "In the air"]].map(([key, label]) => (
              <button key={key} type="button" aria-pressed={draft.shot.height === key} className={draft.shot.height === key ? "on" : ""} onClick={() => update({ shot: { height: draft.shot.height === key ? null : key } })}>{label}</button>
            ))}
          </div>

          <button type="button" aria-expanded={showAdvanced} className="lb-advanced-toggle" onClick={() => setShowAdvanced((v) => !v)}>{showAdvanced ? "Fewer details" : "More details"}</button>
          {showAdvanced && (
            <div className="lb-advanced">
              <label>Bowling angle (°)<input type="number" step="1" min="-45" max="45" value={draft.bowlAngle} onChange={(e) => update({ bowlAngle: clamp(+e.target.value || 0, -45, 45) })} /></label>
              <label>Line<select value={draft.bounce.x ?? ""} onChange={(e) => update({ bounce: { x: asNumber(e.target.value, -1.9, 1.9) } })}>
                <option value="">Not set</option>{[-1.3, -0.5, -0.17, 0, 0.17, 0.5, 0.9, 1.3].map((x) => <option key={x} value={x}>{lineZone(x).label}</option>)}
              </select></label>
              <label>Swing (cm)<input type="number" step="1" min="-40" max="40" value={draft.swingCm ?? ""} placeholder="–" onChange={(e) => update({ swingCm: asNumber(e.target.value, -40, 40) })} /></label>
              <label>Pitch type<select value={draft.pitchType || ""} onChange={(e) => update({ pitchType: e.target.value || undefined })}><option value="">Not set</option><option>Hard</option><option>Green</option><option>Dry</option><option>Damp</option></select></label>
              <label>Field<select value={fieldKey} onChange={(e) => onFieldKey?.(e.target.value)}>{Object.entries(FIELD_PRESETS).map(([key, f]) => <option key={key} value={key}>{f.level ? `${f.label} difficulty` : f.label}</option>)}</select></label>
              <label>Bowler type<select value={draft.bowlType || ""} onChange={(e) => update({ bowlType: e.target.value || undefined })}><option value="">Not set</option><option>Pace</option><option>Spin</option></select></label>
              <label className="lb-check"><input type="checkbox" checked={draft.freeHit || false} onChange={(e) => update({ freeHit: e.target.checked })} />Free hit</label>
            </div>
          )}

          {risk && (
            <div className="lb-runout">
              <div>
                <span>Run-out risk if they run {draft.runs}, estimated</span>
                <b>{risk.pct}%</b>
              </div>
              <p>{risk.nearest.name} is nearest, {fmt(risk.nearest.d, 1)} m away. Throw in after {fmt(risk.throwS, 1)} s, batters home after {fmt(risk.runS, 1)} s.</p>
              <i><b style={{ width: `${risk.pct}%` }} /></i>
            </div>
          )}

          <div className="lb-draft-summary" aria-label="This ball">
            {[draft.wicket ? "Wicket" : `${ballTotalRuns(draft)} ${ballTotalRuns(draft) === 1 ? "run" : "runs"}`, EXTRA_NAMES[draft.extra], draft.freeHit && "Free hit", shotZone(draft.shot.angle),
              draft.lengthM != null && lengthZone(draft.lengthM).label, draft.bounce.x != null && lineZone(draft.bounce.x).label,
              draft.shot.height === "air" ? "In the air" : draft.shot.height === "ground" && "Along the ground"].filter(Boolean).map((t) => <span key={t}>{t}</span>)}
          </div>

          <div className="lb-submit">
            <button className="lb-add" onClick={finalize}>Add ball {next}</button>
            <button type="button" onClick={() => setDraft(emptyDraft({ bowler: draft.bowler, batsman: draft.batsman, bowlType: draft.bowlType }))}>Clear form</button>
          </div>
          {notice && <p className="lb-notice" role="status">{notice}</p>}
        </div>
      </div>

      {showReport && <Report balls={balls} fieldKey={fieldKey} hand={hand} ropeM={ropeM} />}
    </section>
  );
}
