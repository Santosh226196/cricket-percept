import { lazy, Suspense, useMemo, useState } from "react";
import WagonField from "./WagonField";
import { fuseShot, shotBoard } from "../lib/shotFusion";
import { carryOf } from "../lib/battingCharts";
import { wheelState } from "../lib/wheelState";
import { predictRuns } from "../lib/match";
import { shotHeight } from "../lib/shotHeight";
import { FIELD_PRESETS } from "../lib/field";
import { SHOT_CATALOG, DETECTABLE_SHOTS } from "../lib/shotCatalog";

const ShotFlight3D = lazy(() => import("./ShotFlight3D"));

const fin = Number.isFinite;

function Figure({ label, value, unit }) {
  return (
    <div className="sr-fig"><span>{label}</span><strong>{value}{value !== "–" && unit ? <small>{unit}</small> : null}</strong></div>
  );
}

/** The full shot list; bars show each shot's share for this ball. */
export function ShotList({ ball, onPick, busy }) {
  const [all, setAll] = useState(false);
  const board = shotBoard(ball);
  return (
    <section className="sr-list" aria-label="All shots">
      <header>
        <div>
          <h3>Shot list</h3>
          <p>{board.measured
            ? "Share of the match for this ball. Hover a greyed shot to see what is missing."
            : "Every shot the app can name. Shares appear once a hit is measured."}</p>
        </div>
        <span className="sr-count">{SHOT_CATALOG.length} shots · {DETECTABLE_SHOTS.length} detected</span>
      </header>
      <div className={`sr-families${all ? " is-all" : ""}`}>
        {board.families.map((g) => (
          <div key={g.family} className="sr-family">
            <h4>{g.family}</h4>
            <ul>
              {g.shots.map((s) => (
                <li key={s.id} className={`is-${s.state}`}
                  title={s.state === "blocked" ? `Needs ${s.needs.join(" and ")}` : s.state === "manual" ? "You name this one; it cannot be told from ball flight" : undefined}>
                  <span>{s.label}</span>
                  {s.state === "manual" ? <em>by hand</em> : <b>{board.measured && s.state !== "blocked" ? `${s.p < 1 ? "<1" : Math.round(s.p)}%` : "–"}</b>}
                  <i aria-hidden="true"><u style={{ width: `${Math.min(100, s.p)}%` }} /></i>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <footer>
        <button type="button" className="sr-more" onClick={() => setAll((v) => !v)} aria-expanded={all}>{all ? "Show fewer" : `Show all ${SHOT_CATALOG.length} shots`}</button>
        {onPick && ball && (
          <label>Wrong shot?
            <select value="" disabled={busy} onChange={(e) => e.target.value && onPick(e.target.value)} aria-label="Choose the right shot">
              <option value="">Choose the right one…</option>
              {board.families.map((g) => (
                <optgroup key={g.family} label={g.family}>{g.shots.map((s) => <option key={s.id}>{s.label}</option>)}</optgroup>
              ))}
            </select>
          </label>
        )}
      </footer>
    </section>
  );
}

/** One ball: shot name and figures, its wagon wheel, and the full shot list. */
export default function ShotReport({ ball, balls = [], hand = "right", ropeM, fieldKey, onFieldKey, powerplay, onPick, busy, pickNote }) {
  const [mode, setMode] = useState("3d");
  const play = useMemo(() => predictRuns(ball, { ropeM, fieldKey }), [ball, ropeM, fieldKey]);
  const height = shotHeight(ball, { ropeM });
  const state = wheelState(ball);
  const drawn = ["ok", "approx", "held"].includes(state.kind);
  const shot = drawn ? fuseShot(ball, ball.shotPrediction || null) : null;
  const m = shot?.measured;
  const d = shot?.detailed;
  const speed = ball?.exitSpeed ?? (ball?.side === "batting" ? ball?.speed : null) ?? m?.exit;
  const carry = ball ? carryOf(ball) : null;
  const num = (v, dp = 0) => (fin(v) ? v.toFixed(dp) : "–");
  // The held ball is not in the log, so it is added to the wheel here only.
  const others = balls.filter((b) => b.id !== ball?.id);
  const name = state.kind === "miss" ? "Play and miss" : state.kind === "empty" ? "No shot yet" : state.kind === "held" ? "Result held" : shot?.name || "Shot not measured";
  // How well one physical flight explains the ball's path in the picture.
  const errors = ball?.shotResult?.errors || ball?.runInput?.errors || null;
  const share = shot?.confirmed ? null : d?.confidence;
  return (
    <section className="sr" aria-label="Shot report">
      <div className="sr-top">
        <div className="sr-shot">
          <span className={`sr-badge is-${state.kind}`}>{{ ok: "Measured", approx: "Approximate", held: "Held", miss: "Missed", none: "Not measured", empty: "Waiting" }[state.kind]}</span>
          <h2>{name}</h2>
          <p className="sr-sub">{shot?.confirmed ? "Set by you" : d ? `${d.family}${d.close && d.alternatives[0] ? ` · could also be ${d.alternatives[0].label.toLowerCase()}` : ""}` : shot ? "From the video model only, not checked against the ball" : state.text}</p>
          {fin(share) && (
            <div className="sr-share"><i><u style={{ width: `${share}%` }} /></i><b>{Math.round(share)}% match</b></div>
          )}
          {d && !shot.confirmed && d.familyShare >= share + 8 && <p className="sr-family-share"><b>{Math.round(d.familyShare)}%</b> for the group: {d.family.toLowerCase()}</p>}
          {d?.alternatives?.length > 0 && !shot.confirmed && (
            <ul className="sr-alts">{d.alternatives.map((a) => <li key={a.id}><span>{a.label}</span><b>{Math.round(a.p)}%</b></li>)}</ul>
          )}
          <div className="sr-figs">
            <Figure label="Ball speed" value={num(ball?.pace?.kmh ?? (ball?.side !== "batting" ? ball?.speed : null))} unit=" km/h" />
            <Figure label="Length" value={num(ball?.lengthM, 1)} unit=" m" />
            <Figure label="Bat speed" value={num(ball?.batSpeed?.kmh ?? ball?.batterMove?.batKmh)} unit=" km/h" />
            <Figure label="Direction" value={m ? (Math.abs(m.angle) < 5 ? "Straight" : `${Math.abs(m.angle)}° ${m.angle > 0 ? "off" : "leg"}`) : "–"} />
            <Figure label="Launch" value={num(m?.launch)} unit="°" />
            <Figure label="Exit speed" value={num(speed)} unit=" km/h" />
            <Figure label="Carry" value={num(carry)} unit=" m" />
            <Figure label="Ground or air" value={height ? height.label : "–"} />
            <Figure label="Contact height" value={num(m?.contactH, 2)} unit=" m" />
          </div>
          {height && <p className="sr-note"><b>{height.label}{height.approx && height.kind !== "unknown" ? " (approximate)" : ""}.</b> {height.text}</p>}
          {errors && ball.shotFit && drawn && <p className="sr-note"><b>Flight check.</b> One flight fits the ball within {ball.shotFit.missPx} px for {ball.shotFit.seconds} s after contact. Runs allow for ±{Math.max(1, Math.round(Math.max(0.07, errors.speed) * speed || 0))} km/h and ±{Math.round(Math.max(ball.directionQuality?.ok === false ? 14 : 4, errors.angleDeg))}°.</p>}
          {d && <p className="sr-note">Based on {d.used.join(", ")}. {d.missing.length ? `Not measured: ${d.missing.join(", ")}. ` : ""}The match is how well the ball fits this shot, not a tested accuracy.</p>}
          {pickNote && <p className="sr-note" role="status">{pickNote}</p>}
          <div className="sr-runs">
            <div className="sr-runs-head">
              <div><span>{ball?.runs === -1 && ball.runsCorrected ? "Result, set by you" : ball?.runsCorrected ? "Runs, set by you" : "Predicted runs"}</span>
                <strong>{ball?.runsCorrected ? (ball.runs === -1 ? "Out" : ball.runs) : play ? play.runs : ball?.contact && state.kind !== "held" && fin(ball?.runs) && carry != null ? ball.runs : "–"}</strong></div>
              {onFieldKey && (
                <label>Field setup
                  <select value={fieldKey} onChange={(e) => onFieldKey(e.target.value)}>
                    {Object.entries(FIELD_PRESETS).map(([k, f]) => <option key={k} value={k}>{f.label}</option>)}
                  </select>
                </label>
              )}
            </div>
            {play && !ball.runsCorrected ? (<>
              <dl className="sr-xr">
                <div><dt>Expected runs</dt><dd>{play.expected.toFixed(1)}</dd></div>
                <div><dt>Boundary chance</dt><dd>{Math.round(play.boundaryChance * 100)}%</dd></div>
                <div><dt>Caught chance</dt><dd>{Math.round(play.catchChance * 100)}%</dd></div>
              </dl>
              <ul>{play.probs.map((p) => <li key={p.runs}><span>{p.runs === 0 ? "No run" : p.runs}</span><i><u style={{ width: `${p.p * 100}%` }} /></i><b>{Math.round(p.p * 100)}%</b></li>)}</ul>
              <p>{play.reason}.</p>
            </>) : <p>{ball?.runsCorrected ? "Your score is kept when the field changes." : state.kind === "miss" ? "No contact, so no runs off the bat." : state.kind === "held" ? "Held results are not scored." : ball && carry != null ? "This older ball kept its score but not its flight, so a new field does not change it." : ball ? "The carry was not measured, so runs cannot be predicted." : "Runs appear once a shot is measured."}</p>}
            <p className="is-muted">Fielders stand where the chosen setup puts them; they are not seen in the video. Runs are an estimate.</p>
          </div>
        </div>
        <div className="sr-wheel">
          <div className="sr-wheel-head">
            <h3>Wagon wheel</h3>
            <div className="sr-seg" role="group" aria-label="Wagon wheel view">
              {[["3d", "3D flight"], ["2d", "2D wheel"]].map(([k, l]) => <button key={k} type="button" aria-pressed={mode === k} onClick={() => setMode(k)}>{l}</button>)}
            </div>
          </div>
          {mode === "3d" ? (
            <Suspense fallback={<div className="sf3-stage"><p>Loading 3D…</p></div>}><ShotFlight3D ball={ball} hand={ball?.hand || hand} ropeM={ropeM} fieldKey={fieldKey} play={play} /></Suspense>
          ) : (<>
          <WagonField shots={drawn ? [...others, ball] : others} deliveries={[]} hand={ball?.hand || hand} ropeM={ropeM}
            fieldKey={fieldKey} powerplay={powerplay} focusId={ball ? ball.id : null} simple activeFielder={play?.stop?.name} />
          <p className="sr-note">Bowler’s end is at the bottom. {(ball?.hand || hand) === "left" ? "Left" : "Right"}-handed batter, {ropeM} m boundary.</p>
          </>)}
          <div className={`sr-state is-${state.kind}`} role="status"><b>{state.title}</b><span>{state.text}</span></div>
        </div>
      </div>
      <ShotList ball={ball} onPick={onPick} busy={busy} />
    </section>
  );
}
