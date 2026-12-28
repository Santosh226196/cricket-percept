import { useEffect, useMemo, useRef, useState } from "react";
import { umpireCalls } from "../lib/umpire";
import { creaseAt, pitchCalibration } from "../lib/crease";
import { biomechanics } from "../lib/biomech";
import { ballFigures, figureCount } from "../lib/ballFigures";
import { predictRuns } from "../lib/match";
import { PITCH_M, STUMP_W } from "../lib/cricketMath";
import { HALF_PITCH_W } from "../lib/pitch";
import { batFlow } from "../lib/batFlow";
import BatFlow from "./BatFlow";
import { useWidth } from "./MatchGraphs";

const fin = Number.isFinite;
const pct = (v) => `${Math.round(v * 100)}%`;
const MARK = { ok: "✓", bad: "!", warn: "?", note: "i", off: "–" };
const APPLY = { W: "Give out", Wide: "Score as wide", "No-ball": "Score as no-ball", Bye: "Score a bye", "Leg-bye": "Score a leg bye" };

/* ── Umpire's view ── */
function Umpire({ calls, onApply, applied }) {
  if (!calls) return null;
  return (
    <section id="rp-umpire" className="br-card br-ump" aria-labelledby="br-ump-h">
      <header><div><h3 id="br-ump-h">Umpire’s view</h3><p>{calls.headline}</p></div></header>
      <ul>
        {calls.calls.map((c) => (
          <li key={c.id} className={`is-${c.tone}`}>
            <i aria-hidden="true">{MARK[c.tone]}</i>
            <div>
              <p><span>{c.label}</span><strong>{c.verdict}</strong></p>
              <small>{c.reason}</small>
            </div>
            <div className="br-ump-end">
              {c.confidence != null && <b title="How sure the app is, not a tested accuracy">{pct(c.confidence)} sure</b>}
              {onApply && c.apply && (applied === c.apply ? <em>Scored</em> : <button type="button" onClick={() => onApply(c.apply)}>{APPLY[c.apply]}</button>)}
            </div>
          </li>
        ))}
      </ul>
      <p className="br-foot">Suggestions from one camera. The score changes only when you press a button.</p>
    </section>
  );
}

/* ── Crease and pitch map ── */
const S = 24, PAD_Y = 50, W = 176;                 // px per metre along the pitch, margins, width
const X = 34;                                      // px per metre across, so the line of the ball can be read
const Y = (z) => PAD_Y + z * S;
function PitchMap({ ball, striker, bowler, hand }) {
  const mid = W / 2, sx = (xr) => mid + (hand === "left" ? 1 : -1) * xr * X;    // off side on the left for a right-hander, as filmed
  const H = PITCH_M * S + PAD_Y * 2, half = HALF_PITCH_W * X;
  const b = ball?.angles?.bowl, drop = b?.points?.bounce, rel = b?.points?.release, end = b?.impact || b?.crease;
  const line = [rel, drop, end].filter((p) => p && fin(p.xr) && fin(p.z) && Math.abs(p.xr) < 2.2 && p.z > -1 && p.z <= PITCH_M + 1);
  const crease = (c, z) => (
    <g className={`br-crease is-${c.status}`}>
      <line x1={mid - half - 10} x2={mid + half + 10} y1={Y(z)} y2={Y(z)} />
      <title>{`${c.end === "striker" ? "Batter's" : "Bowler's"} crease: ${c.label}`}</title>
    </g>
  );
  return (
    <svg className="br-pitch" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Pitch from above. Batter's crease ${striker.label.toLowerCase()}, bowler's crease ${bowler.label.toLowerCase()}${drop ? `, ball pitched ${drop.z.toFixed(1)} m from the stumps` : ""}`}>
      <rect x={mid - half} y={Y(0) - 24} width={half * 2} height={PITCH_M * S + 48} rx="3" className="br-turf" />
      <rect x={mid - (STUMP_W + 0.02) * X} y={Y(0)} width={(STUMP_W + 0.02) * 2 * X} height={PITCH_M * S} className="br-lane" />
      {crease(striker, 1.22)}{crease(bowler, PITCH_M - 1.22)}
      {[0, PITCH_M].map((z) => [-STUMP_W, 0, STUMP_W].map((x) => <circle key={`${z}${x}`} cx={mid + x * X} cy={Y(z)} r="2.4" className="br-stump" />))}
      {line.length > 1 && <polyline points={line.map((p) => `${sx(p.xr)},${Y(p.z)}`).join(" ")} className="br-path" />}
      {drop && fin(drop.xr) && <circle cx={sx(drop.xr)} cy={Y(drop.z)} r="6" className="br-drop"><title>{`Pitched ${drop.z.toFixed(1)} m from the stumps`}</title></circle>}
      {end && fin(end.xr) && fin(end.z) && <circle cx={sx(end.xr)} cy={Y(end.z)} r="4" className="br-meet"><title>Where the ball met or passed the batter</title></circle>}
      <text x={mid} y="13" textAnchor="middle">Batter</text>
      <text x={mid} y={H - 5} textAnchor="middle">Bowler</text>
    </svg>
  );
}

function End({ c, title }) {
  return (
    <div className="br-end">
      <p><strong>{title}</strong><span className={`br-chip is-${c.tone}`}>{c.label}</span>{c.confidence > 0 && <b>{pct(c.confidence)} sure</b>}</p>
      <p className="br-say">{c.say}</p>
      <ul>{c.evidence.map((e) => <li key={e}>{e}</li>)}</ul>
    </div>
  );
}

function Crease({ ball, hand }) {
  const striker = creaseAt(ball?.crease, "striker"), bowler = creaseAt(ball?.crease, "bowler");
  const cal = pitchCalibration(ball?.crease);
  return (
    <section id="rp-crease" className="br-card br-creases" aria-labelledby="br-cr-h">
      <header><div><h3 id="br-cr-h">Crease and pitch</h3><p>{cal ? cal.label : "The pitch could not be measured from this clip"}</p></div></header>
      <div className="br-cr-body">
        <PitchMap ball={ball} striker={striker} bowler={bowler} hand={hand} />
        <div className="br-cr-info">
          <End c={striker} title="Batter’s crease" />
          <End c={bowler} title="Bowler’s crease" />
          {cal && (
            <dl className="br-cal">
              <div><dt>Camera to batter’s stumps</dt><dd>{cal.farM.toFixed(1)} m{fin(cal.errorM) ? <small> ±{cal.errorM.toFixed(1)}</small> : null}</dd></div>
              {fin(cal.pitchM) && <div><dt>Between the stumps</dt><dd>{cal.pitchM.toFixed(1)} m</dd></div>}
              {fin(cal.heightM) && <div><dt>Camera height</dt><dd>{cal.heightM.toFixed(2)} m</dd></div>}
            </dl>
          )}
          <p className="br-key"><span><i className="is-detected" />Seen</span><span><i className="is-reconstructed" />Partly seen</span><span><i className="is-estimated" />Estimated</span></p>
        </div>
      </div>
    </section>
  );
}

/* ── Bat and body ── */
/** Height of the bat through the swing: one line, one moment marked. */
function LiftChart({ bio }) {
  const [at, setAt] = useState(null);
  const [ref, w] = useWidth(420);
  const rows = bio.series.filter((p) => fin(p.up));
  if (rows.length < 8) return null;
  const h = 176, l = 44, r = 10, t = 12, b = 26, lo = rows[0].ms, hi = rows[rows.length - 1].ms;
  const x = (ms) => l + ((ms - lo) / (hi - lo)) * (w - l - r), y = (v) => t + ((90 - v) / 180) * (h - t - b);
  const cur = at != null ? rows[at] : null;
  // The line stops where the video did not show the bat.
  const runs = rows.reduce((all, p, i) => { if (i && p.ms - rows[i - 1].ms <= 45) all[all.length - 1].push(p); else all.push([p]); return all; }, []);
  const near = (e) => { const q = e.currentTarget.getBoundingClientRect(), ms = lo + ((((e.clientX - q.left) / q.width) * w - l) / (w - l - r)) * (hi - lo); setAt(rows.reduce((k, p, i) => (Math.abs(p.ms - ms) < Math.abs(rows[k].ms - ms) ? i : k), 0)); };
  return (
    <figure className="br-lift" ref={ref}>
      <figcaption>Bat angle {cur ? <b>{cur.up}° at {cur.ms} ms</b> : <span>through the swing</span>}</figcaption>
      <svg width={w} height={h} tabIndex={0} role="img" aria-label="Bat angle through the swing, up is above level" onPointerMove={near} onPointerLeave={() => setAt(null)}
        onKeyDown={(e) => { const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (s) { e.preventDefault(); setAt((v) => Math.max(0, Math.min(rows.length - 1, (v ?? 0) + s))); } }}>
        {[[90, "Up"], [0, "Level"], [-90, "Down"]].map(([v, name]) => <g key={v}><line x1={l} x2={w - r} y1={y(v)} y2={y(v)} className={v ? "mg-grid" : "mg-base"} /><text x={l - 6} y={y(v) + 4} textAnchor="end">{name}</text></g>)}
        <line x1={x(0)} x2={x(0)} y1={t} y2={h - b} className="mg-ref" />
        <text x={x(0)} y={h - 8} textAnchor="middle" className="is-strong">{bio.missed ? "Ball passes" : "Contact"}</text>
        {x(0) - l > 100 && <text x={l} y={h - 8}>{lo} ms</text>}{w - r - x(0) > 90 && <text x={w - r} y={h - 8} textAnchor="end">+{hi} ms</text>}
        {runs.map((run) => run.length > 1 ? <polyline key={run[0].ms} points={run.map((p) => `${x(p.ms)},${y(p.up)}`).join(" ")} className="br-line" /> : <circle key={run[0].ms} cx={x(run[0].ms)} cy={y(run[0].up)} r="2" className="br-dot" />)}
        {cur && <circle cx={x(cur.ms)} cy={y(cur.up)} r="4.5" className="br-dot" />}
      </svg>
    </figure>
  );
}

function Movement({ bio, flow }) {
  return (
    <section id="rp-move" className="br-card br-move" aria-labelledby="br-mv-h">
      <header><div><h3 id="br-mv-h">Bat and body movement</h3><p>{bio ? `Seen from the bowler’s end · ${pct(bio.confidence)} sure` : "The batter was not followed closely enough in this clip"}</p></div></header>
      {bio && (
        <div className="br-mv-body">
          {flow ? <BatFlow flow={flow} /> : <p className="bf-none">The bat was not seen clearly enough in this video to draw its path.</p>}
          <div>
            <div className="br-speed"><span>{bio.missed ? "Bat speed as the ball passed" : "Bat speed at the ball"}</span>
              <strong>{bio.bat.kmh ?? "–"}{bio.bat.kmh != null && <small> km/h</small>}</strong>
              <em>{bio.bat.kmh != null ? `${bio.bat.highKmh > 2 * bio.bat.lowKmh ? "Rough estimate" : "Estimate"}, between ${bio.bat.lowKmh} and ${bio.bat.highKmh}` : bio.bat.agrees === false ? `Not measured: the bat was seen too little around the ball. The ball left so fast that it needs at least ${bio.bat.needKmh} km/h` : "The bat was hidden or blurred around the ball"}</em></div>
            <LiftChart bio={bio} />
            {bio.notes.length > 0 && <ul className="br-notes">{bio.notes.map((q) => <li key={q.text} className={`is-${q.tone}`}>{q.text}</li>)}</ul>}
          </div>
        </div>
      )}
      {bio && <p className="br-foot">{bio.limits}</p>}
    </section>
  );
}

/* ── Every figure ── */
function Figures({ groups }) {
  const { known, total } = figureCount(groups);
  // On a phone the list is six screens long: folded until it is wanted.
  const [open, setOpen] = useState(() => typeof window === "undefined" || window.innerWidth > 700);
  return (
    <details id="rp-figs" className="br-card br-figs" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary><h3>All figures</h3><p>{known} of {total} could be read from this ball</p></summary>
      <div className="br-fig-grid">
        {groups.map((g) => (
          <div key={g.id}>
            <h4>{g.title}</h4>
            <dl>
              {g.rows.map((r) => (
                <div key={r.label} className={`is-${r.kind}`}>
                  <dt>{r.label}{r.note && <small>{r.note}</small>}</dt>
                  <dd>{r.value == null ? "Not measured" : <>{r.kind === "estimate" && <abbr title="Worked out, not read directly">~</abbr>}{r.value}{r.unit}</>}</dd>
                </div>
              ))}
            </dl>
          </div>
        ))}
      </div>
      <p className="br-foot">~ marks a figure worked out from others rather than read directly.</p>
    </details>
  );
}

/** Everything known about one ball beyond the shot itself. */
export default function BallReport({ ball, hand = "right", ropeM, fieldKey, onApply }) {
  const own = ball?.hand || hand;
  const calls = useMemo(() => umpireCalls(ball), [ball]);
  const bio = useMemo(() => (ball ? biomechanics(ball, { hand: own }) : null), [ball, own]);
  const flow = useMemo(() => batFlow(ball), [ball]);
  const play = useMemo(() => (ball?.contact ? predictRuns(ball, { ropeM, fieldKey }) : null), [ball, ropeM, fieldKey]);
  const groups = useMemo(() => ballFigures(ball, bio, { runs: play }), [ball, bio, play]);
  if (!ball || ball.id === "none" || ball.manual || !calls) return null;
  const applied = ball.runs === -1 ? "W" : ball.extraType || null;
  return (
    <section className="br" aria-label="Ball report">
      <Umpire calls={calls} onApply={onApply} applied={applied} />
      <Crease ball={ball} hand={own} />
      <Movement bio={bio} flow={flow} />
      <Figures groups={groups} />
    </section>
  );
}
