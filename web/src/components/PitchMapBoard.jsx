import { useMemo, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { PITCH_W } from "../lib/pitch";
import { ballTotalRuns } from "../lib/liveBall";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const num = (v, d = 0) => (Number.isFinite(Number(v)) ? Number(v) : d);

const TOP = 50, S = 21, CX = 158, PANEL_W = 316, PANEL_H = 560;
const px = (x) => CX + x * S;
const py = (z) => TOP + clamp(z, 0, PITCH_M) * S;

const BANDS = [
  { key: "yorker", lo: 0, hi: 1.5, label: "Yorker", color: "#e5383b" },
  { key: "full", lo: 1.5, hi: 4, label: "Full", color: "#f4a261" },
  { key: "good", lo: 4, hi: 8, label: "Good", color: "#7bd389" },
  { key: "short", lo: 8, hi: 13, label: "Short", color: "#5da9e9" },
  { key: "bouncer", lo: 13, hi: PITCH_M, label: "Bouncer", color: "#b98cff" },
];

const dotColor = (ball) => {
  if (ball.wicket) return "#f8fafc";
  const runs = ballTotalRuns(ball);
  if (runs >= 4) return "#ffd166";
  if (runs > 0) return "#5da9e9";
  return "#e5383b";
};

const lengthKey = (ball) => {
  const m = ball.lengthM;
  return BANDS.find((b) => m >= b.lo && m < b.hi)?.key || "bouncer";
};

/** Pace or spin only when it was entered: a slow ball is not proof of spin. */
const typeOf = (ball) => ({ pace: "pace", spin: "spin" })[String(ball.bowlType || "").toLowerCase()] || "unknown";
const bounced = (ball) => Number.isFinite(ball.lengthM) && Number.isFinite(ball.bounce?.x);

function PitchPanel({ title, hand, balls, showAngle, showRelease }) {
  const overs = balls.map((b) => b.over).filter(Number.isFinite);
  return (
    <div className="pmb-panel">
      <div className="pmb-panel-head">
        <b>{title}</b>
        <span>off side on the right</span>
      </div>
      <svg viewBox={`0 0 ${PANEL_W} ${PANEL_H}`} className="pmb-svg" role="img" aria-label={`Pitch map for ${title}`}>
        <rect x="0" y="0" width={PANEL_W} height={PANEL_H} rx="12" fill="#0b1d17" />
        <rect x={px(-PITCH_W / 2) - 35} y={py(0) - 16} width={PITCH_W * S + 70} height={PITCH_M * S + 46} rx="8" fill="#17442d" />
        <rect x={px(-PITCH_W / 2)} y={py(0)} width={PITCH_W * S} height={PITCH_M * S} fill="#c9a97a" stroke="#f2dfbb" strokeWidth="1.5" />
        {BANDS.map((b) => (
          <g key={b.key}>
            <rect x={px(-PITCH_W / 2)} y={py(b.lo)} width={PITCH_W * S} height={(b.hi - b.lo) * S}
              fill={b.color} opacity=".085" />
            <line x1={px(-PITCH_W / 2)} x2={px(PITCH_W / 2)} y1={py(b.lo)} y2={py(b.lo)}
              stroke={b.color} strokeOpacity=".45" strokeDasharray="4 4" />
            <text x={px(PITCH_W / 2) + 7} y={py(b.lo) + (b.hi - b.lo) * S / 2 + 4}
              className="pmb-band" fill={b.color}>{b.label}</text>
          </g>
        ))}
        {[2, 4, 6, 8, 10.06].map((z) => (
          <g key={z}>
            <line x1={px(-PITCH_W / 2) - 5} x2={px(PITCH_W / 2) + 5} y1={py(z)} y2={py(z)}
              stroke="#f5ead2" strokeOpacity=".55" strokeDasharray="2 5" />
            <text x={px(-PITCH_W / 2) - 9} y={py(z) + 4} textAnchor="end" className="pmb-tick">
              {z === 10.06 ? "Halfway" : `${z} m`}
            </text>
          </g>
        ))}
        <line x1={px(-1.22)} x2={px(1.22)} y1={py(0)} y2={py(0)} stroke="#fffdf0" strokeWidth="2.5" />
        <line x1={px(-1.22)} x2={px(1.22)} y1={py(1.22)} y2={py(1.22)} stroke="#fffdf0" strokeWidth="1.6" />
        {[-.1143, 0, .1143].map((x) => (
          <line key={x} x1={px(x)} x2={px(x)} y1={py(0) - 7} y2={py(0) + 1} stroke="#fffdf0" strokeWidth="2" />
        ))}
        <text x={px(PITCH_W / 2) + 8} y={py(0) - 6} className="pmb-side">OFF</text>
        <text x={px(-PITCH_W / 2) - 8} y={py(0) - 6} textAnchor="end" className="pmb-side">LEG</text>
        <text x={CX} y={py(0) - 22} textAnchor="middle" className="pmb-end">BATTER · STUMPS</text>
        <text x={CX} y={py(PITCH_M) + 30} textAnchor="middle" className="pmb-end dim">BOWLER · RELEASE</text>

        {balls.map((ball, i) => {
          const bx = num(ball.bounce?.x);
          const bz = num(ball.bounce?.z, num(ball.lengthM, 5));
          const color = dotColor(ball);
          const rx = showRelease ? num(ball.release?.x, bx) : bx;
          const rz = showRelease ? num(ball.release?.z, PITCH_M) : bz;
          return (
            <g key={ball.id ?? `${i}-${bx}-${bz}`} className="pmb-delivery">
              {showAngle && (
                <line x1={px(rx)} y1={py(rz)} x2={px(bx)} y2={py(bz)}
                  stroke={color} strokeOpacity=".52" strokeWidth="1.5" strokeDasharray="5 4"
                  markerEnd={`url(#pmb-arrow-${hand})`} />
              )}
              {showRelease && <circle cx={px(rx)} cy={py(rz)} r="2.5" fill={color} opacity=".7" />}
              <circle cx={px(bx)} cy={py(bz)} r={ball.wicket ? 6.5 : 5.4} fill={color}
                stroke={ball.wicket ? "#ffd166" : "#07140e"} strokeWidth={ball.wicket ? 2.2 : 1.2}>
                <title>{`Ball ${ball.ball ?? i + 1} · ${ball.lengthLabel || ""} · ${ball.lineLabel || ""} · ${ball.wicket ? "WICKET" : `${ballTotalRuns(ball)} runs`}`}</title>
              </circle>
            </g>
          );
        })}
        <defs>
          <marker id={`pmb-arrow-${hand}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#eaf2f7" />
          </marker>
        </defs>
        <text x={PANEL_W / 2} y={PANEL_H - 10} textAnchor="middle" className="pmb-count">
          {balls.length} {balls.length === 1 ? "ball" : "balls"}{balls.length ? ` · ${overs.filter((o) => o === Math.max(...overs)).length} in over ${Math.max(...overs)}` : ""}
        </text>
      </svg>
    </div>
  );
}

/** Broadcast-style pitch maps, one for each batting hand that faced a ball. */
export default function PitchMapBoard({ balls = [], hand = "right", className = "" }) {
  const [bowler, setBowler] = useState("all");
  const [overFrom, setOverFrom] = useState(1);
  const [overTo, setOverTo] = useState(99);
  const [kind, setKind] = useState("all");
  const [line, setLine] = useState("all");
  const [length, setLength] = useState("all");
  const [showAngle, setShowAngle] = useState(true);
  const [showRelease, setShowRelease] = useState(true);

  const bowlers = useMemo(() => [...new Set(balls.map((b) => b.bowler).filter(Boolean))], [balls]);
  const filtered = useMemo(() => balls.filter((b) => {
    if (bowler !== "all" && b.bowler !== bowler) return false;
    if (num(b.over, 1) < overFrom || num(b.over, 1) > overTo) return false;
    if (kind !== "all" && typeOf(b) !== kind) return false;
    if (line !== "all" && (b.lineSide || "unknown") !== line) return false;
    if (length !== "all" && lengthKey(b) !== length) return false;
    return true;
  }), [balls, bowler, overFrom, overTo, kind, line, length]);

  const seen = filtered.filter(bounced);
  const handOf = (b) => b.hand || hand;
  const hands = ["right", "left"].filter((h) => balls.some((b) => handOf(b) === h));
  const unseen = filtered.length - seen.length;

  return (
    <section className={`pmb ${className}`} aria-label="Pitch map and filters">
      <div className="pmb-head">
        <div>
          <h3>Pitch map</h3>
          <p>Where each ball bounced, and the line it came from.</p>
        </div>
        <div className="pmb-legend">
          <span><i style={{ background: "#e5383b" }} />Dot</span>
          <span><i style={{ background: "#5da9e9" }} />1–3</span>
          <span><i style={{ background: "#ffd166" }} />Boundary</span>
          <span><i style={{ background: "#f8fafc" }} />Wicket</span>
        </div>
      </div>

      <div className="pmb-filters">
        <label>Bowler
          <select value={bowler} onChange={(e) => setBowler(e.target.value)}>
            <option value="all">All bowlers</option>
            {bowlers.map((b) => <option key={b}>{b}</option>)}
          </select>
        </label>
        <label>Overs
          <span className="pmb-range">
            <input type="number" aria-label="From over" min="1" max="50" value={overFrom} onChange={(e) => setOverFrom(clamp(+e.target.value || 1, 1, 50))} />
            <b>–</b>
            <input type="number" aria-label="To over" min="1" max="50" value={overTo > 50 ? 50 : overTo} onChange={(e) => setOverTo(clamp(+e.target.value || 50, 1, 50))} />
          </span>
        </label>
        <label>Type
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="all">Any type</option><option value="pace">Pace</option><option value="spin">Spin</option><option value="unknown">Not entered</option>
          </select>
        </label>
        <label>Line
          <select value={line} onChange={(e) => setLine(e.target.value)}>
            <option value="all">Any line</option><option value="off">Off</option><option value="middle">Middle</option><option value="leg">Leg</option><option value="unknown">Unknown</option>
          </select>
        </label>
        <label>Length
          <select value={length} onChange={(e) => setLength(e.target.value)}>
            <option value="all">Any length</option>{BANDS.map((b) => <option key={b.key} value={b.key}>{b.label}</option>)}
          </select>
        </label>
        <label className="pmb-toggle"><input type="checkbox" checked={showAngle} onChange={(e) => setShowAngle(e.target.checked)} />Ball path</label>
        <label className="pmb-toggle"><input type="checkbox" checked={showRelease} onChange={(e) => setShowRelease(e.target.checked)} />Release point</label>
      </div>

      <div className={`pmb-panels${hands.length < 2 ? " one" : ""}`}>
        {(hands.length ? hands : [hand]).map((h) => (
          <PitchPanel key={h} title={h === "left" ? "Left-hand batter" : "Right-hand batter"} hand={h}
            balls={seen.filter((b) => handOf(b) === h)} showAngle={showAngle} showRelease={showRelease} />
        ))}
      </div>
      <p className="pmb-foot">{seen.length} of {balls.length} {balls.length === 1 ? "ball" : "balls"} shown.{unseen > 0 ? ` ${unseen} ${unseen === 1 ? "has" : "have"} no line and length, so ${unseen === 1 ? "it is" : "they are"} not on the map.` : ""}</p>
    </section>
  );
}
