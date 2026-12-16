import { useMemo, useRef, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { getField } from "../lib/field";
import { WAGON_ZONES, runsFromShot } from "../lib/match";
import "./WagonField.css";

/* angle convention: 0 = straight toward the bowler, + = off side.
   Field positions come from lib/field.js in real metres from the striker. */

const SHOT_ZONES = [
  { key: "Straight", angle: 0, radius: 0.80 },
  { key: "Off drive", angle: 16, radius: 0.76 },
  { key: "Cover", angle: 44, radius: 0.74 },
  { key: "Square cut", angle: 80, radius: 0.68 },
  { key: "Late cut", angle: 116, radius: 0.66 },
  { key: "Leg glance", angle: -62, radius: 0.68 },
  { key: "Pull / hook", angle: -104, radius: 0.68 },
  { key: "On drive", angle: -16, radius: 0.76 },
];

const RUN_STYLE = {
  0: { color: "#94a3b8", label: "Dot" },
  1: { color: "#8b5cf6", label: "1" },
  2: { color: "#a16207", label: "2" },
  3: { color: "#eab308", label: "3" },
  4: { color: "#f8fafc", label: "4" },
  5: { color: "#2563eb", label: "5" },
  6: { color: "#ef4444", label: "6" },
};

const CX = 320;
const CY = 350;
const R = 255;
const VIEW_W = 640;
const VIEW_H = 724;
const rad = (deg) => (deg * Math.PI) / 180;
const norm = (a) => {
  let x = a % 360;
  if (x > 180) x -= 360;
  if (x < -180) x += 360;
  return x;
};
const sideSign = (hand) => (hand === "left" ? 1 : -1);

function point(angle, distance, origin = { x: CX, y: CY }, hand = "right") {
  const a = rad(angle);
  const s = sideSign(hand);
  return {
    x: origin.x + s * Math.sin(a) * distance * R,
    y: origin.y + Math.cos(a) * distance * R,
  };
}

/** Distance along a ray from the striker to the boundary (circle centred on the ground). */
function boundaryDistance(angle, striker, hand) {
  const a = rad(angle);
  const dx = sideSign(hand) * Math.sin(a);
  const dy = Math.cos(a);
  const ox = striker.x - CX;
  const oy = striker.y - CY;
  const b = 2 * (ox * dx + oy * dy);
  const c = ox * ox + oy * oy - R * R;
  return (-b + Math.sqrt(Math.max(0, b * b - 4 * c))) / 2;
}

function shotPoint(angle, fraction, striker, hand) {
  const t = boundaryDistance(angle, striker, hand) * fraction;
  const a = rad(angle);
  return {
    x: striker.x + sideSign(hand) * Math.sin(a) * t,
    y: striker.y + Math.cos(a) * t,
  };
}

function starPath(x, y) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const r = i % 2 === 0 ? 8 : 3.4;
    pts.push(`${(x + Math.cos(a) * r).toFixed(1)} ${(y + Math.sin(a) * r).toFixed(1)}`);
  }
  return `M ${pts.join(" L ")} Z`;
}

/** Clean TV wagon wheel + fielding map. Pure SVG data view. */
export default function WagonField({
  shots = [], deliveries = [], hand = "right", ropeM = 65, fieldKey = "attacking",
  powerplay = false, selectedId = null,
}) {
  const [showFielders, setShowFielders] = useState(true);
  const [showLines, setShowLines] = useState(true);
  const [showZones, setShowZones] = useState(false);
  const [runFilter, setRunFilter] = useState("all");
  const [tip, setTip] = useState(null);
  const svgRef = useRef(null);

  const pitchPx = Math.min(112, Math.max(74, (PITCH_M / ropeM) * R));
  const striker = { x: CX, y: CY - pitchPx / 2 };
  const bowler = { x: CX, y: CY + pitchPx / 2 };

  const allShots = useMemo(() => {
    const src = Array.isArray(shots) && shots.length ? shots : deliveries || [];
    return src.filter(Boolean).map((s, i) => {
      const angle = Number.isFinite(s.angleDeg)
        ? s.angleDeg
        : Number.isFinite(s.angle)
          ? s.angle
          : Number.isFinite(s.direction?.angleDeg)
            ? s.direction.angleDeg
            : null;
      if (angle == null) return null;
      const runs = Number.isFinite(s.runs) ? s.runs : runsFromShot(s);
      const carry = Number.isFinite(s.carry)
        ? s.carry
        : Number.isFinite(s.distance)
          ? s.distance
          : Number.isFinite(s.shotResult?.distance)
            ? s.shotResult.distance
            : 0;
      const a = norm(angle);
      const zone = WAGON_ZONES.find((z) => a >= z.lo && a < z.hi)?.key || "Other";
      return {
        id: s.id ?? i,
        // Bat direction from the player tracker (approximate; see batDirection).
        tracked: Number.isFinite(s.trackedBat?.angleDeg) ? s.trackedBat.angleDeg : null,
        angle,
        runs,
        carry,
        zone,
        shot: s.shot || s.label || "Shot",
        height: s.height || s.shot?.height ||
          (s.shotResult?.launchAngle >= 10 || s.launchAngle >= 10 ? "air" : "ground"),
        end: shotPoint(
          angle,
          runs >= 6 ? 1.035 : runs === 4 ? 0.995 : Math.min(0.94, 0.12 + (carry / ropeM) * 0.82),
          striker,
          hand
        ),
      };
    }).filter(Boolean);
  }, [shots, deliveries, hand, ropeM]);

  const filtered = useMemo(() => allShots.filter((s) => {
    if (runFilter !== "all" && String(s.runs) !== runFilter) return false;
    return true;
  }), [allShots, runFilter]);

  const summary = useMemo(() => {
    const out = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, runs: 0, bf: 0 };
    // Prefer the delivery log so dot balls and extras are counted in the
    // batter card even when there is no shot line to draw.
    const rows = Array.isArray(deliveries) && deliveries.length
      ? deliveries.filter((d) => d && d.legalBall !== false)
      : allShots;
    rows.forEach((d) => {
      const raw = Number.isFinite(d.batterRuns) ? d.batterRuns : d.runs;
      const r = Number.isFinite(raw) ? Math.max(0, raw) : 0;
      if (r in out) out[r] += 1;
      out.runs += r;
      out.bf += 1;
    });
    return out;
  }, [allShots, deliveries]);

  const strikeRate = summary.bf ? ((summary.runs / summary.bf) * 100).toFixed(1) : "0.0";
  const boundaries = summary[4] + summary[6];
  const control = summary.bf ? Math.round(((summary.bf - summary[0]) / summary.bf) * 100) : 0;
  // The legend counts drawn shot lines only, so each chip matches what the
  // filter actually shows. The batter card still counts every delivery.
  const runCounts = useMemo(() => {
    const out = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 };
    allShots.forEach((s) => { if (s.runs in out) out[s.runs] += 1; });
    return out;
  }, [allShots]);
  const legendRuns = [0, 1, 2, 3, 4, 5, 6].filter((r) => runCounts[r] > 0);
  const field = getField(fieldKey);
  // A powerplay field may only have two fielders outside the 30-yard circle.
  const outside = field.fielders.filter((f) => f.role !== "keeper" && f.role !== "bowler" && f.distance > 27.43).length;
  const ppViolation = powerplay && outside > 2;
  const latestShot = filtered[filtered.length - 1] || null;

  const showTip = (lines, p) => {
    const box = svgRef.current?.getBoundingClientRect();
    if (!box) return;
    setTip({
      x: box.left + (p.x / VIEW_W) * box.width,
      y: box.top + (p.y / VIEW_H) * box.height,
      lines,
    });
  };

  const offLeft = hand !== "left";
  const offLabel = offLeft
    ? { x: CX - R * 0.72, y: CY + R * 0.70 }
    : { x: CX + R * 0.72, y: CY + R * 0.70 };
  const legLabel = offLeft
    ? { x: CX + R * 0.72, y: CY + R * 0.70 }
    : { x: CX - R * 0.72, y: CY + R * 0.70 };

  return (
    <div className="wf">
      <div className="wf-batcard">
        <div className="wf-bat-title">Wagon wheel <span>{hand === "left" ? "LHB" : "RHB"}</span></div>
        <div><b>{summary.runs}</b><span>Runs</span></div>
        <div><b>{summary.bf}</b><span>Balls</span></div>
        <div><b>{strikeRate}</b><span>SR</span></div>
        <div><b>{boundaries}</b><span>4s+6s</span></div>
        <div><b>{control}%</b><span>Control</span></div>
      </div>

      <div className="wf-bar">
        <span className="wf-fieldname">{field.short} field</span>
        {powerplay && (
          <span className={`wf-pp${ppViolation ? " bad" : ""}`}>
            Powerplay · {outside} outside{ppViolation ? " · violation" : ""}
          </span>
        )}
        <div className="wf-toggles">
          <label className="wf-check"><input type="checkbox" checked={showLines} onChange={(e) => setShowLines(e.target.checked)} />Shots</label>
          <label className="wf-check"><input type="checkbox" checked={showFielders} onChange={(e) => setShowFielders(e.target.checked)} />Fielders</label>
          <label className="wf-check"><input type="checkbox" checked={showZones} onChange={(e) => setShowZones(e.target.checked)} />Zones</label>
        </div>
      </div>

      <div className="wf-stage">
        <svg ref={svgRef} viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} className="wf-svg" role="img" aria-label="Cricket wagon wheel and fielding map">
          <defs>
            <radialGradient id="wf-grass" cx="50%" cy="46%" r="72%">
              <stop offset="0%" stopColor="#3b9b55" />
              <stop offset="100%" stopColor="#1e5f34" />
            </radialGradient>
            <pattern id="wf-stripes" width="30" height="30" patternUnits="userSpaceOnUse" patternTransform="rotate(9)">
              <rect width="15" height="30" fill="#3a9b54" />
              <rect x="15" width="15" height="30" fill="#2d8246" />
            </pattern>
          </defs>

          <circle cx={CX} cy={CY} r={R + 22} fill="#0b2717" />
          <circle cx={CX} cy={CY} r={R + 8} fill="#eef2f5" />
          <circle cx={CX} cy={CY} r={R} fill="url(#wf-grass)" />
          <circle cx={CX} cy={CY} r={R} fill="url(#wf-stripes)" opacity="0.34" />
          <circle cx={CX} cy={CY} r={R * 0.42} fill="none" stroke="#e5e7eb" strokeOpacity="0.7" strokeWidth="2" strokeDasharray="7 6" />
          <circle cx={CX} cy={CY} r={R * 0.21} fill="none" stroke="#d1d5db" strokeOpacity="0.55" strokeWidth="1.4" strokeDasharray="2 5" />

          <text x={offLabel.x} y={offLabel.y} textAnchor="middle" className="wf-side">Off side</text>
          <text x={legLabel.x} y={legLabel.y} textAnchor="middle" className="wf-side">On (Leg) side</text>

          <rect x={CX - 12} y={striker.y} width="24" height={pitchPx} rx="2" fill="#c69a63" stroke="#744b2a" strokeWidth="1.5" />
          <rect x={CX - 16} y={striker.y - 5} width="32" height="5" fill="#fef3c7" />
          <rect x={CX - 16} y={bowler.y} width="32" height="5" fill="#fef3c7" />

          {showZones && SHOT_ZONES.map((z) => {
            const a = point(z.angle, 0.17, striker, hand);
            const b = point(z.angle, z.radius, striker, hand);
            const t = point(z.angle, z.radius + 0.07, striker, hand);
            return (
              <g key={z.key}>
                <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} className="wf-region-line" />
                <text x={t.x} y={t.y} className="wf-region-label" textAnchor="middle">{z.key}</text>
              </g>
            );
          })}

          {showFielders && field.fielders.map((f, i) => {
            const boundaryM = boundaryDistance(f.angle, striker, hand) * (ropeM / R);
            const fraction = Math.max(.02, Math.min(.98, f.distance / Math.max(1, boundaryM)));
            const p = shotPoint(f.angle, fraction, striker, hand);
            const anchor = p.x > CX ? "start" : "end";
            const staff = f.role === "keeper" || f.role === "bowler";
            const fill = staff ? "#b91c1c" : f.role === "close" ? "#d97706" : "#dc2626";
            return (
              <g key={`${f.name}-${i}`} tabIndex={0} className="wf-fielder"
                 style={{ transform: `translate(${p.x}px, ${p.y}px)` }}
                 onMouseEnter={() => showTip([f.name, `${f.distance.toFixed(0)} m from batter`], p)}
                 onMouseLeave={() => setTip(null)}
                 onFocus={() => showTip([f.name, `${f.distance.toFixed(0)} m from batter`], p)}
                 onBlur={() => setTip(null)}>
                <circle r={staff ? 6.5 : 5.2} fill={fill} stroke="#fff" strokeWidth="1.2" />
                <text x={anchor === "start" ? 8 : -8} y="3" className="wf-field-label" textAnchor={anchor}>{f.name}</text>
              </g>
            );
          })}

          <g tabIndex={0}
             onMouseEnter={() => showTip(["Striker", hand === "left" ? "left hand" : "right hand"], striker)}
             onMouseLeave={() => setTip(null)}>
            <path d={starPath(striker.x, striker.y)} fill="#1d4ed8" stroke="#fff" strokeWidth="1" />
            <text x={striker.x + 11} y={striker.y - 6} className="wf-player-label">Striker</text>
          </g>
          <circle cx={CX + 28} cy={bowler.y} r="5" fill="#bfdbfe" stroke="#1e3a8a" />
          <text x={CX + 38} y={bowler.y + 4} className="wf-player-label">Non-striker</text>

          {showLines && filtered.map((s, i) => {
            const style = RUN_STYLE[s.runs] || RUN_STYLE[0];
            const p = s.end;
            const selected = selectedId != null && s.id === selectedId;
            const latest = selectedId == null && i === filtered.length - 1;
            const hi = selected || latest;
            return (
              <g key={`${s.id}-${i}`} className={`wf-shot${hi ? " hi" : ""}`}
                 style={{ animationDelay: `${Math.min(i * 40, 640)}ms` }}
                 onMouseEnter={() => showTip([s.shot, `${s.runs} run${s.runs === 1 ? "" : "s"}`, `${Math.round(s.carry)} m`, s.zone], p)}
                 onMouseLeave={() => setTip(null)}>
                <line pathLength="1" x1={striker.x} y1={striker.y} x2={p.x} y2={p.y}
                      stroke={style.color} strokeWidth={hi ? (s.runs >= 4 ? 4.2 : 3.2) : (s.runs >= 4 ? 3.4 : 2.4)}
                      strokeOpacity={selectedId != null && !selected ? 0.35 : 1} />
                <circle cx={p.x} cy={p.y} r={hi ? (s.runs >= 4 ? 6.2 : 5.2) : (s.runs >= 4 ? 5 : 4)}
                      fill={style.color} stroke={hi ? "#fff" : "#0b1a10"} strokeWidth={hi ? 1.6 : 1}
                      opacity={selectedId != null && !selected ? 0.45 : 1} />
                {hi && <circle cx={p.x} cy={p.y} r={s.runs >= 4 ? 10 : 9} fill="none" stroke={style.color} strokeWidth="1.2" opacity=".9" />}
              </g>
            );
          })}

          {showLines && (filtered.find((s) => s.id === selectedId) || filtered[filtered.length - 1]) && (() => {
            const s = filtered.find((x) => x.id === selectedId) || filtered[filtered.length - 1];
            if (!s) return null;
            const p = s.end;
            const mid = { x: striker.x + (p.x - striker.x) * 0.52, y: striker.y + (p.y - striker.y) * 0.52 };
            const tk = s.tracked != null ? shotPoint(s.tracked, 0.9, striker, hand) : null;
            return (
              <g className="wf-shot-focus" aria-hidden="true">
                {tk && (
                  <>
                    <line x1={striker.x} y1={striker.y} x2={tk.x} y2={tk.y} stroke="#22d3ee" strokeWidth="3"
                          strokeDasharray="6 5" strokeLinecap="round" />
                    <text x={tk.x} y={tk.y - 6} className="wf-dir-label" textAnchor="middle" fill="#22d3ee">
                      Tracked bat {s.tracked}°
                    </text>
                  </>
                )}
                <text x={mid.x} y={mid.y - 6} className="wf-dir-label" textAnchor="middle">
                  {s.zone} · {s.runs} run{s.runs === 1 ? "" : "s"} · {Math.round(s.carry)} m
                </text>
              </g>
            );
          })()}

          <text x={CX} y={VIEW_H - 20} textAnchor="middle" className="wf-foot">
            {hand === "left" ? "Left-hander · field mirrored" : "Right-hander"} · rope {ropeM} m
            {runFilter !== "all" ? ` · ${filtered.length} of ${allShots.length} shots` : ""}
          </text>
        </svg>

        {tip && (
          <div className="wf-tip" style={{ left: tip.x + 10, top: tip.y + 10 }}>
            {tip.lines.map((line) => <div key={line}>{line}</div>)}
          </div>
        )}
      </div>

      <div className="wf-legend">
        <button type="button" className={`wf-chip${runFilter === "all" ? " is-on" : ""}`}
                onClick={() => setRunFilter("all")}>
          All shots <b>{allShots.length}</b>
        </button>
        {legendRuns.map((r) => (
          <button type="button" key={r}
                  className={`wf-chip${runFilter === String(r) ? " is-on" : ""}`}
                  onClick={() => setRunFilter(runFilter === String(r) ? "all" : String(r))}
                  aria-pressed={runFilter === String(r)}>
            <i style={{ background: RUN_STYLE[r].color }} />{RUN_STYLE[r].label} <b>{runCounts[r]}</b>
          </button>
        ))}
      </div>
    </div>
  );
}
