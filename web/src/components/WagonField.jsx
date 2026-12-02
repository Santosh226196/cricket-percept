import { useMemo, useRef, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { WAGON_ZONES, runsFromShot } from "../lib/match";
import "./WagonField.css";

/* angle convention: 0 = straight toward the bowler, + = off side.
   distance = fraction of the boundary radius from the centre of the ground. */
const WAGON_FIELDERS = [
  // Mandatory
  { name: "Wicket keeper", angle: 180, distance: 0.045, type: "wk" },
  { name: "Bowler", angle: 0, distance: 0.27, type: "bowler" },
  { name: "Umpire (bowler)", angle: 3, distance: 0.30, type: "umpire" },
  { name: "Umpire (square)", angle: -90, distance: 0.38, type: "umpire" },

  // Off side — slips arc and close catchers
  { name: "1st slip", angle: 172, distance: 0.08, type: "primary" },
  { name: "2nd slip", angle: 168, distance: 0.10, type: "primary" },
  { name: "3rd slip", angle: 164, distance: 0.12, type: "primary" },
  { name: "4th slip", angle: 160, distance: 0.14, type: "primary" },
  { name: "5th slip", angle: 156, distance: 0.16, type: "primary" },
  { name: "6th slip", angle: 152, distance: 0.18, type: "variation" },
  { name: "7th slip", angle: 148, distance: 0.20, type: "variation" },
  { name: "8th slip", angle: 144, distance: 0.22, type: "variation" },
  { name: "9th slip", angle: 140, distance: 0.24, type: "variation" },
  { name: "Gully", angle: 118, distance: 0.32, type: "primary" },
  { name: "Fly slip", angle: 150, distance: 0.42, type: "variation" },
  { name: "Silly point", angle: 84, distance: 0.20, type: "variation" },
  { name: "Silly mid off", angle: 18, distance: 0.24, type: "variation" },

  // Off side — traditional positions
  { name: "Point", angle: 86, distance: 0.40, type: "primary" },
  { name: "Cover point", angle: 62, distance: 0.55, type: "primary" },
  { name: "Cover", angle: 45, distance: 0.62, type: "primary" },
  { name: "Extra cover", angle: 30, distance: 0.60, type: "primary" },
  { name: "Mid off", angle: 12, distance: 0.56, type: "primary" },
  { name: "Third man", angle: 135, distance: 0.62, type: "primary" },

  // Off side — variations
  { name: "Short point", angle: 84, distance: 0.45, type: "variation" },
  { name: "Deep point", angle: 82, distance: 0.92, type: "variation" },
  { name: "Wide third man", angle: 148, distance: 0.84, type: "variation" },
  { name: "Straight third man", angle: 132, distance: 0.82, type: "variation" },
  { name: "Short cover", angle: 50, distance: 0.46, type: "variation" },
  { name: "Deep cover", angle: 44, distance: 0.92, type: "variation" },
  { name: "Wide mid off", angle: 8, distance: 0.78, type: "variation" },
  { name: "Short mid off", angle: 16, distance: 0.38, type: "variation" },
  { name: "Deep mid off", angle: 5, distance: 0.93, type: "variation" },
  { name: "Straight mid off", angle: 7, distance: 0.68, type: "variation" },

  // On / leg side — close catchers
  { name: "Leg slip", angle: -172, distance: 0.08, type: "primary" },
  { name: "Leg gully", angle: -118, distance: 0.32, type: "primary" },
  { name: "Short leg", angle: -160, distance: 0.18, type: "variation" },
  { name: "Backward short leg", angle: -140, distance: 0.22, type: "variation" },

  // On / leg side — traditional positions
  { name: "Square leg", angle: -86, distance: 0.40, type: "primary" },
  { name: "Mid-wicket", angle: -36, distance: 0.62, type: "primary" },
  { name: "Mid on", angle: -12, distance: 0.56, type: "primary" },
  { name: "Fine leg", angle: -145, distance: 0.84, type: "primary" },
  { name: "Long leg", angle: -150, distance: 0.93, type: "primary" },

  // On / leg side — variations
  { name: "Silly mid on", angle: -14, distance: 0.24, type: "variation" },
  { name: "Straight fine leg", angle: -168, distance: 0.90, type: "variation" },
  { name: "Short square leg", angle: -84, distance: 0.45, type: "variation" },
  { name: "Deep square leg", angle: -92, distance: 0.92, type: "variation" },
  { name: "Short mid-wicket", angle: -40, distance: 0.40, type: "variation" },
  { name: "Deep mid-wicket", angle: -38, distance: 0.92, type: "variation" },
  { name: "Wide mid on", angle: -8, distance: 0.78, type: "variation" },
  { name: "Short mid on", angle: -16, distance: 0.38, type: "variation" },
  { name: "Deep mid on", angle: -4, distance: 0.93, type: "variation" },

  // Straight / behind the bowler
  { name: "Long stop", angle: 180, distance: 0.90, type: "variation" },
  { name: "Straight hit", angle: 0, distance: 0.90, type: "variation" },
  { name: "Long off", angle: 4, distance: 0.93, type: "primary" },
  { name: "Long on", angle: -4, distance: 0.93, type: "primary" },
];

const SHOT_ZONES = [
  { key: "Straight Drive", angle: 0, radius: 0.80 },
  { key: "Off Drive", angle: 15, radius: 0.76 },
  { key: "On Drive", angle: -15, radius: 0.76 },
  { key: "Cover Drive", angle: 34, radius: 0.74 },
  { key: "Square Drive", angle: 54, radius: 0.70 },
  { key: "Square Cut", angle: 72, radius: 0.68 },
  { key: "Cut", angle: 88, radius: 0.66 },
  { key: "Late Cut", angle: 104, radius: 0.64 },
  { key: "Leg Glance", angle: -70, radius: 0.68 },
  { key: "Hook", angle: -90, radius: 0.68 },
  { key: "Pull", angle: -108, radius: 0.66 },
];

const RUN_STYLE = {
  0: { color: "#94a3b8", label: "0" },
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

function shapeFill(type) {
  if (type === "bowler" || type === "wk") return "#7f1d1d";
  if (type === "umpire") return "#2563eb";
  if (type === "batsman") return "#1d4ed8";
  if (type === "variation") return "#f59e0b";
  return "#dc2626";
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

/** Production-style wagon wheel + fielding map. Pure SVG data view. */
export default function WagonField({ shots = [], deliveries = [], hand = "right", ropeM = 65 }) {
  const [showFielders, setShowFielders] = useState(true);
  const [showLines, setShowLines] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [runFilter, setRunFilter] = useState("all");
  const [zoneFilter, setZoneFilter] = useState("all");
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
        angle,
        runs,
        carry,
        zone,
        shot: s.shot || s.label || "Shot",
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
    if (zoneFilter !== "all" && s.zone !== zoneFilter) return false;
    return true;
  }), [allShots, runFilter, zoneFilter]);

  const summary = useMemo(() => {
    const out = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, runs: 0, bf: 0 };
    allShots.forEach((s) => {
      const r = [0, 1, 2, 3, 4, 5, 6].includes(s.runs) ? s.runs : 0;
      out[r] += 1;
      out.runs += r;
      out.bf += 1;
    });
    return out;
  }, [allShots]);

  const zones = useMemo(() => Array.from(new Set(allShots.map((s) => s.zone))).sort(), [allShots]);
  const strikeRate = summary.bf ? ((summary.runs / summary.bf) * 100).toFixed(1) : "0.0";
  const boundaries = summary[4] + summary[6];
  const control = summary.bf ? Math.round(((summary.bf - summary[0]) / summary.bf) * 100) : 0;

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
      <div className="wf-topbar">
        <div className="wf-toggles">
          <label className="wf-check"><input type="checkbox" checked={showFielders} onChange={(e) => setShowFielders(e.target.checked)} />Fielders</label>
          <label className="wf-check"><input type="checkbox" checked={showLines} onChange={(e) => setShowLines(e.target.checked)} />Shot lines</label>
          <label className="wf-check"><input type="checkbox" checked={showZones} onChange={(e) => setShowZones(e.target.checked)} />Shot zones</label>
        </div>
        <div className="wf-selects">
          <label>Runs <select value={runFilter} onChange={(e) => setRunFilter(e.target.value)}>
            <option value="all">All</option>{[0, 1, 2, 3, 4, 5, 6].map((r) => <option key={r} value={r}>{r}</option>)}
          </select></label>
          <label>Zone <select value={zoneFilter} onChange={(e) => setZoneFilter(e.target.value)}>
            <option value="all">All</option>{zones.map((z) => <option key={z} value={z}>{z}</option>)}
          </select></label>
        </div>
      </div>

      <div className="wf-batcard">
        <div className="wf-bat-title">TV wagon wheel <span>{hand === "left" ? "LHB" : "RHB"}</span></div>
        <div><b>{summary.runs}</b><span>Runs</span></div>
        <div><b>{summary.bf}</b><span>Balls</span></div>
        <div><b>{strikeRate}</b><span>SR</span></div>
        <div><b>{boundaries}</b><span>4s+6s</span></div>
        <div><b>{control}%</b><span>Control</span></div>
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
          <circle cx={CX} cy={CY} r={R} fill="url(#wf-stripes)" opacity="0.42" />
          <circle cx={CX} cy={CY} r={R * 0.42} fill="none" stroke="#e5e7eb" strokeWidth="2" strokeDasharray="7 6" />
          <circle cx={CX} cy={CY} r={R * 0.21} fill="none" stroke="#d1d5db" strokeWidth="1.4" strokeDasharray="2 5" />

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

          {showFielders && WAGON_FIELDERS.map((f, i) => {
            const p = shotPoint(f.angle, f.distance, striker, hand);
            const fill = shapeFill(f.type);
            const labelAnchor = p.x > CX ? "start" : "end";
            const lx = p.x + (p.x > CX ? 7 : -7);
            return (
              <g key={`${f.name}-${i}`} tabIndex={0}
                 onMouseEnter={() => showTip([f.name, f.type, `${Math.abs(f.angle)}°`, `${(f.distance * ropeM).toFixed(1)} m from batter`], p)}
                 onMouseLeave={() => setTip(null)}
                 onFocus={() => showTip([f.name, f.type, `${Math.abs(f.angle)}°`, `${(f.distance * ropeM).toFixed(1)} m from batter`], p)}
                 onBlur={() => setTip(null)}>
                {f.type === "umpire"
                  ? <rect x={p.x - 5.5} y={p.y - 5.5} width="11" height="11" fill={fill} stroke="#fff" strokeWidth="1" />
                  : <circle cx={p.x} cy={p.y} r={f.type === "wk" || f.type === "bowler" ? 6.5 : 5.2} fill={fill} stroke="#fff" strokeWidth="1.2" />}
                <text x={lx} y={p.y + 3} className="wf-field-label" textAnchor={labelAnchor}>{f.name}</text>
              </g>
            );
          })}

          <g tabIndex={0}
             onMouseEnter={() => showTip(["Striker", "batsman", hand === "left" ? "left hand" : "right hand"], striker)}
             onMouseLeave={() => setTip(null)}>
            <path d={starPath(striker.x, striker.y)} fill="#1d4ed8" stroke="#fff" strokeWidth="1" />
            <text x={striker.x + 11} y={striker.y - 6} className="wf-player-label">Striker</text>
          </g>
          <circle cx={CX + 26} cy={bowler.y} r="5" fill="#bfdbfe" stroke="#1e3a8a" />
          <text x={CX + 36} y={bowler.y + 4} className="wf-player-label">Non-striker</text>

          {showLines && filtered.map((s, i) => {
            const style = RUN_STYLE[s.runs] || RUN_STYLE[0];
            const p = s.end;
            return (
              <g key={`${s.id}-${i}`} className="wf-shot"
                 style={{ animationDelay: `${Math.min(i * 40, 640)}ms` }}
                 onMouseEnter={() => showTip([s.shot, `${s.runs} run${s.runs === 1 ? "" : "s"}`, `${Math.round(s.carry)} m`, s.zone], p)}
                 onMouseLeave={() => setTip(null)}>
                <line pathLength="1" x1={striker.x} y1={striker.y} x2={p.x} y2={p.y}
                      stroke={style.color} strokeWidth={s.runs >= 4 ? 3.4 : 2.4} />
                <circle cx={p.x} cy={p.y} r={s.runs >= 4 ? 5 : 4} fill={style.color} stroke="#0b1a10" strokeWidth="1" />
              </g>
            );
          })}

          <text x={CX} y={VIEW_H - 20} textAnchor="middle" className="wf-foot">
            {hand === "left" ? "Left-hander · field mirrored" : "Right-hander"} · rope {ropeM} m · {filtered.length}/{allShots.length} shots shown
          </text>
        </svg>

        {tip && (
          <div className="wf-tip" style={{ left: tip.x + 10, top: tip.y + 10 }}>
            {tip.lines.map((line) => <div key={line}>{line}</div>)}
          </div>
        )}
      </div>

      <div className="wf-legend">
        {[1, 2, 3, 4, 5, 6].map((r) => (
          <span key={r}><i style={{ background: RUN_STYLE[r].color }} />{r}s</span>
        ))}
      </div>
      <div className="wf-summary">
        {[1, 2, 3, 4, 5, 6].map((r) => <span key={r}>{r}s <b>{summary[r]}</b></span>)}
        <span>Runs <b>{summary.runs}</b></span>
        <span>BF <b>{summary.bf}</b></span>
      </div>
    </div>
  );
}
