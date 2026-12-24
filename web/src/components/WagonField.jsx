import { useMemo, useRef, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { placedField } from "../lib/field";
import { useFullScreen } from "../lib/useFullScreen.js";
import { groundCentre } from "../lib/wagon3d";
import { WAGON_ZONES } from "../lib/match";
import { carryOf, shotAngleOf } from "../lib/battingCharts";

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
  0: { color: "#9fb3a6", label: "Dot" },
  1: { color: "#ffffff", label: "1" },
  2: { color: "#8fc4ff", label: "2" },
  3: { color: "#8fc4ff", label: "3" },
  4: { color: "#d4f24a", label: "4" },
  5: { color: "#d4f24a", label: "5" },
  6: { color: "#ffb020", label: "6" },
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
  powerplay = false, focusId = null, simple = false, activeFielder = null,
}) {
  const [showFielders, setShowFielders] = useState(true);
  const boxRef = useRef(null), [full, toggleFull] = useFullScreen(boxRef);
  const [showLines, setShowLines] = useState(true);
  const [showZones, setShowZones] = useState(false);
  const [runFilter, setRunFilter] = useState("all");
  const [tip, setTip] = useState(null);
  const svgRef = useRef(null);

  // A small ground is drawn to scale: the pitch fills most of a box-cricket net.
  const small = ropeM < 55, scale = (PITCH_M / ropeM) * R;
  const pitchPx = small ? scale : Math.min(112, Math.max(74, scale));
  const striker = { x: CX, y: small ? CY - (groundCentre(ropeM) / ropeM) * R : CY - pitchPx / 2 };
  const bowler = { x: CX, y: striker.y + pitchPx };

  const allShots = useMemo(() => {
    const src = Array.isArray(shots) && shots.length ? shots : deliveries || [];
    return src.filter(Boolean).map((s, i) => {
      const angle = shotAngleOf(s);
      if (angle == null) return null;
      const runs = Number.isFinite(s.runs) ? s.runs : null;     // unknown stays unknown
      const carry = carryOf(s) ?? 0;
      const a = norm(angle);
      const zone = WAGON_ZONES.find((z) => a >= z.lo && a < z.hi)?.key || "Other";
      return {
        id: s.id ?? i,
        angle,
        runs,
        carry,
        zone,
        approx: Boolean(s.untrusted) || s.directionQuality?.ok === false,
        measuredCarry: carryOf(s) != null,
        shot: s.shot || s.label || "Shot",
        height: s.height || s.shot?.height ||
          (s.shotResult?.launchAngle >= 10 || s.launchAngle >= 10 ? "air" : "ground"),
        end: shotPoint(
          angle,
          runs >= 6 ? 1.035 : runs === 4 ? 0.995 : carryOf(s) == null ? 0.45     // direction only: a plain mid-length line
            : Math.min(0.94, 0.12 + ((Number.isFinite(s.runDetail?.stop?.s) ? s.runDetail.stop.s : carry + (Number.isFinite(s.runDetail?.rollM) ? s.runDetail.rollM : 0)) / ropeM) * 0.82),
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
  const field = placedField(fieldKey, ropeM);
  // A powerplay field may only have two fielders outside the 30-yard circle.
  const outside = field.fielders.filter((f) => f.role !== "keeper" && f.role !== "bowler" && f.distance > 27.43).length;
  const ppViolation = powerplay && outside > 2;
  const latestShot = filtered[filtered.length - 1] || null;

  const showTip = (lines, p) => {
    const box = svgRef.current?.getBoundingClientRect();
    if (!box) return;
    setTip({
      x: box.left + ((p.x - (CX - R - 24)) / (2 * R + 48)) * box.width,
      y: box.top + ((p.y - (CY - R - 24)) / (2 * R + 48)) * box.height,
      lines,
    });
  };

  const offLeft = hand !== "left";

  return (
    <div className="wf">
      {!simple && <div className="wf-batcard">
        <div className="wf-bat-title">{hand === "left" ? "Left-hander" : "Right-hander"}</div>
        <div><b>{summary.runs}</b><span>Runs</span></div>
        <div><b>{summary.bf}</b><span>Balls</span></div>
        <div><b>{strikeRate}</b><span>SR</span></div>
        <div><b>{boundaries}</b><span>4s+6s</span></div>
        <div><b>{control}%</b><span>Control</span></div>
      </div>}

      {!simple && <div className="wf-bar">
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
      </div>}

      <div className={`wf-stage${full ? " is-full" : ""}`} ref={boxRef}>
        <button type="button" className="fs-btn" aria-pressed={full} onClick={toggleFull}>{full ? "Exit full screen" : "Full screen"}</button>
        <svg ref={svgRef} viewBox={`${CX - R - 24} ${CY - R - 24} ${2 * R + 48} ${2 * R + 48}`} className={`wf-svg${simple ? " is-simple" : ""}`} role="img" aria-label="Cricket wagon wheel and fielding map">
          <defs>
            <radialGradient id="wf-grass" cx="50%" cy="46%" r="72%">
              <stop offset="0%" stopColor="#2c5a30" />
              <stop offset="100%" stopColor="#17331b" />
            </radialGradient>
            <pattern id="wf-stripes" width="30" height="30" patternUnits="userSpaceOnUse" patternTransform="rotate(9)">
              <rect width="15" height="30" fill="#2f6235" />
              <rect x="15" width="15" height="30" fill="#244d2a" />
            </pattern>
          </defs>

          <circle cx={CX} cy={CY} r={R + 22} fill="#0d140c" />
          <circle cx={CX} cy={CY} r={R + 5} fill="#f4f4f1" />
          <circle cx={CX} cy={CY} r={R} fill="url(#wf-grass)" />
          <circle cx={CX} cy={CY} r={R} fill="url(#wf-stripes)" opacity="0.34" />
          {!small && <><circle cx={CX} cy={CY} r={R * 0.42} fill="none" stroke="#e5e7eb" strokeOpacity="0.7" strokeWidth="2" strokeDasharray="7 6" />
          <circle cx={CX} cy={CY} r={R * 0.21} fill="none" stroke="#d1d5db" strokeOpacity="0.55" strokeWidth="1.4" strokeDasharray="2 5" /></>}

          <text x={offLeft ? CX - R - 18 : CX + R + 18} y={CY - R + 4} textAnchor={offLeft ? "start" : "end"} className="wf-side">Off side</text>
          <text x={offLeft ? CX + R + 18 : CX - R - 18} y={CY - R + 4} textAnchor={offLeft ? "end" : "start"} className="wf-side">Leg side</text>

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

          {showLines && [...filtered].sort((a, b) => (a.runs || 0) - (b.runs || 0)).map((s, i) => {
            const style = RUN_STYLE[s.runs] || RUN_STYLE[0];
            const p = s.end;
            return (
              <g key={`${s.id}-${i}`} className={`wf-shot${s.approx ? " is-approx" : ""}${focusId != null && s.id !== focusId ? " is-faded" : ""}`}
                 style={{ animationDelay: `${Math.min(i * 40, 640)}ms` }}
                 onMouseEnter={() => showTip([s.shot, s.runs == null ? "runs not verified" : `${s.runs} run${s.runs === 1 ? "" : "s"}`, s.measuredCarry ? `${Math.round(s.carry)} m carry` : "distance not measured", s.approx ? `${s.zone} · approximate` : s.zone], p)}
                 onMouseLeave={() => setTip(null)}>
                <line pathLength="1" x1={striker.x} y1={striker.y} x2={p.x} y2={p.y}
                      stroke={style.color} strokeWidth={s.id === focusId ? 5 : s.runs >= 4 ? 3.4 : 2.4} />
                <circle cx={p.x} cy={p.y} r={s.id === focusId ? 7 : s.runs >= 4 ? 5 : 4} fill={style.color} stroke="#0b1a10" strokeWidth="1" />
              </g>
            );
          })}

          {showFielders && field.fielders.map((f, i) => {
            const boundaryM = boundaryDistance(f.angle, striker, hand) * (ropeM / R);
            const fraction = Math.max(.02, Math.min(.98, f.distance / Math.max(1, boundaryM)));
            const p = shotPoint(f.angle, fraction, striker, hand);
            const anchor = p.x > CX ? "start" : "end";
            const staff = f.role === "keeper" || f.role === "bowler";
            const fill = f.name === activeFielder ? "#d9f36b" : staff ? "#b91c1c" : f.role === "close" ? "#d97706" : "#dc2626";
            return (
              <g key={`${f.name}-${i}`} tabIndex={0} className={`wf-fielder is-${f.role || "field"}`}
                 style={{ transform: `translate(${p.x}px, ${p.y}px)` }}
                 onMouseEnter={() => showTip([f.name, `${f.distance.toFixed(0)} m from batter`], p)}
                 onMouseLeave={() => setTip(null)}
                 onFocus={() => showTip([f.name, `${f.distance.toFixed(0)} m from batter`], p)}
                 onBlur={() => setTip(null)}>
                <circle r={f.name === activeFielder ? 8.5 : staff ? 6.5 : 5.2} fill={fill} stroke="#fff" strokeWidth="1.2" />
                <text x={small && f.role === "bowler" ? 0 : anchor === "start" ? 8 : -8} y={small && f.role === "bowler" ? 20 : 3} className="wf-field-label" textAnchor={small && f.role === "bowler" ? "middle" : anchor}>{f.name}</text>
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
          {!(small && showFielders && field.fielders.length > 2) && <text x={CX + 38} y={bowler.y + 4} className="wf-player-label">Non-striker</text>}

        </svg>

        {tip && (
          <div className="wf-tip" style={{ left: tip.x + 10, top: tip.y + 10 }}>
            {tip.lines.map((line) => <div key={line}>{line}</div>)}
          </div>
        )}
      </div>

      {!simple && <div className="wf-legend">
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
      </div>}
    </div>
  );
}
