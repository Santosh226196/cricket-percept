import { HALF_PITCH_W, PITCH_W } from "../lib/pitch";
import { PITCH_M, STUMP_W } from "../lib/cricketMath";
import "./PitchMap.css";

const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const ZONES = [
  { key: "yorker", from: 0, to: 1.5, color: "#e5383b" },
  { key: "full", from: 1.5, to: 4, color: "#f4a261" },
  { key: "good", from: 4, to: 8, color: "#7bd389" },
  { key: "short", from: 8, to: 13, color: "#5da9e9" },
  { key: "bouncer", from: 13, to: PITCH_M, color: "#b98cff" },
];

/* Pitch plan: batter at the bottom, bowler at the top, off side to the right. */
const SX = 26, SY = 26, CX = 180, Y0 = 600;
const px = (x) => CX + x * SX;
const py = (z) => Y0 - clamp(z, -1, PITCH_M + 1) * SY;
const line = (pts) => pts.map((p) => `${px(p.x)},${py(p.z)}`).join(" ");

export function PitchMap({ mode, report, points = [], hand = "right", speedKmh }) {
  const raw = report?.path ?? points.map((p) => ({ ...p, phase: "before" }));
  const before = raw.filter((p) => p.phase !== "after");
  const after = raw.filter((p) => p.phase === "after");
  const bounce = report?.bounce ?? null;
  const focus = bounce ?? points[0] ?? null;
  const release = report?.release ?? points[0] ?? null;
  const afterLine = bounce ? [bounce, ...after] : after;
  const arrow = report?.direction?.kind ?? "straight";

  return (
    <svg className="pm-svg" viewBox="0 0 360 650" role="img"
      aria-label={`Pitch map, ${mode === "bowler" ? "bowling" : "batting"} side`}>
      <defs>
        <marker id="pmArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill={arrow === "out" ? "#f4a261" : "#5da9e9"} />
        </marker>
      </defs>

      <text x="18" y="26" className="pm-title">
        PITCH MAP · {mode === "bowler" ? "BOWLING SIDE" : "BATTING SIDE"}
      </text>
      <text x="18" y="44" className="pm-sub">
        {Number.isFinite(speedKmh) ? `${fmt(speedKmh, 0)} km/h · ` : ""}
        {hand === "right" ? "Right" : "Left"} hand · off side → 
      </text>

      {/* turf and pitch */}
      <rect x="18" y="60" width="324" height="540" rx="10" fill="#163024" />
      <rect x={px(-HALF_PITCH_W)} y={py(PITCH_M)} width={PITCH_W * SX} height={PITCH_M * SY}
        fill="#c9a97a" stroke="#eaf2f7" strokeOpacity=".75" />

      {/* creases */}
      {[0, 1.22, PITCH_M - 1.22, PITCH_M].map((z) => (
        <line key={z} x1={px(-HALF_PITCH_W)} x2={px(HALF_PITCH_W)} y1={py(z)} y2={py(z)}
          stroke="#eaf2f7" strokeOpacity={z === 0 || z === PITCH_M ? 0.95 : 0.4} strokeWidth={2} />
      ))}

      {/* stumps at both ends */}
      {[0, PITCH_M].map((z) => [-STUMP_W, 0, STUMP_W].map((x) => (
        <rect key={`${z}-${x}`} x={px(x) - 2} y={py(z) - 8} width="4" height="16" rx="1" fill="#f4f7fa" />
      )))}

      {/* length zone strip + ruler */}
      {ZONES.map((zone) => (
        <rect key={zone.key} x="112" y={py(zone.to)} width="7" height={(zone.to - zone.from) * SY}
          fill={zone.color} opacity={report?.length?.key === zone.key ? 1 : 0.42} />
      ))}
      {[2, 4, 6, 8, 10, 12, 14, 16, 18, 20].map((z) => (
        <g key={z}>
          <line x1="104" x2="110" y1={py(z)} y2={py(z)} stroke="#8fa3b5" />
          <text x="100" y={py(z) + 4} textAnchor="end" className="pm-tick">{z}</text>
        </g>
      ))}
      <text x="100" y={py(0) + 20} textAnchor="end" className="pm-tick">m</text>

      {/* direction arrow (release → bounce) */}
      {release && focus && Math.abs(release.z - focus.z) > 0.4 && (
        <line x1={px(release.x)} y1={py(release.z)} x2={px(focus.x)} y2={py(focus.z)}
          stroke={arrow === "out" ? "#f4a261" : "#5da9e9"} strokeWidth="2.5"
          strokeDasharray="5 3" markerEnd="url(#pmArrow)" opacity=".95" />
      )}

      {/* flight: solid before the bounce, dashed after */}
      {before.length > 1 && <polyline points={line(before)} fill="none" stroke="#e5383b" strokeWidth="3" strokeLinejoin="round" />}
      {afterLine.length > 1 && <polyline points={line(afterLine)} fill="none" stroke="#ffd166" strokeWidth="2.5" strokeDasharray="5 4" strokeLinejoin="round" />}

      {/* bounce / focus point */}
      {focus && (
        <>
          <circle cx={px(focus.x)} cy={py(focus.z)} r="7" fill="#e5383b" stroke="#fff" strokeWidth="2" />
          <line x1={px(focus.x) + 7} y1={py(focus.z)} x2="228" y2={py(focus.z)} stroke="#8fa3b5" />
          <text x="234" y={py(focus.z) - 2} className="pm-label">
            {fmt(focus.z, 1)} m · {fmt(focus.z * 3.280839895, 0)} ft
          </text>
          <text x="234" y={py(focus.z) + 13} className="pm-label dim">
            {bounce ? report.length.label : "first tracked point"}
          </text>
          {report?.line && (
            <text x="234" y={py(focus.z) + 28} className="pm-label dim">
              {fmt(Math.abs(report.lineM) * 100, 0)} cm {report.line.side === "middle" ? "middle" : report.line.side}
            </text>
          )}
        </>
      )}

      {/* end labels */}
      <text x={px(HALF_PITCH_W) + 6} y="622" className="pm-side" textAnchor="start">OFF</text>
      <text x={px(-HALF_PITCH_W) - 6} y="622" className="pm-side" textAnchor="end">LEG</text>
      <text x="180" y="642" textAnchor="middle" className="pm-sub">BATTER</text>
      <text x="180" y="72" textAnchor="middle" className="pm-sub">BOWLER</text>
    </svg>
  );
}

const WEDGES = [
  [-90, -60, ["FINE", "LEG"]], [-60, -30, ["SQUARE", "LEG"]], [-30, -12, ["MID-WKT"]],
  [-12, 12, ["STRAIGHT"]], [12, 30, ["MID-OFF"]], [30, 60, ["COVER"]], [60, 90, ["POINT"]],
];

/** Field-direction fan from the batter's end. angle: 0 straight, + off side. */
export function ShotMap({ direction, carry, points = [], ropeM = 65, hand = "right" }) {
  const CX = 215, CY = 258, R = 210;
  const scale = R / Math.max(20, ropeM || 65);
  const rad = (a) => (a * Math.PI) / 180;
  const polar = (a, r) => ({ x: CX + Math.sin(rad(a)) * r, y: CY - Math.cos(rad(a)) * r });
  const wedge = (a1, a2) => {
    const p1 = polar(a1, R), p2 = polar(a2, R);
    return `M ${CX} ${CY} L ${p1.x} ${p1.y} A ${R} ${R} 0 0 1 ${p2.x} ${p2.y} Z`;
  };
  const angle = clamp(direction?.angleDeg ?? 0, -90, 90);
  const tip = polar(angle, clamp((carry || ropeM) * scale, 55, R - 8));
  const labelAt = polar(angle, R * 0.44);

  return (
    <svg className="sm-svg" viewBox="0 0 430 290" role="img" aria-label="Shot direction map">
      <defs>
        <marker id="smArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#e5383b" />
        </marker>
      </defs>

      <text x="16" y="22" className="pm-title">SHOT DIRECTION · {hand.toUpperCase()} HAND</text>

      {WEDGES.map(([a1, a2, words], i) => {
        const mid = (a1 + a2) / 2;
        const at = polar(mid, R * 0.74);
        return (
          <g key={a1}>
            <path d={wedge(a1, a2)} fill={i % 2 ? "#1d3b2a" : "#244831"} stroke="#3d5b4a" />
            <text x={at.x} y={at.y} textAnchor="middle" className="sm-wedge">
              {words.map((w, k) => <tspan key={w} x={at.x} dy={k ? 13 : 0}>{w}</tspan>)}
            </text>
          </g>
        );
      })}
      <path d={`M ${polar(-90, R).x} ${polar(-90, R).y} A ${R} ${R} 0 0 1 ${polar(90, R).x} ${polar(90, R).y}`}
        fill="none" stroke="#eaf2f7" strokeOpacity=".7" strokeWidth="2" />

      {/* early flight projected on the ground */}
      {points.length > 1 && (
        <polyline points={points.map((p) => `${CX + clamp(p.x, -R, R) * scale},${CY - clamp(p.z, 0, ropeM * 1.1) * scale}`).join(" ")}
          fill="none" stroke="#eaf2f7" strokeOpacity=".55" strokeWidth="2" />
      )}

      {/* shot ray */}
      {direction && (
        <>
          <line x1={CX} y1={CY} x2={tip.x} y2={tip.y} stroke="#e5383b" strokeWidth="3.5" markerEnd="url(#smArrow)" />
          <text x={labelAt.x} y={labelAt.y} textAnchor="middle" className="sm-shot">{direction.region}</text>
          <text x={labelAt.x} y={labelAt.y + 16} textAnchor="middle" className="sm-shot dim">
            {fmt(Math.abs(direction.angleDeg), 0)}° {direction.side}
          </text>
        </>
      )}

      <circle cx={CX} cy={CY} r="10" fill="#7bd389" stroke="#0f1720" strokeWidth="2" />
      <text x={CX} y={CY + 26} textAnchor="middle" className="pm-sub">BATTER</text>
      <text x="16" y="284" className="pm-sub">OFF SIDE →</text>
      {direction?.behindWicket && <text x="414" y="284" textAnchor="end" className="pm-sub">behind wicket</text>}
    </svg>
  );
}
