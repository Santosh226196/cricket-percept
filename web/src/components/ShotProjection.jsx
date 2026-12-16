import { useMemo, useRef, useState } from "react";
import { PITCH_M } from "../lib/cricketMath";
import { getField, fielderMetres } from "../lib/field";
import { LEVELS, SHOT_TYPES, launchForTarget, predictRuns } from "../lib/runPredict";
import "./ShotProjection.css";

/* Top-down ground: the striker sits near the top, a straight hit goes down
   the screen, and the off side is on the left for a right-hander (mirrored
   for a left-hander), the same way round as the wagon wheel. */

const RUN_COLOR = { 0: "#94a3b8", 1: "#a78bfa", 2: "#f59e0b", 3: "#eab308", 4: "#f8fafc", 6: "#ef4444" };
const colorFor = (p) => (p?.label === "CAUGHT?" ? "#f472b6" : RUN_COLOR[p?.runs] ?? "#7bd389");
const big = (p) => (p?.label === "CAUGHT?" ? "OUT?" : p?.runs === 0 ? "DOT" : String(p?.runs ?? "–"));

function useGeometry(ropeM, hand) {
  const pad = 6;
  const side = hand === "left" ? 1 : -1;             // relative +x (off) → screen x
  const to = (x, z) => [side * x, z];
  const box = { x: -ropeM - pad, y: -ropeM - pad, w: 2 * (ropeM + pad), h: 2 * (ropeM + pad) };
  return { to, side, box };
}

/**
 * @param projection  predictRuns() result to draw (tracked ball). Ignored in calculator mode.
 * @param calculator  true: drag on the ground to try a shot.
 */
export default function ShotProjection({
  projection = null, calculator = false, hand = "right", ropeM = 65, pitchLen = PITCH_M,
  fieldKey = "attacking", level = "club", onLevel, onUse, title, initial = null, useLabel = "Log this ball",
}) {
  const svgRef = useRef(null);
  const [target, setTarget] = useState(() => ({
    angleDeg: Number.isFinite(initial?.angleDeg) ? initial.angleDeg : 35,
    distanceM: Number.isFinite(initial?.distanceM) ? initial.distanceM : 38,
  }));
  const [type, setType] = useState(() => (SHOT_TYPES[initial?.type] ? initial.type : "ground"));
  const [drag, setDrag] = useState(false);
  const { to, side, box } = useGeometry(ropeM, hand);

  const calc = useMemo(() => {
    if (!calculator) return null;
    const { launch, exitKmh } = launchForTarget({ ...target, type });
    return { ...predictRuns(launch, { ropeM, fieldKey, level, pitchLen }), exitKmh };
  }, [calculator, target, type, ropeM, fieldKey, level, pitchLen]);
  const p = calculator ? calc : projection;

  const fielders = useMemo(() => getField(fieldKey).fielders.map((f) => ({ ...f, ...fielderMetres(f, "right") })), [fieldKey]);

  const pick = (e) => {
    const svg = svgRef.current;
    if (!svg) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const m = svg.getScreenCTM();
    if (!m) return;
    const q = pt.matrixTransform(m.inverse());
    const x = q.x * side, z = q.y;                     // screen → hand-relative metres
    const distanceM = Math.min(ropeM + 25, Math.max(2, Math.hypot(x, z)));
    setTarget({ angleDeg: (Math.atan2(x, z) * 180) / Math.PI, distanceM });
  };

  if (!p) return null;
  const color = colorFor(p);
  const air = p.path.filter((q) => q.phase === "air");
  const ground = p.path.filter((q) => q.phase === "ground");
  const line = (pts) => pts.map((q) => to(q.x, q.z).join(",")).join(" ");
  // The air line runs to the landing point so the two lines meet.
  const airLine = air.length ? line([...air, ground[0] || air[air.length - 1]]) : "";
  const end = p.rope || p.fielder?.at || p.stop;
  const [lx, lz] = to(p.landing.x, p.landing.z);

  return (
    <section className="sp">
      <header className="sp-head">
        <div className="sp-runs" style={{ color }}>{big(p)}<small>{p.label === "CAUGHT?" ? " catch" : p.runs === 0 ? " ball" : p.runs === 1 ? " run" : " runs"}</small></div>
        <div className="sp-title">
          <b>{title || (calculator ? "Run calculator" : "Shot projection")}</b>
          <span>{p.reason}</span>
        </div>
      </header>

      {calculator && (
        <div className="sp-controls">
          <div className="sp-seg" role="group" aria-label="Shot type">
            {Object.entries(SHOT_TYPES).map(([k, t]) => (
              <button key={k} className={type === k ? "on" : ""} onClick={() => setType(k)}>{t.label}</button>
            ))}
          </div>
          <p className="sp-tip">Drag on the ground to where the ball {SHOT_TYPES[type].target === "total" ? "would stop if nobody fielded it" : "lands"}.</p>
        </div>
      )}

      <svg ref={svgRef} className={`sp-ground${calculator ? " sp-drag" : ""}`} viewBox={`${box.x} ${box.y} ${box.w} ${box.h}`}
        role="img" aria-label={`Shot projection: ${p.label}, ${p.reason}`}
        onPointerDown={calculator ? (e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setDrag(true); pick(e); } : undefined}
        onPointerMove={calculator ? (e) => drag && pick(e) : undefined}
        onPointerUp={calculator ? () => setDrag(false) : undefined}>
        <circle cx="0" cy="0" r={ropeM} className="sp-outfield" />
        <circle cx="0" cy="0" r="27.43" className="sp-ring" />
        <rect x="-1.5" y={-1.2} width="3" height={pitchLen + 2.4} className="sp-pitch" />
        <line x1="-1.3" y1="0" x2="1.3" y2="0" className="sp-crease" />
        <line x1="-1.3" y1={pitchLen} x2="1.3" y2={pitchLen} className="sp-crease" />
        <text x={side * ropeM * 0.72} y={-ropeM * 0.3} className="sp-side">OFF</text>
        <text x={-side * ropeM * 0.72} y={-ropeM * 0.3} className="sp-side">LEG</text>

        {fielders.map((f) => {
          const [x, y] = to(f.x, f.z);
          const hit = p.fielder?.name === f.name;
          return (
            <g key={f.name} className={hit ? "sp-f hit" : "sp-f"}>
              <circle cx={x} cy={y} r={hit ? 2.2 : 1.6} />
              <text x={x} y={y - 3}>{f.name}</text>
            </g>
          );
        })}

        {p.fielder && (() => {
          const [ax, ay] = to(p.fielder.from.x, p.fielder.from.z);
          const [bx, by] = to(p.fielder.at.x, p.fielder.at.z);
          return <line x1={ax} y1={ay} x2={bx} y2={by} className="sp-run" />;
        })()}

        {airLine && <polyline points={airLine} className="sp-air" style={{ stroke: color }} />}
        {ground.length > 1 && <polyline points={line(ground)} className="sp-roll" style={{ stroke: color }} />}
        {!p.rope && ground.length > 0 && <circle cx={lx} cy={lz} r="1.4" className="sp-land" style={{ stroke: color }} />}
        {!p.rope && ground.length > 0 && <text x={lx + 2} y={lz - 2} className="sp-mark">Landing</text>}
        {end && (() => {
          const [ex, ey] = to(end.x, end.z);
          const label = p.rope ? "Boundary" : p.fielder ? `Fielded (${p.fielder.name})` : "Stops";
          return (
            <g>
              <circle cx={ex} cy={ey} r="2" className="sp-end" style={{ fill: color }} />
              <text x={ex + 2.2} y={ey - 2.2} className="sp-mark">{label}</text>
            </g>
          );
        })()}
        <circle cx="0" cy="0" r="1.6" className="sp-bat" />
        <text x={side * 8} y="-2" className="sp-mark">Batter</text>
      </svg>

      <div className="sp-legend"><span><i className="dash" style={{ borderColor: color }} />in the air</span><span><i style={{ background: color }} />along the ground</span><span><i className="run" />fielder's run</span></div>

      <dl className="sp-stats">
        <div><dt>Exit speed</dt><dd>{Math.round(p.exitKmh)} km/h</dd></div>
        <div><dt>Launch</dt><dd>{Math.round(p.launchDeg)}°</dd></div>
        <div><dt>Carry</dt><dd>{Math.round(p.carry)} m</dd></div>
        <div><dt>Carry + roll</dt><dd>{Math.round(p.total)} m</dd></div>
        <div><dt>Max height</dt><dd>{p.maxHeight} m</dd></div>
        <div><dt>Hang time</dt><dd>{p.hangS} s</dd></div>
      </dl>

      {p.timeline && (
        <p className="sp-time">
          Fielded at <b>{p.timeline.collectS} s</b> · ball back at the stumps <b>{p.timeline.ballAtStumpsS} s</b> ({p.timeline.throwM} m throw)
          · batters need <b>{p.timeline.runS.join(" / ")} s</b> for 1 / 2 / 3
          {p.runOutRisk && <> · run {p.runOutRisk.run} would be {p.runOutRisk.shortS > 0 ? `${p.runOutRisk.shortS} s short` : "very tight"}</>}
        </p>
      )}
      {p.catchChance && !p.catchChance.clean && <p className="sp-time">Half-chance to {p.catchChance.name} at {p.catchChance.heightM} m.</p>}

      <div className="sp-foot">
        <label>Fielding <select value={level} onChange={(e) => onLevel?.(e.target.value)} disabled={!onLevel}>
          {Object.entries(LEVELS).map(([k, l]) => <option key={k} value={k}>{l.label}</option>)}
        </select></label>
        <span>{getField(fieldKey).label} · {ropeM} m boundary</span>
        {calculator && onUse && <button onClick={() => onUse(p, { ...target, type })}>{useLabel} ({big(p)})</button>}
      </div>
      <p className="sp-note">
        {calculator ? "A what-if: same physics and fielders as tracked shots." :
          "Projected from the tracked flight: the rest of the shot is simulated, not seen."} Same input always gives the same result.
      </p>
    </section>
  );
}
