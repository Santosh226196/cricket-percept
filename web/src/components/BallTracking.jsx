import { useMemo, useState } from "react";
import { BALL_R, PITCH_M, STUMP_W } from "../lib/cricketMath";
import { groundCentre } from "../lib/wagon3d";
import { STUMP_H } from "../lib/angles";
import { beehivePoints, contactPoints, hawkEyeDecision, hawkPath, runColor } from "../lib/hawkeye";
import { view3D } from "../lib/track3d";

const HALF = STUMP_W / 2;
const sgn = (hand) => (hand === "left" ? -1 : 1);
const runText = (d) => (!d ? "" : d.runUnverified || d.runDetail?.unverified ? "Run not verified" : d.runs === -1 ? "Wicket" : d.extraType ? d.extraType : d.dot || d.runs === 0 ? "Dot ball" : d.runs == null ? "Run not verified" : `${d.runs} run${d.runs === 1 ? "" : "s"}`);

/* ───────── Hawk-Eye: broadcast view from behind the bowler ───────── */

function makeCamera({ W = 360, f = 880 } = {}) {
  // High camera behind the bowler's arm, like TV ball tracking.
  const camZ = PITCH_M + 9, camY = 7, tz = 3.5, ty = 0;
  const th = Math.atan2(camY - ty, camZ - tz);
  const c = Math.cos(th), s = Math.sin(th);
  const cx = W / 2, cy = 86;
  return (p) => {
    const dy = p.y - camY, dz = camZ - p.z;
    const depth = -dy * s + dz * c;
    const up = dy * c + dz * s;
    // From behind the bowler, world +x appears on the left of the screen.
    return { x: cx + (f * -p.x) / depth, y: cy - (f * up) / depth, k: f / depth };
  };
}

function HawkEyeView({ path, hand }) {
  const W = 360, H = 300;
  const P = useMemo(() => makeCamera({ W }), []);
  const poly = (pts) => pts.map((p) => { const q = P(p); return `${q.x.toFixed(1)},${q.y.toFixed(1)}`; }).join(" ");
  const g = (x, z, y = 0) => ({ x, y, z });
  const pitch = [g(-1.525, -1.4), g(1.525, -1.4), g(1.525, PITCH_M + 1.4), g(-1.525, PITCH_M + 1.4)];
  const band = [g(-(HALF + BALL_R), 0), g(HALF + BALL_R, 0), g(HALF + BALL_R, PITCH_M), g(-(HALF + BALL_R), PITCH_M)];
  const segs = (pts, cls) => pts.slice(1).map((p, i) => {
    const a = P(pts[i]), b = P(p);
    const w = Math.max(2, 2.6 * BALL_R * (a.k + b.k) / 2);   // ball drawn ~2.6x size, like broadcast tracking
    return <line key={`${cls}${i}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} strokeWidth={w} className={`he-ball ${cls}`} />;
  });
  const stump = (x) => {
    const top = P(g(x, 0, STUMP_H)), bot = P(g(x, 0, 0));
    return <line key={x} x1={bot.x} y1={bot.y} x2={top.x} y2={top.y} className="he-stump" strokeWidth={Math.max(1.6, 0.035 * bot.k)} />;
  };
  const zone = [g(-HALF, 0, 0), g(HALF, 0, 0), g(HALF, 0, STUMP_H), g(-HALF, 0, STUMP_H)];
  const crease = (z, w = 1.83) => { const a = P(g(-w, z)), b = P(g(w, z)); return <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} className="he-crease" />; };
  const bnc = path ? P(path.bounce) : null;
  const imp = path?.impact ? P(path.impact) : null;
  const stu = path?.stumps ? P(path.stumps) : null;
  const flip = hand === "left";
  const offLeft = P(g(2.1 * sgn(hand), 1.6));
  const legLeft = P(g(-2.1 * sgn(hand), 1.6));
  return (
    <svg className="bt-svg he" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Ball tracking from behind the bowler">
      <defs>
        <linearGradient id="he-sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#050505" /><stop offset=".33" stopColor="#10150a" /><stop offset="1" stopColor="#1f2b12" />
        </linearGradient>
      </defs>
      <rect width={W} height={H} fill="url(#he-sky)" />
      <polygon points={poly(pitch)} className="he-pitch" />
      <polygon points={poly(band)} className="he-band" />
      {crease(1.22)}{crease(PITCH_M - 1.22)}
      <polygon points={poly(zone)} className="he-zone" />
      {[-0.114, 0, 0.114].map(stump)}
      <text x={offLeft.x} y={offLeft.y} className="he-side" textAnchor="middle">OFF</text>
      <text x={legLeft.x} y={legLeft.y} className="he-side" textAnchor="middle">LEG</text>
      {path && (
        <>
          {segs(path.pre, "pre")}
          {segs(path.post, "post")}
          {path.projected.length > 1 && segs(path.projected, "proj")}
          {bnc && <ellipse cx={bnc.x} cy={bnc.y} rx={Math.max(5, 0.12 * bnc.k)} ry={Math.max(2, 0.04 * bnc.k)} className="he-bounce" />}
          {imp && <circle cx={imp.x} cy={imp.y} r={Math.max(4, 0.06 * imp.k)} className="he-impact" />}
          {stu && <circle cx={stu.x} cy={stu.y} r={Math.max(3, BALL_R * 1.4 * stu.k)} className={`he-end ${path.hitting ? "hit" : ""}`} />}
        </>
      )}
      <text x="10" y="16" className="he-cap">BALL TRACKING{flip ? " · LHB" : ""}</text>
      {path?.synthetic && <text x={W - 10} y="16" className="he-cap" textAnchor="end">REBUILT FROM ANGLES</text>}
    </svg>
  );
}

function DecisionPanel({ decision }) {
  if (!decision) return null;
  const row = (title, z) => (
    <div className={`he-row ${z?.status || "na"}`}>
      <span>{title}</span><b>{z?.label || "–"}</b>
    </div>
  );
  const cls = decision.decision === "Out" ? "out" : decision.decision === "Umpire's call" ? "uc" : decision.decision === "Not out" ? "notout" : "na";
  return (
    <div className="he-panel">
      {row("Pitching", decision.pitching)}
      {row("Impact", decision.impact)}
      {row("Wickets", decision.wickets)}
      <div className={`he-decision ${cls}`}><b>{decision.decision}</b><span>{decision.reason}</span></div>
    </div>
  );
}

/* ───────── Beehive / contact map: front-on, as seen from the bowler ───────── */

const FILTERS = [
  ["all", "All"], ["dot", "Dots"], ["runs", "Scoring"], ["boundary", "4s & 6s"], ["wicket", "Wickets"],
];
const passes = (d, f) => f === "all" || (f === "dot" && (d.runs === 0 || d.dot) && d.runs !== -1)
  || (f === "runs" && d.runs > 0) || (f === "boundary" && d.runs >= 4) || (f === "wicket" && d.runs === -1);

function FrontOn({ points, hand, selectedId, onSelect, maxY = 1.6, label, empty }) {
  const W = 320, H = 210, S = 110, cx = W / 2, gy = H - 26;
  const X = (xr) => cx - xr * sgn(hand) * S;        // world +x on the left, as from the bowler
  const Y = (y) => gy - y * S;
  const off = X(0.9), leg = X(-0.9);
  return (
    <svg className="bt-svg fo" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      <rect width={W} height={H} className="fo-bg" />
      {/* line zones: in line, just outside, wide */}
      <rect x={Math.min(X(HALF), X(-HALF))} y={Y(maxY)} width={2 * HALF * S} height={gy - Y(maxY)} className="fo-inline" />
      {[HALF, -HALF, 0.45, -0.45].map((x) => (
        <line key={x} x1={X(x)} x2={X(x)} y1={Y(maxY)} y2={gy} className="fo-grid" />
      ))}
      {[0.5, 1.0, 1.5].filter((y) => y < maxY).map((y) => (
        <g key={y}>
          <line x1="8" x2={W - 8} y1={Y(y)} y2={Y(y)} className="fo-grid" />
          <text x={W - 10} y={Y(y) - 3} className="fo-lbl" textAnchor="end">{y.toFixed(1)} m</text>
        </g>
      ))}
      <line x1="8" x2={W - 8} y1={gy} y2={gy} className="fo-ground" />
      {[-0.114, 0, 0.114].map((x) => <rect key={x} x={X(x) - 1.6} y={Y(STUMP_H)} width="3.2" height={STUMP_H * S} className="fo-stump" />)}
      <line x1={X(-HALF) - 2} x2={X(HALF) + 2} y1={Y(STUMP_H)} y2={Y(STUMP_H)} className="fo-bail" />
      <text x={off} y={gy + 16} className="fo-side" textAnchor="middle">OFF</text>
      <text x={leg} y={gy + 16} className="fo-side" textAnchor="middle">LEG</text>
      {points.map((p) => {
        const sel = p.id === selectedId;
        return (
          <g key={p.id ?? p.index} className="fo-pt" onClick={() => onSelect?.(p.id)}>
            <circle cx={X(p.xr)} cy={Y(Math.min(maxY, p.y))} r={sel ? 7.5 : 5.5} fill={runColor(p.d)}
              stroke={sel ? "#fff" : "#0a1620"} strokeWidth={sel ? 2.4 : 1.2} />
            <title>{`${runText(p.d)} · ${Math.abs(p.xr * 100).toFixed(0)} cm ${p.xr >= 0 ? "off" : "leg"} side, ${p.y.toFixed(2)} m high`}</title>
          </g>
        );
      })}
      {!points.length && <text x={cx} y={Y(maxY / 2)} className="fo-empty" textAnchor="middle">{empty}</text>}
    </svg>
  );
}

function Legend() {
  return (
    <div className="bt-legend">
      {[["Dot", { runs: 0 }], ["1–3", { runs: 1 }], ["4", { runs: 4 }], ["6", { runs: 6 }], ["W", { runs: -1 }], ["Extra", { extraType: "Wide" }]].map(([t, d]) => (
        <span key={t}><i style={{ background: runColor(d) }} />{t}</span>
      ))}
    </div>
  );
}

/* ───────── Shot tracker: top-down ground ───────── */

function ShotTracker({ ball, hand, ropeM }) {
  const W = 320, H = 320, R = 140, cx = W / 2, cy = H / 2;
  const k = R / ropeM;
  const mid = groundCentre(ropeM);
  // Striker at the top, bowler below, off side on the left for a right-hander.
  const X = (x) => cx - x * k;
  const Y = (z) => cy - (mid - z) * k;
  const scene = useMemo(() => view3D(ball, { hand, want: "batter" }), [ball, hand]);
  const shot = scene?.mode === "batter" ? scene.report : null;
  const path = shot?.path || [];
  const start = path[0], land = path[path.length - 1];
  // A landing spot only exists when the analysis measured the carry. Without it
  // the map shows the launch direction, never a synthetic 20 m landing.
  const carryKnown = shot?.carryKnown !== false && Number.isFinite(shot?.distance);
  // Direction-only aim point for the no-carry case: a short arrow, not a 20 m
  // line to a synthetic landing.
  const aim = start && land ? (() => {
    const dx = land.x - start.x, dz = land.z - start.z, L = Math.hypot(dx, dz) || 1;
    const len = Math.min(6, L);
    return { x: start.x + (dx / L) * len, z: start.z + (dz / L) * len };
  })() : null;
  const boundary = ball?.runs >= 4;
  let rope = null;
  if (start && land && boundary) {
    const dx = land.x - start.x, dz = land.z - start.z, L = Math.hypot(dx, dz) || 1;
    // walk out from the landing point to the rope circle (centred mid-pitch)
    let t = 0;
    for (; t < 200; t += 0.5) { const px = land.x + dx / L * t, pz = land.z + dz / L * t; if (Math.hypot(px, pz - mid) >= ropeM) break; }
    rope = { x: land.x + dx / L * t, z: land.z + dz / L * t };
  }
  const bat = ball?.angles?.bat;
  return (
    <div className="st">
      <svg className="bt-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Shot tracker from above">
        <rect width={W} height={H} className="fo-bg" />
        <circle cx={cx} cy={cy} r={R} className="st-field" />
        {ropeM >= 55 && <circle cx={cx} cy={cy} r={27.4 * k} className="st-ring" />}
        <rect x={cx - 1.525 * k} y={Y(0)} width={3.05 * k} height={PITCH_M * k} className="st-pitch" />
        <text x={cx - R * 0.62 * sgn(hand)} y={cy - R * 0.62} className="fo-side" textAnchor="middle">OFF</text>
        <text x={cx + R * 0.62 * sgn(hand)} y={cy - R * 0.62} className="fo-side" textAnchor="middle">LEG</text>
        <line x1={X(0)} y1={Y(0)} x2={X(0)} y2={Y(mid + ropeM)} className="st-straight" />
        {start && land ? (
          carryKnown ? (
            <>
              {rope && <line x1={X(land.x)} y1={Y(land.z)} x2={X(rope.x)} y2={Y(rope.z)} className="st-roll" />}
              <polyline points={path.map((p) => `${X(p.x).toFixed(1)},${Y(p.z).toFixed(1)}`).join(" ")} className="st-shot" />
              <circle cx={X(start.x)} cy={Y(start.z)} r="4" className="st-contact" />
              <circle cx={X(land.x)} cy={Y(land.z)} r="6" fill={runColor(ball)} className="st-land" />
              <text x={X(land.x)} y={Y(land.z) - 10} className="st-lbl" textAnchor="middle">{Math.round(shot.distance)} m</text>
            </>
          ) : (
            <>
              <circle cx={X(start.x)} cy={Y(start.z)} r="4" className="st-contact" />
              {/* Direction only: no measured carry, so no landing claim. */}
              <line x1={X(start.x)} y1={Y(start.z)} x2={X(aim.x)} y2={Y(aim.z)} className="st-shot" strokeDasharray="6 5" />
              <text x={cx} y={cy + R * 0.62} className="fo-empty" textAnchor="middle">Carry unavailable — direction only</text>
            </>
          )
        ) : <text x={cx} y={cy + R * 0.5} className="fo-empty" textAnchor="middle">No shot measured for this ball</text>}
      </svg>
      {shot && (
        <dl className="st-stats">
          <div><dt>Direction</dt><dd>{shot.direction?.region || "–"}</dd></div>
          <div><dt>Shot angle</dt><dd>{Number.isFinite(shot.direction?.angleDeg) ? `${shot.direction.angleDeg.toFixed(1)}°` : "–"}</dd></div>
          <div><dt>Launch</dt><dd>{Number.isFinite(bat?.launchDeg) ? `${bat.launchDeg.toFixed(1)}° · ${bat.plane}` : "–"}</dd></div>
          <div><dt>Carry</dt><dd>{Number.isFinite(shot.distance) ? `${Math.round(shot.distance)} m` : Number.isFinite(ball.carry) ? `${ball.carry} m` : (ball.carryUnavailableReason ? `Unavailable — ${ball.carryUnavailableReason}` : "–")}</dd></div>
          <div><dt>Exit speed</dt><dd>{(ball.exitSpeed ?? ball.speed) ? `${ball.exitSpeed ?? ball.speed} km/h` : "–"}</dd></div>
          <div><dt>Result</dt><dd>{runText(ball)}</dd></div>
        </dl>
      )}
    </div>
  );
}

/**
 * Ball tracking hub. Bowling: Hawk-Eye path + DRS panel for the selected ball,
 * and a beehive of every delivery. Batting: shot tracker for the selected ball,
 * and a contact map of every shot.
 */
export default function BallTracking({ deliveries = [], selected: chosen, hand = "right", ropeM = 65, labelOf, onSelect }) {
  // Opened on a ball without a tracked delivery: start with the last one that has it.
  const [picked, setPicked] = useState(false);
  const selected = useMemo(() => (picked || !chosen || hawkPath(chosen, { hand }) ? chosen
    : [...deliveries].reverse().find((d) => hawkPath(d, { hand })) || chosen), [picked, chosen, deliveries, hand]);
  const choose = (id) => { setPicked(true); onSelect?.(id); };
  const hasShot = Boolean(selected?.angles?.bat || (selected?.contact && Number.isFinite(selected?.angleDeg)));
  const [side, setSide] = useState(selected?.side === "batting" && hasShot ? "bat" : "bowl");
  const [filter, setFilter] = useState("all");
  const idx = deliveries.findIndex((d) => d.id === selected?.id);
  const step = (dir) => {
    const next = deliveries[Math.max(0, Math.min(deliveries.length - 1, (idx < 0 ? deliveries.length - 1 : idx) + dir))];
    if (next) choose(next.id);
  };
  const path = useMemo(() => {
    const p = hawkPath(selected, { hand });
    return p ? { ...p, hitting: selected?.angles?.bowl?.stumps?.hitting } : null;
  }, [selected, hand]);
  const decision = useMemo(() => hawkEyeDecision(selected?.angles?.bowl, { contact: Boolean(selected?.contact) }), [selected]);
  const hive = useMemo(() => beehivePoints(deliveries).filter((p) => passes(p.d, filter)), [deliveries, filter]);
  const contacts = useMemo(() => contactPoints(deliveries).filter((p) => passes(p.d, filter)), [deliveries, filter]);

  if (!deliveries.length) return <p className="mc-note">Record a ball to see ball tracking.</p>;
  return (
    <div className="bt">
      <div className="bt-head">
        <div className="mc-seg mc-seg-sm" role="group" aria-label="Tracking view">
          <button className={side === "bowl" ? "on" : ""} onClick={() => setSide("bowl")}>Bowling</button>
          <button className={side === "bat" ? "on" : ""} onClick={() => setSide("bat")}>Batting</button>
        </div>
        <div className="bt-step">
          <button onClick={() => step(-1)} disabled={idx === 0} aria-label="Previous ball">‹</button>
          <span>Ball {labelOf?.get(selected?.id) || idx + 1}<em>{runText(selected)}</em></span>
          <button onClick={() => step(1)} disabled={idx === deliveries.length - 1 || idx < 0} aria-label="Next ball">›</button>
        </div>
      </div>

      {side === "bowl" ? (
        <>
          <section className="bt-block">
            <h3>Ball path</h3>
            {path ? (
              <>
                <HawkEyeView path={path} hand={hand} />
                <DecisionPanel decision={decision} />
                <p className="bt-note">Solid: tracked flight · orange: projected path to the stumps. Ball drawn larger than life, as on TV.</p>
              </>
            ) : <p className="mc-note">This ball’s path was not measured: it was entered by hand, or its bounce was not seen. Use the arrows to choose another ball.</p>}
          </section>
          <section className="bt-block">
            <h3>Beehive: where each ball passed the batter</h3>
            <div className="bt-filters">{FILTERS.map(([k, t]) => <button key={k} className={filter === k ? "on" : ""} onClick={() => setFilter(k)}>{t}</button>)}</div>
            <FrontOn points={hive} hand={hand} selectedId={selected?.id} onSelect={choose} label="Beehive of deliveries at the batting crease"
              empty="No tracked deliveries for this filter" />
            <Legend />
          </section>
        </>
      ) : (
        <>
          <section className="bt-block">
            <h3>Shot tracker</h3>
            <ShotTracker ball={selected} hand={hand} ropeM={ropeM} />
          </section>
          <section className="bt-block">
            <h3>Contact map: where the bat met the ball</h3>
            <div className="bt-filters">{FILTERS.map(([k, t]) => <button key={k} className={filter === k ? "on" : ""} onClick={() => setFilter(k)}>{t}</button>)}</div>
            <FrontOn points={contacts} hand={hand} selectedId={selected?.id} onSelect={choose} maxY={1.6}
              label="Contact points of every shot" empty="No bat contact recorded yet" />
            <Legend />
          </section>
        </>
      )}
    </div>
  );
}
