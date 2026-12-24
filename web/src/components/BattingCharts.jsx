import { useMemo, useState } from "react";
import {
  PITCH_BANDS, batSpeedSeries, beehive, classifyShot, flightStats, pitchMap,
  shotFlights, flightViewM, shotMix, swingGeometry, wagonSpokes,
} from "../lib/battingCharts";

/* Outcome colours: the same key on the pitch map, wagon wheel and shot distance. */
const KIND = {
  dot: { label: "Dot ball", color: "#8f8f8a" },
  runs: { label: "1–3 runs", color: "#4c9bff" },
  four: { label: "4 runs", color: "#d0fd20" },
  six: { label: "6 runs", color: "#ffb020" },
  wicket: { label: "Wicket", color: "#f0503f" },
};
const RUN_COLOR = { 0: "#9fb3a4", [-1]: "#ff8a7a", 1: "#ffffff", 2: "#8fc4ff", 3: "#8fc4ff", 4: "#d4f24a", 6: "#ffb020" }   /* on grass, as in WagonField */;

function Card({ title, note, children, stats }) {
  return (
    <section className="bc-card">
      <header><h3>{title}</h3></header>
      {stats && <div className="bc-stats">{stats.map(([l, v]) => <div key={l}><span>{l}</span><b>{v ?? "–"}</b></div>)}</div>}
      {children}
      {note && <p className="bc-note">{note}</p>}
    </section>
  );
}

function Legend({ items }) {
  return (
    <ul className="bc-legend">
      {items.map(([label, color]) => <li key={label}><i style={{ background: color }} />{label}</li>)}
    </ul>
  );
}

const Empty = ({ children }) => <div className="bc-empty">{children}</div>;
const ballName = (labelOf, d, i) => `Ball ${labelOf?.get?.(d?.id) || i + 1}`;

/* ───────── Wagon wheel ───────── */
function WagonWheel({ deliveries, hand, ropeM, labelOf }) {
  const spokes = useMemo(() => wagonSpokes(deliveries, ropeM, { scoringOnly: false }), [deliveries, ropeM]);
  const C = 190, R = 134;
  const s = hand === "left" ? 1 : -1;   // off side on the left for a right-hander
  const at = (deg, r) => { const a = (deg * Math.PI) / 180; return [C + s * Math.sin(a) * r, C + Math.cos(a) * r]; };
  const labels = [[180, "Behind wicket"], [140, "Third man"], [-140, "Fine leg"], [90, "Point"], [-90, "Square leg"],
    [52, "Cover"], [-52, "Midwicket"], [20, "Long off"], [-20, "Long on"], [0, "Straight"]];
  const runs = spokes.reduce((t, p) => t + Math.max(0, p.runs), 0);
  return (
    <Card title="Batting wagon wheel"
      stats={[["Shots", spokes.length], ["Runs", runs], ["Boundaries", spokes.filter((p) => p.runs >= 4).length]]}>
      {spokes.length ? (
        <svg viewBox="-14 6 408 372" className="bc-svg" role="img" aria-label={`Wagon wheel of ${spokes.length} shots`}>
          <circle cx={C} cy={C} r={R + 8} className="bc-ground-edge" />
          <circle cx={C} cy={C} r={R} className="bc-ground" />
          <circle cx={C} cy={C} r={R * 0.46} className="bc-ring" />
          {[0, 45, 90, 135].map((a) => { const p = at(a, R), q = at(a + 180, R); return <line key={a} x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} className="bc-sector" />; })}
          <rect x={C - 7} y={C - 16} width="14" height="46" rx="2" className="bc-pitch" />
          {spokes.map((p, i) => {
            const e = at(p.angleDeg, R * p.reach);
            return (
              <g key={p.id ?? i} className="bc-hover">
                <line x1={C} y1={C} x2={e[0]} y2={e[1]} stroke={RUN_COLOR[p.runs] || RUN_COLOR[1]} strokeWidth="2" strokeLinecap="round" />
                <circle cx={e[0]} cy={e[1]} r="4.5" fill={RUN_COLOR[p.runs] || RUN_COLOR[1]} stroke="#fff" strokeWidth="1.5" />
                <line x1={C} y1={C} x2={e[0]} y2={e[1]} stroke="transparent" strokeWidth="12">
                  <title>{`${ballName(labelOf, p.d, i)} · ${p.runs === -1 ? "out" : `${p.runs} run${p.runs === 1 ? "" : "s"}`} · ${p.region} · ${p.carry} m`}</title>
                </line>
              </g>
            );
          })}
          <circle cx={C} cy={C} r="4" fill="#fff" />
          {labels.map(([a, t]) => { const p = at(a, R + 24); return <text key={t} x={p[0]} y={p[1] + 4} className="bc-region" textAnchor="middle">{t}</text>; })}
        </svg>
      ) : <Empty>No shot with a measured direction yet.</Empty>}
      <Legend items={[["No run", RUN_COLOR[0]], ["1 run", RUN_COLOR[1]], ["2–3 runs", RUN_COLOR[2]], ["4 runs", RUN_COLOR[4]], ["6 runs", RUN_COLOR[6]], ...(spokes.some((p) => p.runs === -1) ? [["Out", RUN_COLOR[-1]]] : [])]} />
    </Card>
  );
}

/* ───────── 3D ball trajectory and shot distance ───────── */
function ShotDistance({ deliveries, hand, ropeM, labelOf }) {
  const all = useMemo(() => shotFlights(deliveries), [deliveries]);
  const st = flightStats(all);
  const shown = useMemo(() => {
    const recent = all.slice(-8);
    return st && !recent.includes(st.longest) ? [st.longest, ...recent.slice(1)] : recent;
  }, [all, st]);
  const viewM = flightViewM(shown, ropeM);
  const k = 160 / Math.max(viewM, 25, (st?.longest?.carry || 0) * 1.04);
  const ox = 190, oy = 170;
  const lat = hand === "left" ? 1 : -1;
  // Oblique view: straight down the ground runs up and to the right.
  const P = (x, z, h = 0) => { const l = lat * x; return [ox + (z * 0.78 + l * 0.62) * k, oy - (z * 0.34 - l * 0.44) * k - h * k * 0.95]; };
  const rope = Array.from({ length: 73 }, (_, i) => { const a = (i / 72) * 2 * Math.PI; return P(Math.sin(a) * viewM, Math.cos(a) * viewM).join(","); }).join(" ");
  const placed = [];   // distances already written, so two never land on each other
  const free = ([x, y]) => { const ok = placed.every((q) => Math.abs(q[0] - x) > 34 || Math.abs(q[1] - y) > 13); if (ok) placed.push([x, y]); return ok; };
  const labelled = new Set(shown.length <= 4 ? [st?.longest, ...shown].filter((f) => f && free(P(f.x, f.z))) : [st?.longest]);
  const pitch = [[-1.5, -1], [1.5, -1], [1.5, 21], [-1.5, 21]].map(([x, z]) => P(x, z).join(",")).join(" ");
  return (
    <Card title="3D ball trajectory and shot distance"
      stats={st ? [["Longest shot", `${Math.round(st.longest.carry)} m`], ["Peak height", `${Math.round(st.highest.peak)} m`],
        ["Launch (longest)", Number.isFinite(st.launch) ? `${Math.round(st.launch)}°` : null]] : null}>
      {shown.length ? (
        <svg viewBox="0 0 380 300" className="bc-svg" role="img" aria-label={`Flight of ${shown.length} shots; longest ${Math.round(st.longest.carry)} metres`}>
          <polygon points={rope} className="bc-ground" />
          {[0.25, 0.5, 0.75].map((f) => (
            <polygon key={f} className="bc-ring" fill="none"
              points={Array.from({ length: 49 }, (_, i) => { const a = (i / 48) * 2 * Math.PI; return P(Math.sin(a) * viewM * f, Math.cos(a) * viewM * f).join(","); }).join(" ")} />
          ))}
          <polygon points={pitch} className="bc-pitch" />
          {shown.map((f, i) => {
            const n = 28;
            const pts = Array.from({ length: n + 1 }, (_, j) => { const s = j / n; return P(f.x * s, f.z * s, 4 * f.peak * s * (1 - s)).join(","); }).join(" ");
            const end = P(f.x, f.z);
            const top = P(f.x / 2, f.z / 2, f.peak);
            const longest = f === st.longest;
            const color = KIND[f.kind]?.color || KIND.runs.color;
            return (
              <g key={f.id ?? i} className="bc-hover">
                <polyline points={pts} fill="none" stroke={longest ? "#ffb020" : color} strokeWidth={longest ? 2.6 : 2}
                  strokeDasharray={longest ? "6 4" : undefined} strokeLinecap="round" />
                <line x1={top[0]} y1={top[1]} x2={P(f.x / 2, f.z / 2)[0]} y2={P(f.x / 2, f.z / 2)[1]} className="bc-drop" />
                <circle cx={end[0]} cy={end[1]} r="4.5" fill={color} stroke="#fff" strokeWidth="1.5" />
                {labelled.has(f) && <text x={end[0] > 330 ? end[0] - 9 : end[0] + 7} y={end[0] > 330 ? end[1] - 9 : end[1] + 4} textAnchor={end[0] > 330 ? "end" : "start"} className={`bc-dist${longest ? " top" : ""}`}>{Math.round(f.carry)} m</text>}
                <polyline points={pts} fill="none" stroke="transparent" strokeWidth="12">
                  <title>{`${ballName(labelOf, f.d, i)} · ${Math.round(f.carry)} m · peak ${f.peak.toFixed(1)} m${Number.isFinite(f.launch) ? ` · launch ${Math.round(f.launch)}°` : ""}`}</title>
                </polyline>
              </g>
            );
          })}
          <circle cx={P(0, 0)[0]} cy={P(0, 0)[1]} r="3.5" fill="#fff" />
        </svg>
      ) : <Empty>No hit with a measured carry yet.</Empty>}
      {shown.length > 0 && <p className="bc-note">{viewM < ropeM ? `Closer view: the edge is ${viewM} m from the bat and the rope, at ${ropeM} m, is outside it.` : `The edge is the rope, ${ropeM} m from the bat.`}</p>}
      <Legend items={[["Longest (dashed)", "#ffb020"], ...["dot", "runs", "four", "six"].map((k2) => [KIND[k2].label, KIND[k2].color])]} />
    </Card>
  );
}

/* ───────── Delivery pitch map ───────── */
function DeliveryPitchMap({ deliveries, labelOf }) {
  const pts = useMemo(() => pitchMap(deliveries), [deliveries]);
  const X0 = 96, W = 176, Y0 = 46, LEN = 16, H = 330;
  const px = (xr) => X0 + W / 2 + Math.max(-1.45, Math.min(1.45, xr)) * (W / 3);
  const py = (z) => Y0 + (Math.min(LEN, Math.max(0, z)) / LEN) * H;
  return (
    <Card title="Delivery pitch map" note="Bounce point of each delivery. Off side on the right for both hands.">
      {pts.length ? (
        <svg viewBox="0 0 300 420" className="bc-svg" role="img" aria-label={`Pitch map of ${pts.length} deliveries`}>
          <text x={X0 + W / 2} y="20" className="bc-axis-t" textAnchor="middle">BATTER</text>
          <rect x={X0} y={Y0 - 14} width={W} height={H + 14} rx="6" className="bc-pitch-big" />
          {PITCH_BANDS.map((b, i) => (
            <g key={b.label}>
              <rect x={X0} y={py(b.from)} width={W} height={py(b.to) - py(b.from)} className={i % 2 ? "bc-band alt" : "bc-band"} />
              <line x1={X0} x2={X0 + W} y1={py(b.to)} y2={py(b.to)} className="bc-band-line" />
              <text x={X0 - 8} y={(py(b.from) + py(b.to)) / 2 + 4} className="bc-axis" textAnchor="end">{b.label}</text>
            </g>
          ))}
          <line x1={X0} x2={X0 + W} y1={py(0)} y2={py(0)} className="bc-crease" />
          <line x1={X0} x2={X0 + W} y1={py(1.22)} y2={py(1.22)} className="bc-crease" />
          {[-0.114, 0, 0.114].map((x) => <rect key={x} x={px(x) - 2} y={py(0) - 12} width="4" height="12" className="bc-stump" />)}
          {[-0.5, 0.5].map((x) => <line key={x} x1={px(x)} x2={px(x)} y1={py(0)} y2={py(LEN)} className="bc-dash" />)}
          {pts.map((p, i) => (
            <circle key={p.id} cx={px(p.xr)} cy={py(p.lengthM)} r="7" fill={KIND[p.kind].color} stroke="#fff" strokeWidth="1.5" className="bc-hover">
              <title>{`${ballName(labelOf, p.d, i)} · ${p.d.lengthZone || ""} ${p.lengthM.toFixed(1)} m · ${p.d.line || ""} · ${KIND[p.kind].label}`}</title>
            </circle>
          ))}
          <text x={px(-1)} y={Y0 + H + 22} className="bc-axis" textAnchor="middle">Leg</text>
          <text x={px(0)} y={Y0 + H + 22} className="bc-axis" textAnchor="middle">Middle</text>
          <text x={px(1)} y={Y0 + H + 22} className="bc-axis" textAnchor="middle">Off</text>
        </svg>
      ) : <Empty>No delivery with a tracked bounce yet.</Empty>}
      <Legend items={["dot", "runs", "four", "six", "wicket"].map((k2) => [KIND[k2].label, KIND[k2].color])} />
    </Card>
  );
}

/* ───────── Beehive ───────── */
function Beehive({ deliveries, labelOf }) {
  const pts = useMemo(() => beehive(deliveries), [deliveries]);
  const X0 = 46, W = 300, Y0 = 16, H = 230, XR = 1.2, YM = 2;
  const px = (xr) => X0 + ((Math.max(-XR, Math.min(XR, xr)) + XR) / (2 * XR)) * W;
  const py = (y) => Y0 + H - (Math.max(0, Math.min(YM, y)) / YM) * H;
  const conn = pts.filter((p) => p.connected).length;
  return (
    <Card title="Beehive" note="Where each ball reached the batter, as the bowler sees it. Off side on the right for both hands."
      stats={[["Connected", conn], ["Missed", pts.length - conn]]}>
      {pts.length ? (
        <svg viewBox="0 0 360 290" className="bc-svg" role="img" aria-label={`Beehive: ${conn} connected, ${pts.length - conn} missed`}>
          <rect x={X0} y={Y0} width={W} height={H} rx="6" className="bc-plot" />
          {[1, 2, 3, 4, 5].map((i) => <line key={`v${i}`} x1={X0 + (W / 6) * i} x2={X0 + (W / 6) * i} y1={Y0} y2={Y0 + H} className="bc-grid" />)}
          {[0.5, 1, 1.5].map((y) => <line key={`h${y}`} x1={X0} x2={X0 + W} y1={py(y)} y2={py(y)} className="bc-grid" />)}
          {[0.5, 1, 1.5].map((y) => <text key={`l${y}`} x={X0 - 6} y={py(y) + 4} className="bc-axis" textAnchor="end">{y} m</text>)}
          {[-0.114, 0, 0.114].map((x) => <rect key={x} x={px(x) - 3} y={py(0.711)} width="6" height={py(0) - py(0.711)} className="bc-stump" />)}
          <rect x={px(-0.114) - 3} y={py(0.711) - 3} width={px(0.114) - px(-0.114) + 6} height="4" className="bc-stump" />
          {pts.map((p, i) => (
            <circle key={p.id ?? i} cx={px(p.xr)} cy={py(p.y)} r="7" fill={p.connected ? "#d0fd20" : "#f0503f"} stroke="#fff" strokeWidth="1.5" className="bc-hover">
              <title>{`${ballName(labelOf, p.d, p.index)} · ${p.connected ? "connected" : "missed"} · ${p.y.toFixed(2)} m high · ${Math.round(Math.abs(p.xr) * 100)} cm ${p.xr >= 0 ? "off" : "leg"} side`}</title>
            </circle>
          ))}
          <text x={X0 + 6} y={Y0 + H + 18} className="bc-axis">Leg</text>
          <text x={X0 + W - 6} y={Y0 + H + 18} className="bc-axis" textAnchor="end">Off</text>
          <text x={X0 + W / 2} y={Y0 + H + 34} className="bc-axis" textAnchor="middle">Lateral position at the batting crease</text>
        </svg>
      ) : <Empty>No ball reached the batter in a tracked clip yet.</Empty>}
      <Legend items={[["Connected", "#d0fd20"], ["Missed", "#f0503f"]]} />
    </Card>
  );
}

/* ───────── Bat speed ───────── */
const PRO_REF = 105;   // km/h, a typical elite bat speed at the hit (reference line)
function BatSpeed({ deliveries, labelOf }) {
  const s = useMemo(() => batSpeedSeries(deliveries, labelOf), [deliveries, labelOf]);
  const [hover, setHover] = useState(null);
  const pts = s.points;
  const X0 = 46, W = 300, Y0 = 14, H = 170;
  const ks = [...pts.map((p) => p.kmh), PRO_REF];
  const lo = Math.floor((Math.min(...ks) - 8) / 10) * 10, hi = Math.ceil((Math.max(...ks) + 8) / 10) * 10;
  const px = (i) => X0 + (pts.length > 1 ? (i / (pts.length - 1)) * W : W / 2);
  const py = (v) => Y0 + H - ((v - lo) / Math.max(1, hi - lo)) * H;
  const ticks = [lo, Math.round((lo + hi) / 2), hi];
  const h = hover != null ? pts[hover] : null;
  return (
    <Card title="Bat speed analysis"
      stats={[["Maximum bat speed", s.max ? `${s.max} km/h` : null], ["Average bat speed", s.avg ? `${s.avg} km/h` : null]]}
      note={pts.length ? `${s.tracked ? `Filled points: the bat was followed in the video (${s.tracked} of ${pts.length}). ` : ""}${s.tracked < pts.length ? "Open points: the least speed that sends the ball off that fast. " : ""}Estimates from one camera.` : null}>
      {pts.length ? (
        <div className="bc-plotwrap" onMouseLeave={() => setHover(null)}>
          <svg viewBox="0 0 360 222" className="bc-svg" role="img" aria-label={`Bat speed for ${pts.length} shots, maximum ${s.max} km/h`}
            onMouseMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const x = ((e.clientX - r.left) / r.width) * 360;
              let best = 0; pts.forEach((_, i) => { if (Math.abs(px(i) - x) < Math.abs(px(best) - x)) best = i; });
              setHover(best);
            }}>
            {ticks.map((t) => (
              <g key={t}><line x1={X0} x2={X0 + W} y1={py(t)} y2={py(t)} className="bc-grid" /><text x={X0 - 6} y={py(t) + 4} className="bc-axis" textAnchor="end">{t}</text></g>
            ))}
            <line x1={X0} x2={X0 + W} y1={py(PRO_REF)} y2={py(PRO_REF)} className="bc-ref" />
            <text x={X0 + W} y={py(PRO_REF) - 5} className="bc-axis" textAnchor="end">Pro reference {PRO_REF}</text>
            {pts.length > 1 && <polyline points={pts.map((p, i) => `${px(i)},${py(p.kmh)}`).join(" ")} fill="none" stroke="#4c9bff" strokeWidth="2" strokeLinejoin="round" />}
            {h && <line x1={px(hover)} x2={px(hover)} y1={Y0} y2={Y0 + H} className="bc-cross" />}
            {pts.map((p, i) => (
              <circle key={p.id ?? i} cx={px(i)} cy={py(p.kmh)} r={hover === i ? 6 : 4.5}
                fill={p.src === "tracked" ? "#4c9bff" : "#0b0b0b"} stroke="#4c9bff" strokeWidth="2" />
            ))}
            {pts.map((p, i) => (pts.length <= 12 || i % Math.ceil(pts.length / 12) === 0) && (
              <text key={`x${p.id ?? i}`} x={px(i)} y={Y0 + H + 16} className="bc-axis" textAnchor="middle">{p.label}</text>
            ))}
            <text x={X0 + W / 2} y={Y0 + H + 32} className="bc-axis" textAnchor="middle">Ball · km/h</text>
          </svg>
          {h && (
            <div className="bc-tip" style={{ left: `${(px(hover) / 360) * 100}%` }}>
              <b>Ball {h.label}: {h.kmh} km/h</b><span>{h.src === "tracked" ? "tracked swing" : `estimated · ${h.src}`}{h.runs >= 0 ? ` · ${h.runs} runs` : ""}</span>
            </div>
          )}
        </div>
      ) : <Empty>No hit with a measured exit speed yet.</Empty>}
      <Legend items={[["Bat speed (filled = tracked swing)", "#4c9bff"], ["Pro reference", "#a6a6a0"]]} />
    </Card>
  );
}

/* ───────── Bat swing path ───────── */
function SwingPath({ deliveries, selected, labelOf }) {
  const pick = useMemo(() => {
    const ok = (d) => d && swingGeometry(d);
    if (ok(selected)) return selected;
    for (let i = deliveries.length - 1; i >= 0; i--) if (ok(deliveries[i])) return deliveries[i];
    return null;
  }, [deliveries, selected]);
  const g = pick ? swingGeometry(pick) : null;
  const S = 92, GX = 160, GY = 214;
  const X = (h) => GX + h * S, Y = (y) => GY - y * S;
  const batAt = (p) => {
    const dh = p.h - g.pivot.h, dy = p.y - g.pivot.y, n = Math.hypot(dh, dy) || 1;
    return [X(g.pivot.h), Y(g.pivot.y), X(g.pivot.h + (dh / n) * g.batLen), Y(g.pivot.y + (dy / n) * g.batLen)];
  };
  const mid = g && g.points.filter((p) => p.t > g.top.t && p.t < g.impact.t);
  const midP = mid?.length ? mid[Math.floor(mid.length / 2)] : null;
  // Motion-found bat positions jitter frame to frame: a 3-point median keeps
  // the arc and drops single-frame jumps (drawing only; angles use raw points).
  const swingPts = g ? (() => {
    const raw = g.points.filter((p) => p.t <= g.impact.t + 0.05);
    const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    return raw.map((p, i) => {
      const w = raw.slice(Math.max(0, i - 1), i + 2);
      return { h: med(w.map((q) => q.h)), y: med(w.map((q) => q.y)) };
    });
  })() : [];
  return (
    <Card title="Bat swing path"
      stats={g ? [["Backlift angle", `${g.backliftDeg}°`], ["Downswing time", g.durationMs ? `${g.durationMs} ms` : "Not seen"], ["Bat angle at impact", `${g.impactDeg}°`]] : null}
      note={g ? `${ballName(labelOf, pick, deliveries.indexOf(pick))} · side-on, bowler to the right · ${g.src === "wrists + bat" ? "bat followed from the batter's wrists (pose model)" : g.src === "bat model" ? "bat detected by the model" : "bat found from motion"} · ${g.confidence} confidence${g.heights === "batter" ? " · heights scaled to the batter" : g.heights === "relative" ? " · heights relative (camera tilt not set)" : ""}${g.footwork ? ` · ${g.footwork}` : ""}`
        : null}>
      {g ? (
        <svg viewBox="0 0 360 236" className="bc-svg" role="img" aria-label={`Bat swing: backlift ${g.backliftDeg} degrees, impact ${g.impactDeg} degrees`}>
          <line x1="16" x2="344" y1={GY} y2={GY} className="bc-groundline" />
          {/* batter, side-on: back foot, front foot, hips, shoulders, head */}
          <g className="bc-body">
            <polyline points={`${X(-0.28)},${Y(0)} ${X(-0.12)},${Y(0.45)} ${X(-0.05)},${Y(0.9)} ${X(0.2)},${Y(0.5)} ${X(0.38)},${Y(0)}`} />
            <line x1={X(-0.05)} y1={Y(0.9)} x2={X(-0.1)} y2={Y(1.42)} />
            <polyline points={`${X(-0.1)},${Y(1.36)} ${X(-0.02)},${Y(1.15)} ${X(g.pivot.h)},${Y(g.pivot.y)}`} />
            <circle cx={X(-0.12)} cy={Y(1.58)} r={0.13 * S} />
          </g>
          {swingPts.length > 1 && <polyline points={swingPts.map((p) => `${X(p.h)},${Y(p.y)}`).join(" ")} className="bc-swing" />}
          {[g.top, midP].filter(Boolean).map((p, i) => { const b = batAt(p); return <line key={i} x1={b[0]} y1={b[1]} x2={b[2]} y2={b[3]} className="bc-bat ghost" />; })}
          {(() => { const b = batAt(g.impact); return <><line x1={b[0]} y1={b[1]} x2={b[2]} y2={b[3]} className="bc-bat" /><circle cx={b[2]} cy={b[3]} r="6" fill="#f0503f" /></>; })()}
          <text x={X(g.top.h)} y={Math.max(14, Y(g.top.y) - 10)} className="bc-lbl" textAnchor="middle">Backlift</text>
          {midP && <text x={X(midP.h) + 12} y={Y(midP.y)} className="bc-lbl">Downswing</text>}
          <text x={batAt(g.impact)[2] + 10} y={batAt(g.impact)[3] - 6} className="bc-lbl">Impact</text>
        </svg>
      ) : <Empty>Bat tracking comes from the Python engine. Start it, then analyse a clip that shows the batter.</Empty>}
    </Card>
  );
}

/* ───────── Shot classification ───────── */
function ShotClassification({ deliveries, selected }) {
  const mix = useMemo(() => shotMix(deliveries), [deliveries]);
  const C = 110, R = 92, r = 54;
  let acc = 0;
  const arcs = mix.rows.map((t) => {
    const a0 = (acc / mix.total) * 2 * Math.PI; acc += t.count;
    const a1 = (acc / mix.total) * 2 * Math.PI;
    const p = (a, rad) => [C + Math.sin(a) * rad, C - Math.cos(a) * rad];
    const big = a1 - a0 > Math.PI ? 1 : 0;
    const [x0, y0] = p(a0, R), [x1, y1] = p(a1, R), [x2, y2] = p(a1, r), [x3, y3] = p(a0, r);
    const d = mix.rows.length === 1
      ? `M ${C} ${C - R} A ${R} ${R} 0 1 1 ${C - 0.01} ${C - R} L ${C - 0.01} ${C - r} A ${r} ${r} 0 1 0 ${C} ${C - r} Z`
      : `M ${x0} ${y0} A ${R} ${R} 0 ${big} 1 ${x1} ${y1} L ${x2} ${y2} A ${r} ${r} 0 ${big} 0 ${x3} ${y3} Z`;
    return { ...t, d };
  });
  const sel = classifyShot(selected);
  return (
    <Card title="Shot classification"
      note={sel ? `Selected ball: ${sel.shot}. Type comes from direction, launch, carry, length and ball height at the hit.` : "Type comes from direction, launch, carry, length and ball height at the hit."}>
      {mix.total ? (
        <div className="bc-donut">
          <svg viewBox="0 0 220 220" className="bc-svg bare" role="img" aria-label={`${mix.total} shots by type`}>
            {arcs.map((a) => <path key={a.key} d={a.d} fill={a.color} stroke="#0b0b0b" strokeWidth="1.5" className="bc-hover"><title>{`${a.label}: ${a.count} (${Math.round((a.count / mix.total) * 100)}%)`}</title></path>)}
            <text x={C} y={C - 2} className="bc-big" textAnchor="middle">{mix.total}</text>
            <text x={C} y={C + 16} className="bc-axis" textAnchor="middle">shots</text>
          </svg>
          <ul className="bc-legend col">
            {mix.rows.map((t) => <li key={t.key}><i style={{ background: t.color }} />{t.label}<b>{t.count}</b>{t.shots.some((s) => s.label !== t.label) && <small>{t.shots.map((s) => `${s.label}${s.count > 1 ? ` ×${s.count}` : ""}`).join(", ")}</small>}</li>)}
          </ul>
        </div>
      ) : <Empty>No hit recorded yet.</Empty>}
    </Card>
  );
}

/** Batting dashboard: seven charts from the logged balls of one batter hand. */
export default function BattingCharts({ deliveries = [], selected = null, hand = "right", ropeM = 65, labelOf }) {
  // Charts with nothing to draw are named in one line instead of leaving empty boxes.
  const hasSwing = Boolean((selected && swingGeometry(selected)) || deliveries.some((d) => swingGeometry(d)));
  const missing = [!beehive(deliveries).length && "the beehive", !hasSwing && "the bat swing path", !batSpeedSeries(deliveries, labelOf).points.length && "bat speed"].filter(Boolean);
  return (
    <>
      <div className="bc-grid">
        <WagonWheel deliveries={deliveries} hand={hand} ropeM={ropeM} labelOf={labelOf} />
        <ShotDistance deliveries={deliveries} hand={hand} ropeM={ropeM} labelOf={labelOf} />
        <DeliveryPitchMap deliveries={deliveries} labelOf={labelOf} />
        {!missing.includes("the beehive") && <Beehive deliveries={deliveries} labelOf={labelOf} />}
        {!missing.includes("bat speed") && <BatSpeed deliveries={deliveries} labelOf={labelOf} />}
        {hasSwing && <SwingPath deliveries={deliveries} selected={selected} labelOf={labelOf} />}
        <ShotClassification deliveries={deliveries} selected={selected} />
      </div>
      {missing.length > 0 && <p className="bc-missing">Not shown yet: {missing.join(", ").replace(/, ([^,]*)$/, " and $1")}. {missing.length > 1 ? "They need" : "It needs"} a ball analysed by the Python engine.</p>}
    </>
  );
}
