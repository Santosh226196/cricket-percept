import { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  LINE_BANDS, appealCounts, groundOrAir, innings, inningsSummary, lengthLine, manhattan, matchFigures, paceSeries,
  rateSeries, scoringAreas, scoringSplit, shotTable,
} from "../lib/matchGraphs";
import { umpireCalls } from "../lib/umpire";

/* Lime, blue and amber stay apart for colour-blind viewers (checked in pairs);
   wickets are red and always carry a W. */
const C = { main: "#d0fd20", second: "#4c9bff", third: "#ffb020", wicket: "#f0503f", quiet: "#5b5b57", ref: "#a6a6a0" };

/** Width of the card, so type stays the same size on every screen. */
export function useWidth(fallback = 420) {
  const ref = useRef(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    if (!ref.current) return undefined;
    const ro = new ResizeObserver(([e]) => setW(Math.max(240, Math.round(e.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

/** Round axis steps: 0, 5, 10 … */
function ticks(max, n = 4) {
  const raw = Math.max(1, max) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = Math.max(1, [1, 2, 5, 10].map((k) => k * mag).find((s) => s >= raw));
  const out = [];
  for (let v = 0; v < max + step; v += step) out.push(v);
  return out;
}

function Tip({ tip, width }) {
  if (!tip) return null;
  const left = Math.max(70, Math.min(width - 70, tip.x));
  return (
    <div className="mg-tip" style={{ left, top: tip.y }} role="status">
      <b>{tip.title}</b>
      {tip.rows.map(([label, value, color]) => <span key={label}>{color && <i style={{ background: color }} />}<strong>{value}</strong>{label}</span>)}
    </div>
  );
}

const Key = ({ items }) => <ul className="mg-key">{items.map(([label, color, kind]) => <li key={label}><i className={kind || ""} style={{ background: color }} />{label}</li>)}</ul>;

/** Card with a title, one-line reading, the graph, and the same data as a table. */
function Card({ title, sub, table, empty, wide, children }) {
  const [asTable, setAsTable] = useState(false);
  const id = useId();
  return (
    <section className={`mg-card${wide ? " is-wide" : ""}`} aria-labelledby={id}>
      <header>
        <div><h3 id={id}>{title}</h3>{sub && <p>{sub}</p>}</div>
        {!empty && <button type="button" aria-pressed={asTable} onClick={() => setAsTable((v) => !v)}>{asTable ? "Graph" : "Table"}</button>}
      </header>
      {empty ? <p className="mg-empty">{empty}</p> : asTable ? (
        <div className="mg-tablewrap"><table>
          <thead><tr>{table.head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
          <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((c, j) => (j ? <td key={j}>{c ?? "–"}</td> : <th key={j} scope="row">{c}</th>))}</tr>)}</tbody>
        </table></div>
      ) : children}
    </section>
  );
}

const H = 230, PAD = { l: 34, r: 14, t: 16, b: 30 };

function YAxis({ marks, y, w }) {
  return marks.map((v) => (
    <g key={v}><line x1={PAD.l} x2={w - PAD.r} y1={y(v)} y2={y(v)} className={v ? "mg-grid" : "mg-base"} />
      <text x={PAD.l - 8} y={y(v) + 4} textAnchor="end" className="mg-axis">{v}</text></g>
  ));
}

/** A column with a rounded top and a flat foot. */
const column = (x, y, w, h, r) => {
  const k = Math.min(r, h, w / 2);
  return `M${x},${y + h} V${y + k} Q${x},${y} ${x + k},${y} H${x + w - k} Q${x + w},${y} ${x + w},${y + k} V${y + h} Z`;
};

function Manhattan({ balls }) {
  const [ref, w] = useWidth();
  const [tip, setTip] = useState(null);
  const overs = useMemo(() => manhattan(balls), [balls]);
  const marks = ticks(Math.max(6, ...overs.map((o) => o.runs + o.wickets * 1.6)));
  const top = marks.at(-1), y = (v) => H - PAD.b - (v / top) * (H - PAD.t - PAD.b);
  const slots = Math.max(6, overs.length), slot = (w - PAD.l - PAD.r) / slots, bw = Math.min(24, slot * 0.62);
  const best = overs.reduce((b, o) => (o.runs > (b?.runs ?? -1) ? o : b), null);
  const every = Math.ceil(slots / Math.max(1, Math.floor((w - PAD.l) / 26)));
  return (
    <Card title="Manhattan" sub={best ? `Best over: ${best.over}, ${best.runs} run${best.runs === 1 ? "" : "s"}` : null}
      table={{ head: ["Over", "Runs", "In boundaries", "Wickets", "Balls"], rows: overs.map((o) => [o.over, o.runs, o.boundary, o.wickets, o.balls.join(" ")]) }}>
      <div className="mg-plot" ref={ref}>
        <svg width={w} height={H} role="img" aria-label={`Runs in each over: ${overs.map((o) => `over ${o.over} ${o.runs}`).join(", ")}`}>
          <YAxis marks={marks} y={y} w={w} />
          {overs.map((o, i) => {
            const x = PAD.l + slot * i + (slot - bw) / 2, h1 = y(0) - y(o.other), h2 = y(0) - y(o.boundary), gap = o.other && o.boundary ? 2 : 0;
            const show = () => setTip({ x: x + bw / 2, y: y(o.runs) - 10, title: `Over ${o.over}${o.complete ? "" : " (in progress)"}`, rows: [["runs", o.runs], ["in boundaries", o.boundary, C.main], ["run or extras", o.other, C.second], ...(o.wickets ? [["wickets", o.wickets, C.wicket]] : [])] });
            return (
              <g key={o.over} tabIndex={0} className="mg-hit" onPointerEnter={show} onPointerLeave={() => setTip(null)} onFocus={show} onBlur={() => setTip(null)} aria-label={`Over ${o.over}: ${o.runs} runs, ${o.wickets} wickets`}>
                <rect x={PAD.l + slot * i} y={PAD.t} width={slot} height={H - PAD.t - PAD.b} fill="transparent" />
                {o.other > 0 && <path d={column(x, y(o.other), bw, h1, o.boundary ? 0 : 4)} fill={C.second} />}
                {o.boundary > 0 && <path d={column(x, y(o.runs), bw, Math.max(1, h2 - gap), 4)} fill={C.main} />}
                {Array.from({ length: o.wickets }, (_, k) => (
                  <g key={k} transform={`translate(${x + bw / 2} ${y(o.runs) - 11 - k * 17})`}><circle r="7.5" fill={C.wicket} /><text y="3.5" textAnchor="middle" className="mg-w">W</text></g>
                ))}
              </g>
            );
          })}
          {Array.from({ length: slots }, (_, i) => (i % every === 0 ? <text key={i} x={PAD.l + slot * (i + 0.5)} y={H - 11} textAnchor="middle" className="mg-axis">{i + 1}</text> : null))}
        </svg>
        <Tip tip={tip} width={w} />
      </div>
      <Key items={[["Boundaries", C.main], ["Run between wickets, extras", C.second], ["Wicket", C.wicket, "dot"]]} />
    </Card>
  );
}

/** Lines over the overs bowled, with a crosshair that reads every line at once. */
function Lines({ rows, series, yMarks, overs, tipOf, label, children, startOver = 0 }) {
  const [ref, w] = useWidth();
  const [at, setAt] = useState(null);
  const top = yMarks.at(-1), y = (v) => H - PAD.b - (Math.min(v, top) / top) * (H - PAD.t - PAD.b);
  const x = (o) => PAD.l + ((o - startOver) / Math.max(0.5, overs - startOver)) * (w - PAD.l - PAD.r);
  const nearest = (px) => rows.reduce((b, r, i) => (Math.abs(x(r.overs) - px) < Math.abs(x(rows[b].overs) - px) ? i : b), 0);
  const cur = at != null ? rows[at] : null;
  const step = Math.max(1, Math.ceil((overs - startOver) / Math.max(2, Math.floor((w - PAD.l) / 40))));
  return (
    <div className="mg-plot" ref={ref}>
      <svg width={w} height={H} role="img" aria-label={label} tabIndex={0}
        onPointerMove={(e) => setAt(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))} onPointerLeave={() => setAt(null)}
        onFocus={() => setAt((v) => v ?? rows.length - 1)} onBlur={() => setAt(null)}
        onKeyDown={(e) => { const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (s) { e.preventDefault(); setAt((v) => Math.max(0, Math.min(rows.length - 1, (v ?? rows.length - 1) + s))); } }}>
        <YAxis marks={yMarks} y={y} w={w} />
        {Array.from({ length: Math.floor((overs - startOver) / step) + 1 }, (_, i) => startOver + i * step).map((o) => <text key={o} x={x(o)} y={H - 11} textAnchor="middle" className="mg-axis">{o}</text>)}
        {cur && <line x1={x(cur.overs)} x2={x(cur.overs)} y1={PAD.t} y2={H - PAD.b} className="mg-cross" />}
        {children?.({ x, y, w })}
        {series.map((s) => {
          const pts = rows.filter((r) => Number.isFinite(r[s.key]));
          if (!pts.length) return null;
          const line = `${s.fromZero ? `${x(0)},${y(0)} ` : ""}${pts.map((r) => `${x(r.overs)},${y(r[s.key])}`).join(" ")}`;
          const end = pts.at(-1);
          return (
            <g key={s.key}>
              {s.area && <polygon points={`${line} ${x(end.overs)},${y(0)}`} fill={s.color} opacity=".1" />}
              <polyline points={line} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
              <circle cx={x(end.overs)} cy={y(end[s.key])} r="4.5" fill={s.color} stroke="#0b0b0b" strokeWidth="2" />
              {cur && Number.isFinite(cur[s.key]) && <circle cx={x(cur.overs)} cy={y(cur[s.key])} r="4.5" fill={s.color} stroke="#0b0b0b" strokeWidth="2" />}
            </g>
          );
        })}
        {series.some((s) => s.wickets) && rows.filter((r) => r.wicket).map((r) => (
          <g key={r.label + r.wickets} transform={`translate(${x(r.overs)} ${y(r.total)})`}><circle r="8" fill={C.wicket} stroke="#0b0b0b" strokeWidth="2" /><text y="3.5" textAnchor="middle" className="mg-w">W</text></g>
        ))}
      </svg>
      <Tip tip={cur ? { x: x(cur.overs), y: Math.max(8, y(Math.max(...series.map((s) => cur[s.key] || 0))) - 12), ...tipOf(cur) } : null} width={w} />
    </div>
  );
}

function Worm({ balls, target, totalOvers }) {
  const rows = useMemo(() => innings(balls), [balls]);
  const last = rows.at(-1);
  const overs = target ? totalOvers : Math.max(2, Math.ceil(last.overs));
  const marks = ticks(Math.max(10, last.total, target || 0));
  return (
    <Card title="Worm" sub={target ? `Dashed line: the pace needed to reach ${target}` : "Running total, ball by ball"}
      table={{ head: ["Ball", "Runs", "Total", "Wickets"], rows: rows.map((r) => [r.label, r.wicket ? "W" : r.runs, r.total, r.wickets]) }}>
      <Lines rows={rows} yMarks={marks} overs={overs} label={`Running total: ${last.total} for ${last.wickets} after ${last.overs.toFixed(1)} overs`}
        series={[{ key: "total", color: C.main, area: true, fromZero: true, wickets: true }]}
        tipOf={(r) => ({ title: `Ball ${r.label}`, rows: [["total", `${r.total}/${r.wickets}`, C.main], [r.wicket ? "wicket" : "this ball", r.wicket ? "W" : r.runs]] })}>
        {({ x, y, w }) => target ? (<>
          <line x1={x(0)} y1={y(0)} x2={x(totalOvers)} y2={y(target)} className="mg-ref" />
          <text x={w - PAD.r} y={Math.max(11, y(target) - 6)} textAnchor="end" className="mg-reflabel">Target {target}</text>
        </>) : null}
      </Lines>
    </Card>
  );
}

function RunRate({ balls, target, totalOvers }) {
  const rows = useMemo(() => rateSeries(balls, { target, totalOvers }), [balls, target, totalOvers]);
  const series = [{ key: "innings", color: C.main }, { key: "recent", color: C.second }, ...(target ? [{ key: "required", color: C.third }] : [])];
  const names = { innings: "Innings", recent: "Last 2 overs", required: "Required" };
  const last = rows.at(-1);
  return (
    <Card title="Run rate" sub={last ? `Now ${last.innings.toFixed(1)} an over, ${last.recent.toFixed(1)} in the last two` : null}
      empty={rows.length < 2 ? "Appears after the first over." : null}
      table={{ head: ["Ball", ...series.map((s) => names[s.key])], rows: rows.map((r) => [r.label, ...series.map((s) => r[s.key]?.toFixed(1))]) }}>
      {rows.length >= 2 && <>
        <Lines rows={rows} yMarks={ticks(Math.min(36, Math.max(6, ...rows.flatMap((r) => series.map((s) => r[s.key] || 0)))))} startOver={1} overs={Math.max(2, Math.ceil(last.overs))}
          label={`Run rate now ${last.innings}`} series={series}
          tipOf={(r) => ({ title: `After ${r.label}`, rows: series.filter((s) => Number.isFinite(r[s.key])).map((s) => [names[s.key].toLowerCase(), r[s.key].toFixed(1), s.color]) })} />
        <Key items={series.map((s) => [names[s.key], s.color, "line"])} />
      </>}
    </Card>
  );
}

/** Horizontal bars: name, bar, one number. */
function Bars({ rows, max, color = C.main }) {
  return (
    <ul className="mg-bars">
      {rows.map((r) => (
        <li key={r.label} title={r.detail} tabIndex={0} aria-label={`${r.label}: ${r.detail}`}>
          <span>{r.label}<small>{r.note}</small></span>
          <i><u style={{ width: `${max ? (r.value / max) * 100 : 0}%`, background: r.color || color }} /></i>
          <b>{r.text ?? r.value}</b>
        </li>
      ))}
    </ul>
  );
}

const SPLIT_COLOR = { dot: C.quiet, one: "#a9ceff", two: "#7ab3ff", three: C.second, four: C.main, six: C.third, extra: "#8f8f8a", wicket: C.wicket };
function Split({ balls }) {
  const { rows, total } = useMemo(() => scoringSplit(balls), [balls]);
  const shown = rows.filter((r) => r.balls);
  const max = Math.max(1, ...shown.map((r) => r.balls));
  const boundary = rows.filter((r) => r.key === "four" || r.key === "six").reduce((a, r) => a + r.runs, 0), all = rows.reduce((a, r) => a + r.runs, 0);
  return (
    <Card title="How the balls were scored" sub={all ? `${Math.round((boundary / all) * 100)}% of the runs came in boundaries` : `${total} balls`}
      table={{ head: ["Result", "Balls", "Share", "Runs"], rows: rows.map((r) => [r.label, r.balls, `${r.share}%`, r.runs]) }}>
      <Bars max={max} rows={shown.map((r) => ({ label: r.label, note: r.runs ? `${r.runs} run${r.runs === 1 ? "" : "s"}` : "", value: r.balls, color: SPLIT_COLOR[r.key], detail: `${r.balls} balls, ${r.share}% of all, ${r.runs} runs` }))} />
    </Card>
  );
}

function Shots({ balls }) {
  const rows = useMemo(() => shotTable(balls), [balls]);
  const top = rows.slice(0, 8), max = Math.max(1, ...top.map((r) => r.runs));
  return (
    <Card title="Runs by shot" sub={rows.length ? `${rows.length} different shots played${rows.length > 8 ? ", top 8 shown" : ""}` : null}
      empty={rows.length ? null : "Appears once a shot is measured."}
      table={{ head: ["Shot", "Balls", "Runs", "Strike rate", "4s and 6s"], rows: rows.map((r) => [r.shot, r.balls, r.runs, r.strikeRate, r.boundaries]) }}>
      <Bars max={max} rows={top.map((r) => ({ label: r.shot, note: `${r.balls} ball${r.balls === 1 ? "" : "s"}, SR ${r.strikeRate}`, value: r.runs, detail: `${r.runs} run${r.runs === 1 ? "" : "s"} off ${r.balls} balls, strike rate ${r.strikeRate}` }))} />
    </Card>
  );
}

/** One hue, dark to lime; the text on it switches for contrast. */
const shade = (k) => {
  const a = [34, 42, 10], b = [208, 253, 32], t = Math.max(0, Math.min(1, k));
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`;
};

function Areas({ balls, hand }) {
  const { areas, total, hits, offPct, legPct, unplaced } = useMemo(() => scoringAreas(balls), [balls]);
  const [tip, setTip] = useState(null);
  const S = 300, c = S / 2, R = 142, side = hand === "left" ? 1 : -1;
  const at = (deg, r) => { const a = (deg * Math.PI) / 180; return [c + side * Math.sin(a) * r, c + Math.cos(a) * r]; };
  const max = Math.max(1, ...areas.map((a) => a.runs));
  // The two behind-square areas run on to the keeper.
  const span = (z) => [z.lo === -150 ? -180 : z.lo, z.hi === 150 ? 180 : z.hi];
  return (
    <Card title="Scoring areas" sub={total ? `${offPct}% off side, ${legPct}% leg side` : null}
      empty={hits ? null : "Appears once a shot direction is measured."}
      table={{ head: ["Area", "Balls", "Runs", "Share"], rows: areas.map((a) => [a.key, a.balls, a.runs, `${a.share}%`]) }}>
      <div className="mg-plot mg-round">
        <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label={`Runs by area: ${areas.filter((a) => a.runs).map((a) => `${a.key} ${a.runs}`).join(", ")}`}>
          {areas.map((z) => {
            const [lo, hi] = span(z), p0 = at(lo, R), p1 = at(hi, R), m = at((lo + hi) / 2, R * (hi - lo < 30 ? 0.83 : 0.68)), k = z.runs / max;
            const show = () => setTip({ x: (m[0] / S) * 300, y: m[1] - 14, title: z.key, rows: [["runs", z.runs], ["balls", z.balls], ["of the runs", `${z.share}%`]] });
            return (
              <g key={z.key} tabIndex={0} className="mg-hit" onPointerEnter={show} onPointerLeave={() => setTip(null)} onFocus={show} onBlur={() => setTip(null)} aria-label={`${z.key}: ${z.runs} runs from ${z.balls} balls`}>
                <path d={`M${c},${c} L${p0} A${R},${R} 0 0 ${side < 0 ? 1 : 0} ${p1} Z`} fill={z.runs ? shade(0.15 + k * 0.85) : "#161616"} stroke="#0b0b0b" strokeWidth="2" />
                <text x={m[0]} y={m[1] - 2} textAnchor="middle" className={`mg-area${k > 0.3 ? " on-bright" : ""}`}>{z.runs}</text>
                <text x={m[0]} y={m[1] + 11} textAnchor="middle" className={`mg-area-name${k > 0.3 ? " on-bright" : ""}`}>{z.key}</text>
              </g>
            );
          })}
          <rect x={c - 5} y={c} width="10" height="40" rx="2" fill="#d9bf94" stroke="#0b0b0b" />
          <circle cx={c} cy={c} r="5" fill="#f4f4f1" stroke="#0b0b0b" strokeWidth="2" />
        </svg>
        <Tip tip={tip} width={300} />
      </div>
      <p className="mg-note">Bowler’s end at the bottom, {hand === "left" ? "left" : "right"}-hander’s view.{unplaced ? ` ${unplaced} hit${unplaced === 1 ? "" : "s"} had no measured direction.` : ""}</p>
    </Card>
  );
}

function Lengths({ balls }) {
  const { rows, total, max } = useMemo(() => lengthLine(balls), [balls]);
  return (
    <Card title="Bowling length and line" sub={total ? "Balls in each spot, and runs an over from there" : null}
      empty={total ? null : "Appears once a bounce is measured."}
      table={{ head: ["Length", "Line", "Balls", "Runs", "Per over", "Wickets"], rows: rows.flatMap((r) => r.cells.filter((c) => c.balls).map((c) => [r.label, c.line, c.balls, c.runs, c.economy, c.wickets])) }}>
      <div className="mg-heat" role="table" aria-label="Balls by length and line">
        <div role="row"><span role="columnheader" /> {LINE_BANDS.map((l) => <span key={l.label} role="columnheader">{l.label}</span>)}</div>
        {rows.map((r) => (
          <div key={r.label} role="row">
            <span role="rowheader">{r.label}<small>{r.from}–{r.to} m</small></span>
            {r.cells.map((c) => {
              const k = max ? c.balls / max : 0;
              return (
                <div key={c.line} role="cell" className={k > 0.3 ? "on-bright" : ""} style={{ background: c.balls ? shade(0.12 + k * 0.88) : "#161616" }}
                  title={c.balls ? `${r.label}, ${c.line}: ${c.balls} balls, ${c.runs} runs, ${c.wickets} wickets` : undefined}>
                  {c.balls ? <><b>{c.balls}</b><small>{c.economy.toFixed(1)}</small>{c.wickets > 0 && <em>{c.wickets}W</em>}</> : null}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </Card>
  );
}

function Pace({ balls, labelOf }) {
  const { points, avg, max, min } = useMemo(() => paceSeries(balls, labelOf), [balls, labelOf]);
  const [ref, w] = useWidth();
  const [tip, setTip] = useState(null);
  const lo = Math.max(0, Math.floor(((min ?? 0) - 8) / 10) * 10), hi = Math.ceil(((max ?? 10) + 5) / 10) * 10;
  const y = (v) => H - PAD.b - ((v - lo) / Math.max(1, hi - lo)) * (H - PAD.t - PAD.b);
  const x = (i) => PAD.l + 10 + (points.length < 2 ? 0.5 : i / (points.length - 1)) * (w - PAD.l - PAD.r - 20);
  const step = Math.max(5, Math.ceil((hi - lo) / 4 / 5) * 5), marks = [];
  for (let v = lo; v <= hi; v += step) marks.push(v);
  const every = Math.ceil(points.length / Math.max(2, Math.floor((w - PAD.l) / 44)));
  return (
    <Card title="Ball speed" sub={points.length ? `Quickest ${max} km/h, slowest ${min} km/h` : null}
      empty={points.length ? null : "Appears once a delivery's pace is measured."}
      table={{ head: ["Ball", "km/h", "Length"], rows: points.map((p) => [p.label, p.kmh, p.length]) }}>
      <div className="mg-plot" ref={ref}>
        <svg width={w} height={H} role="img" aria-label={`Speed of ${points.length} balls, average ${avg} km/h`}>
          {marks.map((v) => <g key={v}><line x1={PAD.l} x2={w - PAD.r} y1={y(v)} y2={y(v)} className="mg-grid" /><text x={PAD.l - 8} y={y(v) + 4} textAnchor="end" className="mg-axis">{v}</text></g>)}
          {points.map((p, i) => {
            const show = () => setTip({ x: x(i), y: y(p.kmh) - 12, title: `Ball ${p.label}`, rows: [["km/h", p.kmh], ...(p.length ? [["", p.length]] : []), ...(p.wicket ? [["wicket", "W", C.wicket]] : [])] });
            return (
              <g key={p.id} tabIndex={0} className="mg-hit" onPointerEnter={show} onPointerLeave={() => setTip(null)} onFocus={show} onBlur={() => setTip(null)} aria-label={`Ball ${p.label}: ${p.kmh} km/h${p.wicket ? ", wicket" : ""}`}>
                <circle cx={x(i)} cy={y(p.kmh)} r="12" fill="transparent" />
                <circle cx={x(i)} cy={y(p.kmh)} r={p.wicket ? 8 : 4.5} fill={p.wicket ? C.wicket : C.second} stroke="#0b0b0b" strokeWidth="2" />
                {p.wicket && <text x={x(i)} y={y(p.kmh) + 3.5} textAnchor="middle" className="mg-w">W</text>}
              </g>
            );
          })}
          {avg != null && <><line x1={PAD.l} x2={w - PAD.r} y1={y(avg)} y2={y(avg)} className="mg-ref" pointerEvents="none" /><text x={w - PAD.r} y={PAD.t - 4} textAnchor="end" className="mg-reflabel">Average {avg}</text></>}
          {points.map((p, i) => (i % every === 0 ? <text key={p.id} x={x(i)} y={H - 11} textAnchor="middle" className="mg-axis">{p.label}</text> : null))}
        </svg>
        <Tip tip={tip} width={w} />
      </div>
    </Card>
  );
}

function Heights({ balls, ropeM }) {
  const { rows, total, unclear } = useMemo(() => groundOrAir(balls, { ropeM }), [balls, ropeM]);
  return (
    <Card title="Ground or air" sub={total ? `${total} shots with a measured height` : null} empty={total ? null : "Appears once a shot's height is measured."}
      table={{ head: ["Shot height", "Balls", "Runs", "Strike rate", "Out"], rows: rows.map((r) => [r.label, r.balls, r.runs, r.strikeRate, r.outs]) }}>
      <Bars max={Math.max(1, ...rows.map((r) => r.strikeRate || 0))} color={C.second}
        rows={rows.map((r) => ({ label: r.label, note: `${r.runs} run${r.runs === 1 ? "" : "s"} off ${r.balls}`, value: r.strikeRate || 0, text: r.strikeRate ?? "–", detail: `${r.runs} run${r.runs === 1 ? "" : "s"} off ${r.balls} balls, strike rate ${r.strikeRate ?? "none"}` }))} />
      <p className="mg-note">Bars show strike rate.{unclear ? ` ${unclear} shot${unclear === 1 ? " was" : "s were"} not clear.` : ""}</p>
    </Card>
  );
}

/** Averages and extremes; a table is the clearest form for eight unlike measures. */
function MatchFigures({ balls, labelOf }) {
  const rows = useMemo(() => matchFigures(balls, labelOf), [balls, labelOf]);
  const appeals = useMemo(() => appealCounts(balls, umpireCalls), [balls]);
  const got = rows.filter((r) => r.balls), none = rows.filter((r) => !r.balls);
  return (
    <section className="mg-card is-wide" aria-labelledby="mg-mf">
      <header><div><h3 id="mg-mf">Measurements this innings</h3><p>Only balls where the figure could be read are counted</p></div></header>
      {got.length ? (
        <div className="mg-tablewrap mg-mf"><table>
          <thead><tr>{["", "Average", "Lowest", "Highest", "On ball", "Balls read"].map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
          <tbody>{got.map((r) => <tr key={r.label}><th scope="row">{r.label}</th><td><b>{r.avg}</b></td><td>{r.low}</td><td>{r.high}</td><td>{r.highBall}</td><td>{r.balls} of {balls.length}</td></tr>)}</tbody>
        </table></div>
      ) : <p className="mg-empty">Appears once a clip is analysed.</p>}
      {got.length > 0 && none.length > 0 && <p className="mg-note">Not read on any ball yet: {none.map((r) => r.label.toLowerCase()).join(", ")}.</p>}
      {appeals.length > 0 && <p className="mg-note">Raised by the umpire’s view: {appeals.map((a) => `${a.label.toLowerCase()} ${a.clear + a.close}${a.close ? ` (${a.close} close)` : ""}`).join(", ")}. These are suggestions, not decisions.</p>}
    </section>
  );
}

const readSetup = () => { try { return JSON.parse(localStorage.getItem("cricket-match-setup") || "{}"); } catch { return {}; } };

/** The innings as graphs, with an optional target. */
export default function MatchGraphs({ deliveries = [], hand = "right", ropeM = 65, labelOf }) {
  const [setup, setSetup] = useState(() => ({ overs: 20, target: "", ...readSetup() }));
  useEffect(() => { try { localStorage.setItem("cricket-match-setup", JSON.stringify(setup)); } catch { /* storage off */ } }, [setup]);
  const target = Number(setup.target) > 0 ? Math.round(Number(setup.target)) : null;
  const bowled = useMemo(() => Math.ceil(deliveries.filter((d) => d.legalBall !== false).length / 6), [deliveries]);
  const totalOvers = Math.max(setup.overs, bowled);
  const s = useMemo(() => inningsSummary(deliveries, { target, totalOvers }), [deliveries, target, totalOvers]);
  if (!s) return <p className="mg-empty">Graphs appear once a ball is logged.</p>;
  const facts = [
    ["Run rate", s.rate.toFixed(1)],
    target ? ["Needed", s.need === 0 ? "Won" : `${s.need} off ${s.ballsLeft}`] : [`At this rate, ${totalOvers} overs`, s.atThisRate ?? "–"],
    target ? ["Required rate", s.need === 0 ? "–" : s.required?.toFixed(1) ?? "–"] : ["Balls per boundary", s.ballsPerBoundary ?? "–"],
    [`Last ${s.recent.balls} balls`, `${s.recent.runs}/${s.recent.wickets}`],
    ["Dot balls", `${s.dotPct}%`],
    ["Runs in boundaries", `${s.boundaryPct}%`],
  ];
  return (
    <div className="mg">
      <div className="mg-setup">
        <label>Innings
          <select value={setup.overs} onChange={(e) => setSetup((v) => ({ ...v, overs: +e.target.value }))}>{[2, 5, 10, 20, 50].map((n) => <option key={n} value={n}>{n} overs</option>)}</select>
        </label>
        <label>Target
          <input type="number" min="1" max="999" inputMode="numeric" placeholder="None" value={setup.target} onChange={(e) => setSetup((v) => ({ ...v, target: e.target.value.slice(0, 3) }))} />
        </label>
      </div>
      <dl className="mg-facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <div className="mg-grid-cards">
        <Manhattan balls={deliveries} />
        <Worm balls={deliveries} target={target} totalOvers={totalOvers} />
        <RunRate balls={deliveries} target={target} totalOvers={totalOvers} />
        <Split balls={deliveries} />
        <Areas balls={deliveries} hand={hand} />
        <Shots balls={deliveries} />
        <Lengths balls={deliveries} />
        <Pace balls={deliveries} labelOf={labelOf} />
        <Heights balls={deliveries} ropeM={ropeM} />
        <MatchFigures balls={deliveries} labelOf={labelOf} />
      </div>
    </div>
  );
}
