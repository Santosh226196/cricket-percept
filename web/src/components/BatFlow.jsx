import { useEffect, useRef, useState } from "react";

const BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const name = (ms) => (Math.abs(ms) <= 12 ? "Contact" : `${ms > 0 ? "+" : "\u2212"}${Math.abs(ms)} ms`);

/**
 * The bat drawn on the frames of the video it was read from. `flow` is batFlow(ball).
 * Balls saved some time ago have no pictures any more: the traced body is drawn instead.
 */
export default function BatFlow({ flow }) {
  const { stills, frames, joined, box } = flow;
  const list = stills.length ? stills : frames.filter((_, i) => i % Math.max(1, Math.round(frames.length / 9)) === 0 || frames[i] === flow.hit).map((frame) => ({ ms: frame.ms, frame }));
  const start = list.reduce((b, s, i) => (Math.abs(s.ms) < Math.abs(list[b].ms) ? i : b), 0);
  const [pick, setPick] = useState(null), timer = useRef(0);
  useEffect(() => { clearInterval(timer.current); setPick(null); return () => clearInterval(timer.current); }, [flow]);
  const at = Math.min(pick ?? start, list.length - 1), now = list[at];
  const calm = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  const play = () => {
    clearInterval(timer.current);
    let i = 0; setPick(0);
    timer.current = setInterval(() => { i += 1; if (i >= list.length) { clearInterval(timer.current); setPick(null); } else setPick(i); }, 420);
  };
  const w = box[2] - box[0], h = box[3] - box[1], k = 100 / w;
  const xy = (p) => [(p[0] - box[0]) * k, (p[1] - box[1]) * k];
  const line = (a, b, cls, key) => { const [x1, y1] = xy(a), [x2, y2] = xy(b); return <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} className={cls} />; };
  const side = (ms) => (ms < 0 ? "is-before" : "is-after");
  const f = now.frame, tip = xy(f.tip);
  return (
    <div className="bf">
      <div className="bf-view" style={{ aspectRatio: `${w} / ${h}`, "--bf-ratio": w / h }}>
        {now.img && <img src={now.img} alt={`Video frame, ${name(now.ms)}`} />}
        <svg viewBox={`0 0 100 ${h * k}`} role="img" aria-label={`Bat traced on the video, ${name(now.ms)}`}>
          {!now.img && BONES.map(([a, b]) => f.joints[a] && f.joints[b] && line(f.joints[a], f.joints[b], "bf-bone", `${a}-${b}`))}
          {joined.map((run) => run.map((p, i) => i > 0 && p.ms <= now.ms && line(run[i - 1].tip, p.tip, `bf-tip ${side(p.ms)}`, `t${p.t}`)))}
          {line(f.hands, f.tip, "bf-bat-edge", "edge")}
          {line(f.hands, f.tip, "bf-bat", "bat")}
          <circle cx={tip[0]} cy={tip[1]} r="1.3" className="bf-end" />
        </svg>
        <b>{name(now.ms)}</b>
      </div>
      <div className="bf-row">
        <div className="bf-steps" role="group" aria-label="Moments of the swing">
          {list.map((s, i) => <button key={s.ms} type="button" className={i === at ? "on" : ""} aria-pressed={i === at} onClick={() => { clearInterval(timer.current); setPick(i); }}>{name(s.ms)}</button>)}
        </div>
        {!calm && <button type="button" className="bf-play" onClick={play}>Play swing</button>}
      </div>
      <p className="bf-note"><span><i className="is-before" />Bat’s end before the ball</span><span><i className="is-after" />After</span>
        <span>{`Bat seen in ${flow.seen} of ${flow.total} frames. Where it is hidden or too blurred, nothing is drawn.`}</span></p>
    </div>
  );
}
