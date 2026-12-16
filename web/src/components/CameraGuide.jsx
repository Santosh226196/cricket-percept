// CameraGuide.jsx — live-camera placement guide.
// Draws where the pitch and the far stumps should sit, checks every 250 ms
// that the phone is steady, level and the light is fine, and turns the guide
// green once everything has held for a second. Then: GO (record + analyse),
// started automatically after a short countdown when "Auto-start" is on.
import { useEffect, useRef, useState } from "react";
import { GUIDE, frameStats, guideState, motionBetween, rollFromGravity } from "../lib/cameraGuide";
import "./CameraGuide.css";

const TIPS = {
  bowler: [
    "Place the phone behind the bowler/umpire, looking straight down the pitch.",
    "Keep the batter, both sets of stumps and the ball's full flight in frame.",
    "Hold steady on a tripod/chair; landscape is best.",
  ],
  batter: [
    "Place the phone behind the batter, looking toward the bowler.",
    "Keep the bowler's release, the bounce and the bat contact in frame.",
    "Hold steady and avoid zooming during the ball.",
  ],
};

const SAMPLE_W = 96;

export default function CameraGuide({ children, videoRef, active, end = "bowler", onEnd, onGo, autoStart = true, onAutoStart }) {
  const [state, setState] = useState({ ok: false, items: [] });
  const [greenSince, setGreenSince] = useState(null);
  const [count, setCount] = useState(null);
  const [dims, setDims] = useState({ w: 16, h: 9 });
  const [showTips, setShowTips] = useState(true);
  const prevRef = useRef(null);
  const rollRef = useRef(null);
  const canvasRef = useRef(null);

  // Phone level from the motion sensor, when the browser gives it.
  useEffect(() => {
    if (!active) return undefined;
    const onMotion = (e) => {
      const g = e.accelerationIncludingGravity;
      const angle = window.screen?.orientation?.angle ?? window.orientation ?? 0;
      rollRef.current = rollFromGravity({ x: g?.x, y: g?.y }, angle);
    };
    window.addEventListener("devicemotion", onMotion);
    return () => window.removeEventListener("devicemotion", onMotion);
  }, [active]);

  // Read a small copy of the picture four times a second.
  useEffect(() => {
    if (!active) { setState({ ok: false, items: [] }); setGreenSince(null); setCount(null); return undefined; }
    const tick = () => {
      const v = videoRef.current;
      if (!v || !v.videoWidth) { setState(guideState({ end })); return; }
      if (v.videoWidth !== dims.w || v.videoHeight !== dims.h) setDims({ w: v.videoWidth, h: v.videoHeight });
      const h = Math.max(1, Math.round((SAMPLE_W * v.videoHeight) / v.videoWidth));
      const c = canvasRef.current || (canvasRef.current = document.createElement("canvas"));
      c.width = SAMPLE_W; c.height = h;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(v, 0, 0, SAMPLE_W, h);
      const st = frameStats(ctx.getImageData(0, 0, SAMPLE_W, h).data, SAMPLE_W, h);
      const motion = motionBetween(prevRef.current, st?.luma);
      prevRef.current = st?.luma || null;
      const next = guideState({ light: st?.light, motion, rollDeg: rollRef.current, pitch: st?.pitch, end });
      setState(next);
      setGreenSince((since) => (next.ok ? since ?? Date.now() : null));
    };
    const id = setInterval(tick, 250);
    return () => clearInterval(id);
  }, [active, end, videoRef, dims.w, dims.h]);

  const green = state.ok && greenSince != null && Date.now() - greenSince >= GUIDE.holdMs;

  // Auto-start: 3-2-1 once green; any problem cancels the countdown.
  useEffect(() => {
    if (!active || !autoStart || !green) { setCount(null); return undefined; }
    setCount(3);
    const id = setInterval(() => setCount((n) => (n == null ? null : n - 1)), 1000);
    return () => clearInterval(id);
  }, [active, autoStart, green]);
  useEffect(() => { if (count === 0) { setCount(null); onGo?.(); } }, [count, onGo]);

  // Same tree whether active or not, so the <video> is never re-mounted.
  if (!active) return <><div className="mc-live-frame">{children}</div></>;
  const { w, h } = dims;
  // Template: far stumps box near the top centre, the strip widening toward the camera.
  const cx = w / 2, topY = h * 0.3, botY = h * 0.97;
  const strip = `${cx - w * 0.05},${topY} ${cx + w * 0.05},${topY} ${cx + w * 0.2},${botY} ${cx - w * 0.2},${botY}`;
  const box = { x: cx - w * 0.06, y: topY - h * 0.13, w: w * 0.12, h: h * 0.15 };
  const tone = green ? "go" : state.ok ? "hold" : "wait";

  return (
    <>
      <div className="mc-live-frame">
      {children}
      <svg className={`cg-overlay cg-${tone}`} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
        <line x1={0} y1={h * 0.12} x2={w} y2={h * 0.12} className="cg-level" />
        <polygon points={strip} className="cg-strip" />
        <rect x={box.x} y={box.y} width={box.w} height={box.h} rx={w * 0.006} className="cg-stumps" />
        <text x={cx} y={box.y - h * 0.02} className="cg-target-label" textAnchor="middle">
          {end === "batter" ? "Bowler's stumps" : "Batter's stumps"}
        </text>
        <text x={cx} y={botY - h * 0.03} className="cg-target-label" textAnchor="middle">
          {end === "batter" ? "Batter / camera end" : "Bowler / camera end"}
        </text>
        {green && <line x1={w * 0.04} y1={h * 0.985} x2={w * 0.96} y2={h * 0.985} className="cg-goline" />}
      </svg>
      </div>
      <div className={`cg-panel cg-${tone}`} role="status" aria-live="polite">
        <div className="cg-head">
          <b>{green ? (count != null ? `GO in ${count}…` : "GO — ready to record") : state.ok ? "Hold still…" : "Set up the camera"}</b>
          <div className="cg-end" role="group" aria-label="Where is the camera">
            {[["bowler", "Behind bowler / umpire"], ["batter", "Behind batter"]].map(([k, label]) => (
              <button key={k} type="button" className={end === k ? "on" : ""} aria-pressed={end === k} onClick={() => onEnd?.(k)}>{label}</button>
            ))}
          </div>
        </div>
        <div className="cg-guide-row">
          <span className="cg-guide-note">Best for analysis: full pitch in frame, ball visible from release to contact/landing.</span>
          <button type="button" className="cg-guide-toggle" onClick={() => setShowTips((v) => !v)}>
            {showTips ? "Hide guide" : "Show guide"}
          </button>
        </div>
        {showTips && (
          <ul className="cg-tips">
            {(TIPS[end] || TIPS.bowler).map((t) => <li key={t}>• {t}</li>)}
          </ul>
        )}
        <ul>
          {state.items.map((i) => (
            <li key={i.id} className={i.ok ? "ok" : i.blocking ? "bad" : "tip"}>{i.ok ? "✓" : i.blocking ? "✕" : "•"} {i.label}</li>
          ))}
        </ul>
        <label className="cg-auto"><input type="checkbox" checked={autoStart} onChange={(e) => onAutoStart?.(e.target.checked)} /> Auto-start recording when green</label>
      </div>
    </>
  );
}
