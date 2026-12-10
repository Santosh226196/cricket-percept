// StumpCalibration.jsx — tap both sets of stumps on one frame to measure the
// phone (zoom, distance, height, tilt, offset). See lib/stumpCalib.js.
//
// Press on the frame, slide to aim using the magnifier, let go to place the
// point. Placing to well under a pixel matters: the far stumps can be only
// 15–25 px tall, and 1 px there moves the phone's distance by metres.
import { useEffect, useMemo, useRef, useState } from "react";
import { TAP_ORDER, calibrateFromStumps } from "../lib/stumpCalib";
import { project } from "../lib/cricketMath";
import { CREASE_Z, STUMP_H } from "../lib/angles";
import "./StumpCalibration.css";

const LOUPE = 150, ZOOM = 4;

export default function StumpCalibration({ videoRef, pitchLen, current, onSave, onClose }) {
  const canvasRef = useRef(null);
  const frameRef = useRef(null);       // the grabbed frame (full resolution)
  const [size, setSize] = useState(null);
  const [taps, setTaps] = useState({});
  const [aim, setAim] = useState(null); // { u, v, x, y } while pressing
  const [error, setError] = useState("");

  const grab = () => {
    const v = videoRef?.current;
    if (!v || !v.videoWidth) { setError("No video frame yet. Open the camera or a clip first."); return; }
    const c = document.createElement("canvas");
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    frameRef.current = c;
    setSize({ w: c.width, h: c.height });
    setTaps({});
    setError("");
  };
  useEffect(grab, []); // eslint-disable-line react-hooks/exhaustive-deps

  const next = TAP_ORDER.find(({ key }) => !taps[key]);
  const result = useMemo(() => (next || !size ? null : calibrateFromStumps(taps, { width: size.w, height: size.h, pitchLen })), [taps, next, size, pitchLen]);

  // Draw: frame, taps, and once solved the pitch as the measured camera sees it.
  useEffect(() => {
    const c = canvasRef.current, f = frameRef.current;
    if (!c || !f) return;
    c.width = f.width; c.height = f.height;
    const g = c.getContext("2d");
    g.drawImage(f, 0, 0);
    const s = Math.max(1.5, f.width / 640);
    if (result?.cam) {
      const P = (x, y, z) => project({ x, y, z }, result.cam);
      const line = (pts, color, w = 2) => {
        const q = pts.map(([x, y, z]) => P(x, y, z));
        if (q.some((p) => !p)) return;
        g.strokeStyle = color; g.lineWidth = w * s; g.beginPath();
        q.forEach((p, i) => (i ? g.lineTo(p.u, p.v) : g.moveTo(p.u, p.v))); g.stroke();
      };
      const col = result.ok ? "rgba(46,230,107,.9)" : "rgba(255,138,138,.9)";
      const hw = 1.52;                                    // pitch half-width (m)
      line([[-hw, 0, 0], [hw, 0, 0], [hw, 0, pitchLen], [-hw, 0, pitchLen], [-hw, 0, 0]], col, 1.5);
      for (const z of [CREASE_Z, pitchLen - CREASE_Z]) line([[-hw - 0.4, 0, z], [hw + 0.4, 0, z]], col, 1.5);
      for (const z of [0, pitchLen]) for (const x of [-0.114, 0, 0.114]) line([[x, 0, z], [x, STUMP_H, z]], col, 1.2);
    }
    for (const { key } of TAP_ORDER) {
      const p = taps[key];
      if (!p) continue;
      g.strokeStyle = "#ffd166"; g.lineWidth = 1.5 * s;
      g.beginPath(); g.moveTo(p.u - 8 * s, p.v); g.lineTo(p.u + 8 * s, p.v); g.moveTo(p.u, p.v - 8 * s); g.lineTo(p.u, p.v + 8 * s); g.stroke();
    }
  }, [taps, result, size, pitchLen]);

  // Pointer → frame pixel (sub-pixel; the loupe makes aiming at that scale possible).
  const toFrame = (e) => {
    const c = canvasRef.current, r = c.getBoundingClientRect();
    return { u: ((e.clientX - r.left) / r.width) * c.width, v: ((e.clientY - r.top) / r.height) * c.height, x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const down = (e) => { if (!next) return; e.currentTarget.setPointerCapture?.(e.pointerId); setAim(toFrame(e)); };
  const move = (e) => { if (aim) setAim(toFrame(e)); };
  const up = (e) => {
    if (!aim || !next) return;
    const p = toFrame(e);
    setTaps((t) => ({ ...t, [next.key]: { u: p.u, v: p.v } }));
    setAim(null);
  };

  // The magnifier: a zoomed patch of the frame around the finger, offset above it.
  const loupeRef = useRef(null);
  useEffect(() => {
    const l = loupeRef.current, f = frameRef.current;
    if (!l || !f || !aim) return;
    const g = l.getContext("2d");
    const half = LOUPE / ZOOM / 2;
    g.imageSmoothingEnabled = false;
    g.clearRect(0, 0, LOUPE, LOUPE);
    g.drawImage(f, aim.u - half, aim.v - half, half * 2, half * 2, 0, 0, LOUPE, LOUPE);
    g.strokeStyle = "#ffd166"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(LOUPE / 2, 0); g.lineTo(LOUPE / 2, LOUPE); g.moveTo(0, LOUPE / 2); g.lineTo(LOUPE, LOUPE / 2); g.stroke();
  }, [aim]);

  const undo = () => {
    const done = TAP_ORDER.filter(({ key }) => taps[key]);
    if (!done.length) return;
    const { [done[done.length - 1].key]: _, ...rest } = taps;
    setTaps(rest);
  };

  return (
    <div className="sc">
      <div className="sc-head">
        <b>Calibrate with the stumps</b>
        <span>Phone on a tripod, both sets of stumps in view. Do it once per tripod position.</span>
      </div>
      {error && <p className="mc-warn">{error}</p>}
      {size && (
        <div className="sc-frame">
          <canvas ref={canvasRef} className="sc-canvas" onPointerDown={down} onPointerMove={move} onPointerUp={up}
            onPointerCancel={() => setAim(null)} />
          {aim && (
            <canvas ref={loupeRef} width={LOUPE} height={LOUPE} className="sc-loupe"
              style={{ left: Math.max(0, aim.x - LOUPE / 2), top: Math.max(0, aim.y - LOUPE - 40) }} />
          )}
        </div>
      )}
      <div className="sc-steps">
        {TAP_ORDER.map(({ key, label }, i) => (
          <span key={key} className={taps[key] ? "done" : next?.key === key ? "now" : ""}>{i + 1}. {label}</span>
        ))}
      </div>
      {next && size && <p className="sc-tip">Press near the <b>{next.label.toLowerCase()}</b>, slide until the cross sits on it in the magnifier, then let go.</p>}
      {result && (
        <div className={`sc-result ${result.ok ? "ok" : "bad"}`}>
          <b>{result.ok ? result.summary : "Can't use these taps"}</b>
          {!result.ok && <p>{result.reason}</p>}
          {result.ok && <p>The green lines show the pitch as this camera sees it. They should sit on the real pitch and creases.</p>}
          <ul>{(result.checks || []).filter((c) => c.level !== "bad").map((c) => <li key={c.label}>{c.label}: {c.detail}</li>)}</ul>
        </div>
      )}
      <div className="sc-bar">
        <button onClick={undo} disabled={!Object.keys(taps).length}>Undo tap</button>
        <button onClick={grab}>New frame</button>
        {current && <button onClick={() => onSave(null)}>Remove calibration</button>}
        <button onClick={onClose}>Close</button>
        <button className="go" disabled={!result?.ok} onClick={() => onSave(result)}>Use this calibration</button>
      </div>
    </div>
  );
}
