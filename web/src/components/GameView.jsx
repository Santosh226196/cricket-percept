// GameView.jsx — game-style replay of one shot: your real batter plays it,
// then the predicted shot runs on an aerial field (ball, fielders, both batters,
// running score). All motion comes from the run prediction (lib/gameReplay.js).
// Plain 2D canvas: light enough for any phone.
import { useEffect, useMemo, useRef, useState } from "react";
import { buildReplay } from "../lib/gameReplay";
import "./GameView.css";

const INNER = 27.43;               // 30-yard circle (m)
const INTRO_BEFORE = 1.3, INTRO_AFTER = 0.6, INTRO_MIN = 2.2;

/** Aerial camera behind the batter, fitted to the ground in the canvas. */
function makeCamera(ropeM, W, H, behind = false) {
  const R = ropeM * 1.03;
  // Low behind the batter, looking down the ground (a broadcast/game view).
  // Shots behind square need the whole ground: a high, near-overhead view.
  const cam = behind ? { x: 0, y: 1.6 * R, z: -0.75 * R } : { x: 0, y: 0.42 * R, z: -0.42 * R };
  const tgt = behind ? { x: 0, y: 0, z: 0.05 * R } : { x: 0, y: 0, z: 0.45 * R };
  let fx = tgt.x - cam.x, fy = tgt.y - cam.y, fz = tgt.z - cam.z;
  const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
  // right = (1,0,0) (camera looks straight down the ground); up = right × forward... flipped to point up
  const ux = 0, uy = fz, uz = -fy;
  const raw = (x, y, z) => {
    const dx = x - cam.x, dy = y - cam.y, dz = z - cam.z;
    const depth = dx * fx + dy * fy + dz * fz;
    return depth > 0.5 ? { u: dx / depth, v: -(dx * ux + dy * uy + dz * uz) / depth, depth } : null;
  };
  // Anchor the picture like a game camera: the far boundary near the top, the
  // batter's stumps in the lower part; the wide sides may run off the edges.
  const far = raw(0, 0, R), near = behind ? raw(0, 0, -R) : raw(0, 0, 0);
  const bottom = behind ? 0.97 : 0.8;
  let F = (H * (bottom - 0.04)) / (near.v - far.v);
  if (behind) F = Math.min(F, (W * 0.48) / Math.abs(raw(R, 0, 0).u));
  const ox = W / 2, oy = H * 0.04 - F * far.v;
  return (x, y, z) => {
    const q = raw(x, y, z);
    return q ? { x: ox + F * q.u, y: oy + F * q.v, s: F / q.depth, depth: q.depth } : null;
  };
}

function drawGround(g, P, r, W, H) {
  const R = r.ropeM;
  g.fillStyle = "#0b2414"; g.fillRect(0, 0, W, H);
  // Points behind the camera (the rope behind the keeper) are dropped: off screen anyway.
  const oval = [];
  for (let a = 0; a <= 360; a += 4) oval.push(P(Math.sin((a * Math.PI) / 180) * R, 0, Math.cos((a * Math.PI) / 180) * R));
  const ovalIn = oval.filter(Boolean);
  g.save();
  g.beginPath(); ovalIn.forEach((q, i) => (i ? g.lineTo(q.x, q.y) : g.moveTo(q.x, q.y))); g.closePath();
  g.fillStyle = "#2f8f3a"; g.fill(); g.clip();
  // Mowing stripes across the ground.
  for (let z = -R, k = 0; z < R; z += 6, k++) {
    if (k % 2) continue;
    const a = P(-R, 0, z), b = P(R, 0, z), c = P(R, 0, z + 6), d = P(-R, 0, z + 6);
    if (!a || !b || !c || !d) continue;
    g.fillStyle = "rgba(255,255,255,.06)";
    g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.lineTo(c.x, c.y); g.lineTo(d.x, d.y); g.fill();
  }
  g.restore();
  // Rope.
  g.strokeStyle = "#f4f4f4"; g.lineWidth = 3;
  g.beginPath();
  oval.forEach((q, i) => { if (!q) return; (i && oval[i - 1] ? g.lineTo(q.x, q.y) : g.moveTo(q.x, q.y)); });
  g.stroke();
  // 30-yard circle around the pitch.
  g.setLineDash([6, 6]); g.strokeStyle = "rgba(255,255,255,.45)"; g.lineWidth = 1.5;
  g.beginPath();
  for (let a = 0; a <= 360; a += 6) {
    const q = P(Math.sin((a * Math.PI) / 180) * INNER, 0, r.pitchLen / 2 + Math.cos((a * Math.PI) / 180) * INNER);
    if (q) (a ? g.lineTo(q.x, q.y) : g.moveTo(q.x, q.y));
  }
  g.stroke(); g.setLineDash([]);
  // Pitch, creases, stumps.
  const quad = (x0, x1, z0, z1, fill) => {
    const a = P(x0, 0, z0), b = P(x1, 0, z0), c = P(x1, 0, z1), d = P(x0, 0, z1);
    if (!a || !b || !c || !d) return;
    g.fillStyle = fill; g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.lineTo(c.x, c.y); g.lineTo(d.x, d.y); g.fill();
  };
  quad(-1.52, 1.52, -1.5, r.pitchLen + 1.5, "#cdb57c");
  g.strokeStyle = "#fff"; g.lineWidth = 1.2;
  for (const z of [1.22, r.pitchLen - 1.22]) {
    const a = P(-2.6, 0, z), b = P(2.6, 0, z);
    if (!a || !b) continue;
    g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
  }
  g.strokeStyle = "#ffe8a3"; g.lineWidth = 2;
  for (const z of [0, r.pitchLen]) for (const x of [-0.11, 0, 0.11]) {
    const a = P(x, 0, z), b = P(x, 0.71, z);
    if (!a || !b) continue;
    g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
  }
  // Side labels.
  g.font = "600 12px system-ui, sans-serif"; g.fillStyle = "rgba(255,255,255,.55)";
  const off = r.hand === "left" ? -1 : 1;
  const L = P(-off * R * 0.62, 0, R * 0.12), Rr = P(off * R * 0.62, 0, R * 0.12);
  if (L) { g.textAlign = "center"; g.fillText("LEG", L.x, L.y); }
  if (Rr) g.fillText("OFF", Rr.x, Rr.y);
}

function person(g, q, { body, outline, bat, run, t }) {
  const h = Math.max(10, 1.8 * q.s), w = h * 0.32;
  g.fillStyle = "rgba(0,0,0,.28)";
  g.beginPath(); g.ellipse(q.x, q.y, w * 0.9, w * 0.35, 0, 0, Math.PI * 2); g.fill();
  const stride = run ? Math.sin(t * 14) * w * 0.5 : w * 0.15;
  g.strokeStyle = "#e8e8e8"; g.lineWidth = Math.max(1.5, w * 0.28); g.lineCap = "round";
  g.beginPath(); g.moveTo(q.x - stride, q.y); g.lineTo(q.x, q.y - h * 0.45); g.lineTo(q.x + stride, q.y); g.stroke();
  g.fillStyle = body;
  g.beginPath(); g.roundRect?.(q.x - w / 2, q.y - h * 0.85, w, h * 0.45, w * 0.3); if (!g.roundRect) g.rect(q.x - w / 2, q.y - h * 0.85, w, h * 0.45); g.fill();
  if (outline) { g.strokeStyle = outline; g.lineWidth = 2; g.stroke(); }
  g.fillStyle = "#f1c27d";
  g.beginPath(); g.arc(q.x, q.y - h * 0.93, w * 0.33, 0, Math.PI * 2); g.fill();
  if (bat) {
    g.strokeStyle = "#e6c48a"; g.lineWidth = Math.max(2, w * 0.3);
    g.beginPath(); g.moveTo(q.x + w * 0.5, q.y - h * 0.55); g.lineTo(q.x + w * 1.1, q.y - h * 0.1); g.stroke();
  }
}

function label(g, x, y, text, colour = "#ffd166") {
  g.font = "700 12px system-ui, sans-serif";
  const w = g.measureText(text).width + 10;
  g.fillStyle = "rgba(0,0,0,.65)"; g.fillRect(x - w / 2, y - 16, w, 16);
  g.fillStyle = colour; g.textAlign = "center"; g.fillText(text, x, y - 4);
}

export default function GameView({ projection, hand = "right", fieldKey, batterImg, clipSrc, contactT, title = "Game replay" }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const clipRef = useRef(null);
  const imgRef = useRef(null);
  const [run, setRun] = useState(0);            // bump to replay
  const [slow, setSlow] = useState(false);
  const replay = useMemo(() => buildReplay(projection, { hand, fieldKey }), [projection, hand, fieldKey]);

  useEffect(() => {
    if (!batterImg) { imgRef.current = null; return; }
    const im = new Image(); im.src = batterImg; imgRef.current = im;
  }, [batterImg]);

  useEffect(() => {
    const c = canvasRef.current, wrap = wrapRef.current;
    if (!c || !wrap || !replay) return undefined;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.max(280, wrap.clientWidth), H = Math.round(W * 0.6);
    c.width = W * dpr; c.height = H * dpr; c.style.height = `${H}px`;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const P = makeCamera(replay.ropeM, W, H, Math.abs(replay.result.angleDeg) > 80);
    const speed = slow ? 0.5 : 1;
    const res = replay.result;
    let raf, stopped = false;

    // Phase 1: your real batter plays the shot (when the clip is here).
    const v = clipRef.current;
    const hasClip = Boolean(clipSrc && v && Number.isFinite(contactT));
    let introEnd = 0;
    const startField = () => { introEnd = performance.now(); };
    // From a little before the shot to just after it, at least INTRO_MIN long.
    const from = Math.max(0, contactT - INTRO_BEFORE);
    const to = Math.max(contactT + INTRO_AFTER, from + INTRO_MIN);
    if (hasClip) {
      v.currentTime = from;
      v.playbackRate = slow ? 0.5 : 1;
      v.play().catch(startField);
    } else startField();

    const drawIntro = () => {
      g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
      if (v.videoWidth) {
        const s = Math.min(W / v.videoWidth, H / v.videoHeight);
        const w = v.videoWidth * s, h = v.videoHeight * s;
        g.drawImage(v, (W - w) / 2, (H - h) / 2, w, h);
      }
      label(g, 70, 30, "YOUR SHOT", "#fff");
      if (v.currentTime >= to || v.ended) { v.pause(); startField(); }
    };

    const frame = (now) => {
      if (stopped) return;
      if (!introEnd) { drawIntro(); raf = requestAnimationFrame(frame); return; }
      const t = Math.min(replay.duration, ((now - introEnd) / 1000) * speed);
      drawGround(g, P, replay, W, H);
      // Predicted ground line of the flight so far (faint), then everything by depth.
      g.strokeStyle = "rgba(255,255,255,.35)"; g.setLineDash([4, 5]); g.lineWidth = 1.5;
      g.beginPath();
      for (let k = 0, s = 0; s <= Math.min(t, replay.result.bannerT); s += 0.05, k++) {
        const b = replay.ballAt(s); if (b.held || b.thrown) break;
        const q = P(b.x, 0, b.z); if (q) (k ? g.lineTo(q.x, q.y) : g.moveTo(q.x, q.y));
      }
      g.stroke(); g.setLineDash([]);
      const items = [];
      for (const f of replay.fieldersAt(t)) {
        const q = P(f.x, 0, f.z); if (q) items.push({ d: q.depth, draw: () => {
          person(g, q, { body: f.active ? "#1e40af" : "#1d4ed8", outline: f.active ? "#ffd166" : null, run: f.running, t });
          if (f.active) label(g, q.x, q.y - Math.max(12, 2.1 * q.s), f.name);
        } });
      }
      for (const rn of replay.runnersAt(t)) {
        const q = P(rn.x, 0, rn.z); if (q) items.push({ d: q.depth, draw: () => person(g, q, { body: "#f8fafc", bat: true, run: replay.runsAt(replay.duration) > 0 && t > 0.3 && t < replay.result.bannerT, t }) });
      }
      const b = replay.ballAt(t);
      const sh = P(b.x, 0, b.z), bq = P(b.x, b.y, b.z);
      if (sh && bq) items.push({ d: sh.depth - 0.01, draw: () => {
        g.fillStyle = "rgba(0,0,0,.35)";
        g.beginPath(); g.ellipse(sh.x, sh.y, Math.max(2, 0.12 * sh.s), Math.max(1, 0.05 * sh.s), 0, 0, Math.PI * 2); g.fill();
        // Trail.
        g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 2; g.beginPath();
        for (let k = 0, s = Math.max(0, t - 0.35); s <= t; s += 0.05, k++) {
          const p = replay.ballAt(s), q = P(p.x, p.y, p.z); if (q) (k ? g.lineTo(q.x, q.y) : g.moveTo(q.x, q.y));
        }
        g.stroke();
        g.fillStyle = "#d62828"; g.strokeStyle = "#fff"; g.lineWidth = 1;
        g.beginPath(); g.arc(bq.x, bq.y, Math.max(3, 0.11 * bq.s), 0, Math.PI * 2); g.fill(); g.stroke();
      } });
      items.sort((a, c) => c.d - a.d).forEach((it) => it.draw());

      // HUD: runs counter, your batter card, latest event, result banner, stats.
      const runsNow = replay.runsAt(t);
      g.fillStyle = "rgba(4,12,24,.85)"; g.fillRect(10, 10, 92, 54);
      g.fillStyle = "#9fb3c8"; g.font = "600 10px system-ui"; g.textAlign = "left"; g.fillText("THIS BALL", 18, 24);
      g.fillStyle = "#fff"; g.font = "800 28px system-ui"; g.fillText(String(runsNow), 18, 55);
      g.font = "600 11px system-ui"; g.fillStyle = "#9fb3c8"; g.fillText(runsNow === 1 ? "run" : "runs", 50, 55);
      const im = imgRef.current;
      if (im?.complete && im.naturalWidth) {
        const ch = Math.min(110, H * 0.34);
        g.font = "700 10px system-ui";
        const cw = Math.max(g.measureText("YOUR BATTER").width + 4, ch * Math.min(0.8, im.naturalWidth / im.naturalHeight));
        const x = W - cw - 10;
        g.fillStyle = "rgba(4,12,24,.85)"; g.fillRect(x - 4, 6, cw + 8, ch + 26);
        g.drawImage(im, x, 10, cw, ch);
        g.fillStyle = "#ffd166"; g.font = "700 10px system-ui"; g.textAlign = "center"; g.fillText("YOUR BATTER", x + cw / 2, ch + 25);
      }
      const ev = [...replay.events].reverse().find((e) => t >= e.t && t < e.t + 1.1 && e.kind !== "boundary");
      if (ev && t < res.bannerT) label(g, W / 2, 34, ev.text, "#fff");
      if (t >= res.bannerT) {
        const k = Math.min(1, (t - res.bannerT) / 0.25);
        g.save(); g.translate(W / 2, H * 0.42); g.scale(0.6 + 0.4 * k, 0.6 + 0.4 * k);
        g.font = `900 ${Math.round(Math.min(64, W / 9))}px system-ui`; g.textAlign = "center";
        g.lineWidth = 6; g.strokeStyle = "rgba(0,0,0,.7)"; g.strokeText(res.banner, 0, 0);
        g.fillStyle = res.runs >= 4 ? "#ffd166" : res.banner === "CAUGHT!" ? "#ff6b6b" : "#fff"; g.fillText(res.banner, 0, 0);
        g.restore();
      }
      if (t < replay.duration) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { stopped = true; cancelAnimationFrame(raf); v?.pause?.(); };
  }, [replay, run, slow, clipSrc, contactT]);

  if (!replay) return null;
  const r = replay.result;
  const fmt = (n, d = 0) => (Number.isFinite(n) ? n.toFixed(d) : "–");
  return (
    <div className="gv">
      <div className="gv-head">
        <b>{title}</b>
        <span>{r.banner} · {r.region}</span>
      </div>
      <div ref={wrapRef} className="gv-stage">
        <canvas ref={canvasRef} className="gv-canvas" role="img"
          aria-label={`Game replay: ${r.banner}, shot to ${r.region}, ${fmt(r.carry)} metres carry`} />
        {clipSrc && <video ref={clipRef} src={clipSrc} muted playsInline preload="auto" className="gv-clip" />}
      </div>
      <div className="gv-stats">
        <span><small>Shot</small>{r.region} · {fmt(Math.abs(r.angleDeg))}° {r.side}</span>
        <span><small>Off the bat</small>{fmt(r.exitKmh)} km/h</span>
        <span><small>Carry / total</small>{fmt(r.carry)} m / {r.total >= replay.ropeM ? "to the rope" : `${fmt(r.total)} m`}</span>
        <span><small>Height</small>{fmt(r.maxHeight, 1)} m</span>
        <span><small>Fielder</small>{r.fielder || (r.runs >= 4 ? "Boundary" : "–")}</span>
      </div>
      <p className="gv-why">{r.reason}</p>
      <div className="gv-bar">
        <button onClick={() => setRun((n) => n + 1)}>▶ Replay</button>
        <button className={slow ? "on" : ""} onClick={() => setSlow((s) => !s)}>Slow-mo</button>
      </div>
    </div>
  );
}
