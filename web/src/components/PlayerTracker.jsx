// PlayerTracker.jsx — click the batter, then follow the batter, bat and ball.
//
// 1. "Track players" reads the clip with the pose model (in this browser) and
//    links every person across frames into a track.
// 2. The track nearest the ball at contact is pre-selected; tap any person on the
//    video to change who is followed (tap empty space to clear).
// 3. While the clip plays: green box = batter, orange line = bat (from the
//    forearms), yellow = ball and its recent trail, faint white boxes = others.
import { useEffect, useRef, useState } from "react";
import { getPoseLandmarker } from "../lib/poseRunner";
import { personBox } from "../lib/batterPose";
import { buildTracks, pickTrack, pointAt, batLine, pathStats, ballTrail, trackNearest, batDirection } from "../lib/playerTrack";
import "./PlayerTracker.css";

const FPS = 8;                 // pose reads per second of clip
const MAX_SECONDS = 20;        // same limit as the ball scan
const DETECT_SIDE = 960;       // longest side fed to the pose model

function seek(v, t) {
  return new Promise((resolve) => {
    const done = () => { v.removeEventListener("seeked", done); resolve(); };
    v.addEventListener("seeked", done);
    v.currentTime = Math.max(0, Math.min((v.duration || t) - 0.01, t));
  });
}

/** Video-pixel → canvas CSS-pixel mapping for an <video> with object-fit: contain. */
function fitRect(el, vw, vh) {
  const s = Math.min(el.width / vw, el.height / vh);
  return { s, ox: (el.width - vw * s) / 2, oy: (el.height - vh * s) / 2 };
}

export default function PlayerTracker({ src, ballPts = [], contactT, hand = "right", onBatAngle, label = "Track batter, bat & ball" }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const tracksRef = useRef([]);
  const selRef = useRef(null);
  const ballRef = useRef(ballPts);
  const dimsRef = useRef({ vw: 0, vh: 0 });
  const [status, setStatus] = useState("idle");       // idle | running | done | error
  const [pct, setPct] = useState(0);
  const [tracks, setTracks] = useState([]);
  const [selId, setSelId] = useState(null);
  const [err, setErr] = useState("");
  const [, setTick] = useState(0);                     // re-render the stats when the selection changes

  useEffect(() => { ballRef.current = ballPts; }, [ballPts]);
  useEffect(() => { selRef.current = selId; setTick((n) => n + 1); }, [selId]);
  useEffect(() => { tracksRef.current = tracks; }, [tracks]);

  // Stop any running read when the clip changes or the panel goes away.
  const cancelRef = useRef(false);
  useEffect(() => () => { cancelRef.current = true; }, []);
  useEffect(() => {
    cancelRef.current = true;                           // a run on the previous clip must not land here
    setStatus("idle"); setTracks([]); setSelId(null); setPct(0); setErr("");
  }, [src]);

  async function runTracking() {
    if (!src) return;
    cancelRef.current = false;
    setStatus("running"); setPct(0); setErr("");
    try {
      const landmarker = await getPoseLandmarker();
      const v = document.createElement("video");
      v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = src;
      await new Promise((resolve, reject) => {
        v.onloadeddata = resolve;
        v.onerror = () => reject(new Error("the clip can't be read here"));
      });
      const W = v.videoWidth, H = v.videoHeight, dur = v.duration || 0;
      dimsRef.current = { vw: W, vh: H };
      const k = Math.min(1, DETECT_SIDE / Math.max(W, H));
      const c = document.createElement("canvas");
      c.width = Math.round(W * k); c.height = Math.round(H * k);
      const ctx = c.getContext("2d", { willReadFrequently: true });
      const end = Math.min(dur || MAX_SECONDS, MAX_SECONDS);
      const steps = Math.max(1, Math.floor(end * FPS));
      const frames = [];
      for (let i = 0; i <= steps; i++) {
        if (cancelRef.current) return;
        const t = i / FPS;
        await seek(v, t);
        ctx.drawImage(v, 0, 0, c.width, c.height);
        const res = landmarker.detect(c);
        const dets = [];
        for (const lm of res.landmarks || []) {
          const box = personBox(lm, W, H);
          if (!box || box.w < 2 || box.h < 4) continue;
          const seen = lm.filter((p) => (p.visibility ?? 1) >= 0.3).length;
          const score = Math.round((lm.reduce((s, p) => s + (p.visibility ?? 0), 0) / lm.length) * 100) / 100;
          if (seen < 6) continue;                       // too little of a person to follow
          dets.push({ box, score, kp: lm.map((p) => ({ x: p.x * W, y: p.y * H, v: p.visibility ?? 1 })) });
        }
        frames.push({ t, dets });
        setPct((i + 1) / (steps + 1));
      }
      if (cancelRef.current) return;
      const built = buildTracks(frames);
      // Pre-select the person nearest the ball at contact (or the longest track).
      const ball = ballRef.current || [];
      const at = Number.isFinite(contactT) ? contactT : null;
      const bp = at != null ? ball.reduce((b, p) => (!b || Math.abs(p.t - at) < Math.abs(b.t - at) ? p : b), null) : null;
      let pick = bp ? trackNearest(built, bp.u, bp.v, bp.t, 0.6) : null;
      if (pick == null && built.length) pick = built.reduce((a, b) => (b.points.length > a.points.length ? b : a)).id;
      tracksRef.current = built;
      setTracks(built);
      setSelId(pick);
      setStatus(built.length ? "done" : "error");
      if (!built.length) setErr("No people found in this clip. Film closer, with the batter in the middle of the picture.");
    } catch (e) {
      if (!cancelRef.current) { setStatus("error"); setErr(e?.message || "Tracking failed"); }
    }
  }

  // Draw the overlay in step with the video.
  useEffect(() => {
    if (status !== "done") return undefined;
    let raf;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const v = videoRef.current, cv = canvasRef.current;
      if (!v || !cv) return;
      const { vw, vh } = dimsRef.current;
      if (!vw || !vh) return;
      const r = cv.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      if (cv.width !== Math.round(r.width * dpr) || cv.height !== Math.round(r.height * dpr)) {
        cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
      }
      const g = cv.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, r.width, r.height);
      const { s, ox, oy } = fitRect({ width: r.width, height: r.height }, vw, vh);
      const X = (x) => ox + x * s, Y = (y) => oy + y * s;
      const now = v.currentTime || 0;
      const lw = Math.max(2, r.width / 260);
      const font = `bold ${Math.max(11, Math.round(r.width / 30))}px system-ui, sans-serif`;
      g.font = font;

      const label = (text, x, y, color) => {
        const tw = g.measureText(text).width + 8, th = parseInt(font.match(/(\d+)px/)[1], 10) + 4;
        const ty = y >= th ? y - th : y;
        g.fillStyle = color; g.fillRect(x, ty, tw, th);
        g.fillStyle = "#08140a"; g.fillText(text, x + 4, ty + th - 5);
      };
      const box = (b, color, w) => {
        g.lineWidth = w; g.strokeStyle = color;
        g.strokeRect(X(b.x), Y(b.y), b.w * s, b.h * s);
      };

      // Everyone else, faint.
      const sel = selRef.current;
      for (const tr of tracksRef.current) {
        if (tr.id === sel) continue;
        const p = pointAt(tr, now, 0.15);
        if (!p) continue;
        g.globalAlpha = 0.85;
        box(p.box, "rgba(255,255,255,0.8)", lw * 0.6);
        g.globalAlpha = 1;
      }

      // Ball and its recent trail.
      const trail = ballTrail(ballRef.current, now, 0.6);
      if (trail.length) {
        g.strokeStyle = "#ffd60a"; g.lineWidth = lw * 0.7; g.beginPath();
        trail.forEach((p, i) => (i ? g.lineTo(X(p.u), Y(p.v)) : g.moveTo(X(p.u), Y(p.v))));
        g.stroke();
      }
      const bNow = (ballRef.current || []).find((p) => Math.abs(p.t - now) <= 0.06);
      if (bNow) {
        g.fillStyle = "#ffd60a";
        g.beginPath(); g.arc(X(bNow.u), Y(bNow.v), Math.max(4, r.width / 70), 0, Math.PI * 2); g.fill();
        label("ball", X(bNow.u) + 8, Y(bNow.v) - 8, "#ffd60a");
      }

      // The batter we follow: trail, box, bat.
      const tr = tracksRef.current.find((t) => t.id === sel);
      if (tr) {
        g.strokeStyle = "rgba(124,252,58,0.55)"; g.lineWidth = lw * 0.6; g.setLineDash([4, 4]);
        g.beginPath();
        let first = true;
        for (const p of tr.points) {
          if (p.t > now) break;
          const cx = p.box.x + p.box.w / 2, cy = p.box.y + p.box.h / 2;
          first ? g.moveTo(X(cx), Y(cy)) : g.lineTo(X(cx), Y(cy));
          first = false;
        }
        g.stroke(); g.setLineDash([]);
        const p = pointAt(tr, now, 0.15);
        if (p) {
          box(p.box, "#7CFC3A", lw);
          label(`Batter ${p.score.toFixed(2)}`, X(p.box.x), Y(p.box.y), "#7CFC3A");
          const bat = batLine(p.kp, p.box.h);
          if (bat) {
            // A thick bar along the bat axis, so the bat reads as an object, plus a label box.
            const bw = Math.max(4, r.width / 60);
            g.strokeStyle = "rgba(255,159,28,0.9)"; g.lineWidth = bw; g.lineCap = "round";
            g.beginPath(); g.moveTo(X(bat.grip.x), Y(bat.grip.y)); g.lineTo(X(bat.tip.x), Y(bat.tip.y)); g.stroke();
            g.fillStyle = "#ff9f1c";
            g.beginPath(); g.arc(X(bat.tip.x), Y(bat.tip.y), bw * 0.6, 0, Math.PI * 2); g.fill();
            label("Bat", X(bat.tip.x) + 8, Y(bat.tip.y) + 4, "#ff9f1c");
          }
        }
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [status]);

  // Tap a person to follow them; tap empty space to clear.
  const onTap = (e) => {
    const v = videoRef.current;
    const { vw, vh } = dimsRef.current;
    if (!v || !vw) return;
    const r = v.getBoundingClientRect();
    if (e.clientY > r.bottom - 48) return;                // the native control bar, not the picture
    const { s, ox, oy } = fitRect({ width: r.width, height: r.height }, vw, vh);
    const x = (e.clientX - r.left - ox) / s, y = (e.clientY - r.top - oy) / s;
    if (x < 0 || y < 0 || x > vw || y > vh) return;
    const id = pickTrack(tracksRef.current, x, y, v.currentTime || 0, 0.15);
    setSelId(id);
  };

  // Tell the wagon wheel which way the bat went at contact.
  useEffect(() => {
    if (!onBatAngle) return;
    const tr = tracks.find((t) => t.id === selId);
    onBatAngle(tr ? batDirection(tr, contactT, hand) : null);
  }, [tracks, selId, contactT, hand]);

  // Stats for the followed batter, bat and ball.
  const sel = tracks.find((t) => t.id === selId) || null;
  const stats = sel ? (() => {
    const bodyPts = sel.points.map((p) => ({ t: p.t, x: p.box.x + p.box.w / 2, y: p.box.y + p.box.h / 2, h: p.box.h }));
    const body = pathStats(bodyPts);
    const tipPts = sel.points.flatMap((p) => {
      const b = p.kp && batLine(p.kp, p.box.h);
      return b ? [{ t: p.t, x: b.tip.x, y: b.tip.y, h: p.box.h }] : [];
    });
    const bat = pathStats(tipPts);
    const meanH = body.meanH || 1;
    const ball = pathStats((ballPts || []).map((p) => ({ t: p.t, x: p.u, y: p.v, h: meanH })));
    return { body, bat, batFrames: tipPts.length, ballFrames: (ballPts || []).length, ball };
  })() : null;

  return (
    <div className="pt-wrap">
      <div className="pt-head">
        {status !== "done" && (
          <button type="button" className="pt-go" onClick={runTracking} disabled={!src || status === "running"}>
            {status === "running" ? `Tracking… ${Math.round(pct * 100)}%` : label}
          </button>
        )}
        {status === "done" && <span className="pt-hint">Tap the batter</span>}
        {status === "done" && (
          <div className="pt-chips" role="group" aria-label="People found">
            {tracks.map((tr) => (
              <button key={tr.id} type="button" className={tr.id === selId ? "on" : ""} aria-pressed={tr.id === selId}
                onClick={() => setSelId(tr.id === selId ? null : tr.id)}>
                #{tr.id}
              </button>
            ))}
          </div>
        )}
      </div>

      {src && (
        <div className="pt-stage" onClick={status === "done" ? onTap : undefined}>
          <video ref={videoRef} src={src} muted playsInline controls preload="auto" className="pt-video"
            onError={() => { setStatus("error"); setErr("This clip can no longer be played. Record or load it again."); }} />
          {status === "done" && <canvas ref={canvasRef} className="pt-canvas" aria-label="Video with tracked people" />}
        </div>
      )}

      {status === "running" && <div className="pt-progress"><i style={{ width: `${pct * 100}%` }} /></div>}
      {status === "error" && <p className="pt-warn">{err}</p>}

      {status === "done" && !sel && <p className="pt-note">Tap a batter on the video.</p>}
      {stats && (
        <div className="pt-stats">
          <span><b>Batter</b> {stats.body.maxSpeed} body/s</span>
          <span><b>Bat</b> {stats.batFrames ? `${stats.bat.maxSpeed} body/s` : "–"}</span>
          <span><b>Ball</b> {stats.ballFrames ? `${stats.ballFrames} pts` : "–"}</span>
        </div>
      )}
    </div>
  );
}
