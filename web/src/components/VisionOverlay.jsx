import { useEffect, useMemo, useRef, useState } from "react";
import { batAt } from "../lib/batFlow";
import { oneBatter } from "../lib/oneBatter";
import { interpolateVision, motionTrail } from "../lib/visionOverlay";

const ROLE_COLOURS = { batsman: "#5BE3A0", bowler: "#FF8A4C" };
const ROLE_LABELS = { batsman: "Batsman", bowler: "Bowler" };
const BONE_COLOUR = "#B98CFF";
const BALL_COLOUR = "#FFB45B";
const BAT_COLOUR = "#FF6B6B";
const WICKET_COLOUR = "#5FA8FF";
const LINE_COLOUR = "#D8E36A";
const CREASE_COLOUR = "#FFFFFF";

/**
 * Draws cricket detections on the Match Centre video:
 * batsman, bowler, ball, bat, wickets (both ends) and a wicket-to-wicket line.
 * Pose bones stay attached to those two players. Sampled service frames are
 * interpolated at video time and painted every animation frame so posture and
 * detections move smoothly frame-by-frame.
 */
export default function VisionOverlay({ videoRef, vision: seen, ballPath = [], players = null, visionStatus = "idle", crease = null, children }) {
  const swing = players?.swing || null;
  const vision = useMemo(() => oneBatter(seen, players), [seen, players]);
  const canvasRef = useRef(null);
  const wrapRef = useRef(null);
  const [layers, setLayers] = useState({
    players: true, bones: true, ball: true, bat: true, wicket: true, crease: true, debug: false,
  });
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Keep the overlay inside the real fullscreen element. If the browser puts
  // only the <video> in fullscreen (native controls), promote the wrapper so
  // the canvas and layer buttons stay in the same top layer as the picture.
  useEffect(() => {
    const syncFullscreen = () => {
      const root = document.fullscreenElement || document.webkitFullscreenElement || null;
      const wrap = wrapRef.current;
      const video = videoRef?.current;
      setIsFullscreen(root === wrap);
      if (root === video && wrap) {
        try {
          const exit = document.exitFullscreen || document.webkitExitFullscreen;
          const enter = wrap.requestFullscreen || wrap.webkitRequestFullscreen;
          Promise.resolve(exit?.call(document)).then(() => enter?.call(wrap)).catch(() => {});
        } catch { /* fullscreen promotion is best-effort */ }
      }
    };
    document.addEventListener("fullscreenchange", syncFullscreen);
    document.addEventListener("webkitfullscreenchange", syncFullscreen);
    syncFullscreen();
    return () => {
      document.removeEventListener("fullscreenchange", syncFullscreen);
      document.removeEventListener("webkitfullscreenchange", syncFullscreen);
    };
  }, [videoRef]);

  useEffect(() => {
    const video = videoRef?.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return undefined;

    // Time of the frame on screen. requestVideoFrameCallback reports the exact
    // presented frame; currentTime read on a screen repaint can be a frame or
    // two off at 60 fps, so the overlay trailed the picture.
    let shownT = null;
    const render = () => {
      const wrap = canvas.parentElement;
      const vr = video.getBoundingClientRect();
      const wr = wrap?.getBoundingClientRect();
      const cw = vr.width || video.clientWidth || video.videoWidth || 0;
      const ch = vr.height || video.clientHeight || video.videoHeight || 0;
      if (!cw || !ch) return;
      if (wr) {
        canvas.style.left = `${vr.left - wr.left}px`;
        canvas.style.top = `${vr.top - wr.top}px`;
      }
      canvas.style.width = `${cw}px`;
      canvas.style.height = `${ch}px`;
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      const targetW = Math.round(cw * ratio);
      const targetH = Math.round(ch * ratio);
      if (canvas.width !== targetW) canvas.width = targetW;
      if (canvas.height !== targetH) canvas.height = targetH;
      const g = canvas.getContext("2d");
      if (!g) return;
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, cw, ch);

      const vw = Number(vision?.width) || video.videoWidth || 1;
      const vh = Number(vision?.height) || video.videoHeight || 1;
      const scale = Math.min(cw / vw, ch / vh);
      const ox = (cw - vw * scale) / 2;
      const oy = (ch - vh * scale) / 2;
      const px = (u) => Number(u) * scale + ox;
      const py = (v) => Number(v) * scale + oy;
      const t = Number.isFinite(shownT) && !video.seeking ? shownT : (Number(video.currentTime) || 0);
      const line = Math.max(2, cw / 320);
      const font = `600 ${Math.max(10, Math.round(cw / 64))}px system-ui, sans-serif`;
      const frame = interpolateVision(vision, t);
      const samples = Array.isArray(vision?.frames) ? vision.frames : [];

      const tag = (text, x, y, colour) => {
        g.font = font;
        const width = g.measureText(text).width + line * 3;
        const height = line * 5;
        const bx = Math.max(0, Math.min(cw - width, x));
        const by = Math.max(height, y);
        g.fillStyle = "rgba(8, 12, 20, 0.82)";
        g.fillRect(bx, by - height, width, height);
        g.fillStyle = colour;
        g.fillText(text, bx + line * 1.5, by - line * 1.4);
      };

      const roundRect = (x, y, w, h, r) => {
        const rr = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
        g.beginPath();
        g.moveTo(x + rr, y);
        g.arcTo(x + w, y, x + w, y + h, rr);
        g.arcTo(x + w, y + h, x, y + h, rr);
        g.arcTo(x, y + h, x, y, rr);
        g.arcTo(x, y, x + w, y, rr);
        g.closePath();
      };

      // Draw wickets on both ends and a line between them (pitch line).
      if (layers.wicket) {
        const wickets = Array.isArray(vision?.wickets) && vision.wickets.length
          ? vision.wickets
          : (vision?.wicket?.box ? [vision.wicket] : []);
        const centres = [];
        wickets.forEach((wk, idx) => {
          const box = wk?.box;
          if (!Array.isArray(box) || box.length !== 4) return;
          const x = px(box[0]);
          const y = py(box[1]);
          const w = (box[2] - box[0]) * scale;
          const h = (box[3] - box[1]) * scale;
          const cx = x + w / 2;
          const cy = y + h / 2;
          centres.push({ x: cx, y: cy, end: wk.end, box: [x, y, w, h] });
          g.save();
          g.strokeStyle = WICKET_COLOUR;
          g.lineWidth = Math.max(2, line * 1.1);
          const stumpCount = 3;
          for (let i = 0; i < stumpCount; i += 1) {
            const sx = x + (w * (i + 0.5)) / stumpCount;
            g.beginPath();
            g.moveTo(sx, y + h);
            g.lineTo(sx, y + h * 0.08);
            g.stroke();
          }
          g.lineWidth = Math.max(1.5, line * 0.8);
          g.beginPath();
          g.moveTo(x + w * 0.2, y + h * 0.08);
          g.lineTo(x + w * 0.8, y + h * 0.08);
          g.stroke();
          g.restore();
          const label = wickets.length > 1 ? (wk.end === "far" ? "Wicket (far)" : "Wicket (near)") : "Wicket";
          tag(label, x, y, WICKET_COLOUR);
        });

        const pl = vision?.pitchLine;
        if (pl && Number.isFinite(pl.x1) && Number.isFinite(pl.y1) && Number.isFinite(pl.x2) && Number.isFinite(pl.y2)) {
          g.save();
          g.strokeStyle = LINE_COLOUR;
          g.lineWidth = Math.max(2, line);
          if (pl.estimated) g.setLineDash([line * 2, line * 1.5]);
          g.beginPath();
          g.moveTo(px(pl.x1), py(pl.y1));
          g.lineTo(px(pl.x2), py(pl.y2));
          g.stroke();
          g.setLineDash([]);
          g.restore();
        } else if (centres.length === 2) {
          g.save();
          g.strokeStyle = LINE_COLOUR;
          g.lineWidth = Math.max(2, line);
          g.beginPath();
          g.moveTo(centres[0].x, centres[0].y);
          g.lineTo(centres[1].x, centres[1].y);
          g.stroke();
          g.restore();
        }
      }

      // Popping creases: solid where the paint was seen, dashed where worked out.
      if (layers.crease && Array.isArray(crease?.size)) {
        const kx = vw / crease.size[0], ky = vh / crease.size[1];
        ["striker", "bowler"].forEach((end) => {
          const c = crease[end];
          if (!Array.isArray(c?.line) || c.status === "unavailable") return;
          const [[u1, v1], [u2, v2]] = c.line, seen = c.status === "detected";
          const a = [px(u1 * kx), py(v1 * ky)], b = [px(u2 * kx), py(v2 * ky)];
          g.save();
          g.lineCap = "butt";
          g.strokeStyle = "rgba(8, 12, 20, 0.55)"; g.lineWidth = Math.max(3.5, line * 2);
          g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
          g.strokeStyle = CREASE_COLOUR; g.lineWidth = Math.max(2, line * 1.1);
          if (!seen) g.setLineDash(c.status === "reconstructed" ? [line * 6, line * 2] : [line * 2.5, line * 2]);
          g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
          g.restore();
          tag(`Crease, ${c.status}`, a[0], a[1] + line * 7, CREASE_COLOUR);
        });
      }

      // Flow of the ball and the bat up to the frame on screen: fading trails
      // that grow as the video plays. Gaps in the sightings break the trail.
      const drawTrail = (segments, colour, width) => {
        segments.forEach((seg) => {
          for (let i = 1; i < seg.length; i += 1) {
            const age = (t - seg[i].t) / 0.6;
            g.save();
            g.globalAlpha = Math.max(0.12, 0.95 - age * 0.85);
            g.strokeStyle = colour;
            g.lineWidth = width;
            g.lineCap = "round";
            g.beginPath();
            g.moveTo(px(seg[i - 1].u), py(seg[i - 1].v));
            g.lineTo(px(seg[i].u), py(seg[i].v));
            g.stroke();
            g.restore();
          }
          const head = seg[seg.length - 1];
          if (t - head.t <= 0.1) {
            g.save();
            g.fillStyle = colour;
            g.beginPath();
            g.arc(px(head.u), py(head.v), Math.max(2.5, width * 0.9), 0, Math.PI * 2);
            g.fill();
            g.restore();
          }
        });
      };
      // The bat traced through the swing. Where it was not seen, nothing is drawn.
      const traced = layers.bat ? batAt(swing, t) : null;
      const swinging = Boolean(traced?.traced);
      if (!traced && layers.bat) drawTrail(motionTrail(vision, t, "bat", { windowS: 0.5 }), BAT_COLOUR, Math.max(2.5, line * 1.3));
      // Drawn last, over the player's box and bones. No label: at this size it would cover the bat.
      const drawBat = () => {
        if (!traced) return;
        const size = traced.line ? Math.hypot(...[0, 1].map((k) => (traced.line[1][k] - traced.line[0][k]) * scale)) : 0;
        drawTrail(traced.trail, BAT_COLOUR, Math.max(1.5, line * 0.6));
        if (!traced.line) return;
        const [a, b] = traced.line.map((q) => [px(q[0]), py(q[1])]);
        const wide = Math.max(1.8, Math.min(line * 1.6, size * 0.07));
        g.save();
        g.lineCap = "round";
        [["rgba(8, 12, 20, 0.6)", wide + 2], [BAT_COLOUR, wide]].forEach(([colour, w]) => {
          g.strokeStyle = colour; g.lineWidth = w;
          g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
        });
        g.restore();
      };
      if (layers.ball) drawTrail(motionTrail(vision, t, "ball", { windowS: 0.8 }), BALL_COLOUR, Math.max(2, line));

      // The analysed ball path, drawn only up to the frame on screen.
      const visiblePath = Array.isArray(ballPath)
        ? ballPath.filter((p) => Number.isFinite(Number(p?.t)) && Number.isFinite(Number(p?.u)) && Number.isFinite(Number(p?.v))
          && Number(p.t) <= t + 1e-3)
        : [];
      if (layers.ball && visiblePath.length > 1) {
        g.strokeStyle = "rgba(255,180,91,.75)";
        g.lineWidth = line;
        g.beginPath();
        visiblePath.forEach((p, i) => {
          const x = px(p.u), y = py(p.v);
          i ? g.lineTo(x, y) : g.moveTo(x, y);
        });
        g.stroke();
      }

      if (layers.ball && Array.isArray(frame?.balls)) {
        frame.balls.forEach((b) => {
          const r = Math.max(3, (Number(b.d) || 12) * scale / 2);
          const conf = Math.max(0, Math.min(1, Number(b.conf) || 0));
          g.save();
          g.globalAlpha = b.held ? 0.45 : 0.6 + conf * 0.4;
          g.fillStyle = "rgba(255, 180, 91, .18)";
          g.beginPath();
          g.arc(px(b.u), py(b.v), r * 1.9, 0, Math.PI * 2);
          g.fill();
          g.strokeStyle = BALL_COLOUR;
          g.lineWidth = line;
          g.beginPath();
          g.arc(px(b.u), py(b.v), r, 0, Math.PI * 2);
          g.stroke();
          g.restore();
          if (!swinging) tag(conf > 0 ? `Ball ${Math.round(conf * 100)}%` : "Ball",
            px(b.u) + r, py(b.v) - r, BALL_COLOUR);
        });
      }

      if (layers.bat && !traced?.traced && Array.isArray(frame?.bats)) {
        frame.bats.forEach((bat) => {
          const box = bat.box || [];
          if (box.length !== 4) return;
          const conf = Math.max(0, Math.min(1, Number(bat.score) || 0));
          const x = px(box[0]);
          const y = py(box[1]);
          const w = (box[2] - box[0]) * scale;
          const h = (box[3] - box[1]) * scale;
          g.save();
          g.globalAlpha = bat.held ? 0.45 : 0.7 + conf * 0.3;
          g.fillStyle = "rgba(255, 107, 107, 0.14)";
          g.strokeStyle = BAT_COLOUR;
          g.lineWidth = Math.max(2, line * 1.1);
          roundRect(x, y, w, h, Math.max(3, line));
          g.fill();
          g.stroke();
          g.restore();
          tag(conf > 0 ? `Bat ${Math.round(conf * 100)}%` : "Bat", x, y, BAT_COLOUR);
        });
      }

      const bones = Array.isArray(vision?.bones) ? vision.bones : [];
      (frame?.people || []).forEach((person) => {
        const role = String(person.role || "").toLowerCase();
        if (!(role in ROLE_COLOURS)) return;   // never draw fielders/keepers
        const box = person.box || [];
        const colour = ROLE_COLOURS[role];
        if (layers.players && box.length === 4) {
          const conf = Math.max(0, Math.min(1, Number(person.score) || 0));
          const x = px(box[0]);
          const y = py(box[1]);
          const w = (box[2] - box[0]) * scale;
          const h = (box[3] - box[1]) * scale;
          g.save();
          g.globalAlpha = 0.18 + conf * 0.15;
          g.fillStyle = colour;
          roundRect(x, y, w, h, Math.max(4, line * 1.5));
          g.fill();
          g.globalAlpha = 0.9;
          g.strokeStyle = colour;
          g.lineWidth = Math.max(2, line);
          roundRect(x, y, w, h, Math.max(4, line * 1.5));
          g.stroke();
          // Corner accents make the shape clearer than a plain rectangle.
          const cLen = Math.max(10, Math.min(w, h) * 0.18);
          g.lineWidth = Math.max(2.5, line * 1.4);
          g.beginPath();
          g.moveTo(x, y + cLen); g.lineTo(x, y); g.lineTo(x + cLen, y);
          g.moveTo(x + w - cLen, y); g.lineTo(x + w, y); g.lineTo(x + w, y + cLen);
          g.moveTo(x, y + h - cLen); g.lineTo(x, y + h); g.lineTo(x + cLen, y + h);
          g.moveTo(x + w - cLen, y + h); g.lineTo(x + w, y + h); g.lineTo(x + w, y + h - cLen);
          g.stroke();
          g.restore();
          // During the swing the batter's label goes below the crease, clear of the bat.
          tag(conf > 0 ? `${ROLE_LABELS[role]} ${Math.round(conf * 100)}%` : ROLE_LABELS[role], x, swinging && role === "batsman" ? y + h + line * 13 : y, colour);
        }
        const points = person.keypoints || [];
        if (!layers.bones || points.length < 17) return;
        const visible = (i) => {
          const p = points[i];
          return p && Number.isFinite(p[0]) && Number.isFinite(p[1]) && (p[2] ?? 1) >= 0.25;
        };
        // Skeleton glow + line for clearer pose/bones overlay.
        g.save();
        g.strokeStyle = BONE_COLOUR;
        g.lineWidth = Math.max(2.5, line * 1.2);
        g.lineCap = "round";
        g.shadowColor = "rgba(185, 140, 255, 0.55)";
        g.shadowBlur = Math.max(4, line * 1.5);
        bones.forEach(([a, b]) => {
          if (!visible(a) || !visible(b)) return;
          g.beginPath();
          g.moveTo(px(points[a][0]), py(points[a][1]));
          g.lineTo(px(points[b][0]), py(points[b][1]));
          g.stroke();
        });
        g.shadowBlur = 0;
        for (let i = 0; i < points.length; i++) {
          if (!visible(i)) continue;
          g.fillStyle = "rgba(255,255,255,0.95)";
          g.beginPath();
          g.arc(px(points[i][0]), py(points[i][1]), Math.max(2.2, line * 0.9), 0, Math.PI * 2);
          g.fill();
          g.strokeStyle = "rgba(40, 20, 60, 0.35)";
          g.lineWidth = 1;
          g.stroke();
        }
        [9, 10].forEach((i) => {
          if (!visible(i)) return;
          g.fillStyle = "#FFE066";
          g.beginPath();
          g.arc(px(points[i][0]), py(points[i][1]), Math.max(3.2, line * 1.3), 0, Math.PI * 2);
          g.fill();
        });
        g.restore();
      });

      drawBat();

      // Debug overlay: every candidate person with per-cue scores and the
      // final role, so it is visible why a role was chosen. Enable with
      // localStorage.setItem("visionDebug", "1") before loading a clip.
      if (layers.debug && samples.length) {
        let nearest = samples[0];
        samples.forEach((s) => {
          if (Math.abs(Number(s.t) - t) < Math.abs(Number(nearest.t) - t)) nearest = s;
        });
        (nearest?.debugCandidates || []).forEach((cand) => {
          const box = cand.box || [];
          if (box.length !== 4) return;
          const x = px(box[0]);
          const y = py(box[1]);
          const w = (box[2] - box[0]) * scale;
          const h = (box[3] - box[1]) * scale;
          const role = String(cand.role || "none");
          const cues = cand.roleCues || {};
          const score = cand.roleScore != null ? Number(cand.roleScore).toFixed(1) : "-";
          const text = `#${cand.trackId ?? "?"} ${role} ${score} | hold ${cues.batHold ?? 0} `
            + `run ${cues.batRun ?? 0} ${cand.roleReason || ""} | bat ${cues.bat ?? 0} `
            + `end ${cues.strikerEnd ?? 0} stump ${cues.stump ?? 0} `
            + `ballS ${cues.ballStart ?? 0} ballE ${cues.ballEnd ?? 0} `
            + `near ${cues.nearCamera ?? 0} mot ${cues.motion ?? 0}`;
          g.save();
          g.setLineDash([line * 2, line * 2]);
          g.strokeStyle = role === "batsman" ? ROLE_COLOURS.batsman
            : role === "bowler" ? ROLE_COLOURS.bowler : "#C9D2E3";
          g.lineWidth = Math.max(1.5, line * 0.8);
          roundRect(x, y, w, h, Math.max(3, line));
          g.stroke();
          g.restore();
          tag(text, x, y, role === "batsman" ? ROLE_COLOURS.batsman
            : role === "bowler" ? ROLE_COLOURS.bowler : "#C9D2E3");
        });
      }
    };

    let raf = 0;
    let vfc = 0;
    const hasVfc = typeof video.requestVideoFrameCallback === "function";
    // Paint on every decoded video frame, in step with what is shown.
    const onFrame = (_now, meta) => {
      vfc = 0;
      shownT = Number(meta?.mediaTime);
      render();
      if (!video.paused && !video.ended) vfc = video.requestVideoFrameCallback(onFrame);
    };
    const loop = () => {
      raf = 0;
      render();
      if (!hasVfc && !video.paused && !video.ended) raf = requestAnimationFrame(loop);
    };
    const wake = (event) => {
      // A seek or pause moves the picture without a new frame callback.
      if (event?.type === "seeked" || event?.type === "seeking" || event?.type === "loadeddata") shownT = null;
      if (hasVfc && !vfc && !video.paused && !video.ended) vfc = video.requestVideoFrameCallback(onFrame);
      if (!raf) raf = requestAnimationFrame(loop);
    };
    const events = ["timeupdate", "seeking", "seeked", "loadeddata", "canplay", "play", "playing", "pause", "ended", "resize"];
    events.forEach((name) => video.addEventListener(name, wake));
    window.addEventListener("resize", wake);
    document.addEventListener("fullscreenchange", wake);
    document.addEventListener("webkitfullscreenchange", wake);
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(wake) : null;
    observer?.observe(video);
    if (canvas.parentElement) observer?.observe(canvas.parentElement);
    wake();
    return () => {
      if (raf) cancelAnimationFrame(raf);
      if (vfc && hasVfc) video.cancelVideoFrameCallback?.(vfc);
      events.forEach((name) => video.removeEventListener(name, wake));
      window.removeEventListener("resize", wake);
      document.removeEventListener("fullscreenchange", wake);
      document.removeEventListener("webkitfullscreenchange", wake);
      observer?.disconnect();
    };
  }, [videoRef, vision, swing, ballPath, crease, layers, isFullscreen]);

  const frames = Array.isArray(vision?.frames) ? vision.frames : [];
  const ballCount = frames.some((f) => (f.balls || []).length) ? 1 : 0;
  const batCount = frames.some((f) => (f.bats || []).length) ? 1 : 0;
  const roleSummary = Object.values(vision?.roleTracks || {}).filter((role) => role in ROLE_LABELS);
  const wicketCount = Array.isArray(vision?.wickets) ? vision.wickets.length : (vision?.wicket ? 1 : 0);
  const hasDetections = !!vision && (roleSummary.length || ballCount || batCount || wicketCount || vision?.pitchLine);

  let overlayLabel = "No clip loaded";
  if (visionStatus === "loading") overlayLabel = "Detecting…";
  else if (visionStatus === "unavailable") overlayLabel = "Detection unavailable";
  else if (vision && !hasDetections) overlayLabel = "No batsman/bowler/ball/bat/wicket in window";
  else if (vision) {
    overlayLabel = `${roleTextFor(roleSummary) || "0 players"} · ${ballCount} ball · ${batCount} bat · `
      + `${wicketCount ? `${wicketCount} wicket${wicketCount>1?"s":""}` : "no wicket"} · ${vision.frameCount || 0} frames`;
  }

  const toggle = (key, label) => (
    <button type="button" aria-pressed={layers[key]}
      onClick={() => setLayers((l) => ({ ...l, [key]: !l[key] }))}
      className={layers[key] ? "on" : ""}>{label}</button>
  );

  const toggleFullscreen = (event) => {
    if (event?.target?.closest?.("button, input")) return;
    event?.preventDefault?.();
    const wrap = wrapRef.current;
    if (!wrap) return;
    const root = document.fullscreenElement || document.webkitFullscreenElement || null;
    if (root) {
      const exit = document.exitFullscreen || document.webkitExitFullscreen;
      try { Promise.resolve(exit?.call(document)).catch(() => {}); } catch { /* ignore */ }
      return;
    }
    const enter = wrap.requestFullscreen || wrap.webkitRequestFullscreen;
    try { Promise.resolve(enter?.call(wrap)).catch(() => {}); } catch { /* ignore */ }
  };

  return (
    <div ref={wrapRef} className="mc-vision-wrap" onDoubleClick={toggleFullscreen}>
      {children}
      <canvas ref={canvasRef} className="mc-vision-canvas" aria-label="Cricket detection overlay" />
      <div className={`mc-vision-bar${visionStatus === "loading" ? " scanning" : ""}`}>
        {toggle("players", "Players")}
        {toggle("bones", "Bones")}
        {toggle("ball", "Ball")}
        {toggle("bat", "Bat")}
        {toggle("wicket", "Wicket/Line")}
        {crease ? toggle("crease", "Crease") : null}
        {vision?.debug ? toggle("debug", "Debug") : null}
        <button type="button" className="mc-vision-expand" aria-pressed={isFullscreen}
          onClick={toggleFullscreen}>{isFullscreen ? "Exit full" : "Fullscreen"}</button>
        <span className="mc-vision-status">{overlayLabel}</span>
      </div>
    </div>
  );
}

function roleTextFor(roles) {
  const counts = roles.reduce((acc, role) => {
    const key = ROLE_LABELS[role] || "Player";
    acc[key] = (acc[key] || 0) + 1;
    return acc;
  }, {});
  return Object.entries(counts).map(([role, count]) => `${count} ${role.toLowerCase()}${count === 1 ? "" : "s"}`).join(", ");
}
