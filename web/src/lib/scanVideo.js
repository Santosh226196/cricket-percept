// scanVideo.js — find the ball track in a clip, deterministically.
//
// The old scanner played the video at 2–4× and captured frames from
// requestVideoFrameCallback. Which frames it actually got depended on decode
// speed and timer jitter, so the SAME upload could yield a different track (and
// a different report) on every run. It now walks a fixed time grid and seeks to
// each timestamp; the frames sampled are identical every time. Playback is kept
// only for non-seekable blobs (e.g. a just-recorded MediaRecorder stream).
import { motionCandidates, buildTracks, rankStitchedTracks } from "./autoDetect";

const CANNED = () => new DOMException("cancelled", "AbortError");
const SEEK_TIMEOUT_MS = 2500;

/** True when the browser can seek this video to arbitrary times. */
function seekLimit(video) {
  try {
    const s = video.seekable;
    if (!s || !s.length) return null;
    const end = s.end(s.length - 1);
    if (Number.isFinite(end) && end > 0) return end;
  } catch { /* not seekable */ }
  return null;
}

/** One seek to an exact time. Rejects instead of drawing a stale frame. */
function seekTo(video, t) {
  return new Promise((resolve, reject) => {
    let finished = false;
    const finish = (ok) => {
      if (finished) return;
      finished = true;
      video.removeEventListener("seeked", onSeeked);
      clearTimeout(timer);
      ok ? resolve() : reject(new Error("video seek stalled"));
    };
    const onSeeked = () => finish(true);
    const timer = setTimeout(() => {
      // Some browsers update currentTime but never fire `seeked` when the seek
      // target is already buffered; accept only if the position really moved.
      finish(Math.abs(video.currentTime - t) < 0.05);
    }, SEEK_TIMEOUT_MS);
    video.addEventListener("seeked", onSeeked, { once: true });
    try {
      if (Math.abs(video.currentTime - t) > 0.002) video.currentTime = t;
      else finish(true);
    } catch {
      finish(false);
    }
  });
}

/**
 * @param opts.rate      playback multiplier for the non-seekable fallback
 * @param opts.maxSeconds how much of the clip to inspect
 * @param opts.earlyExit stop before the end only when a clip is clearly done
 */
export function scanVideo(video, {
  fps = 30,
  width = 360,
  maxSeconds = 8,
  startSeconds = 0,
  maxFrames = 300,
  timeoutMs = 16000,
  rate = 4,
  earlyExit = false,
  coarse = true,
  onProgress,
  signal,
} = {}) {
  const scale = width / Math.max(1, video.videoWidth);
  const w = width;
  const h = Math.max(1, Math.round(video.videoHeight * scale));
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d", { willReadFrequently: true });

  const win = [], cands = [[]], times = [];
  let stopped = false, done = false, frames = 0, lastT = -1;
  const oldRate = video.playbackRate;
  const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : null;
  const seekEnd = seekLimit(video);
  const mediaEnd = duration ?? seekEnd;
  const maxStart = mediaEnd ? Math.max(0, mediaEnd - Math.min(maxSeconds, mediaEnd)) : Infinity;
  const startT = Math.max(0, Math.min(Number.isFinite(startSeconds) ? startSeconds : 0, maxStart));
  const endT = Math.min(mediaEnd ?? (startT + maxSeconds), startT + maxSeconds);
  // A finite duration (an uploaded file) or a real seekable range means we can
  // use the deterministic grid. A live MediaRecorder blob may report Infinity.
  const canSeek = Boolean((duration ?? seekEnd) && endT > startT && Number.isFinite(endT));
  const sampleFps = Math.max(1, fps);

  if (!(video.videoWidth > 0 && video.videoHeight > 0)) {
    return Promise.reject(new Error("Could not read the video size."));
  }

  return new Promise((resolve, reject) => {
    let watchdog = null;
    const cleanup = () => {
      stopped = true;
      clearTimeout(watchdog);
      try { video.pause(); } catch { /* not playing */ }
      try { video.playbackRate = oldRate; } catch { /* ignore */ }
    };
    const settle = (value, err) => {
      if (done) return;
      done = true;
      signal?.removeEventListener("abort", onAbort);
      cleanup();
      onProgress?.(1);
      if (err) reject(err); else resolve(value);
    };
    const onAbort = () => settle(null, CANNED());
    signal?.addEventListener("abort", onAbort, { once: true });

    const capture = (t) => {
      ctx.drawImage(video, 0, 0, w, h);
      const px = ctx.getImageData(0, 0, w, h).data;
      const g = new Uint8Array(w * h);
      for (let i = 0, j = 0; i < g.length; i++, j += 4) {
        g[i] = (px[j] * 77 + px[j + 1] * 150 + px[j + 2] * 29) >> 8;
      }
      win.push(g); times.push(t);
      if (win.length > 3) win.shift();
      if (win.length === 3) cands.push(motionCandidates(win[0], win[1], win[2], w, h));
      frames++;
    };

    function buildResult() {
      cands.push([]);
      const raw = buildTracks(cands, times, { w });
      // Join a split delivery/shot before ranking so the full flight can win.
      const ranked = rankStitchedTracks(raw, { w });
      if (!ranked.length) return null;
      const toPts = (track) => track.pts.map((p) => ({
        t: p.t, u: p.u / scale, v: p.v / scale, d: Math.max(4, p.d / scale),
      }));
      const best = ranked[0];
      return {
        ...best,
        pts: toPts(best),
        // Separate tracks often hold the delivery and the shot after a fast
        // deflection. Analyse all of the strongest ones, not just one.
        alternatives: ranked.slice(1, 6).map((tr) => ({ ...tr, pts: toPts(tr) })),
      };
    }

    const finishOk = () => settle(buildResult(), null);

    const reset = () => { win.length = 0; cands.length = 0; cands.push([]); times.length = 0; frames = 0; };

    /** Seek through [t0, t1) on a fixed grid of `rate` frames per second. */
    const seekRange = async (t0, t1, rate, p0 = 0, p1 = 0.95) => {
      reset();
      const step = 1 / rate;
      // Grid aligned to the whole clip, so a window always lands on the same times.
      const k0 = Math.max(0, Math.floor(t0 * rate));
      const k1 = Math.min(Math.ceil(t1 * rate), k0 + maxFrames);
      for (let k = k0; k < k1; k++) {
        if (stopped || done) return false;
        // Midpoint of each step: the time we store is the time we asked for.
        const t = Math.min(Math.max(t0, (k + 0.5) * step), Math.max(t0, endT - 1e-3));
        try {
          await seekTo(video, t);
        } catch (e) {
          // A single stubborn seek must not silently poison the report with a
          // stale frame. Retry once, then stop with a clear reason.
          try { await seekTo(video, t); }
          catch { settle(null, new Error(`Could not read frame at ${t.toFixed(2)} s — ${e.message}`)); return false; }
        }
        if (stopped || done) return false;
        capture(t);
        if (k % 4 === 0) onProgress?.(Math.min(p1, p0 + (p1 - p0) * (k - k0 + 1) / Math.max(1, k1 - k0)));
      }
      return true;
    };

    /**
     * Where is the ball in this clip? A quick pass at a low frame rate finds the
     * moving-ball window; only that window is then read at the full rate. On a
     * phone every seek costs 50–150 ms, so a 20 s clip at 60 fps (1200 seeks)
     * drops to ~200 quick seeks plus the 2–4 s of actual flight.
     */
    const COARSE_FPS = 10;
    const findWindow = async () => {
      if (!(await seekRange(startT, endT, COARSE_FPS, 0, 0.3))) return null;
      cands.push([]);
      // Frames are 3–6x further apart than at full rate: allow longer jumps
      // and shorter tracks; this only has to find the time, not measure it.
      const raw = buildTracks(cands, times, { w: w * 2.2, minPoints: 3 });
      const top = rankStitchedTracks(raw, { w }).filter((tr) => tr.pts?.length >= 3).slice(0, 3);
      if (!top.length) return null;
      const ts = top.flatMap((tr) => tr.pts.map((p) => p.t));
      let a = Math.min(...ts) - 0.6, b = Math.max(...ts) + 1.0;   // pad: release before, shot after
      if (b - a > 7) { const best = top[0].pts.map((p) => p.t); a = Math.min(...best) - 0.6; b = Math.max(...best) + 1.0; }
      a = Math.max(startT, a); b = Math.min(endT, b);
      return b - a < (endT - startT) * 0.7 ? [a, b] : null;        // no real saving: read it all
    };

    /* ── deterministic path: fixed time grid, exact seeks ── */
    const seekScan = async () => {
      const useCoarse = coarse && sampleFps >= 20 && endT - startT > 3;
      const window = useCoarse ? await findWindow() : null;
      if (stopped || done) return;
      if (window) {
        if (!(await seekRange(window[0], window[1], sampleFps, 0.3, 0.95))) return;
        const r = buildResult();
        if (r) { settle({ ...r, window: { start: window[0], end: window[1] } }, null); return; }
        // The quick pass pointed at the wrong place: read the whole clip.
      }
      if (!(await seekRange(startT, endT, sampleFps, window ? 0.5 : 0, 0.95))) return;
      finishOk();
    };

    /* ── fallback: non-seekable blob, play it through ── */
    const playScan = async () => {
      const onEnded = () => finishOk();
      video.addEventListener("ended", onEnded, { once: true });
      signal?.addEventListener("abort", () => video.removeEventListener("ended", onEnded), { once: true });
      try {
        if (startT > 0) await seekTo(video, startT);
        video.playbackRate = rate;
        await video.play();
      } catch {
        settle(null, null);
        return;
      }
      const cb = (_now, meta) => {
        if (stopped || done) return;
        const t = meta?.mediaTime ?? video.currentTime;
        if (t - lastT >= 0.8 / sampleFps) { capture(t); lastT = t; }
        if (frames % 4 === 0) onProgress?.(Math.min(.95, (t - startT) / Math.max(.001, endT - startT)));
        if (t >= endT || frames >= maxFrames || video.ended) { finishOk(); return; }
        if (frames % 8 === 0 && earlyExit && readyToFinish(t)) { finishOk(); return; }
        video.requestVideoFrameCallback(cb);
      };
      video.requestVideoFrameCallback(cb);
    };

    // Only cut a non-seekable scan short when the ball has left the frame and
    // enough of the delivery has been seen.
    const readyToFinish = (t) => {
      if (frames < 40) return false;
      const best = rankStitchedTracks(buildTracks(cands, times, { w }), { w })[0];
      if (!best || best.pts.length < 20 || best.coverage < .65) return false;
      const last = best.pts[best.pts.length - 1];
      const offFrame = last.u < w * .06 || last.u > w * .94 || last.v < h * .04 || last.v > h * .96;
      return offFrame && t - startT >= 1.2;
    };

    if (canSeek) {
      seekScan().catch((e) => settle(null, e));
    } else if (video.requestVideoFrameCallback) {
      // Wall-clock ceiling only for the live fallback; deterministic scans are
      // bounded by maxFrames instead so they never return a partial report.
      watchdog = setTimeout(() => {
        const r = buildResult();
        settle(r ? { ...r, stoppedEarly: true } : null, null);
      }, timeoutMs);
      playScan().catch((e) => settle(null, e));
    } else {
      // No rVFC: seek if we can, otherwise there is no frame source.
      settle(null, new Error("This browser cannot read video frames."));
    }
  });
}
