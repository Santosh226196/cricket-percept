// scanVideo.js — find the ball track by playing the clip and sampling presented frames.
// No seeking per frame (that hung on long clips / recorded blobs), hard caps + watchdog.
// Broadcast mode: fast playback, early finish once a stable track is found.
import { motionCandidates, buildTracks, pickBallTrack } from "./autoDetect";

const CANNED = () => new DOMException("cancelled", "AbortError");

/** One seek with a timeout: if the browser never fires `seeked`, continue anyway. */
function seekSafe(video, t, ms = 250) {
  return new Promise((resolve) => {
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      video.removeEventListener("seeked", finish);
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(finish, ms);
    video.addEventListener("seeked", finish);
    if (Math.abs(video.currentTime - t) > 0.002) {
      try { video.currentTime = t; } catch { finish(); }
    } else finish();
  });
}

/**
 * @param opts.rate      playback multiplier (default 8 — up to 8× real time)
 * @param opts.maxSeconds how much of the clip to inspect (default 6)
 * @param opts.earlyExit stop as soon as a usable flight is in hand
 */
export function scanVideo(video, {
  fps = 30,
  width = 360,
  maxSeconds = 6,
  maxFrames = 240,
  timeoutMs = 12000,
  rate = 8,
  earlyExit = true,
  onProgress,
  signal,
} = {}) {
  const scale = width / video.videoWidth;
  const w = width;
  const h = Math.max(1, Math.round(video.videoHeight * scale));
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d", { willReadFrequently: true });

  const win = [], cands = [[]], times = [];
  let stopped = false, done = false, frames = 0, lastT = -1;
  const oldRate = video.playbackRate;
  const endT = Math.min(Number.isFinite(video.duration) ? video.duration : maxSeconds, maxSeconds);

  return new Promise((resolve, reject) => {
    const cleanup = () => {
      stopped = true;
      try { video.pause(); } catch { /* not playing */ }
      try { video.playbackRate = oldRate; } catch { /* ignore */ }
    };
    const settle = (value, err) => {
      if (done) return;
      done = true;
      clearTimeout(watchdog);
      signal?.removeEventListener("abort", onAbort);
      cleanup();
      onProgress?.(1);
      if (err) reject(err); else resolve(value);
    };
    const onAbort = () => settle(null, CANNED());
    signal?.addEventListener("abort", onAbort, { once: true });
    // Hard ceiling: return whatever we have rather than making the user wait.
    const watchdog = setTimeout(() => settle(buildResult(), null), timeoutMs);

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
      const best = pickBallTrack(buildTracks(cands, times, { w }), { w });
      if (!best) return null;
      return {
        ...best,
        pts: best.pts.map((p) => ({ t: p.t, u: p.u / scale, v: p.v / scale, d: Math.max(4, p.d / scale) })),
      };
    }

    const finishOk = () => settle(buildResult(), null);

    // A clean, continuous flight with a bounce/landing is enough — no need to
    // watch the rest of a 6-second recording.
    const readyToFinish = (t) => {
      if (!earlyExit || frames < 24) return false;
      const best = pickBallTrack(buildTracks(cands, times, { w }), { w });
      if (!best || best.pts.length < 12 || best.coverage < .65) return false;
      const last = best.pts[best.pts.length - 1];
      const edge = last.u < w * .08 || last.u > w * .92 || last.v < h * .08 || last.v > h * .92;
      return edge || (t >= 1.6 && best.pts.length >= 18);
    };

    const playScan = async () => {
      await seekSafe(video, 0);
      if (stopped) return;
      try {
        video.playbackRate = rate;
        await video.play();
      } catch {
        settle(null, null);
        return;
      }
      const cb = (_now, meta) => {
        if (stopped || done) return;
        const t = meta?.mediaTime ?? video.currentTime;
        if (t - lastT >= 0.8 / fps) { capture(t); lastT = t; }
        if (frames % 4 === 0) onProgress?.(Math.min(.95, t / Math.max(.001, endT)));
        if (t >= endT || frames >= maxFrames || video.ended) { finishOk(); return; }
        if (frames % 8 === 0 && readyToFinish(t)) { finishOk(); return; }
        video.requestVideoFrameCallback(cb);
      };
      video.requestVideoFrameCallback(cb);
    };

    const seekScan = async () => {
      const total = Math.min(Math.floor(endT * fps), maxFrames);
      for (let k = 0; k < total; k++) {
        if (stopped || done) return;
        await seekSafe(video, (k + .5) / fps, 150);
        capture(k / fps);
        if (k % 4 === 0) onProgress?.(Math.min(.95, k / Math.max(1, total)));
      }
      finishOk();
    };

    (video.requestVideoFrameCallback ? playScan() : seekScan()).catch((e) => settle(null, e));
  });
}
