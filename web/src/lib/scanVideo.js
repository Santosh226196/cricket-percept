// scanVideo.js — find the ball track by playing the clip and sampling presented frames.
// No seeking per frame (that hung on long clips / recorded blobs), hard caps + watchdog.
// Full-flight mode: track the ball through release, bounce and the shot so bat
// contact is not cut off by a premature "found it" early exit.
import { motionCandidates, buildTracks, rankStitchedTracks } from "./autoDetect";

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
 * @param opts.rate      playback multiplier (default 4 — dense enough to keep
 *                       a fast delivery linked, still faster than real time)
 * @param opts.maxSeconds how much of the clip to inspect (default 8)
 * @param opts.earlyExit stop before the end only when a clip is clearly done
 */
export function scanVideo(video, {
  fps = 30,
  width = 360,
  maxSeconds = 8,
  maxFrames = 300,
  timeoutMs = 16000,
  rate = 4,
  earlyExit = false,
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

    // Only cut a scan short when the ball has left the frame and enough of the
    // delivery has been seen. Anything earlier risks stopping mid-flight and
    // losing the bounce or the bat contact.
    const readyToFinish = (t) => {
      if (!earlyExit || frames < 40) return false;
      const best = rankStitchedTracks(buildTracks(cands, times, { w }), { w })[0];
      if (!best || best.pts.length < 20 || best.coverage < .65) return false;
      const last = best.pts[best.pts.length - 1];
      const offFrame = last.u < w * .06 || last.u > w * .94 || last.v < h * .04 || last.v > h * .96;
      return offFrame && t >= 1.2;
    };

    const playScan = async () => {
      await seekSafe(video, 0);
      if (stopped) return;
      // Recorded blobs often report duration = Infinity, so the clip can end
      // before endT. Finish on `ended` instead of waiting for the watchdog.
      const onEnded = () => finishOk();
      video.addEventListener("ended", onEnded, { once: true });
      signal?.addEventListener("abort", () => video.removeEventListener("ended", onEnded), { once: true });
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
