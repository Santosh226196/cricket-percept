const SEEK_TIMEOUT_MS = 2500;

/** Seek to one exact timestamp, rejecting rather than reading a stale frame. */
export function seekTo(video, t) {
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
      // Some browsers update currentTime but never fire `seeked` for buffered frames.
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