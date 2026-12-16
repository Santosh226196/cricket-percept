// batterCard.js — a small picture of YOUR batter from the clip, at the moment
// of the shot: cropped to the batter's box when the engine found one, else the
// middle of the frame. Stored with the ball (a ~10 KB JPEG) so the game replay
// can show the real batter even after the clip is gone.

/**
 * @param url       the clip (object URL)
 * @param t         time of the shot (s)
 * @param box       [x0, y0, x1, y1] batter box in clip pixels, or null
 * @returns Promise<string|null>  data URL
 */
export function grabBatter(url, t, box = null, { maxH = 200 } = {}) {
  return new Promise((resolve) => {
    if (!url || typeof document === "undefined") { resolve(null); return; }
    const v = document.createElement("video");
    v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
    const done = (r) => { v.removeAttribute("src"); v.load?.(); resolve(r); };
    const timer = setTimeout(() => done(null), 6000);
    v.onerror = () => { clearTimeout(timer); done(null); };
    v.onloadedmetadata = () => {
      const dur = Number.isFinite(v.duration) ? v.duration : 0;
      v.currentTime = Math.max(0, Math.min(dur ? dur - 0.05 : 0, Number.isFinite(t) ? t : dur / 2));
    };
    v.onseeked = () => {
      clearTimeout(timer);
      try {
        const W = v.videoWidth, H = v.videoHeight;
        let [x0, y0, x1, y1] = Array.isArray(box) && box.length === 4 ? box : [W * 0.3, H * 0.1, W * 0.7, H * 0.95];
        // Room around the batter for the bat and the swing.
        const bw = x1 - x0, bh = y1 - y0;
        x0 = Math.max(0, x0 - bw * 0.35); x1 = Math.min(W, x1 + bw * 0.35);
        y0 = Math.max(0, y0 - bh * 0.12); y1 = Math.min(H, y1 + bh * 0.06);
        const s = Math.min(1, maxH / (y1 - y0));
        const c = document.createElement("canvas");
        c.width = Math.max(1, Math.round((x1 - x0) * s)); c.height = Math.max(1, Math.round((y1 - y0) * s));
        c.getContext("2d").drawImage(v, x0, y0, x1 - x0, y1 - y0, 0, 0, c.width, c.height);
        done(c.toDataURL("image/jpeg", 0.8));
      } catch { done(null); }
    };
  });
}
