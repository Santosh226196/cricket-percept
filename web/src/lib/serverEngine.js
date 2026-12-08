// serverEngine.js — optional Python analysis (every frame, YOLO when configured).
// When it fails the app falls back to the browser scan, and says why: every
// failure returns { error } instead of a silent null.

let healthCache = null;

/** Is the Python clip engine reachable? Cached for 30 s. */
export async function serverEngineInfo({ signal } = {}) {
  if (healthCache && Date.now() - healthCache.at < 30000) return healthCache.info;
  let info = null;
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 1500);
    signal?.addEventListener("abort", () => ctl.abort(), { once: true });
    const r = await fetch("/health", { signal: ctl.signal });
    clearTimeout(timer);
    const h = r.ok ? await r.json() : null;
    if (h?.clipEngine) info = { detector: h.detector || "motion", model: h.model || null };
  } catch { info = null; }
  healthCache = { at: Date.now(), info };
  return info;
}

/**
 * Upload the clip and get the ball's pixel track.
 * @returns {Promise<{pts, alternatives, detector, sampleFps, width, height, players, warnings} | {error:string}>}
 */
export async function analyseOnServer(blob, { signal, timeoutMs = 45000 } = {}) {
  if (!blob) return { error: "no video file to upload" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  signal?.addEventListener("abort", () => ctl.abort(), { once: true });
  try {
    const r = await fetch("/analyse-clip", {
      method: "POST",
      headers: { "Content-Type": blob.type || "application/octet-stream" },
      body: blob,
      signal: ctl.signal,
    });
    const res = await r.json().catch(() => null);
    if (!res) return { error: `engine answered ${r.status} without a result` };
    if (!r.ok || !res.ok) return { error: res.reason || `engine error ${r.status}`, warnings: res.warnings || [] };
    const events = { wicket: res.wicket || null, scenes: res.scenes || null, scene: res.scene || null, cameraMotion: res.cameraMotion || null };
    const warnings = Array.isArray(res.warnings) ? res.warnings : [];
    if (!Array.isArray(res.points) || res.points.length < 4) {
      // No flight, but the stumps were seen being hit: the wicket is still a result.
      if (res.wicket) return { wicketOnly: true, ...events, warnings, detector: res.detector, fps: res.fps, width: res.width, height: res.height };
      return { error: "engine found fewer than 4 ball positions", warnings };
    }
    if (!(res.width > 0 && res.height > 0)) return { error: "engine did not report the video size" };
    return {
      ...events,
      pts: res.points, alternatives: (res.alternatives || []).map((pts) => ({ pts })),
      detector: res.detector, sampleFps: res.sampleFps, width: res.width, height: res.height,
      players: res.players && !res.players.error ? res.players : null,
      warnings,
      fps: res.fps,
    };
  } catch (e) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    return { error: ctl.signal.aborted ? `engine took longer than ${Math.round(timeoutMs / 1000)} s` : "engine not reachable" };
  } finally { clearTimeout(timer); }
}
