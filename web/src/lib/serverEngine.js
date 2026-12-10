// serverEngine.js — optional Python analysis (every frame, YOLO when configured).
// When it fails the app falls back to the browser scan, and says why: every
// failure returns { error } instead of a silent null.

let healthCache = null;
export const SERVER_ANALYSIS_TIMEOUT_MS = 90000;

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
export async function analyseOnServer(blob, { signal, timeoutMs = SERVER_ANALYSIS_TIMEOUT_MS, startSeconds = 0, endSeconds = null, cameraEnd = null, hand = null, side = null } = {}) {
  if (!blob) return { error: "no video file to upload" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  signal?.addEventListener("abort", () => ctl.abort(), { once: true });
  try {
    const start = Number.isFinite(startSeconds) ? Math.max(0, startSeconds) : 0;
    const end = Number.isFinite(endSeconds) ? Math.max(start + 0.1, endSeconds) : null;
    const params = new URLSearchParams();
    if (start > 0) params.set("start_seconds", String(start));
    if (end != null) params.set("end_seconds", String(end));
    if (cameraEnd) params.set("camera_end", String(cameraEnd));
    if (hand) params.set("hand", String(hand));
    if (side) params.set("side", String(side));
    params.set("nocache", "1");
    const qs = params.toString();
    const url = qs ? `/analyse-clip?${qs}` : "/analyse-clip?nocache=1";
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": blob.type || "application/octet-stream" },
      body: blob,
      signal: ctl.signal,
    });
    const res = await r.json().catch(() => null);
    if (!res) return { error: `engine answered ${r.status} without a result` };
    const meta = {
      warnings: Array.isArray(res.warnings) ? res.warnings : [],
      serverWarnings: Array.isArray(res.warnings) ? res.warnings : [],
      detector: res.detector, fps: res.fps, sampleFps: res.sampleFps, frames: res.frames,
      width: res.width, height: res.height, scene: res.scene || null, scenes: res.scenes || null,
      cameraMotion: res.cameraMotion || null, wicket: res.wicket || null,
      players: res.players && !res.players.error ? res.players : null,
      analysisWindow: res.analysisWindow || null, tracksFound: res.tracksFound ?? null,
    };
    if (res.partialSwingOnly) {
      return {
        ...meta,
        partialSwingOnly: true,
        reason: res.reason || 'Ball not tracked',
        swingT: res.swingT ?? res.players?.swingT ?? null,
        points: Array.isArray(res.points) ? res.points : [],
        alternatives: (res.alternatives || []).map((pts) => ({ pts })),
      };
    }
    if (!r.ok || !res.ok) return {
      error: res.reason || `engine error ${r.status}`,
      ...meta,
    };
    const events = { wicket: meta.wicket, scenes: meta.scenes, scene: meta.scene, cameraMotion: meta.cameraMotion };
    const warnings = meta.warnings;
    if (!Array.isArray(res.points) || res.points.length < 4) {
      // No flight, but the stumps were seen being hit: the wicket is still a result.
      if (res.wicket) return { wicketOnly: true, ...events, ...meta, warnings };
      return { error: "engine found fewer than 4 ball positions", ...meta, warnings };
    }
    if (!(res.width > 0 && res.height > 0)) return { error: "engine did not report the video size", ...meta };
    return {
      ...events,
      ...meta,
      pts: res.points, alternatives: (res.alternatives || []).map((pts) => ({ pts })),
      warnings,
    };
  } catch (e) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    return { error: ctl.signal.aborted ? `engine took longer than ${Math.round(timeoutMs / 1000)} s` : "engine not reachable" };
  } finally { clearTimeout(timer); }
}

/** Use the browser scanner when the API fails or its track cannot form a delivery. */
export async function analyseClipWithFallback(blob, browserScan, {
  signal, timeoutMs = SERVER_ANALYSIS_TIMEOUT_MS, useServer = true, shouldSupplement, startSeconds = 0, endSeconds = null, cameraEnd = null, hand = null, side = null,
} = {}) {
  let serverError = null;
  let serverResult = null;
  let serverWarnings = [];
  if (useServer) {
    const server = await analyseOnServer(blob, { signal, timeoutMs, startSeconds, endSeconds, cameraEnd, hand, side });
    if (!server.error) {
      let supplement = false;
      try { supplement = shouldSupplement?.(server) === true; } catch { supplement = true; }
      serverResult = { ...server, engine: `python-${server.detector || 'server'}` };
      if (!supplement) return serverResult;
    } else {
      serverError = server.error;
      serverWarnings = server.serverWarnings || server.warnings || [];
      // Keep server diagnostics (scene/camera/warnings) even when no ball track was found.
      serverResult = { ...server, engine: `python-${server.detector || 'server'}`, serverError, serverWarnings };
    }
  }
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  let local = null;
  try { local = typeof browserScan === "function" ? await browserScan() : null; }
  catch (error) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    if (!serverResult) return {
      error: serverError || error.message || "browser scan failed",
      serverError,
      warnings: serverWarnings,
      serverWarnings,
      engine: "browser",
    };
    return {
      ...serverResult,
      browserSupplemented: false,
      warnings: [...(serverResult.warnings || []), {
        id: "browser-supplement", level: "warn", label: "Browser scan unavailable",
        detail: `The server track did not pass delivery validation and the browser scan could not complete: ${error.message}`,
      }],
    };
  }
  if (serverResult) {
    if (!local?.pts?.length) {
      return {
        ...serverResult,
        browserSupplemented: false,
        warnings: [...(serverResult.warnings || []), {
          id: "browser-supplement", level: "warn", label: "Browser scan found no usable track",
          detail: "The server track did not pass delivery validation, and the browser scan found no additional candidate track.",
        }],
      };
    }
    const localTracks = [
      { pts: local.pts },
      ...(Array.isArray(local.alternatives) ? local.alternatives : []),
    ].filter((track) => Array.isArray(track?.pts) && track.pts.length >= 4);
    if (!localTracks.length) {
      return {
        ...serverResult,
        browserSupplemented: false,
        warnings: [...(serverResult.warnings || []), {
          id: "browser-supplement", level: "warn", label: "Browser scan found no usable track",
          detail: "The server track did not pass delivery validation, and the browser scan found no additional candidate track.",
        }],
      };
    }
    return {
      ...serverResult,
      alternatives: [...(serverResult.alternatives || []), ...localTracks],
      browserSupplemented: true,
      warnings: [...(serverResult.warnings || []), {
        id: "browser-supplement", level: "warn", label: "Browser scan added",
        detail: "The server track did not pass delivery validation; browser detections were checked as additional candidates.",
      }],
      engine: `${serverResult.engine}+browser`,
    };
  }
  if (!local) return serverError ? {
    error: serverError, serverError, warnings: serverWarnings, serverWarnings, engine: "browser",
  } : null;
  return {
    ...local,
    engine: "browser",
    ...(serverError ? { serverError, serverWarnings, warnings: [...serverWarnings, ...(local.warnings || [])] } : {}),
  };
}
