// serverEngine.js — optional Python analysis (every frame, YOLO when configured).
// When it fails the app falls back to the browser scan, and says why: every
// failure returns { error } instead of a silent null.

// One upload per clip: after the first call the service knows the video by its
// id, and later calls (player marks, shot model, another window) send only that.
const clipIds = new WeakMap();
const uploads = new WeakMap();

/** The service's id for this video, uploading it once. Null when it cannot. */
export function uploadClip(blob, { signal } = {}) {
  if (!blob) return Promise.resolve(null);
  if (blob.storedClip) return Promise.resolve(blob.storedClip);     // a ball the engine cut out itself
  if (clipIds.has(blob)) return Promise.resolve(clipIds.get(blob));
  if (!uploads.has(blob)) {
    const job = fetch("/clip", { method: "POST", headers: { "Content-Type": blob.type || "application/octet-stream" }, body: blob })
      .then((r) => (r.ok ? r.json() : null))
      .then((r) => { if (r?.clip) clipIds.set(blob, r.clip); return r?.clip || null; })
      .catch(() => null)
      .finally(() => uploads.delete(blob));
    uploads.set(blob, job);
  }
  // The upload is shared: one caller giving up must not stop it for the others.
  return signal
    ? Promise.race([uploads.get(blob), new Promise((ok) => signal.addEventListener("abort", () => ok(null), { once: true }))])
    : uploads.get(blob);
}

/** Upload a long video and say how far it is. Resolves to { clip, seconds } or { error }. */
export function uploadVideo(blob, { signal, onProgress = () => {} } = {}) {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();                 // fetch cannot report upload progress
    xhr.open("POST", "/clip");
    xhr.setRequestHeader("Content-Type", blob.type || "application/octet-stream");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let res = null;
      try { res = JSON.parse(xhr.responseText); } catch { /* not the engine's answer */ }
      if (res?.clip) { clipIds.set(blob, res.clip); resolve({ clip: res.clip, seconds: res.seconds ?? null }); return; }
      resolve({ error: res?.reason || "The engine is not reachable. Start it with bash run-all.sh, then try again." });
    };
    xhr.onerror = () => resolve({ error: "The upload stopped. Check the connection to the computer and try again." });
    xhr.onabort = () => resolve({ error: "cancelled" });
    signal?.addEventListener("abort", () => xhr.abort(), { once: true });
    xhr.send(blob);
  });
}

/** A handle for a video that is only on the engine: every call here accepts it in place of a file. */
export const storedClip = (clip) => ({ storedClip: clip });

/** The video of a stored clip as a file, remembered as already uploaded. */
export async function fetchStoredClip(clip, { signal } = {}) {
  const r = await fetch(`/clip/${clip}`, { signal });
  if (!r.ok) throw new Error("This ball's video is no longer on the computer. Upload the video again.");
  const blob = await r.blob();
  const file = new File([blob], blob.type === "video/webm" ? "ball.webm" : "ball.mp4", { type: blob.type || "video/mp4" });
  clipIds.set(file, clip);
  return file;
}

/** Length of a video in seconds as this browser reads it, or null when it cannot. */
export function videoSeconds(blob, { timeoutMs = 4000 } = {}) {
  if (!blob || typeof document === "undefined") return Promise.resolve(null);
  return new Promise((resolve) => {
    const v = document.createElement("video"), url = URL.createObjectURL(blob);
    const end = (seconds) => { clearTimeout(timer); v.onloadedmetadata = v.onerror = null; v.removeAttribute("src"); v.load(); URL.revokeObjectURL(url); resolve(seconds); };
    const timer = setTimeout(() => end(null), timeoutMs);
    v.preload = "metadata"; v.muted = true;
    v.onloadedmetadata = () => end(Number.isFinite(v.duration) && v.duration > 0 ? v.duration : null);
    v.onerror = () => end(null);
    v.src = url;
  });
}

/** POST a video call: by id when the service has the clip, else with the video itself. */
async function postClip(path, blob, params = new URLSearchParams(), signal) {
  const url = (p) => { const q = p.toString(); return q ? `${path}?${q}` : path; };
  const id = await uploadClip(blob, { signal });
  if (id && !signal?.aborted) {
    const named = new URLSearchParams(params);
    named.set("clip", id);
    const r = await fetch(url(named), { method: "POST", signal });
    if (r.status !== 409 || blob.storedClip) return r;
    clipIds.delete(blob);                 // the service restarted or needed the room
  }
  return fetch(url(params), {
    method: "POST", signal, body: blob,
    headers: { "Content-Type": blob.type || "application/octet-stream" },
  });
}

/** Can this browser show the video as it is? Phones film HEVC .MOV, which Safari
 * and most Chrome versions on a Mac play: then no copy has to be made. */
export function canPlayVideo(blob, { timeoutMs = 4000 } = {}) {
  if (!blob || typeof document === "undefined") return Promise.resolve(false);
  return new Promise((resolve) => {
    const v = document.createElement("video");
    const url = URL.createObjectURL(blob);
    const end = (ok) => {
      clearTimeout(timer);
      v.onloadeddata = v.onerror = null;
      v.removeAttribute("src"); v.load();
      URL.revokeObjectURL(url);
      resolve(ok);
    };
    const timer = setTimeout(() => end(false), timeoutMs);
    v.muted = true; v.playsInline = true; v.preload = "auto";
    v.onloadeddata = () => end(v.videoWidth > 0 && v.readyState >= 2);   // sound without a picture is not playing
    v.onerror = () => end(false);
    v.src = url;
  });
}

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

/** Ask the local Python service to classify the batting shot (optional). */
export async function predictShotOnServer(blob, { signal, timeoutMs = 120000, startSeconds = 0, endSeconds = null } = {}) {
  if (!blob) return { ok: false, reason: "no video file to upload" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  signal?.addEventListener("abort", () => ctl.abort(), { once: true });
  try {
    const start = Number.isFinite(startSeconds) ? Math.max(0, startSeconds) : 0;
    const end = Number.isFinite(endSeconds) ? Math.max(start + 0.1, endSeconds) : null;
    const params = new URLSearchParams();
    if (start > 0) params.set("start_seconds", String(start));
    if (end != null) params.set("end_seconds", String(end));
    const r = await postClip("/predict-shot", blob, params, ctl.signal);
    const res = await r.json().catch(() => null);
    if (!res) return { ok: false, reason: r.ok ? "Shot model did not return JSON" : `Shot model unavailable (HTTP ${r.status})` };
    return res;
  } catch (e) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    return { ok: false, reason: ctl.signal.aborted ? `shot model took longer than ${Math.round(timeoutMs / 1000)} s` : "shot model not reachable" };
  } finally { clearTimeout(timer); }
}


/**
 * Convert a video to a browser-playable MP4 (H.264/AAC) via local ffmpeg service.
 * Used for MOV/HEVC/ProRes files that browsers cannot decode.
 */
export async function convertVideoForPlayback(blob, { signal, timeoutMs = 300000 } = {}) {
  if (!blob) return { reason: "no video file to upload" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  signal?.addEventListener("abort", () => ctl.abort(), { once: true });
  try {
    const r = await postClip("/convert-video", blob, undefined, ctl.signal);
    if (!r.ok) {
      const err = await r.json().catch(() => null);
      return { reason: err?.reason || `conversion failed (HTTP ${r.status})` };
    }
    const out = await r.blob();
    if (!out || out.size === 0) return { reason: "conversion produced an empty file" };
    const mp4 = new File([out], ((blob.name || "clip").replace(/\.[^.]+$/, "") || "clip") + ".mp4", { type: "video/mp4" });
    mp4.__converted = true;
    return { blob: mp4 };
  } catch (e) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    return { reason: ctl.signal.aborted ? "video conversion timed out" : "video conversion service not reachable" };
  } finally {
    clearTimeout(timer);
  }
}

/** Ask the local Python service for player boxes, ball candidates and pose bones. */
export async function detectPoseOnServer(blob, { signal, timeoutMs = 300000, startSeconds = 0, endSeconds = null, maxFrames = 120, debug = false } = {}) {
  if (!blob) return { ok: false, reason: "no video file to upload" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  signal?.addEventListener("abort", () => ctl.abort(), { once: true });
  try {
    const start = Number.isFinite(startSeconds) ? Math.max(0, startSeconds) : 0;
    const end = Number.isFinite(endSeconds) ? Math.max(start + 0.1, endSeconds) : null;
    const params = new URLSearchParams();
    if (start > 0) params.set("start_seconds", String(start));
    if (end != null) params.set("end_seconds", String(end));
    if (Number.isFinite(maxFrames)) params.set("max_frames", String(Math.max(1, Math.min(240, Math.round(maxFrames)))));
    if (debug) params.set("debug", "1");
    const r = await postClip("/detect-pose", blob, params, ctl.signal);
    const res = await r.json().catch(() => null);
    if (!res) return { ok: false, reason: r.ok ? "Vision model did not return JSON" : `Vision model unavailable (HTTP ${r.status})` };
    return res;
  } catch (e) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    return { ok: false, reason: ctl.signal.aborted ? `vision model took longer than ${Math.round(timeoutMs / 1000)} s` : "vision model not reachable" };
  } finally { clearTimeout(timer); }
}


/**
 * Upload the clip and get the ball's pixel track.
 * @returns {Promise<{pts, alternatives, detector, sampleFps, width, height, players, warnings} | {error:string}>}
 */
export async function analyseOnServer(blob, { signal, timeoutMs = SERVER_ANALYSIS_TIMEOUT_MS, startSeconds = 0, endSeconds = null, cameraEnd = null, hand = null, side = null, noCache = false } = {}) {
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
    // The server caches by clip bytes + settings + engine version, so the same
    // upload gives the same track instantly. Bypass only when asked to.
    if (noCache) params.set("nocache", "1");
    const r = await postClip("/analyse-clip", blob, params, ctl.signal);
    const res = await r.json().catch(() => null);
    if (!res) {
      // The dev server's proxy answers 500/502/503/504 with no JSON when
      // nothing listens on port 8000: say that, not "engine failed".
      const down = [500, 502, 503, 504].includes(r.status);
      return {
        error: down
          ? `Python service is not running (HTTP ${r.status} from the web server's proxy to port 8000). Start it with: bash run-service.sh`
          : `Python engine did not return a valid result${r.ok ? "" : ` (HTTP ${r.status})`}. Restart the Python service, then analyze again`,
        warnings: [],
        serverWarnings: [],
      };
    }
    const meta = {
      warnings: Array.isArray(res.warnings) ? res.warnings : [],
      serverWarnings: Array.isArray(res.warnings) ? res.warnings : [],
      detector: res.detector, fps: res.fps, sampleFps: res.sampleFps, frames: res.frames,
      width: res.width, height: res.height, scene: res.scene || null, scenes: res.scenes || null,
      cameraMotion: res.cameraMotion || null, wicket: res.wicket || null,
      players: res.players && !res.players.error ? res.players : null,
      // Bounce, bat contact and landing read from the full ball path.
      ballPath: res.ballPath || null,
      lens: res.lens || null,
      // Creases, stumps and camera position, each with its status.
      crease: res.crease || null,
      analysisWindow: res.analysisWindow || null, tracksFound: res.tracksFound ?? null,
      // Candidate delivery windows from a long selected range (no single swing).
      candidates: Array.isArray(res.candidates) ? res.candidates : [],
      // Deliveries the engine recognised in a long selection, and the one it
      // analysed when there was only one.
      delivery: res.delivery || null,
      deliveries: Array.isArray(res.deliveries) ? res.deliveries : [],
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
    if (!r.ok || !res.ok) {
      const points = Array.isArray(res.points) ? res.points : [];
      const base = {
        ...meta,
        // Keep whatever tracks the engine did see: a long range still needs its
        // candidate windows even when no single delivery was validated.
        pts: points,
        points,
        alternatives: (res.alternatives || []).map((pts) => ({ pts })),
      };
      const reason = res.reason || `engine error ${r.status}`;
      // A completed run that measured a ball but refused to call it a delivery
      // (range too long, no batter at the camera's striker end) is a diagnostic,
      // not a crashed Python engine. The browser samples fewer frames and must
      // not replace it with a guessed shot. Without measured points this is a
      // genuine failure and still takes the existing browser-fallback path.
      if (points.length >= 4) return { ...base, engineDiagnostic: true, ok: false, reason };
      return { error: reason, ...base };
    }
    const events = { wicket: meta.wicket, scenes: meta.scenes, scene: meta.scene, cameraMotion: meta.cameraMotion };
    const warnings = meta.warnings;
    if (!Array.isArray(res.points) || res.points.length < 4) {
      // No flight, but the stumps were seen being hit: the wicket is still a result.
      if (res.wicket) return { wicketOnly: true, ...events, ...meta, warnings };
      return { error: "engine found fewer than 4 ball positions", ...meta,
        pts: Array.isArray(res.points) ? res.points : [],
        points: Array.isArray(res.points) ? res.points : [],
        alternatives: (res.alternatives || []).map((pts) => ({ pts })), warnings };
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
  signal, timeoutMs = SERVER_ANALYSIS_TIMEOUT_MS, useServer = true, shouldSupplement, startSeconds = 0, endSeconds = null, cameraEnd = null, hand = null, side = null, noCache = false,
} = {}) {
  let serverError = null;
  let serverResult = null;   // a server track worth keeping (supplemented by the browser)
  let serverDiag = null;     // what a failed server run still saw: scene, camera, players
  let serverWarnings = [];
  if (useServer) {
    const server = await analyseOnServer(blob, { signal, timeoutMs, startSeconds, endSeconds, cameraEnd, hand, side, noCache });
    if (!server.error) {
      // A completed Python run that explains why this is not one delivery is a
      // result in its own right. The browser samples fewer frames, so replacing
      // the diagnosis with a coarser scan would hide the real reason.
      if (server.engineDiagnostic) return { ...server, engine: `python-${server.detector || 'server'}` };
      let supplement = false;
      try { supplement = shouldSupplement?.(server) === true; } catch { supplement = true; }
      serverResult = { ...server, engine: `python-${server.detector || 'server'}` };
      if (!supplement) return serverResult;
    } else {
      serverError = server.error;
      serverWarnings = server.serverWarnings || server.warnings || [];
      serverDiag = serverDiagnostics(server);
    }
  }
  if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  let local = null;
  try { local = typeof browserScan === "function" ? await browserScan() : null; }
  catch (error) {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
    if (!serverResult) return {
      ...(serverDiag || {}),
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
  // Server failed (or was not used): the browser track, when there is one, is
  // the result. The server's error must not ride along and hide it.
  if (!local?.pts?.length) return serverError ? {
    ...(serverDiag || {}),
    error: serverError, serverError, warnings: serverWarnings, serverWarnings, engine: "browser",
  } : local;
  return {
    // Scene/camera/player facts from the server still describe this clip.
    ...(serverDiag || {}),
    ...local,
    engine: "browser",
    ...(serverError ? { serverError, serverWarnings, warnings: [...serverWarnings, ...(local.warnings || [])] } : {}),
  };
}

/** The parts of a failed server answer that are still true about the clip. */
function serverDiagnostics(server) {
  const keep = ["scene", "scenes", "cameraMotion", "wicket", "players", "analysisWindow", "candidates", "tracksFound", "fps", "frames"];
  const out = {};
  for (const k of keep) if (server?.[k] != null) out[k] = server[k];
  // A long range is held on the server: its candidate windows must survive.
  if (Array.isArray(server?.candidates) && !server.candidates.length) delete out.candidates;
  return out;
}
