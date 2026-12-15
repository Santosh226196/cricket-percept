// analysisCache.js — content-addressed memo for clip analysis.
//
// Why: the ball maths is deterministic, but the browser scanner used to sample
// frames while the video played in real time. A slower decode dropped different
// frames on each run, so the same clip could produce a different report every
// time it was uploaded. Hashing the clip bytes and reusing the first track makes
// "same video in, same report out" a guarantee, even when the Python engine is
// unavailable or a scan starts late.
//
// The cache is keyed by the video content plus the analysis configuration
// (window, camera end/angle, mode, hand, detector/model/pipeline versions), so
// changing any setting or upgrading a model asks for a fresh run.

// The cache key must describe everything that changes the report, not only the
// bytes: the selected window, camera end/angle, batting/bowling mode, batter
// hand, and the detector/model/pipeline versions. A new model or pipeline must
// never silently reuse an old track.
const KEY_PREFIX = "cricket-clip-track:v3:";
const INDEX_KEY = "cricket-clip-track:v3:index";
const MAX_ENTRIES = 8;

// Bump these when the maths or the shipped models change.
export const PIPELINE_VERSION = "clip-pipeline-v4";
export const DETECTOR_VERSION = "yolo11n-people-v1";
export const BALL_MODEL_VERSION = "cricket-ball-yolov8-v1";

let BYPASS = false;
/** Turn the memo off for this session (tests and "fresh analysis" debugging). */
export function setClipCacheBypass(on) { BYPASS = Boolean(on); }
/** True when the page asked for a fresh run via ?nocache=1. */
export function clipCacheBypassed() {
  if (BYPASS) return true;
  try { return new URLSearchParams(globalThis.location?.search || "").get("nocache") === "1"; }
  catch { return false; }
}

const num = (v, d = 3) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "na");

/**
 * Content-and-configuration cache key. Returns null when the video hash is
 * unknown, in which case nothing is cached.
 * @param {object} o
 * @param {string} o.hash  video content hash
 * @param {number} o.start  selected start (s)
 * @param {number} o.end    selected end (s)
 * @param {string} o.cameraEnd "bowler" | "batter" | "auto"
 * @param {string} o.hand   "right" | "left"
 * @param {string} o.side   "batting" | "bowling"
 * @param {string} o.mode   engine/mode (e.g. "auto" | "server" | "browser")
 * @param {object} o.cam    camera {f,height,tiltDeg,cx,cy}
 * @param {string} [o.detector]
 * @param {string} [o.model]
 */
export function analysisCacheKey({ hash, start, end, cameraEnd, hand, side, mode, cam, detector, model } = {}) {
  if (!hash) return null;
  const angle = cam
    ? [num(cam.f, 1), num(cam.height, 2), num(cam.tiltDeg, 2), num(cam.cx, 1), num(cam.cy, 1)].join(",")
    : "na";
  return [
    hash,
    `range=${num(start)}-${num(end)}`,
    `camEnd=${cameraEnd || "auto"}`,
    `hand=${hand || "right"}`,
    `side=${side || "batting"}`,
    `mode=${mode || "auto"}`,
    `angle=${angle}`,
    `det=${detector || DETECTOR_VERSION}`,
    `model=${model || BALL_MODEL_VERSION}`,
    `pipe=${PIPELINE_VERSION}`,
  ].join(":");
}

// Hashing a huge clip byte-by-byte on a phone is slow. Above this size we hash a
// fixed sample (head, middle, tail + size): the *same* file always hashes to the
// same value, which is all a cache key needs.
const FULL_HASH_LIMIT = 8 * 1024 * 1024;
const SAMPLE_BYTES = 256 * 1024;

const memory = new Map(); // fallback when storage is unavailable / disabled

/** 64-bit FNV-1a over a Uint8Array, as a hex string. Deterministic, no crypto needed. */
function fnv1a(bytes) {
  let h1 = 0x811c9dc5, h2 = 0xcbf29ce4;
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i];
    h1 ^= b; h1 = Math.imul(h1, 0x01000193);
    h2 ^= b; h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0");
}

async function sampleBytes(blob) {
  if (blob.size <= FULL_HASH_LIMIT) return new Uint8Array(await blob.arrayBuffer());
  const head = new Uint8Array(await blob.slice(0, SAMPLE_BYTES).arrayBuffer());
  const midAt = Math.max(0, Math.floor(blob.size / 2) - SAMPLE_BYTES / 2);
  const mid = new Uint8Array(await blob.slice(midAt, midAt + SAMPLE_BYTES).arrayBuffer());
  const tail = new Uint8Array(await blob.slice(blob.size - SAMPLE_BYTES).arrayBuffer());
  const out = new Uint8Array(head.length + mid.length + tail.length);
  out.set(head, 0);
  out.set(mid, head.length);
  out.set(tail, head.length + mid.length);
  return out;
}

/**
 * Stable content hash for a video blob. Uses SHA-256 when the platform offers
 * it (https / localhost), otherwise a deterministic 64-bit hash.
 * @returns {Promise<string|null>}
 */
export async function hashBlob(blob) {
  if (!blob || typeof blob.size !== "number") return null;
  try {
    if (globalThis.crypto?.subtle && blob.size <= FULL_HASH_LIMIT) {
      const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
      return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    }
  } catch { /* insecure context or no WebCrypto: fall through */ }
  try {
    const bytes = await sampleBytes(blob);
    return `fnv-${fnv1a(bytes)}-${blob.size}`;
  } catch {
    return null;
  }
}

function storage() {
  try {
    return globalThis.localStorage || null;
  } catch {
    return null;
  }
}

function readIndex(store) {
  try {
    const v = JSON.parse(store.getItem(INDEX_KEY) || "[]");
    return Array.isArray(v) ? v.filter((k) => typeof k === "string") : [];
  } catch {
    return [];
  }
}

function writeIndex(store, keys) {
  try { store.setItem(INDEX_KEY, JSON.stringify(keys.slice(0, MAX_ENTRIES))); } catch { /* quota */ }
}

/** Keep the fields the report is built from; drop bulky decode-only data. */
function slim(res) {
  if (!res || typeof res !== "object") return null;
  return {
    pts: res.pts,
    wicketOnly: res.wicketOnly || false,
    alternatives: res.alternatives,
    width: res.width,
    height: res.height,
    coverage: res.coverage,
    stoppedEarly: res.stoppedEarly,
    detector: res.detector,
    engine: res.engine,
    sampleFps: res.sampleFps,
    fps: res.fps,
    wicket: res.wicket || null,
    scenes: res.scenes || null,
    scene: res.scene || null,
    cameraMotion: res.cameraMotion || null,
    players: res.players || null,
    candidates: res.candidates || [],
    warnings: res.warnings || [],
  };
}

/** Reuse the exact pixel track from an earlier upload of the same bytes. */
export function clipCacheGet(hash) {
  if (!hash || clipCacheBypassed()) return null;
  const mem = memory.get(hash);
  if (mem) return mem;
  const store = storage();
  if (!store) return null;
  try {
    const raw = store.getItem(KEY_PREFIX + hash);
    if (!raw) return null;
    const res = JSON.parse(raw);
    if (!res || !Array.isArray(res.pts) || res.pts.length < 4) return null;
    memory.set(hash, res);
    return res;
  } catch {
    return null;
  }
}

/** Remember a completed track so the next upload of the same clip is identical. */
export function clipCacheSet(hash, res) {
  if (clipCacheBypassed()) return;
  const value = slim(res);
  if (!hash || !value || !Array.isArray(value.pts) || value.pts.length < 4) return;
  memory.set(hash, value);
  const store = storage();
  if (!store) return;
  try {
    const keys = readIndex(store).filter((k) => k !== hash);
    keys.unshift(hash);
    for (const old of keys.slice(MAX_ENTRIES)) {
      try { store.removeItem(KEY_PREFIX + old); } catch { /* ignore */ }
    }
    store.setItem(KEY_PREFIX + hash, JSON.stringify(value));
    writeIndex(store, keys);
  } catch {
    // Storage full or disabled: the in-memory copy still protects this session.
  }
}

/** Clear the memo (used by tests and by "clear match" style resets). */
export function clearClipCache() {
  memory.clear();
  const store = storage();
  if (!store) return;
  try {
    for (const key of readIndex(store)) store.removeItem(KEY_PREFIX + key);
    store.removeItem(INDEX_KEY);
  } catch { /* ignore */ }
}
