// cameraRecorder.js — the best recording a browser camera can give the engine.
//
// A cricket ball at the batter's end is a few pixels wide. The browser's default
// recording (720p, 30 fps, 2.5 Mbit/s) smears it away, so ask for full HD at
// 60 fps and enough bits to keep it.

export const CAMERA_REQUEST = {
  video: {
    facingMode: { ideal: "environment" },
    width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 60 },
  },
  audio: false,
};

// H.264 first: phones encode it on a chip at full speed. VP9 in software drops
// frames at 1080p60, and a dropped frame is a lost ball position.
export const RECORD_TYPES = [
  "video/mp4;codecs=avc1.64002A", "video/mp4;codecs=avc1.640028", "video/webm;codecs=h264",
  "video/webm;codecs=vp8", "video/webm;codecs=vp9", "video/webm", "video/mp4",
];

/** Bits per second for a picture size and rate: 1080p60 = 15 Mbit/s. */
export function recordBits({ width = 1280, height = 720, frameRate = 30 } = {}) {
  return Math.round(Math.max(4e6, Math.min(20e6, (width || 1280) * (height || 720) * (frameRate || 30) * 0.12)));
}

export function makeRecorder(stream, Recorder = globalThis.MediaRecorder) {
  const mimeType = RECORD_TYPES.find((t) => Recorder.isTypeSupported?.(t));
  const videoBitsPerSecond = recordBits(stream.getVideoTracks?.()[0]?.getSettings?.() || {});
  for (const options of [{ mimeType, videoBitsPerSecond }, { videoBitsPerSecond }]) {
    if ("mimeType" in options && !mimeType) continue;
    try { return new Recorder(stream, options); } catch { /* try with fewer wishes */ }
  }
  return new Recorder(stream);
}

/**
 * Why the camera did not open, and what to do. The browser's own words
 * ("Permission denied") do not say who refused: this browser, the site setting or the system.
 */
export function cameraProblem(error, { agent = globalThis.navigator?.userAgent || "", address = globalThis.location?.origin || "this page" } = {}) {
  const name = error?.name || "", said = error?.message || "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    if (/\b(Claude|Electron)\//.test(agent)) return `The browser inside this app does not allow the camera. Open ${address} in Chrome or Safari, or choose a video.`;
    if (/system/i.test(said)) return "Your computer or phone blocks the camera for this browser. Allow it in the system settings under Privacy, Camera, then restart the browser.";
    if (/dismiss/i.test(said)) return "The camera question was closed without an answer. Tap the button again and choose Allow.";
    return "The camera is blocked for this site. Tap the icon beside the web address, set Camera to Allow, then reload the page.";
  }
  if (name === "NotFoundError") return "No camera was found on this device. Choose a video, or open the app on your phone.";
  if (name === "NotReadableError") return "The camera is in use or did not start. Close other apps that use it, then try again.";
  return said ? `The camera did not open: ${said}` : "The camera did not open. Try again, or choose a video.";
}

/** What the camera really gives, with a warning when it is too little for the ball. */
export function cameraQuality(stream) {
  const s = stream?.getVideoTracks?.()[0]?.getSettings?.() || {};
  const long = Math.max(s.width || 0, s.height || 0), rate = Math.round(s.frameRate || 0);
  if (!long) return null;
  const weak = [long < 1280 && "picture is small", rate > 0 && rate < 50 && "under 50 frames a second"].filter(Boolean);
  return {
    text: `${s.width}×${s.height}${rate ? ` at ${rate} fps` : ""}`,
    weak: weak.length ? `That is too little (${weak.join(" and ")}), so a fast ball may be lost. The phone's own camera app at 4K 60 fps gives the best result.` : null,
  };
}

/** Recorded clips often say "duration: Infinity" until they are read to the end. */
export function realDuration(video, { timeoutMs = 2500 } = {}) {
  if (Number.isFinite(video.duration)) return Promise.resolve(video.duration);
  return new Promise((resolve) => {
    const end = () => {
      if (!Number.isFinite(video.duration) && !late) return;
      clearTimeout(timer);
      video.removeEventListener("durationchange", end);
      const d = Number.isFinite(video.duration) ? video.duration : 0;
      video.currentTime = 0;
      resolve(d);
    };
    let late = false;
    const timer = setTimeout(() => { late = true; end(); }, timeoutMs);
    video.addEventListener("durationchange", end);
    video.currentTime = 1e7;
  });
}
