/**
 * The crowd's roar, made in the browser (no sound file): filtered noise that swells
 * and fades, with claps on top. Browsers allow sound only after a tap or key press on
 * the page; before that it stays silent.
 */
const KEY = "cricket-crowd-sound";
export const crowdSoundOn = () => { try { return localStorage.getItem(KEY) !== "off"; } catch { return true; } };
export const setCrowdSound = (on) => { try { localStorage.setItem(KEY, on ? "on" : "off"); } catch { /* disabled */ } if (!on) hush(); };

let ctx = null, noise = null, playing = null;

/** `loud` 0 to 1. Returns whether it could be played. */
export function roar(loud = 1) {
  const Audio = typeof window !== "undefined" && (window.AudioContext || window.webkitAudioContext);
  if (!Audio || !crowdSoundOn() || navigator.userActivation?.hasBeenActive === false) return false;
  ctx ||= new Audio();
  if (ctx.state === "suspended") ctx.resume().catch(() => {});
  if (!noise) {
    noise = ctx.createBuffer(1, ctx.sampleRate * 3, ctx.sampleRate);
    const d = noise.getChannelData(0); let low = 0;
    for (let i = 0; i < d.length; i++) { const w = Math.random() * 2 - 1; low = 0.96 * low + 0.04 * w; d[i] = low * 5 + w * 0.12; }
  }
  hush();
  const now = ctx.currentTime, len = 1.6 + 3 * loud, out = ctx.createGain(); out.connect(ctx.destination);
  out.gain.setValueAtTime(0.0001, now); out.gain.exponentialRampToValueAtTime(0.05 + 0.2 * loud, now + 0.35);
  out.gain.setValueAtTime(0.05 + 0.2 * loud, now + len * 0.45); out.gain.exponentialRampToValueAtTime(0.0001, now + len);
  const sources = [420, 900, 1700].map((f, i) => {
    const s = ctx.createBufferSource(), b = ctx.createBiquadFilter(), g = ctx.createGain(), wob = ctx.createOscillator(), depth = ctx.createGain();
    s.buffer = noise; s.loop = true; b.type = "bandpass"; b.frequency.value = f; b.Q.value = 0.8; g.gain.value = [1, 0.8, 0.45][i];
    wob.frequency.value = 2.3 + i * 1.7; depth.gain.value = 0.25; wob.connect(depth).connect(g.gain);
    s.connect(b).connect(g).connect(out); s.start(now, i * 0.7); s.stop(now + len); wob.start(now); wob.stop(now + len);
    return s;
  });
  playing = { out, sources };
  return true;
}

export function hush() {
  if (!playing || !ctx) return;
  const { out, sources } = playing; playing = null;
  out.gain.cancelScheduledValues(ctx.currentTime); out.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.05);
  sources.forEach((s) => { try { s.stop(ctx.currentTime + 0.3); } catch { /* already over */ } });
}
