// cameraGuide.js — is the phone placed well enough to film a ball?
// Pure: works on RGBA pixel arrays, so the tests run it without a camera.
//
// Gate (all must hold for ~1 s before "GO"):
//   steady  — the picture barely changes between checks (phone not moving)
//   light   — not too dark, not blown out
//   level   — phone not tilted sideways (only when the motion sensor is available)
// Advice (shown, never blocks): the pitch strip is found and centred.

export const GUIDE = {
  maxMotion: 6,        // mean |Δluma| between checks (0–255) for "steady"
  minLight: 45, maxLight: 225,
  maxRollDeg: 10,      // the maths copes with 10° (tested); more and labels can drift
  holdMs: 1000,        // all green this long before GO
};

function hsv(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d) {
    if (mx === r) h = ((g - b) / d) % 6;
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60; if (h < 0) h += 360;
  }
  return [h, mx ? d / mx : 0, mx / 255];
}

/** Brightness, a small luma copy (for steadiness) and the pitch strip, if any. */
export function frameStats(data, width, height) {
  const n = width * height;
  if (!data || n <= 0 || data.length < n * 4) return null;
  const luma = new Uint8Array(n);
  let sum = 0, beigeN = 0, greenN = 0, sx = 0;
  const rows = new Array(height).fill(null).map(() => [Infinity, -Infinity]);
  for (let i = 0; i < n; i++) {
    const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    const y = (r * 299 + g * 587 + b * 114) / 1000;
    luma[i] = y; sum += y;
    const [h, s, v] = hsv(r, g, b);
    if (h >= 16 && h <= 64 && s >= 0.1 && s <= 0.55 && v >= 0.47) {
      beigeN++;
      const x = i % width, row = (i / width) | 0;
      sx += x;
      if (x < rows[row][0]) rows[row][0] = x;
      if (x > rows[row][1]) rows[row][1] = x;
    } else if (h >= 52 && h <= 180 && s >= 0.2 && v >= 0.2) greenN++;
  }
  let pitch = null;
  if (beigeN > n * 0.03 && greenN > n * 0.15) {
    const filled = rows.map((r, y) => ({ y, w: r[1] - r[0] })).filter((r) => r.w > 2);
    if (filled.length >= height * 0.2) {
      const k = Math.max(1, Math.floor(filled.length / 5));
      const top = filled.slice(0, k).reduce((a, r) => a + r.w, 0) / k;
      const bot = filled.slice(-k).reduce((a, r) => a + r.w, 0) / k;
      // A strip seen from one end is narrower at the far (top) end.
      if (top < bot * 0.85) pitch = { cx: sx / beigeN / width, topW: top / width, botW: bot / width };
    }
  }
  return { light: sum / n, luma, pitch };
}

/**
 * Where the far stumps, the batter and the line of the wickets should sit, in
 * picture pixels: a phone held at chest height, looking level down the pitch.
 * Upright, the far stumps then stand two thirds of the way down, which leaves
 * room above the batter for the ball in the air.
 */
export function guideShape(w, h) {
  const upright = h >= w, f = 0.78 * Math.max(w, h);          // a phone's main camera
  const height = 1.5, far = 14, half = 0.6, cx = w / 2;       // metres
  const horizon = h * (upright ? 0.575 : 0.45);
  const row = (z, y = 0) => horizon + ((height - y) / z) * f;
  const botY = h * 0.985, near = (height * f) / (botY - horizon);
  const footY = row(far), dx = (half / far) * f, bx = (half / near) * f;
  const top = row(far - 1, 1.95), boxW = (1.7 / far) * f;
  return {
    strip: [[cx - dx, footY], [cx + dx, footY], [cx + bx, botY], [cx - bx, botY]],
    box: { x: cx - boxW / 2, y: top, w: boxW, h: footY + 0.012 * h - top },
    horizon,
  };
}

/** Mean absolute luma change between two checks. */
export function motionBetween(a, b) {
  if (!a || !b || a.length !== b.length || !a.length) return Infinity;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

/**
 * Sideways tilt of the picture from the gravity vector (devicemotion
 * accelerationIncludingGravity, device axes) and the screen rotation in degrees.
 * 0 = level. null when unknown or the phone is lying flat.
 */
export function rollFromGravity({ x, y } = {}, screenAngle = 0) {
  if (!Number.isFinite(x) || !Number.isFinite(y) || Math.hypot(x, y) < 3) return null;
  const a = (screenAngle * Math.PI) / 180;
  // Device axes → screen axes for the current rotation.
  const sx = x * Math.cos(a) + y * Math.sin(a);
  const sy = -x * Math.sin(a) + y * Math.cos(a);
  let r = (Math.atan2(sx, sy) * 180) / Math.PI;
  // Browsers disagree on the sign of gravity: fold so upright reads 0 either way.
  if (r > 90) r -= 180;
  if (r < -90) r += 180;
  return r;
}

/**
 * @returns {{ ok:boolean, items:Array<{id, ok, label, blocking}> }}
 */
export function guideState({ light, motion, rollDeg = null, pitch = null, end = "bowler" } = {}) {
  const items = [];
  const steady = Number.isFinite(motion) && motion <= GUIDE.maxMotion;
  items.push({ id: "steady", ok: steady, blocking: true, label: steady ? "Phone steady" : "Hold the phone still (rest it on something)" });
  const lit = Number.isFinite(light) && light >= GUIDE.minLight && light <= GUIDE.maxLight;
  items.push({ id: "light", ok: lit, blocking: true,
    label: lit ? "Light OK" : !Number.isFinite(light) ? "Waiting for the camera" : light < GUIDE.minLight ? "Too dark" : "Too bright: avoid facing the sun" });
  if (Number.isFinite(rollDeg)) {
    const lv = Math.abs(rollDeg) <= GUIDE.maxRollDeg;
    items.push({ id: "level", ok: lv, blocking: true,
      label: lv ? "Phone level" : `Straighten the phone: tilted ${Math.round(Math.abs(rollDeg))}° ${rollDeg > 0 ? "right" : "left"}` });
  }
  const far = end === "batter" ? "bowler's" : "batter's";
  if (pitch) {
    const off = pitch.cx - 0.5;
    const centred = Math.abs(off) <= 0.12;
    items.push({ id: "pitch", ok: centred, blocking: false,
      label: centred ? `Pitch lined up: ${far} stumps in the box` : `Turn the phone ${off > 0 ? "right" : "left"} to centre the pitch` });
  } else {
    items.push({ id: "pitch", ok: false, blocking: false, label: `Line up the pitch with the guide, ${far} stumps in the box` });
  }
  return { ok: items.every((i) => i.ok || !i.blocking), items };
}
