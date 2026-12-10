// Stump calibration (src/lib/stumpCalib.js): four taps on the stumps give the
// phone's zoom, distance, height, tilt and offset. Checked against the same
// independent compass-coordinate camera as realcamera.test.js: the app is
// told only the 4 tapped pixels, never where the phone is.
// contact and the delivery and the shot become two separate tracks.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks } from "../src/lib/clipAnalysis.js";
import { broadcastChecks } from "../src/lib/broadcast.js";
import { focalFromFov } from "../src/lib/cricketMath.js";

const D = 0.072, G = 9.81, PL = 20.12;
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a); return a.map((v) => v / l); };

/** Phone camera in compass coordinates [east, north, up], aimed at the far stumps. */
function phone({ end = "bowler", back = 4, side = 0, h = 1.6, zoom = 1, W = 1280, H = 720 }) {
  const pos = end === "bowler" ? [side, PL + back, h] : [side, -back, h];
  const target = [0, end === "bowler" ? 0 : PL, 0.6];
  const fwd = unit(sub(target, pos)), right = unit(cross(fwd, [0, 0, 1])), up = cross(right, fwd);
  return { pos, fwd, right, up, f: focalFromFov(W, H) * zoom, W, H };
}
function shoot(cam, [e, n, u], t) {
  const r = sub([e, n, u], cam.pos), zc = dot(r, cam.fwd);
  return { t, u: cam.W / 2 + (cam.f * dot(r, cam.right)) / zc, v: cam.H / 2 - (cam.f * dot(r, cam.up)) / zc, d: (cam.f * D) / Math.hypot(...r) };
}
/** Delivery then a shot at `deg` (0 = back past the bowler, + = east = off side for a right-hander). */
function play(deg, fps) {
  const dt = 1 / fps, out = [], tb = 0.47, vy0 = (0.036 - 2.1 + 0.5 * G * tb * tb) / tb;
  for (let t = 0; t < tb; t += dt) out.push([0.3 - 0.2 * t / tb, PL - 1 - 30 * t, 2.1 + vy0 * t - 0.5 * G * t * t, t]);
  const vUp = -(vy0 - G * tb) * 0.5, tc = 0.14;
  for (let s = dt; s < tc; s += dt) out.push([0.1, 4.9 - 30 * s, 0.036 + vUp * s - 0.5 * G * s * s, tb + s]);
  const c = [0.1, 4.9 - 30 * tc, 0.036 + vUp * tc - 0.5 * G * tc * tc, tb + tc];
  out.push(c);
  const a = (deg * Math.PI) / 180, l = (10 * Math.PI) / 180;
  for (let s = dt; s < 0.7; s += dt) {
    const y = c[2] + 25 * Math.sin(l) * s - 0.5 * G * s * s;
    if (y < 0) break;
    out.push([c[0] + Math.sin(a) * 25 * Math.cos(l) * s, c[1] + Math.cos(a) * 25 * Math.cos(l) * s, y, c[3] + s]);
  }
  return { pts: out, contactT: c[3] };
}
function film(cam, pts, noise, seed) {
  let s = seed;
  const r = () => { s = (s * 16807) % 2147483647; return s / 2147483647 - 0.5; };
  return pts.map(([e, n, u, t]) => shoot(cam, [e, n, u], t))
    .filter((m) => m.u > 0 && m.u < cam.W && m.v > 0 && m.v < cam.H)
    .map((m) => ({ ...m, u: m.u + r(), v: m.v + r(), d: Math.max(2, m.d * (1 + 2 * noise * r())) }));
}
import { calibrateFromStumps, calibForClip } from "../src/lib/stumpCalib.js";
import { project } from "../src/lib/cricketMath.js";

/** The 4 taps a user would make, with up to `err` px of finger error. */
function taps(cam, err = 1, seed = 3) {
  let s = seed;
  const r = () => { s = (s * 16807) % 2147483647; return (s / 2147483647 - 0.5) * 2 * err; };
  const p = (e, n, u) => { const m = shoot(cam, [e, n, u], 0); return { u: m.u + r(), v: m.v + r() }; };
  return { batterTop: p(0, 0, 0.711), batterBase: p(0, 0, 0), bowlerTop: p(0, PL, 0.711), bowlerBase: p(0, PL, 0) };
}
const med = (v) => { const s = [...v].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

test("exact taps recover the camera the app's own model describes", () => {
  for (const t of [
    { f: 1500, tiltDeg: 4, height: 1.4, z0: PL + 8, facing: -1, x0: 0, yawDeg: 0, rollDeg: 0 },
    { f: 2400, tiltDeg: 2, height: 1.8, z0: PL + 15, facing: -1, x0: 1.2, yawDeg: -3, rollDeg: 3 },
    { f: 1100, tiltDeg: 6, height: 1.2, z0: -6, facing: 1, x0: -0.6, yawDeg: 2, rollDeg: -2 },
  ]) {
    const cam = { ...t, cx: 960, cy: 540 };
    const P = (x, y, z) => project({ x, y, z }, cam);
    const r = calibrateFromStumps({ batterTop: P(0, 0.711, 0), batterBase: P(0, 0, 0), bowlerTop: P(0, 0.711, PL), bowlerBase: P(0, 0, PL) }, { width: 1920, height: 1080 });
    assert.ok(r.ok, r.reason);
    for (const k of ["f", "tiltDeg", "height", "z0", "x0", "yawDeg", "rollDeg"]) {
      assert.ok(Math.abs(r.cam[k] - t[k]) < (k === "f" ? 2 : 0.02), `${k}: ${r.cam[k]} vs ${t[k]}`);
    }
    assert.equal(r.cam.facing, t.facing);
    assert.equal(r.end, t.facing === -1 ? "bowler" : "batter");
  }
});

test("1 px of finger error: distance within the uncertainty the app reports, height within 0.2 m", () => {
  for (const setup of [{ back: 6 }, { back: 15 }, { back: 25, zoom: 2 }, { back: 12, side: 3 }, { end: "batter", back: 6 }]) {
    const cam = phone(setup);
    for (const seed of [3, 7, 11]) {
      const r = calibrateFromStumps(taps(cam, 1, seed), { width: cam.W, height: cam.H });
      assert.ok(r.ok, r.reason);
      const allowed = Math.max(0.08 * setup.back, 1.5 * r.distErrM);
      assert.ok(Math.abs(r.distanceM - setup.back) <= allowed, `distance ${r.distanceM} vs ${setup.back} (±${allowed})`);
      if (r.distErrM > 1.5) assert.ok(r.checks.some((c) => c.label === "Distance uncertain"));
      assert.ok(Math.abs(r.cam.height - 1.6) < 0.2, `height ${r.cam.height}`);
      assert.ok(Math.abs(Math.abs(r.cam.x0) - (setup.side || 0)) < 0.1 * setup.back, `offset ${r.cam.x0}`);
    }
  }
});

test("bad taps are refused with a reason, never turned into a camera", () => {
  const cam = phone({ back: 8 }), t = taps(cam, 0);
  const size = { width: cam.W, height: cam.H };
  assert.equal(calibrateFromStumps({ ...t, bowlerBase: undefined }, size).ok, false);
  assert.match(calibrateFromStumps({ ...t, batterTop: t.batterBase, batterBase: t.batterTop }, size).reason, /top/i);
  // Both sets the same size: a side-on phone.
  const same = { ...t, batterTop: { u: 400, v: 300 }, batterBase: { u: 400, v: 360 }, bowlerTop: { u: 900, v: 300 }, bowlerBase: { u: 900, v: 359 } };
  assert.match(calibrateFromStumps(same, size).reason, /same size/);
  // Points no real camera can produce.
  const odd = { ...t, bowlerTop: { u: t.bowlerTop.u + 60, v: t.bowlerTop.v } };
  assert.match(calibrateFromStumps(odd, size).reason, /lean/);
  // A small tap slip that still leans together is fitted, not refused.
  const slip = { ...t, bowlerTop: { u: t.bowlerTop.u + 1.5, v: t.bowlerTop.v } };
  assert.ok(calibrateFromStumps(slip, size).ok);
});

test("a calibration follows the clip size, but not a clip of another shape", () => {
  const cam = phone({ back: 10, W: 1920, H: 1080 });
  const r = calibrateFromStumps(taps(cam, 0), { width: 1920, height: 1080 });
  const half = calibForClip(r, 960, 540);
  assert.ok(Math.abs(half.f - r.cam.f / 2) < 1e-6);
  assert.equal(half.cx, 480);
  assert.equal(calibForClip(r, 1080, 1920), null);
  assert.equal(calibForClip({ ...r, ok: false }, 1920, 1080), null);
});

const SETUPS = {
  "15 m behind the bowler": { back: 15 },
  "25 m behind the bowler, 2x zoom": { back: 25, zoom: 2 },
  "12 m back, 3 m off the line": { back: 12, side: 3 },
  "8 m back, 1.5 m off the line, phone at 1 m": { back: 8, side: 1.5, h: 1.0 },
};
const SHOTS = [0, 20, -20, 45, -45, 70, -70];

for (const [name, setup] of Object.entries(SETUPS)) {
  test(`calibrated, ${name}: direction, side and length are accurate`, () => {
    const cam = phone(setup);
    const cal = calibrateFromStumps(taps(cam), { width: cam.W, height: cam.H });
    assert.ok(cal.ok, cal.reason);
    const errs = [], lens = [];
    for (const deg of SHOTS) for (const seed of [1, 2, 3]) for (const fps of [30, 60]) {
      const marks = film(cam, play(deg, fps).pts, 0.1, seed);
      const clip = { pts: marks, width: cam.W, height: cam.H };
      const base = { side: "batting", hand: "right", cam: { f: focalFromFov(cam.W, cam.H), height: 1.6, tiltDeg: 5 } };
      const out = analyseClipTracks(clip, { ...base, stumpCalib: cal });
      if (!out.ok || !Number.isFinite(out.ball.angleDeg)) continue;
      assert.equal(out.ball.camera.source, "stumps");
      const b = out.ball;
      errs.push(Math.abs(b.angleDeg - deg));
      if (Math.abs(deg) >= 20) assert.equal(Math.sign(b.angleDeg), Math.sign(deg), `${deg}° read as ${b.angleDeg}° (${fps} fps, seed ${seed})`);
      if (Number.isFinite(b.lengthM)) lens.push(Math.abs(b.lengthM - 5.02));
    }
    assert.ok(errs.length >= 38, `only ${errs.length} of 42 balls read`);
    assert.ok(med(errs) <= 6, `median direction error ${med(errs).toFixed(1)}°`);
    assert.ok(med(lens) <= 0.6, `median length error ${med(lens).toFixed(2)} m`);
  });
}
