// End-to-end direction tests: a known shot is projected into pixels the way a
// phone would see it, from either end of the pitch, with noisy ball size. The
// analysis must report the same physical direction every time.
import test from "node:test";
import assert from "node:assert/strict";
import { BALL_D } from "../src/lib/cricketMath.js";
import { trackToWorld } from "../src/lib/pitch.js";
import { analyseTracks } from "../src/lib/delivery.js";
import { camForEnd, detectCameraEnd, resolveCameraEnd } from "../src/lib/cameraEnd.js";
import { fitDepth } from "../src/lib/depth.js";

const G = 9.81, R = BALL_D / 2, DT = 1 / 60;
const BASE = { f: 1068, height: 1.6, tiltDeg: 5, cx: 640, cy: 360 };

/** World flight: release → bounce → bat contact → shot at `shotDeg` (+ = world +x). */
function flight({ shotDeg = 45, shotSpeed = 26, launchDeg = 12 } = {}) {
  const pts = [];
  const tb = (20.12 - 6) / 30;
  const vy0 = (R - 2.2 + 0.5 * G * tb * tb) / tb;
  for (let t = 0; t < tb; t += DT) pts.push({ t, x: 0.25 - 0.2 * (t / tb), y: 2.2 + vy0 * t - 0.5 * G * t * t, z: 20.12 - 30 * t });
  const vUp = -(vy0 - G * tb) * 0.55;
  const tc = 0.13;
  for (let s = DT; s < tc; s += DT) pts.push({ t: tb + s, x: 0.05, y: R + vUp * s - 0.5 * G * s * s, z: 6 - 30 * s });
  const c = { t: tb + tc, x: 0.05, y: R + vUp * tc - 0.5 * G * tc * tc, z: 6 - 30 * tc };
  pts.push(c);
  const a = (shotDeg * Math.PI) / 180, l = (launchDeg * Math.PI) / 180;
  const vh = shotSpeed * Math.cos(l), vy = shotSpeed * Math.sin(l);
  for (let i = 1; i <= 30; i++) {
    const s = i * DT;
    pts.push({ t: c.t + s, x: c.x + Math.sin(a) * vh * s, y: c.y + vy * s - 0.5 * G * s * s, z: c.z + Math.cos(a) * vh * s });
  }
  return pts;
}

/** Inverse of cricketMath.toWorld: world point → pixel mark for a camera. */
function project(p, cam) {
  const th = (cam.tiltDeg * Math.PI) / 180;
  const fwd = (p.z - cam.z0) * cam.facing;
  const xc = p.x * cam.facing;
  const dy = p.y - cam.height;
  const yc = dy * Math.cos(th) + fwd * Math.sin(th);
  const zc = -dy * Math.sin(th) + fwd * Math.cos(th);
  return { t: p.t, u: cam.cx + (xc * cam.f) / zc, v: cam.cy - (yc * cam.f) / zc, d: (cam.f * BALL_D) / zc };
}

/** Deterministic noise so tests never flake. */
function noisy(marks, amount = 0.08, seed = 7) {
  let s = seed;
  const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647 - 0.5; };
  return marks.map((m) => ({ ...m, d: m.d * (1 + amount * 2 * rnd()), u: m.u + rnd(), v: m.v + rnd() }));
}

function analyseFrom(end, opts = {}, { hand = "right", noise = 0.08 } = {}) {
  const cam = camForEnd(end, BASE);
  const marks = noisy(flight(opts).map((p) => project(p, cam)), noise);
  const detected = detectCameraEnd(marks);
  const used = resolveCameraEnd("auto", detected).end;
  const world = trackToWorld(marks, camForEnd(used, BASE));
  return { detected, result: analyseTracks([world], { side: "batting", hand }) };
}

for (const end of ["bowler", "batter"]) {
  test(`camera behind the ${end}: end detected from the clip`, () => {
    const { detected } = analyseFrom(end);
    assert.equal(detected.end, end);
    assert.equal(detected.confidence, "high");
  });

  test(`camera behind the ${end}: right-hander's cover drive reads off side`, () => {
    const { result } = analyseFrom(end, { shotDeg: 45 });
    assert.equal(result.ok, true, result.reason);
    const b = result.ball;
    assert.equal(b.contact, true);
    assert.ok(b.angleDeg > 20 && b.angleDeg < 70, `angle ${b.angleDeg}`);
    assert.match(b.shot, /Cover|Mid-off/);
  });

  test(`camera behind the ${end}: right-hander's pull reads leg side`, () => {
    const { result } = analyseFrom(end, { shotDeg: -70, launchDeg: 8 });
    assert.equal(result.ok, true, result.reason);
    assert.ok(result.ball.angleDeg < -40, `angle ${result.ball.angleDeg}`);
  });

  test(`camera behind the ${end}: same shot by a left-hander is leg side`, () => {
    const { result } = analyseFrom(end, { shotDeg: 45 }, { hand: "left" });
    assert.ok(result.ball.angleDeg < -20, `angle ${result.ball.angleDeg}`);
  });

  test(`camera behind the ${end}: straight drive stays in front of square`, () => {
    const { result } = analyseFrom(end, { shotDeg: 4 });
    assert.ok(Math.abs(result.ball.angleDeg) < 30, `angle ${result.ball.angleDeg}`);
  });
}

test("a confident clip overrides a wrong camera-end setting", () => {
  const r = resolveCameraEnd("bowler", { end: "batter", confidence: "high" });
  assert.equal(r.end, "batter");
  assert.equal(r.overridden, true);
  assert.equal(resolveCameraEnd("batter", { end: null, confidence: "low" }).end, "batter");
});

test("fitDepth finds the bat-contact kink and ignores outliers", () => {
  const ts = Array.from({ length: 40 }, (_, i) => i / 60);
  const zs = ts.map((t) => (t < 0.4 ? 20 - 30 * t : 8 + 20 * (t - 0.4)));
  zs[10] += 9; zs[25] -= 7;                         // two bad frames
  const fit = fitDepth(ts, zs);
  assert.ok(fit.knots.some((k) => Math.abs(k - 0.4) < 0.05), `knots ${fit.knots}`);
  assert.ok(Math.abs(fit.predict(ts[10]) - (20 - 30 * ts[10])) < 0.5);
});

test("a fixed in-front-of-batter camera is never switched by the clip", () => {
  for (const detected of [{ end: "batter", confidence: "high" }, { end: "batter", confidence: "medium" }, { end: null, confidence: "low" }]) {
    const r = resolveCameraEnd("front", detected);
    assert.equal(r.end, "bowler");
    assert.equal(r.source, "fixed");
    assert.equal(r.overridden, false);
  }
});
