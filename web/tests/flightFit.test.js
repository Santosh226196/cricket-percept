// One physical flight through position and size: blur in the size must not turn
// a ball popped up into a fast drive.
import test from "node:test";
import assert from "node:assert/strict";
import { fitFlight } from "../src/lib/flightFit.js";
import { resolveHand } from "../src/lib/broadcast.js";

const cam = { f: 3000, cx: 1080, cy: 1920, tiltDeg: 4 }, D = 0.067, K = 0.02, G = 9.81;
/** Camera-frame ball: x right, y down, z away from the camera. */
function flight([vx, vy, vz], { secs = 0.3, size = () => 1, noise = 0 } = {}) {
  const th = (cam.tiltDeg * Math.PI) / 180, pts = [];
  let p = [-0.5, 1.2, 9], v = [vx, vy, vz], t = 0;
  for (let i = 1; i <= Math.round(secs * 60); i++) {
    while (t < i / 60 - 1e-9) {
      const h = 1 / 1200, k = K * Math.hypot(...v), a = [-k * v[0], G * Math.cos(th) - k * v[1], G * Math.sin(th) - k * v[2]];
      p = p.map((c, j) => c + v[j] * h); v = v.map((c, j) => c + a[j] * h); t += h;
    }
    const jit = noise * (i % 2 ? 1 : -1);
    pts.push({ t: 1 + t, u: cam.cx + (cam.f * p[0]) / p[2] + jit, v: cam.cy + (cam.f * p[1]) / p[2] - jit, d: ((cam.f * D) / p[2]) * size(i) });
  }
  return pts;
}
const opts = { t0: 1, z0: 9, ballD: D, drag: K };
const kmh = (f) => f.speed * 3.6;

test("a clean flight gives back its own speed", () => {
  const f = fitFlight(flight([4, -6, -18]), cam, opts);
  assert.ok(f.okPx && f.vzSd < 3);
  assert.ok(Math.abs(kmh(f) - 3.6 * Math.hypot(4, 6, 18)) < 5, `${kmh(f)}`);
});

test("a ball popped up stays slow even when blur makes it look twice as big", () => {
  const f = fitFlight(flight([4, -10, -2], { secs: 0.2, noise: 2, size: (i) => 1 + i / 12 }), cam, opts);
  assert.ok(kmh(f) < 65, `${kmh(f)} km/h for a 40 km/h ball`);
});

test("too few positions give no flight", () => {
  assert.equal(fitFlight(flight([4, -6, -18], { secs: 0.07 }), cam, opts), null);
});

test("the batter's hand: a setting wins, then the stance, then the last one with a warning", () => {
  assert.deepEqual(resolveHand("auto", { hand: "left" }, "right"), { hand: "left", source: "stance", issue: null });
  const pick = resolveHand("right", { hand: "left" });
  assert.equal(pick.hand, "right");
  assert.equal(pick.issue.id, "hand-mismatch");
  const none = resolveHand("auto", null, "left");
  assert.equal(none.hand, "left");
  assert.equal(none.issue.id, "hand-assumed");
});
