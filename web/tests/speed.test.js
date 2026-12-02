import test from "node:test";
import assert from "node:assert/strict";
import { bowlSpeed, bowlerSpeed } from "../src/lib/cricketMath.js";

test("pace projects a partial clip to the batting crease", () => {
  // Tracked from z=20 to z=10 in 0.4 s: 25 m/s. Crease at 1.22 m is 0.751 s away.
  const pts = [0, .1, .2, .3, .4].map((t, i) => ({ t, z: 20 - i * 2.5, y: 1.5, x: 0 }));
  const s = bowlSpeed(pts);
  assert.ok(s);
  assert.equal(s.method, "projected");
  assert.ok(Math.abs(s.kmh - 90) < 2, `expected ~90 km/h, got ${s.kmh}`);
  assert.ok(Math.abs(s.dist - 18.78) < .2);
});

test("a late clip no longer reads as an impossible speed", () => {
  // Only 12→8 m in 0.2 s: old code divided 20.12 m by 0.2 s = 362 km/h.
  const pts = [0, .1, .2].map((t, i) => ({ t, z: 12 - i * 2, y: 1.5, x: 0 }));
  const s = bowlSpeed(pts);
  assert.ok(s);
  assert.ok(s.kmh > 50 && s.kmh < 100, `expected realistic pace, got ${s.kmh}`);
});

test("observed crease crossing is preferred over projection", () => {
  const pts = [
    { t: 0, z: 20 }, { t: .2, z: 15 }, { t: .4, z: 10 },
    { t: .6, z: 5 }, { t: .7, z: 1.0 },
  ];
  const s = bowlSpeed(pts);
  assert.equal(s.method, "observed");
  assert.ok(Math.abs(s.dt - .695) < .02);
});

test("bowlerSpeed uses the measured world distance when supplied", () => {
  const slow = bowlerSpeed({ t: 0, z: 20 }, { t: .8, z: 1.2 });
  const partial = bowlerSpeed({ t: 0, z: 20 }, { t: .4, z: 10 });
  assert.ok(Math.abs(slow.kmh - 84.5) < 2);
  assert.ok(partial.kmh > 70 && partial.kmh < 120);   // never double the pace
});

test("bad tracks return null instead of Infinity", () => {
  assert.equal(bowlSpeed([]), null);
  assert.equal(bowlSpeed([{ t: 0, z: 20 }, { t: 1, z: 18 }]), null);
});
