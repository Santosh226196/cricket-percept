import { test } from "node:test";
import assert from "node:assert/strict";
import { calibrateFromStumps, calibForClip } from "../src/lib/stumpCalib.js";
import { project } from "../src/lib/cricketMath.js";
import { gravityTrack } from "../src/lib/gravityFit.js";

// A low phone 3.5 m behind the bowler's stumps (the camera of IMG_3261).
const taps = { batterTop: { u: 576, v: 845.5 }, batterBase: { u: 576, v: 902 }, bowlerTop: { u: 355, v: 890 }, bowlerBase: { u: 355, v: 1267 } };
const cal = calibrateFromStumps(taps, { width: 1080, height: 1920 });
const cam = calibForClip(cal, 1080, 1920);

function noise(seed) {
  let s = seed;
  return () => ((s = (s * 16807) % 2147483647) / 2147483647 - 0.5) * 1.6;  // ±0.8 px
}

/** Release at 19.5 m, bounce at 7 m, 0.6 s on to contact, then a lofted drive back. */
function ballPixels({ withShot = true } = {}) {
  const g = 9.81, rnd = noise(7), pts = [];
  const tb = 0.75, B = { x: 0.3, y: 0.035, z: 7 };
  const V = [-0.4, -5, -16.7];
  const add = (t, P) => { const q = project(P, cam); pts.push({ t, u: q.u + rnd(), v: q.v + rnd(), d: 3 }); };
  for (let t = 0; t < tb - 0.01; t += 1 / 60) {
    const dt = t - tb; add(t, { x: B.x + V[0] * dt, y: B.y + V[1] * dt - 0.5 * g * dt * dt, z: B.z + V[2] * dt });
  }
  const V2 = [-0.3, 3.5, -9];
  let C;
  for (let t = tb + 1 / 60; t < tb + 0.6; t += 1 / 60) {
    const dt = t - tb; C = { x: B.x + V2[0] * dt, y: B.y + V2[1] * dt - 0.5 * g * dt * dt, z: B.z + V2[2] * dt }; add(t, C);
  }
  if (withShot) {
    const tc = tb + 0.65, S = [-1, 9, 9];
    for (let t = tc + 0.05; t < tc + 0.55; t += 1 / 60) {
      const dt = t - tc; add(t, { x: C.x + S[0] * dt, y: C.y + S[1] * dt - 0.5 * g * dt * dt, z: C.z + S[2] * dt });
    }
  }
  return pts;
}

test("gravity fit recovers bounce, pace and shot from a tiny far ball", () => {
  assert.ok(cal.ok);
  const g = gravityTrack(ballPixels(), cam);
  assert.ok(g.ok, g.reason);
  assert.ok(Math.abs(g.bounce.z - 7) < 0.6, `bounce ${g.bounce.z}`);
  assert.ok(Math.abs(g.parts.delivery.kmh - 63) < 6, `pace ${g.parts.delivery.kmh}`);
  const release = g.world[0];
  assert.ok(Math.abs(release.z - 19.5) < 1.5, `release ${release.z}`);
  assert.ok(g.parts.shot, "shot fitted");
  const [vx, vy, vz] = g.parts.shot.V;
  assert.ok(vz > 5 && vy > 5, "lofted back toward the bowler");
  assert.ok(Math.abs(vx) < 2.5);
});

test("noise before the release is left out of the delivery", () => {
  const pts = ballPixels();
  const junk = [0, 1, 2, 3, 4].map((i) => ({ t: -0.2 + i / 60, u: 300 + 9 * i, v: 700 - 20 * i, d: 3 }));
  const g = gravityTrack([...junk, ...pts], cam);
  assert.ok(g.ok, g.reason);
  assert.ok(g.world.every((p) => p.t >= 0), "run-up noise kept");
});

test("refuses a track with no bounce on the pitch, and an uncalibrated camera", () => {
  const pts = ballPixels().filter((p) => p.t < 0.6);   // never reaches the ground
  assert.equal(gravityTrack(pts, cam).ok, false);
  assert.equal(gravityTrack(ballPixels(), { ...cam, calibrated: undefined }).ok, false);
});
