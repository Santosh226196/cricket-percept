import test from "node:test";
import assert from "node:assert/strict";
import { bowlReport } from "../src/lib/pitch.js";
import { bowlingAngles, wicketZone, STUMP_H } from "../src/lib/angles.js";
import { beehivePoints, contactPoints, hawkEyeDecision, hawkPath, impactZone, pitchingZone } from "../src/lib/hawkeye.js";

const G = 9.81, R = 0.0357, DT = 1 / 120;
function delivery({ xRelease = 0.3, xBounce = 0.05, xStumps = 0, bounceUp = 0.55 } = {}) {
  const tb = (20.12 - 6) / 30, vy0 = (R - 2.2 + 0.5 * G * tb * tb) / tb, pts = [];
  for (let t = 0; t < tb; t += DT) pts.push({ t, x: xRelease + (xBounce - xRelease) * (t / tb), y: 2.2 + vy0 * t - 0.5 * G * t * t, z: 20.12 - 30 * t });
  const vUp = -(vy0 - G * tb) * bounceUp, tPost = 6 / 30;
  for (let s = DT; s < tPost; s += DT) pts.push({ t: tb + s, x: xBounce + (xStumps - xBounce) * (s / tPost), y: R + vUp * s - 0.5 * G * s * s, z: 6 - 30 * s });
  return pts;
}
const anglesOf = (world, hand = "right") => bowlingAngles(bowlReport(world, { hand }), world, { hand });

test("wicket zone: hitting, clipping (umpire's call), missing", () => {
  assert.equal(wicketZone(0, 0.3), "Hitting");
  assert.equal(wicketZone(0.13, 0.3), "Umpire's call");
  assert.equal(wicketZone(0.2, 0.3), "Missing");
  assert.equal(wicketZone(0, STUMP_H + 0.02), "Umpire's call");
  assert.equal(wicketZone(0, 0.9), "Missing");
});

test("pitching and impact zones", () => {
  assert.equal(pitchingZone(0.05).label, "In line");
  assert.equal(pitchingZone(0.4).label, "Outside off");
  assert.equal(pitchingZone(-0.4).label, "Outside leg");
  assert.equal(impactZone(0.13).label, "Umpire's call");
  assert.equal(impactZone(-0.3).label, "Outside leg");
});

test("straight delivery hitting middle is out, with impact at the crease", () => {
  const a = anglesOf(delivery());
  assert.equal(a.impact.source, "crease");
  assert.ok(Math.abs(a.crease.xr) < 0.1);
  const d = hawkEyeDecision(a);
  assert.equal(d.pitching.label, "In line");
  assert.equal(d.impact.label, "In line");
  assert.equal(d.wickets.label, "Hitting");
  assert.equal(d.decision, "Out");
});

test("pitching outside leg is not out; bat contact is not LBW", () => {
  const leg = anglesOf(delivery({ xRelease: -0.2, xBounce: -0.4, xStumps: -0.02 }));
  assert.equal(hawkEyeDecision(leg).decision, "Not out");
  assert.match(hawkEyeDecision(leg).reason, /outside leg/);
  assert.equal(hawkEyeDecision(anglesOf(delivery()), { contact: true }).decision, "Bat involved");
  assert.equal(hawkEyeDecision(null), null);
});

test("hawk path splits at the bounce and projects to the stumps", () => {
  const world = delivery();
  const bowl = bowlReport(world);
  const ball = { report: bowl, path: world, angles: { bowl: bowlingAngles(bowl, world) } };
  const p = hawkPath(ball);
  assert.equal(p.synthetic, false);
  assert.ok(p.pre.length > 5 && p.post.length > 2);
  assert.ok(p.pre.every((q) => q.z >= p.bounce.z - 1e-6));
  assert.equal(p.stumps.z, 0);
  // stored balls without a track are rebuilt from the angles
  const rebuilt = hawkPath({ angles: ball.angles });
  assert.equal(rebuilt.synthetic, true);
  assert.ok(rebuilt.pre.length >= 10);
});

test("beehive and contact-map points", () => {
  const a = anglesOf(delivery());
  const log = [
    { id: 1, runs: 0, angles: { bowl: a } },
    { id: 2, runs: 4, angles: { bowl: a, bat: { contactXr: 0.1, contactHeightM: 0.6 } } },
    { id: 3, runs: 1 },
  ];
  assert.equal(beehivePoints(log).length, 2);
  assert.deepEqual(contactPoints(log).map((p) => p.id), [2]);
});

test("batting records keep the delivery flight for ball tracking", async () => {
  const { analyseDelivery } = await import("../src/lib/delivery.js");
  const { compactTrack } = await import("../src/lib/track3d.js");
  const pre = delivery().filter((p) => p.z > 2.1);
  const c = { ...pre[pre.length - 1], t: pre[pre.length - 1].t + DT, z: 2.1 };
  const post = Array.from({ length: 36 }, (_, i) => ({ t: c.t + (i + 1) * DT, x: c.x - 10 * (i + 1) * DT, y: c.y + 9 * (i + 1) * DT - 0.5 * G * ((i + 1) * DT) ** 2, z: c.z + 24 * (i + 1) * DT }));
  const r = analyseDelivery([...pre, c, ...post], { side: "batting", hand: "right" });
  assert.equal(r.ok, true);
  assert.equal(r.ball.contact, true);
  const t = compactTrack(r.ball);
  assert.ok(t.bowl && t.shot, "both delivery and shot stored");
  const p = hawkPath({ ...r.ball, track: t });
  assert.equal(p.synthetic, false);
  assert.ok(p.post.every((q) => q.z >= 2.0), "flight cut at bat contact");
});
