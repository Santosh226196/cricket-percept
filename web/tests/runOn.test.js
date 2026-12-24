import test from "node:test";
import assert from "node:assert/strict";
import { groundRun, rollDistance, TENNIS_DRAG_K } from "../src/lib/cricketMath.js";
import { predictRuns } from "../src/lib/match.js";
import { ballFlight, flightAt, playToShow, runnerAt } from "../src/lib/flight3d.js";
import { GROUNDS, FIELD_PRESETS, placedField } from "../src/lib/field.js";
import { boundaryDistance, boundaryRadius, groundCentre } from "../src/lib/wagon3d.js";

const at = (run, t) => run.find((p) => p.t >= t - 1e-9).s;
const shot = ({ angle = 20, carry = 20.5, exit = 70, launch = 22, landing = 11.8, deg = 30, air = 1.41 } = {}) => ({ id: 1, side: "both", contact: true, contactT: 1, angleDeg: angle, carry, runs: 1,
  directionQuality: { ok: true }, angles: { bat: { launchDeg: launch } },
  shotResult: { distance: carry, exitKmh: exit, launchAngle: launch, landingMs: landing, landingDeg: deg, flightTime: air, drag: TENNIS_DRAG_K, direction: { angleDeg: angle }, directionQuality: { ok: true } },
  track: { shot: { path: Array.from({ length: 11 }, (_, i) => { const d = (carry * i) / 10, a = (angle * Math.PI) / 180, u = i / 10; return { t: u * air, x: Math.sin(a) * d, y: 0.6 * (1 - u) + 10 * u * (1 - u), z: 1 + Math.cos(a) * d }; }) } } });
const net = { ropeM: 30, fieldKey: "open" };

test("after landing the ball bounces on as seen in the clips", () => {
  // IMG_3341: over 6.5 m from the bat 1.25 s after it landed; the old roll stopped it at 3.9 m.
  const run = groundRun(5.9, 36, { drag: TENNIS_DRAG_K, rolling: true });
  assert.ok(at(run, 1.25) > 6 && at(run, 1.25) < 8, String(at(run, 1.25)));
  const early = groundRun(10, 35, { drag: TENNIS_DRAG_K });
  const kept = (at(early, 0.2) - at(early, 0.1)) / 0.1 / 10;
  assert.ok(kept > 0.54 && kept < 0.66, `keeps ${kept.toFixed(2)} of its speed at the first bounce`);
  assert.ok(Math.max(...early.map((p) => p.y)) > 0.5, "it leaves the ground again");
  for (let i = 1; i < early.length; i++) assert.ok(early[i].s >= early[i - 1].s && early[i].y >= 0);
});

test("a harder landing runs farther, and a speed read after the bounce loses nothing more", () => {
  const far = [4, 8, 12, 16].map((v) => rollDistance(v, 25, TENNIS_DRAG_K));
  assert.ok(far.every((d, i) => !i || d > far[i - 1]));
  assert.ok(rollDistance(8, 40, TENNIS_DRAG_K, { rolling: true }) > rollDistance(8, 40, TENNIS_DRAG_K));
  assert.equal(rollDistance(0, 20, TENNIS_DRAG_K), 0);
});

test("the ground decides the boundary: 4 in the net, runs on a full ground, 6 when it carries", () => {
  const b = shot();
  assert.equal(predictRuns(b, net).runs, 4);
  const full = predictRuns(b, { ...net, ropeM: 65 }).runs;
  assert.ok(full >= 1 && full <= 3, String(full));
  assert.equal(predictRuns(shot({ carry: 34, exit: 85, launch: 35 }), net).runs, 6);
  const chance = GROUNDS.map((g) => predictRuns(b, { ropeM: g.m, fieldKey: "low" }).boundaryChance);
  assert.ok(chance.every((c, i) => !i || c <= chance[i - 1] + 0.01), chance.join());
});

test("with nobody in the field no one takes the ball before it slows", () => {
  for (const angle of [0, 11, 45, -60]) {
    const r = predictRuns(shot({ angle }), net);
    assert.equal(r.runs, 4, `${angle}`);
    assert.equal(r.catchChance, 0);
  }
});

test("box cricket has the whole side too, everyone inside the net", () => {
  for (const key of Object.keys(FIELD_PRESETS)) {
    const men = placedField(key, 30).fielders;
    assert.ok(men.length === (FIELD_PRESETS[key].open ? 2 : 11) && men.every((f) => f.distance < 30), key);
  }
});

test("on a small ground the drawn rope is where the metres say", () => {
  for (const deg of [0, 90, 180]) assert.ok(Math.abs(boundaryDistance(deg, 30) - 30) < 3, `${deg}`);
  assert.equal(groundCentre(65), 10.06); assert.ok(boundaryRadius(30) < 30.2);
});

test("batters run the predicted runs, turn at each end and are home at the end", () => {
  const b = shot(), play = { ...predictRuns(b, { ropeM: 65, fieldKey: "low" }), runs: 2, stop: { name: "Cover", s: 32, t: 5, caught: false } };
  const { after, total, duration } = ballFlight(b, { play, ropeM: 65 });
  assert.equal(after.lengths, 2);
  assert.ok(total >= after.go + 2 * after.perRunS && total >= duration);
  const turn = after.go + after.perRunS;
  assert.ok(runnerAt(after, 0).z < 1.3);
  assert.ok(runnerAt(after, turn).z > 18.8);
  assert.equal(runnerAt(after, turn - 0.5).way, 1); assert.equal(runnerAt(after, turn + 0.5).way, -1);
  assert.equal(runnerAt(after, total).done, 2); assert.ok(runnerAt(after, total).z < 1.3);
  const back = after.back[after.back.length - 1];
  assert.ok(Math.abs(back.x) < 0.01 && (back.z < 1 || back.z > 19), "the throw comes in to the stumps");
});

test("a four runs to the rope, and nobody runs for a dot or a catch", () => {
  const b = shot(), play = predictRuns(b, net), f = ballFlight(b, { play, ropeM: 30 });
  const last = flightAt(f.points, f.duration);
  assert.ok(Math.abs(Math.hypot(last.x, last.z) - boundaryDistance(20, 30)) < 1.6);
  assert.equal(f.fielded, null); assert.equal(f.after.back, null);
  for (const p of [{ ...play, runs: 0, stop: { name: "Bowler", s: 15, t: 2 } }, { ...play, runs: 0, stop: { name: "Bowler", s: 15, t: 1, caught: true } }]) assert.equal(ballFlight(b, { play: p, ropeM: 30 }).after.lengths, 0);
});

test("a score set by hand is the one replayed", () => {
  const b = { ...shot(), runs: 1, runsCorrected: true }, play = predictRuns(b, net);
  assert.equal(playToShow(b, play).runs, 1);
  assert.equal(playToShow({ ...b, runs: -1 }, play).out, true);
  assert.equal(playToShow({ ...b, runsCorrected: false }, play), play);
});
