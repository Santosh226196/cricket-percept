import test from "node:test";
import assert from "node:assert/strict";
import { predictRuns, rescore, runInput } from "../src/lib/match.js";
import { measuredShotType } from "../src/lib/shotFusion.js";
import { ballFlight, fieldersOnGround } from "../src/lib/flight3d.js";
import { placedField, FIELD_LEVELS, FIELD_PRESETS } from "../src/lib/field.js";
import { boundaryRadius, groundCentre } from "../src/lib/wagon3d.js";
import { shotHeight } from "../src/lib/shotHeight.js";
import { simulateRuns } from "../src/lib/runModel.js";

const ball = ({ angle = 25, carry = 20, exit = 80, launch = 12, ...more } = {}) => ({ id: 1, side: "both", contact: true, contactT: 1, angleDeg: angle, carry, runs: 1,
  directionQuality: { ok: true }, angles: { bat: { launchDeg: launch } },
  shotResult: { distance: carry, exitKmh: exit, launchAngle: launch, rollM: 25, direction: { angleDeg: angle }, directionQuality: { ok: true } },
  track: { shot: { path: Array.from({ length: 11 }, (_, i) => { const d = (carry * i) / 10, a = (angle * Math.PI) / 180; return { t: i * 0.1, x: Math.sin(a) * d, y: 0.6 + i * 0.3 - i * i * 0.036, z: 1 + Math.cos(a) * d }; }) } }, ...more });

test("the same shot is worth different runs against different fields", () => {
  const got = new Set();
  for (let a = -170; a <= 170; a += 10) {
    const b = ball({ angle: a, carry: 30, exit: 95, launch: 15 });
    got.add(Object.keys(FIELD_PRESETS).map((k) => predictRuns(b, { fieldKey: k }).runs).join());
  }
  assert.ok([...got].some((s) => new Set(s.split(",")).size > 1));
});

test("low, medium and high get harder to score against, on every ground", () => {
  const mean = (fieldKey, ropeM) => {
    let sum = 0, n = 0;
    for (let a = -165; a <= 180; a += 15) for (const [exit, launch, carry] of [[50, 4, 7], [70, 6, 14], [90, 8, 23], [60, 20, 19], [80, 25, 38], [95, 30, 57]]) {
      const w = Math.abs(a) > 120 ? 0.35 : 1;
      sum += w * predictRuns(ball({ angle: a, carry, exit, launch }), { fieldKey, ropeM }).expected; n += w;
    }
    return sum / n;
  };
  for (const ropeM of [55, 65, 75]) {
    const [low, medium, high] = FIELD_LEVELS.map((f) => mean(f.key, ropeM));
    assert.deepEqual(FIELD_LEVELS.map((f) => f.key), ["low", "medium", "high"]);
    assert.ok(low > medium * 1.08 && medium > high * 1.08, `${ropeM} m: ${[low, medium, high].map((v) => v.toFixed(2))}`);
  }
});

test("every level is a legal field: at most five on the leg side, two behind square", () => {
  for (const { key, fielders } of FIELD_LEVELS) {
    const leg = fielders.filter((f) => f.angle < 0);
    assert.ok(leg.length <= 5 && leg.filter((f) => f.angle < -90).length <= 2, key);
    assert.ok(fielders.filter((f) => f.role === "outfield").length <= 5, key);
  }
});

test("the replay ends where the named fielder stops the ball", () => {
  const b = ball(), play = predictRuns(b, { fieldKey: "attacking" });
  assert.ok(play.stop.name && FIELD_PRESETS.attacking.fielders.some((f) => f.name === play.stop.name));
  const f = ballFlight(b, { play });
  assert.equal(f.fielded.name, play.stop.name);
  assert.ok(Math.abs(f.fielded.t - f.duration) < 1e-6);
  assert.ok(f.marks.some((m) => m.key === "field"));
});

test("a six is not fielded", () => {
  const b = ball({ carry: 80, exit: 130, launch: 35 }), play = predictRuns(b, { fieldKey: "defensive" });
  assert.equal(play.runs, 6);
  assert.equal(ballFlight(b, { play }).fielded, null);
});

test("changing the field re-scores a measured ball but never a hand-set, wicket or held one", () => {
  const b = ball();
  assert.equal(rescore(b, { fieldKey: "defensive" }).runs, predictRuns(b, { fieldKey: "defensive" }).runs);
  for (const kept of [{ ...b, runsCorrected: true }, { ...b, wicket: "bowled" }, { ...b, extras: 1 }, { ...b, untrusted: true }, { ...b, carryUnavailable: true }]) assert.equal(rescore(kept, { fieldKey: "defensive" }), kept);
});

test("no runs are predicted for a miss, a held ball or an unknown carry", () => {
  for (const x of [null, ball({ missed: true }), ball({ contact: false }), ball({ untrusted: true }), ball({ carryUnavailable: true })]) assert.equal(predictRuns(x), null);
});

test("every player stands inside the rope, mirrored for a left-hander", () => {
  for (const key of Object.keys(FIELD_PRESETS)) for (const ropeM of [30, 45, 65, 80]) {
    const men = placedField(key, ropeM).fielders.length;
    // Net practice has a bowler and a keeper; every other field is a whole side.
    assert.equal(men, FIELD_PRESETS[key].open ? 2 : 11, `${key} ${ropeM}`);
    for (const f of fieldersOnGround(key, { ropeM })) assert.ok(Math.hypot(f.x, f.z - groundCentre(ropeM)) < boundaryRadius(ropeM), `${key} ${ropeM} ${f.name}`);
  }
  const at = (hand) => fieldersOnGround("attacking", { hand }).find((f) => f.name === "Cover").x;
  assert.ok(at("right") < 0 && Math.abs(at("right") + at("left")) < 1e-9);
});

test("ground, air and mixed shots are told apart", () => {
  const kind = (o) => shotHeight(ball(o))?.kind;
  assert.equal(kind({ launch: -6, carry: 3 }), "grounded");
  assert.equal(kind({ launch: 13, carry: 18 }), "mixed");
  assert.equal(kind({ launch: 40, carry: 72 }), "aerial");
  assert.equal(kind({ launch: 60, carry: 20, runDetail: { rollM: 3 } }), "aerial");
  assert.equal(shotHeight(ball({ missed: true })), null);
});

test("an unclear height says so instead of guessing", () => {
  assert.equal(shotHeight(ball({ untrusted: true })).kind, "unknown");
  assert.equal(shotHeight(ball({ carryUnavailable: true })).kind, "unknown");
  assert.equal(shotHeight(ball({ shotFrom: "net rebound" })).kind, "unknown");
  assert.equal(shotHeight(ball({ launch: 5, carry: 10 })).approx, true);
});

test("a logged ball still predicts the same after its full flight is dropped", () => {
  const b = ball(), logged = JSON.parse(JSON.stringify({ ...b, runInput: runInput({ ...b.shotResult, path: [1, 2, 3] }), shotResult: undefined }));
  assert.equal(logged.runInput.path, undefined);
  assert.deepEqual(predictRuns(logged, { fieldKey: "spin" }), predictRuns(b, { fieldKey: "spin" }));
  assert.deepEqual(shotHeight(logged), shotHeight(b));
});

test("run chances cover every ending: expected runs, boundary and catch agree with them", () => {
  for (const [angle, exit, launch, carry] of [[30, 115, 2, 3], [48, 100, 32, 50], [-70, 95, 4, 8], [14, 60, 30, 18], [5, 130, 38, 80]]) {
    const r = predictRuns(ball({ angle, exit, launch, carry }), { fieldKey: "attacking" });
    const by = Object.fromEntries(r.probs.map((x) => [x.runs, x.p]));
    assert.ok(Math.abs(r.probs.reduce((a, x) => a + x.p, 0) - 1) < 0.04);
    assert.ok(Math.abs(r.expected - r.probs.reduce((a, x) => a + x.runs * x.p, 0)) < 0.12);
    assert.ok(Math.abs(r.boundaryChance - ((by[4] || 0) + (by[6] || 0))) < 0.03);
    assert.ok(r.catchChance <= (by[0] || 0) + 0.01, "a held catch scores nothing");
  }
});

test("a harder hit through the same gap is worth more on average", () => {
  const xr = (exit) => predictRuns(ball({ angle: 30, exit, launch: 2, carry: 3 }), { fieldKey: "attacking" }).expected;
  assert.ok(xr(125) > xr(95));
});

test("the keeper stays at the stumps for a shot rolling through the covers", () => {
  const shot = { distance: 13, exitKmh: 45, launchAngle: 12, direction: { angleDeg: 42 } };
  for (const angleDeg of [42, -42, 10]) {
    assert.doesNotMatch(simulateRuns({ ...shot, direction: { angleDeg } }).fielder || "", /keeper/i);
  }
  const edge = simulateRuns({ distance: 14, exitKmh: 70, launchAngle: 12, direction: { angleDeg: 172 } });
  assert.match(edge.fielder || "", /keeper|slip/i);
});

test("a saved ball keeps the shot name it was given", () => {
  // IMG_3341: read only after it hit the ground, so its pace and carry name nothing.
  const fresh = {
    contact: true, side: "both", angleDeg: -23.3, carry: 1, exitSpeed: 24, lengthM: 1.54, pace: { kmh: 96.1 }, batSlopeDeg: 46,
    angles: { bat: { launchDeg: -28.4, contactHeightM: 0.46, foot: "back" } }, directionQuality: { ok: true }, batterMove: { swingDir: "leg side", confidence: "Medium" },
    shotResult: { grounded: true, distance: 1, exitKmh: 24, launchAngle: -28.4, direction: { angleDeg: -23.3 } },
  };
  const saved = JSON.parse(JSON.stringify({ ...fresh, runInput: runInput(fresh.shotResult), shotResult: undefined }));
  assert.equal(measuredShotType(fresh).label, "Flick");
  assert.equal(measuredShotType(saved).label, "Flick");
});
