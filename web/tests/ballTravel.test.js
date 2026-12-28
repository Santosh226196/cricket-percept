// How far a hit ball travels, moment by moment, and the crowd that answers it.
import test from "node:test";
import assert from "node:assert/strict";
import { ballFlight } from "../src/lib/flight3d.js";
import { ballTravel, cheerAt } from "../src/lib/ballTravel.js";
import { predictRuns } from "../src/lib/match.js";
import { seatPlan, standRows } from "../src/lib/stadium.js";

const RAD = Math.PI / 180;
/** Hit at `deg`, landing `carry` m away after 1.5 s. */
const hit = (o = {}) => {
  const { deg = 45, carry = 20, exitKmh = 70, launch = 18, ...rest } = o;
  const path = Array.from({ length: 16 }, (_, i) => { const u = i / 15; return { t: u * 1.5, x: Math.sin(deg * RAD) * carry * u, y: 0.6 * (1 - u) + 12 * u * (1 - u), z: 1 + Math.cos(deg * RAD) * carry * u }; });
  const direction = { angleDeg: deg };
  return { contact: true, contactT: 1, angleDeg: deg, carry, distance: carry, runs: 1, side: "both", exitSpeed: exitKmh,
    shotResult: { distance: carry, exitKmh, launchAngle: launch, flightTime: 1.5, landingMs: 12, landingDeg: 25, maxHeight: 3, direction }, track: { shot: { path, angleDeg: deg } }, ...rest };
};
const run = (ball, o) => { const play = predictRuns(ball, o), flight = ballFlight(ball, { ...o, play }); return { play, flight, travel: ballTravel(ball, flight, { ...o, play }) }; };

test("the distance starts at the bat, only grows, and ends at the total", () => {
  for (const fieldKey of ["open", "low", "medium", "high"]) for (const ropeM of [30, 65]) for (const deg of [0, 45, -80, 150]) {
    const { travel } = run(hit({ deg }), { ropeM, fieldKey });
    assert.equal(travel.metresAt(travel.batT), 0);
    let last = 0;
    for (let k = 0; k <= 60; k++) { const m = travel.metresAt(travel.batT + (travel.timeS * k) / 60); assert.ok(m >= last - 1e-9); last = m; }
    assert.ok(Math.abs(last - travel.total) < 0.01, `${fieldKey} ${last} ${travel.total}`);
    assert.ok(Math.abs(travel.airM + travel.groundM - travel.total) < 1e-9);
  }
});

test("a fielder ends it where the run estimate says, and only the ball left alone goes farther", () => {
  const { play, travel } = run(hit(), { ropeM: 65, fieldKey: "medium" });
  assert.ok(play.stop); assert.equal(travel.by, play.stop.name);
  assert.ok(Math.abs(travel.total - play.stop.s) < 1e-9);
  assert.ok(travel.alone >= travel.total - 0.5);
});

test("a boundary is measured to the rope, a six by its carry", () => {
  const four = run(hit(), { ropeM: 30, fieldKey: "open" });
  assert.equal(four.play.runs, 4); assert.equal(four.travel.end, "four"); assert.equal(four.travel.total, 30); assert.equal(four.travel.airM, 20);
  const six = run(hit({ carry: 40, launch: 35 }), { ropeM: 30, fieldKey: "open" });
  assert.equal(six.play.runs, 6); assert.equal(six.travel.end, "six"); assert.equal(six.travel.total, 40); assert.equal(six.travel.groundM, 0);
});

test("speed starts as measured off the bat and never goes above it", () => {
  const { travel } = run(hit(), { ropeM: 65, fieldKey: "open" });
  for (let k = 0; k <= 40; k++) { const v = travel.speedAt(travel.batT + (travel.timeS * k) / 40); assert.ok(v >= 0 && v <= 70 + 1e-9); }
  assert.ok(travel.speedAt(travel.endT - 0.2) < travel.speedAt(travel.batT + 0.3));
});

test("metre marks are in order, on the way, and closer together on a small ground", () => {
  const big = run(hit(), { ropeM: 65, fieldKey: "open" }).travel, box = run(hit(), { ropeM: 30, fieldKey: "open" }).travel;
  assert.equal(big.step, 10); assert.equal(box.step, 5);
  assert.deepEqual(box.marks.map((m) => m.m), [5, 10, 15, 20, 25]);
  assert.ok(box.marks.every((m, i) => !i || m.t > box.marks[i - 1].t));
});

test("no distance is given for a miss or a carry that was not measured", () => {
  const unknown = hit({ carryUnavailable: true });
  assert.equal(ballTravel(unknown, ballFlight(unknown), {}), null);
  assert.equal(ballTravel(null, null), null);
});

test("the crowd waits, rises with the ball and is loudest for a boundary", () => {
  const o = { ropeM: 30, fieldKey: "open" }, { travel, flight } = run(hit(), o);
  const c = (t) => cheerAt(travel, t, { ropeM: 30, runs: 4, duration: flight.duration });
  assert.ok(c(0) < c(travel.batT + 0.5) && c(travel.batT + 0.5) < c(travel.batT + 1.4));
  assert.equal(c(travel.endT), 1);
  const dot = run(hit({ carry: 10 }), { ropeM: 65, fieldKey: "high" });
  assert.ok(cheerAt(dot.travel, dot.travel.endT + 1, { ropeM: 65, runs: 0 }) < 0.5);
  assert.ok(cheerAt(null, 3) < 0.2);
});

test("every ground is full, outside the rope, and within what a laptop can draw", () => {
  for (const R of [30, 45, 66, 76]) {
    const { seats } = seatPlan(R, 8000), rows = standRows(R);
    assert.ok(seats.length > 4500 && seats.length <= 8000, `${R}: ${seats.length}`);
    assert.ok(seats.every((s) => s.r > R + 5));
    for (const w of rows) assert.ok(seats.filter((s) => s.r === w.r).length > 100);
  }
});
