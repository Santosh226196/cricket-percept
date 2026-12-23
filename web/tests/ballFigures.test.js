import test from "node:test";
import assert from "node:assert/strict";
import { ballFigures, figureCount } from "../src/lib/ballFigures.js";

const get = (g, l) => g.flatMap((q) => q.rows).find((r) => r.label === l);
test("figures say how they were got, and a missing one stays missing", () => {
  const g = ballFigures({ contact: true, side: "both", pace: { kmh: 101.4 }, exitSpeed: 70, angleDeg: -42, angles: { bat: { launchDeg: 12 } }, batSpeed: { kmh: 68, low: 55, high: 91, need: 51 } });
  assert.equal(get(g, "Ball speed").value, "101"); assert.equal(get(g, "Direction").value, "42° leg");
  assert.equal(get(g, "Bat speed").kind, "estimate"); assert.match(get(g, "Bat speed").note, /55 and 91/);
  assert.equal(get(g, "Carry").kind, "none"); assert.equal(get(g, "Front knee").value, null);
});
test("a missed ball has no shot figures, whatever is left on it", () => {
  const g = ballFigures({ missed: true, contact: true, exitSpeed: 80, carry: 40, angleDeg: 10, side: "both" });
  assert.ok(g.find((q) => q.id === "shot").rows.every((r) => r.kind === "none"));
});
test("the count matches the rows, and no ball gives no figures", () => {
  const g = ballFigures({ pace: { kmh: 90 }, side: "bowling" }), c = figureCount(g);
  assert.ok(c.known >= 1 && c.total === g.reduce((s, q) => s + q.rows.length, 0));
  assert.deepEqual(ballFigures(null), []);
});
test("a held ball shows no figure from its path", () => {
  const groups = ballFigures({ untrusted: true, contact: true, angleDeg: 94, speed: 80, exitSpeed: 60, carry: 30, angles: { bat: { launchDeg: 43, contactHeightM: 1.1, maxHeightM: 19.5, foot: "Down the track" }, bowl: {} } });
  assert.equal(figureCount(groups).known, 0);
  assert.equal(figureCount(groups).total, figureCount(ballFigures({})).total);
});
