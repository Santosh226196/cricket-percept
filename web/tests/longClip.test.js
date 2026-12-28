// A long selection: the deliveries the engine recognised are offered as they are.
import test from "node:test";
import assert from "node:assert/strict";
import { deliverySegments } from "../src/lib/clipSegments.js";

test("recognised deliveries keep their exact times", () => {
  const out = deliverySegments({ deliveries: [{ start: 1.2, end: 3.8, contactT: 2.5 }, { start: 14.3, end: 16.9, contactT: null }] });
  assert.deepEqual(out.map((d) => [d.start, d.end, d.contactT, d.exact]), [[1.2, 3.8, 2.5, true], [14.3, 16.9, null, true]]);
});

test("broken or missing entries are dropped", () => {
  assert.deepEqual(deliverySegments(null), []);
  assert.equal(deliverySegments({ deliveries: [{ start: 3, end: 2 }, { start: NaN, end: 4 }, null] }).length, 0);
});
