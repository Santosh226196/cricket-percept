import test from "node:test";
import assert from "node:assert/strict";
import { logKeeper, slimLog } from "../src/lib/matchLog.js";

test("old balls drop the traced body, recent ones keep it rounded, scores are untouched", () => {
  const ball = (id) => ({ id, runs: 4, players: { batter: [1, 2, 3, 4], swing: [{ t: 1, hands: [1.23456, 2], joints: [[3.98765, 4], null] }] } });
  const log = Array.from({ length: 40 }, (_, i) => ball(i)), out = slimLog(log);
  assert.equal(out.length, 40); assert.ok(out.every((d) => d.runs === 4 && d.players.batter));
  assert.equal(out[0].players.swing.length, 0);
  assert.deepEqual(out[39].players.swing[0], { t: 1, hands: [1.2, 2], joints: [[4, 4], null] });
  assert.equal(log[0].players.swing.length, 1);
});

test("two open tabs do not overwrite each other's balls", () => {
  const store = {}, storage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } };
  const a = logKeeper(storage, "log"), b = logKeeper(storage, "log"), one = [{ id: 1, runs: 4 }], two = [...one, { id: 2, runs: 1 }];
  a.save(one); b.save(one);
  assert.equal(a.save(two), true);
  assert.equal(b.save(one), false, "nothing new in this tab, so nothing is written");
  assert.equal(JSON.parse(store.log).length, 2);
  const seen = b.receive(store.log);
  assert.equal(seen.length, 2); assert.equal(b.save(seen), false);
  b.save([]); assert.equal(store.log, "[]"); assert.deepEqual(a.receive(store.log), []);
});
