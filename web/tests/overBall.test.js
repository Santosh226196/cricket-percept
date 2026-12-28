// A ball cut out of a long video: same checks as a single clip, logged where it was bowled.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseOverBall, ballByHand, logInOrder, overBallKey } from "../src/lib/overBall.js";
import { matchStats, rescore } from "../src/lib/match.js";
import { analyseOnServer } from "../src/lib/serverEngine.js";

const found = { clip: "c1", start: 0.9, end: 3.4, at: 15.6 };
const settings = { video: "v", cam: { f: 1000, height: 1.6, tiltDeg: 5, z0: 24, facing: -1 }, pitchLen: 20.12, ropeM: 65, fieldKey: "medium" };

test("what the engine could not measure is said and never scored", async () => {
  const run = (res) => analyseOverBall(found, settings, { analyse: async () => res, now: () => 0 });
  assert.deepEqual(await run({ error: "engine not reachable" }), { kind: "none", reason: "engine not reachable" });
  assert.equal((await run({ engineDiagnostic: true, reason: "No batter" })).reason, "No batter");
  assert.match((await run({ partialSwingOnly: true })).reason, /no speed or direction/);
  const short = await run({ pts: [1, 2, 3, 4].map((i) => ({ t: i / 60, u: 300 + i, v: 500, d: 9 })), width: 1080, height: 1920, sampleFps: 60, analysisWindow: { startSeconds: 0.9, endSeconds: 3.4 } });
  assert.notEqual(short.kind, "scored");
  assert.ok(short.reason);
});

test("the ball's own clip and section are asked for, not the long video", async () => {
  const real = globalThis.fetch, urls = [];
  globalThis.fetch = async (url) => { urls.push(String(url)); return { ok: false, status: 409, json: async () => ({ ok: false, reason: "clip-not-stored" }) }; };
  try {
    const r = await analyseOverBall(found, settings, { analyse: analyseOnServer });
    assert.equal(r.kind, "none");
    assert.equal(urls.length, 1, "nothing is uploaded again");
    assert.match(urls[0], /^\/analyse-clip\?start_seconds=0\.9&end_seconds=3\.4&.*clip=c1/);
  } finally { globalThis.fetch = real; }
});

test("balls stay in bowling order, also when one is settled later", () => {
  const at = (t, video = "v") => ({ id: `${video}${t}`, clipKey: overBallKey(video, { at: t }), videoAt: t });
  let log = [{ id: "old" }];
  for (const b of [at(2), at(27), at(32), at(5, "w"), at(15)]) log = logInOrder(log, b);
  assert.deepEqual(log.map((d) => d.id), ["old", "v2", "v15", "v27", "v32", "w5"]);
  assert.deepEqual(logInOrder([at(9, "v"), at(1, "x")], at(3, "w"), ["v", "w", "x"]).map((d) => d.id), ["v9", "w3", "x1"], "between the videos filmed before and after it");
  assert.deepEqual(logInOrder(log, { id: "single", clipKey: "123:45" }).at(-1).id, "single");
});

test("a result entered by hand counts in the score and claims nothing measured", () => {
  const four = ballByHand(found, 4, { video: "v", id: "a" }), out = ballByHand(found, -1, { video: "v", id: "b" });
  const s = matchStats([four, out]);
  assert.equal(s.balls, 2); assert.equal(s.runs, 4); assert.equal(s.wickets, 1);
  for (const k of ["speed", "carry", "angleDeg", "lengthM"]) assert.equal(four[k], null);
  assert.equal(rescore(four, { fieldKey: "high" }), four);
});
