// Several balls in one video: found, analysed in order, and none lost on bad Wi-Fi.
import test from "node:test";
import assert from "node:assert/strict";
import { createOverSession, overSummary, pieceSender } from "../src/lib/overSession.js";

const json = (body, status = 200) => ({ ok: status < 400, status, json: async () => body });
const ball = (at, clip = "c" + at) => ({ at, clip, start: 1, end: 3, videoStart: at - 1, videoEnd: at + 1 });

function engine(answers) {
  const calls = [];
  const fetcher = async (url, o = {}) => {
    calls.push(`${o.method || "GET"} ${url}`);
    if (o.method === "POST" && url.startsWith("/balls")) return json({ balls: [], scanned: 0, live: false });
    if (url === "/record?type=video%2Fmp4") return json({ ok: true, clip: "live" });
    if (url.startsWith("/balls/") && !o.method) return json(answers.length > 1 ? answers.shift() : answers[0]);
    return json({ ok: true });
  };
  return { calls, fetcher };
}

test("six balls are analysed one by one, in the order they were bowled", async () => {
  const b = [3, 14, 25, 37, 49, 61].map((t) => ball(t));
  const { fetcher } = engine([
    { balls: b.slice(0, 1), scanned: 6, duration: 70, done: false },
    { balls: [b[1], b[0], b[2]].sort((x, y) => x.at - y.at), scanned: 30, duration: 70, done: false },
    { balls: b, scanned: 70, duration: 70, done: true }]);
  const seen = []; let busy = 0;
  const s = createOverSession({ fetcher, pollMs: 1, analyse: async (x) => {
    assert.equal(busy, 0); busy = 1; await new Promise((ok) => setTimeout(ok, 3)); busy = 0;
    seen.push(x.at);
    return x.at === 25 ? { kind: "held", reason: "Weak tracking" } : { kind: "scored", ball: { runs: x.at === 61 ? -1 : 1 } };
  } });
  const end = await s.search("abc");
  assert.deepEqual(seen, [3, 14, 25, 37, 49, 61]);
  assert.equal(end.phase, "done");
  assert.deepEqual(overSummary(end.balls), { found: 6, scored: 5, runs: 4, wickets: 1, held: 1, left: 0 });
  assert.equal(end.balls[2].reason, "Weak tracking");
});

test("a failing analysis does not stop the balls after it, and can be tried again", async () => {
  const { fetcher } = engine([{ balls: [ball(1), ball(9)], scanned: 12, done: true }]);
  let bad = true;
  const s = createOverSession({ fetcher, pollMs: 1, analyse: async (x) => { if (x.at === 1 && bad) throw new Error("engine error 500"); return { kind: "scored", ball: { runs: 4 } }; } });
  const end = await s.search("abc");
  assert.deepEqual(end.balls.map((b) => b.status), ["none", "scored"]);
  bad = false; s.retry(end.balls[0].key);
  await new Promise((ok) => setTimeout(ok, 5));
  assert.equal(s.state.balls[0].status, "scored");
});

test("live pieces arrive once each and in order although the Wi-Fi drops", async () => {
  const got = []; let calls = 0;
  const p = pieceSender("/record/x", { retryMs: 1, fetcher: async (url, o) => {
    calls += 1;
    if (calls === 2 || calls === 3) throw new TypeError("network");
    got.push([url, o.body.id]);
    return json({ ok: true });
  } });
  for (const id of [0, 1, 2]) p.add({ size: 5, id });
  assert.equal(await p.finish(), null);
  assert.deepEqual(got, [0, 1, 2].map((i) => [`/record/x?n=${i}`, i]));
});

test("a live over is scored while it is filmed and ended on the engine", async () => {
  const answers = [{ balls: [ball(2)], scanned: 5, live: true, done: false }];
  const { calls, fetcher } = engine(answers);
  const s = createOverSession({ fetcher, pollMs: 1, analyse: async () => ({ kind: "scored", ball: { runs: 2 } }) });
  const rec = await s.record("video/mp4;codecs=avc1.64002A");
  rec.add({ size: 3 });
  await new Promise((ok) => setTimeout(ok, 15));
  assert.equal(s.state.phase, "recording");
  assert.equal(s.state.balls[0].status, "scored", "the first ball has its result before the over has ended");
  answers.splice(0, 1, { balls: [ball(2), ball(20)], scanned: 25, live: false, done: true });
  const end = await rec.stop();
  assert.equal(end.phase, "done");
  assert.equal(overSummary(end.balls).runs, 4);
  assert.ok(calls.indexOf("POST /record/live?n=0") < calls.indexOf("POST /record/live/end"));
});

test("a stopped engine is said, not hidden", async () => {
  const s = createOverSession({ fetcher: async () => ({ ok: false, status: 502, json: async () => { throw new Error("no json"); } }), analyse: async () => ({}) });
  const end = await s.search("abc");
  assert.equal(end.phase, "failed");
  assert.match(end.error, /engine is not reachable/i);
});

test("several videos make one list in the order they were chosen; an empty or broken one is named", async () => {
  const has = { a: [ball(8, "a1")], b: [], d: [ball(2, "d1"), ball(20, "d2")] }, deleted = [];
  const fetcher = async (url, o = {}) => {
    const id = /(?:clip=|balls\/)(\w+)/.exec(url)[1];
    if (o.method === "DELETE") { deleted.push(id); return json({}); }
    return json({ balls: o.method === "POST" ? [] : has[id], scanned: 9, duration: 9, done: o.method !== "POST" });
  };
  const seen = [];
  const s = createOverSession({ fetcher, pollMs: 1, analyse: async (x) => { seen.push(x.video + x.at); return { kind: "scored", ball: { runs: 1 } }; } });
  const end = await s.searchAll(["a", "b", "c", "d"].map((n) => ({ name: n + ".mov" })), async (f) => (f.name === "c.mov" ? { error: "not a video" } : { clip: f.name[0] }));
  assert.equal(end.phase, "done");
  assert.deepEqual(seen, ["a8", "d2", "d20"]);
  assert.deepEqual(end.balls.map((b) => b.from), ["a.mov", "d.mov", "d.mov"]);
  assert.deepEqual(end.empty, [{ name: "b.mov", reason: "no ball found" }, { name: "c.mov", reason: "not a video" }]);
  s.close();
  assert.deepEqual(deleted, ["a", "b", "d"]);
});

test("when no video could be sent the reason is shown", async () => {
  const s = createOverSession({ fetcher: async () => json({}), analyse: async () => ({}) });
  const end = await s.searchAll([{ name: "x" }, { name: "y" }], async () => ({ error: "The engine is not reachable." }));
  assert.equal(end.phase, "failed"); assert.match(end.error, /not reachable/);
});
