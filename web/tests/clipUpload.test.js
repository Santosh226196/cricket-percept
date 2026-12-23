import test from "node:test";
import assert from "node:assert/strict";
import { analyseOnServer, detectPoseOnServer, predictShotOnServer, uploadClip } from "../src/lib/serverEngine.js";

const reply = (body, status = 200) => ({ ok: status < 400, status, json: async () => body });
const withFetch = async (fn, run) => {
  const real = globalThis.fetch, calls = [];
  globalThis.fetch = async (url, o = {}) => { calls.push({ url: String(url), body: o.body }); return fn(String(url), o); };
  try { await run(calls); } finally { globalThis.fetch = real; }
};

test("one video is uploaded once for analysis, marks and shot model", async () => {
  const blob = new Blob(["ball"], { type: "video/mp4" });
  await withFetch((url) => reply(url === "/clip" ? { ok: true, clip: "ab" } : { ok: true, frames: [] }), async (calls) => {
    await Promise.all([detectPoseOnServer(blob), predictShotOnServer(blob), analyseOnServer(blob, { startSeconds: 1, endSeconds: 2 })]);
    assert.equal(calls.filter((c) => c.body).length, 1);
    assert.ok(calls.filter((c) => c.url !== "/clip").every((c) => c.url.includes("clip=ab")));
  });
});

test("a service that forgot the clip, or never knew ids, still gets the video", async () => {
  const blob = new Blob(["ball"], { type: "video/mp4" });
  await withFetch((url) => (url === "/clip" ? reply({ clip: "ab" }) : url.includes("clip=ab") ? reply({ ok: false }, 409) : reply({ ok: true })), async (calls) => {
    assert.equal((await predictShotOnServer(blob)).ok, true);
    assert.equal(calls.at(-1).body, blob);
  });
  const other = new Blob(["old"], { type: "video/mp4" });
  await withFetch((url) => (url === "/clip" ? reply(null, 404) : reply({ ok: true })), async (calls) => {
    assert.equal((await predictShotOnServer(other)).ok, true);
    assert.equal(calls.at(-1).body, other);
    assert.equal(await uploadClip(null), null);
  });
});
