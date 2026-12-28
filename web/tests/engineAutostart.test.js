import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:net";
import { portInUse, skipReason } from "../engineAutostart.js";

test("the engine is started only when it is installed, wanted and not already there", () => {
  const ready = { installed: true, running: false };
  assert.equal(skipReason({}, ready), null);
  assert.match(skipReason({}, { ...ready, running: true }), /already running/);
  assert.match(skipReason({}, { ...ready, installed: false }), /run-service/);
  assert.match(skipReason({ SERVICE_URL: "http://x:1" }, ready), /http:\/\/x:1/);
  assert.match(skipReason({ ENGINE: "off" }, ready), /switched off/);
});
test("a listening port is noticed", async () => {
  const s = createServer().listen(0, "127.0.0.1"); await new Promise((r) => s.once("listening", r));
  const { port } = s.address();
  assert.equal(await portInUse(port, "127.0.0.1"), true);
  await new Promise((r) => s.close(r));
  assert.equal(await portInUse(port, "127.0.0.1"), false);
});
