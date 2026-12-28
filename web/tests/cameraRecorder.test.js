import test from "node:test";
import assert from "node:assert/strict";
import { cameraProblem, cameraQuality, makeRecorder, realDuration, recordBits } from "../src/lib/cameraRecorder.js";

const stream = (s) => ({ getVideoTracks: () => [{ getSettings: () => s }] });

test("a full HD 60 fps camera is recorded with enough bits for the ball", () => {
  assert.ok(recordBits({ width: 1920, height: 1080, frameRate: 60 }) >= 14e6);
  assert.equal(recordBits({ width: 320, height: 240, frameRate: 10 }), 4e6);
  assert.equal(recordBits({ width: 3840, height: 2160, frameRate: 60 }), 20e6);
  assert.ok(Number.isFinite(recordBits({})));
});

test("the recorder uses the first type the browser knows and never fails on a refused option", () => {
  class R {
    static isTypeSupported(t) { return t.startsWith("video/webm;codecs=vp8"); }
    constructor(s, o) { this.o = o; }
  }
  assert.equal(makeRecorder(stream({}), R).o.mimeType, "video/webm;codecs=vp8");
  class Fussy extends R { constructor(s, o) { if (o) throw new Error("no"); super(s, o); } }
  assert.equal(makeRecorder(stream({}), Fussy).o, undefined);
});

test("a weak camera is named as weak, a good one is not", () => {
  assert.equal(cameraQuality(stream({ width: 1920, height: 1080, frameRate: 60 })).weak, null);
  assert.match(cameraQuality(stream({ width: 640, height: 480, frameRate: 30 })).weak, /small.*50 frames/);
  assert.equal(cameraQuality(null), null);
});

test("a recording without a duration is read to its end once, then rewound", async () => {
  const v = Object.assign(new EventTarget(), { duration: Infinity });
  let at = 0;
  Object.defineProperty(v, "currentTime", { get: () => at, set: (x) => { at = x; if (x > 1e6) { v.duration = 6.1; v.dispatchEvent(new Event("durationchange")); } } });
  assert.equal(await realDuration(v), 6.1);
  assert.equal(at, 0);
  const dead = Object.assign(new EventTarget(), { duration: Infinity, currentTime: 0 });
  assert.equal(await realDuration(dead, { timeoutMs: 20 }), 0);
});

test("a refused camera says who refused it and what to do", () => {
  const say = (name, message = "", agent = "Chrome/156") => cameraProblem({ name, message }, { agent, address: "http://localhost:3000" });
  assert.match(say("NotAllowedError", "Permission denied", "Claude/19.5 Chrome/156"), /Open http:\/\/localhost:3000 in Chrome or Safari/);
  assert.match(say("NotAllowedError", "Permission denied"), /beside the web address/);
  assert.match(say("NotAllowedError", "Permission denied by system"), /system settings/);
  assert.match(say("NotAllowedError", "Permission dismissed"), /choose Allow/);
  assert.match(say("NotFoundError"), /No camera/);
  assert.match(say("NotReadableError"), /in use/);
  assert.match(cameraProblem(undefined, { agent: "" }), /did not open/);
});
