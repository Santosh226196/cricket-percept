import test from "node:test";
import assert from "node:assert/strict";
import { drawLoop } from "../src/lib/drawLoop.js";

test("a 3D view draws only while it is on screen", () => {
  const saved = { raf: globalThis.requestAnimationFrame, caf: globalThis.cancelAnimationFrame, io: globalThis.IntersectionObserver };
  let queue = new Map(), id = 0, tell, drawn = 0, watching = true;
  globalThis.requestAnimationFrame = (f) => { queue.set(++id, f); return id; };
  globalThis.cancelAnimationFrame = (n) => queue.delete(n);
  globalThis.IntersectionObserver = class { constructor(f) { tell = (on) => f([{ isIntersecting: on }]); } observe() {} disconnect() { watching = false; } };
  const frame = () => { const now = queue; queue = new Map(); for (const f of now.values()) f(0); };
  try {
    const stop = drawLoop({}, () => { drawn++; });
    frame(); frame(); assert.equal(drawn, 2);
    tell(true); frame(); assert.equal(drawn, 3, "still one draw a frame");
    tell(false); frame(); frame(); assert.equal(drawn, 3, "scrolled away");
    tell(true); frame(); assert.equal(drawn, 4, "back again");
    stop(); frame(); tell(true); frame(); assert.equal(drawn, 4); assert.equal(watching, false);
  } finally {
    globalThis.requestAnimationFrame = saved.raf; globalThis.cancelAnimationFrame = saved.caf; globalThis.IntersectionObserver = saved.io;
  }
});
