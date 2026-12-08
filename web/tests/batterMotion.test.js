import test from "node:test";
import assert from "node:assert/strict";
import { BALL_D } from "../src/lib/cricketMath.js";
import { camForEnd } from "../src/lib/cameraEnd.js";
import { batterMotion, footworkLabel, heightBand } from "../src/lib/batterMotion.js";

const BASE = { f: 1068, height: 1.6, tiltDeg: 5, cx: 640, cy: 360 };
const cam = camForEnd("bowler", BASE);
function project(p) {
  const th = (cam.tiltDeg * Math.PI) / 180, fwd = (p.z - cam.z0) * cam.facing, xc = p.x * cam.facing, dy = p.y - cam.height;
  const yc = dy * Math.cos(th) + fwd * Math.sin(th), zc = -dy * Math.sin(th) + fwd * Math.cos(th);
  return { t: p.t, u: cam.cx + (xc * cam.f) / zc, v: cam.cy - (yc * cam.f) / zc, d: (cam.f * BALL_D) / zc };
}
const box = (x, z, t) => {
  const l = project({ t, x: x + 0.3, y: 0, z }), r = project({ t, x: x - 0.3, y: 0, z }), top = project({ t, x, y: 1.6, z });
  return { t, box: [Math.min(l.u, r.u), top.v, Math.max(l.u, r.u), l.v] };
};

test("front-foot drive: batter steps 0.7 m forward and the bat swings to contact", () => {
  const contactT = 0.5;
  const batterTrack = Array.from({ length: 11 }, (_, i) => {
    const t = i * 0.05, f = Math.min(1, t / contactT);
    return box(-0.3, 0.9 + 0.7 * f, t);
  });
  // Bat from a high backlift down through the line to the ball at contact.
  const swing = Array.from({ length: 9 }, (_, i) => {
    const t = 0.3 + i * 0.025, f = (t - 0.3) / 0.2;
    return { ...project({ t, x: -0.2 + 0.5 * f, y: 1.5 - 0.8 * Math.min(1, f), z: 1.6 }), src: "motion" };
  });
  const ball = project({ t: contactT, x: 0.1, y: 0.7, z: 1.6 });
  const m = batterMotion({ batterTrack, swing }, { cam, pixelPts: [ball], contactT, hand: "right" });
  assert.ok(m, "motion expected");
  assert.ok(Math.abs(m.forwardM - 0.7) < 0.2, `forward ${m.forwardM}`);
  assert.match(m.footwork, /^Front foot/);
  assert.ok(Math.abs(m.atContact.z - 1.6) < 0.25, `contact z ${m.atContact.z}`);
  assert.ok(m.swing.length >= 6);
  assert.ok(m.backliftM > 0.5, `backlift ${m.backliftM}`);
  assert.ok(Math.abs(m.batKmh - 17) <= 4, `bat ${m.batKmh}`);   // 0.94 m in 0.2 s
  assert.equal(m.swingDir, "Across to off side");
});

test("no camera or nothing seen gives no motion instead of a guess", () => {
  assert.equal(batterMotion(null, { cam }), null);
  assert.equal(batterMotion({ batterTrack: [], swing: [] }, { cam }), null);
  assert.equal(batterMotion({ batterTrack: [box(0, 1, 0)] }, { cam: {} }), null);
});

test("labels for footwork and hit height", () => {
  assert.equal(footworkLabel(-0.4, 0), "Back foot");
  assert.equal(footworkLabel(1.5, 0), "Down the track");
  assert.equal(footworkLabel(0.05, 0.4), "Stayed in crease · across to off");
  assert.equal(heightBand(0.8), "Knee to waist");
  assert.equal(heightBand(1.4), "Chest to head");
});
