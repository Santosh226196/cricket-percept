import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks, calibrateFromBatter, sideNetRebound } from "../src/lib/clipAnalysis.js";
import { groundDepth } from "../src/lib/pitch.js";
import { BALL_D, PITCH_M } from "../src/lib/cricketMath.js";

// Zoomed phone camera behind the bowler's stumps; the app's lens setting is 3x off.
const W = 720, H = 1280;
const TRUE = { f: 3400, height: 1.6, tiltDeg: 4, cx: W / 2, cy: H / 2, facing: -1, z0: PITCH_M + 4 };

function project({ x, y, z }, cam = TRUE) {
  const th = (cam.tiltDeg * Math.PI) / 180;
  const fwd = cam.facing * (z - cam.z0), dy = y - cam.height;
  const zc = fwd * Math.cos(th) - dy * Math.sin(th);
  const yc = fwd * Math.sin(th) + dy * Math.cos(th);
  const xc = x * cam.facing;
  return { u: cam.cx + (xc * cam.f) / zc, v: cam.cy - (yc * cam.f) / zc, d: (cam.f * BALL_D) / zc };
}

// Batter at the crease: feet on the ground 1 m in front of the stumps, 1.6 m tall.
function batterBox() {
  const feet = project({ x: 0.3, y: 0, z: 1 }), head = project({ x: 0.3, y: 1.6, z: 1 });
  return [feet.u - 40, head.v, feet.u + 40, feet.v];
}

// Shot-only track: ball rolling from the bat toward `deg` (hand-relative, right-hander),
// sizes the detector reports at this zoom: 2-9 px, jumping frame to frame.
function rollingShot(deg, speed = 11) {
  const a = (deg * Math.PI) / 180, sizes = [2.3, 6.1, 3.4, 8.8, 2.2, 5.6, 9.1, 3.3, 2.4, 7.2, 4.4, 2.2, 6.8, 3.1, 8.2, 2.5, 5.3, 3.9];
  return sizes.map((d, i) => {
    const s = 0.3 + speed * (i / 30);
    const p = project({ x: 0.4 + Math.sin(a) * s, y: BALL_D / 2, z: 1.3 + Math.cos(a) * s });
    return { t: 2 + i / 30, u: p.u, v: p.v, d };
  });
}

const players = { detector: "yolo", batter: batterBox(), swingCentre: "motion", swingT: 1.9, contact: null, batterTrack: [], swing: [] };

test("batter calibration recovers the zoom and tilt", () => {
  const c = calibrateFromBatter(players, { ...TRUE, f: 1068, tiltDeg: 10 }, H);
  assert.ok(c);
  assert.ok(Math.abs(c.f - TRUE.f) / TRUE.f < 0.08, `f ${c.f}`);
  assert.ok(Math.abs(c.tiltDeg - TRUE.tiltDeg) < 1.5, `tilt ${c.tiltDeg}`);
  assert.equal(calibrateFromBatter({ ...players, detector: "motion" }, TRUE, H), null);   // a motion box is not a whole batter
});

test("ground depth inverts the projection of a rolling ball", () => {
  const p = project({ x: 0, y: BALL_D / 2, z: 5 });
  const th = (TRUE.tiltDeg * Math.PI) / 180, fwd = TRUE.z0 - 5, dy = BALL_D / 2 - TRUE.height;
  const want = fwd * Math.cos(th) - dy * Math.sin(th);                                   // camera-axis depth
  const zc = groundDepth(p.v, TRUE);
  assert.ok(Math.abs(zc - want) < 0.02, `zc ${zc} want ${want}`);
  assert.equal(groundDepth(TRUE.cy - 400, TRUE), null);                                  // above the horizon
});

for (const deg of [-60, -35, 40]) {
  test(`tiny noisy ball rolling at ${deg}° reads within 10° of it`, () => {
    const res = { pts: rollingShot(deg), alternatives: [], width: W, height: H, players };
    const out = analyseClipTracks(res, { cam: { f: 1068, height: 1.6, tiltDeg: 6 }, cameraEnd: "bowler", side: "batting", hand: "right" });
    assert.ok(out.ok, out.reason);
    assert.equal(out.ball.shotDepth, "ground");
    assert.ok(Math.abs(out.ball.angleDeg - deg) <= 10, `angle ${out.ball.angleDeg}`);
    assert.equal(out.ball.angles.bat.plane, "Along the ground");
  });
}

// A ball rolling back across the batter: `startT` after the hit, from beside the batter.
function crossing(startT, hitT = 1.9) {
  const box = batterBox(), cu = (box[0] + box[2]) / 2;
  return Array.from({ length: 12 }, (_, i) => ({ t: hitT + startT + i / 30, u: cu - 50 + i * 22, v: box[3] - 5 + i * 1.5, x: 0, z: 0 }));
}

test("side-net rebound: late, beside the batter, moving back across → mirrored to the real shot side", () => {
  const box = batterBox();
  const ball = { contact: true, angleDeg: -32, path: crossing(0.43) };
  assert.equal(sideNetRebound(ball, 1.9, box), true);
  // the same path right after the hit is a real shot across the batter (a flick)
  assert.equal(sideNetRebound({ ...ball, path: crossing(0.05) }, 1.9, box), false);
  // a late ball far from the batter is not a rebound past the batter
  const far = crossing(0.43).map((p) => ({ ...p, u: p.u + 400 }));
  assert.equal(sideNetRebound({ ...ball, path: far }, 1.9, box), false);
});

test("clip with a side-net rebound reports the shot on the other side", () => {
  const box = batterBox(), cu = (box[0] + box[2]) / 2;
  // rebound rolling to the leg side of the screen, first seen 0.45 s after the hit
  const pts = [2.3, 6.1, 3.4, 8.8, 2.2, 5.6, 9.1, 3.3, 2.4, 7.2, 4.4, 2.2, 6.8, 3.1].map((d, i) => {
    const p = project({ x: 0.5 - 3.2 * (i / 30) * 1.2, y: BALL_D / 2, z: 1.6 + 4 * (i / 30) });
    return { t: 2.35 + i / 30, u: p.u, v: p.v, d };
  });
  assert.ok(Math.abs(pts[0].u - cu) < 150);
  const out = analyseClipTracks({ pts, alternatives: [], width: W, height: H, players },
    { cam: { f: 1068, height: 1.6, tiltDeg: 6 }, cameraEnd: "bowler", side: "batting", hand: "right" });
  assert.ok(out.ok, out.reason);
  assert.equal(out.ball.shotFrom, "net rebound");
  assert.ok(out.ball.angleDeg > 0, `angle ${out.ball.angleDeg}`);          // off side
  assert.equal(out.ball.angles.bat.shotSide, "off");
});

test("a delivery hidden from its shot by a gap is joined through the batter's swing", async () => {
  const { graftDelivery } = await import("../src/lib/clipAnalysis.js");
  // The delivery from a nets clip (world metres), seen from release to the batter.
  const del = [[1.6333, 0.66, 1.88, 16.61], [1.6667, 0.59, 1.84, 15.67], [1.7, 0.54, 1.72, 14.74], [1.7333, 0.5, 1.61, 13.81],
    [1.7667, 0.46, 1.49, 12.88], [1.8, 0.44, 1.37, 11.95], [1.8333, 0.42, 1.24, 11.02], [1.8667, 0.41, 1.1, 10.08],
    [1.9, 0.41, 0.95, 9.16], [1.9333, 0.42, 0.8, 8.23], [1.9667, 0.43, 0.66, 7.3], [2.0, 0.44, 0.48, 6.37]]
    .map(([t, x, y, z]) => ({ t, x, y, z }));
  const ball = { contact: true, angleDeg: 40, path: [{ t: 2.7, x: 0, y: 0, z: 1 }] };
  assert.equal(graftDelivery(ball, [del, ball.path], 2.1, { hand: "right", pitchLen: PITCH_M }), true);
  assert.ok(Math.abs(ball.lengthM - 4.2) < 1, `length ${ball.lengthM}`);
  assert.ok(ball.pace?.kmh > 85 && ball.pace.kmh < 115, `pace ${ball.pace?.kmh}`);
  assert.equal(ball.merge.via, "batter swing");
  // The shot starting before the swing is not this ball's shot.
  const early = { contact: true, angleDeg: 40, path: [{ t: 1.5, x: 0, y: 0, z: 1 }] };
  assert.equal(graftDelivery(early, [del], 2.1, { hand: "right", pitchLen: PITCH_M }), false);
});
