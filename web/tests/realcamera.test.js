// Shot direction against an INDEPENDENT camera model.
//
// The other direction tests project with the inverse of the app's own formula,
// so they cannot catch a wrong convention or a real-world setup the app does not
// assume. Here the ground truth is written in compass terms from scratch:
//   batter's stumps at the origin, bowler's stumps 20.12 m north, a right-hander
//   faces east in his stance, so his OFF side is EAST.
// The phone is a pinhole camera placed anywhere (behind either end, near or far,
// zoomed, off the pitch line). The app is never told where it is.
//
// Field reports this guards against: drives to mid-off read as mid-on, a shot to
// square leg read as cover — mostly when the ball is lost behind the batter at
// contact and the delivery and the shot become two separate tracks.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks } from "../src/lib/clipAnalysis.js";
import { broadcastChecks } from "../src/lib/broadcast.js";
import { focalFromFov } from "../src/lib/cricketMath.js";

const D = 0.072, G = 9.81, PL = 20.12;
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a); return a.map((v) => v / l); };

/** Phone camera in compass coordinates [east, north, up], aimed at the far stumps. */
function phone({ end = "bowler", back = 4, side = 0, h = 1.6, zoom = 1, W = 1280, H = 720 }) {
  const pos = end === "bowler" ? [side, PL + back, h] : [side, -back, h];
  const target = [0, end === "bowler" ? 0 : PL, 0.6];
  const fwd = unit(sub(target, pos)), right = unit(cross(fwd, [0, 0, 1])), up = cross(right, fwd);
  return { pos, fwd, right, up, f: focalFromFov(W, H) * zoom, W, H };
}
function shoot(cam, [e, n, u], t) {
  const r = sub([e, n, u], cam.pos), zc = dot(r, cam.fwd);
  return { t, u: cam.W / 2 + (cam.f * dot(r, cam.right)) / zc, v: cam.H / 2 - (cam.f * dot(r, cam.up)) / zc, d: (cam.f * D) / Math.hypot(...r) };
}
/** Delivery then a shot at `deg` (0 = back past the bowler, + = east = off side for a right-hander). */
function play(deg, fps) {
  const dt = 1 / fps, out = [], tb = 0.47, vy0 = (0.036 - 2.1 + 0.5 * G * tb * tb) / tb;
  for (let t = 0; t < tb; t += dt) out.push([0.3 - 0.2 * t / tb, PL - 1 - 30 * t, 2.1 + vy0 * t - 0.5 * G * t * t, t]);
  const vUp = -(vy0 - G * tb) * 0.5, tc = 0.14;
  for (let s = dt; s < tc; s += dt) out.push([0.1, 4.9 - 30 * s, 0.036 + vUp * s - 0.5 * G * s * s, tb + s]);
  const c = [0.1, 4.9 - 30 * tc, 0.036 + vUp * tc - 0.5 * G * tc * tc, tb + tc];
  out.push(c);
  const a = (deg * Math.PI) / 180, l = (10 * Math.PI) / 180;
  for (let s = dt; s < 0.7; s += dt) {
    const y = c[2] + 25 * Math.sin(l) * s - 0.5 * G * s * s;
    if (y < 0) break;
    out.push([c[0] + Math.sin(a) * 25 * Math.cos(l) * s, c[1] + Math.cos(a) * 25 * Math.cos(l) * s, y, c[3] + s]);
  }
  return { pts: out, contactT: c[3] };
}
function film(cam, pts, noise, seed) {
  let s = seed;
  const r = () => { s = (s * 16807) % 2147483647; return s / 2147483647 - 0.5; };
  return pts.map(([e, n, u, t]) => shoot(cam, [e, n, u], t))
    .filter((m) => m.u > 0 && m.u < cam.W && m.v > 0 && m.v < cam.H)
    .map((m) => ({ ...m, u: m.u + r(), v: m.v + r(), d: Math.max(2, m.d * (1 + 2 * noise * r())) }));
}
/** What the app does with a clip: the camera position is unknown to it. */
function analyse(setup, deg, { fps = 60, noise = 0.1, seed = 1, split = null, cameraEnd, hand = "right" } = {}) {
  const cam = phone(setup);
  const { pts, contactT } = play(deg, fps);
  const marks = film(cam, pts, noise, seed);
  let res = { pts: marks };
  if (split) {
    // Ball hidden behind the batter at contact: two tracks.
    const del = marks.filter((m) => m.t < contactT - 0.05), shot = marks.filter((m) => m.t > contactT + 0.03);
    res = split === "shot-only" ? { pts: shot } : split === "shot-first" ? { pts: shot, alternatives: [{ pts: del }] } : { pts: del, alternatives: [{ pts: shot }] };
  }
  const out = analyseClipTracks({ ...res, width: cam.W, height: cam.H },
    { cam: { f: focalFromFov(cam.W, cam.H), height: 1.6, tiltDeg: 5 }, side: "batting", hand, ...(cameraEnd ? { cameraEnd } : {}) });
  return out.ok && Number.isFinite(out.ball.angleDeg) ? out.ball : null;
}

const SETUPS = {
  "behind the bowler, 4 m": { back: 4 },
  "behind the bowler, 15 m": { back: 15 },
  "behind the bowler, 25 m, 2x zoom": { back: 25, zoom: 2 },
  "behind the bowler, 12 m back, 3 m off the line": { back: 12, side: 3 },
  "behind the batter, 4 m": { end: "batter", back: 4 },
  "behind the batter, 10 m": { end: "batter", back: 10 },
};
const SHOTS = { "mid-off": 20, "mid-on": -20, cover: 45, "square leg": -45, point: 70, "mid-wicket": -70 };

for (const [name, setup] of Object.entries(SETUPS)) {
  test(`continuous track, ${name}: every shot on its true side`, () => {
    for (const [shot, deg] of Object.entries(SHOTS)) for (const fps of [30, 60]) for (const seed of [1, 2]) {
      const b = analyse(setup, deg, { fps, seed });
      if (!b) continue;
      assert.equal(Math.sign(b.angleDeg), Math.sign(deg), `${shot} (${deg}°) at ${fps} fps read as ${b.shot} (${Math.round(b.angleDeg)}°)`);
      // The run projection is drawn on the same side as the shot.
      const proj = b.runDetail?.projection;
      assert.ok(proj, `${shot}: no run projection`);
      assert.equal(Math.sign(proj.landing.x), Math.sign(deg), `${shot}: projection on the wrong side`);
      assert.equal(proj.runs, b.runs);
    }
  });

  test(`ball lost at contact (two tracks), ${name}: never the wrong side on air`, () => {
    let wrong = 0, n = 0;
    for (const [shot, deg] of Object.entries(SHOTS)) for (const split of ["shot-first", "delivery-first"]) for (const seed of [1, 2]) {
      const b = analyse(setup, deg, { split, seed, noise: 0.12 });
      if (!b) continue;
      n++;
      if (Math.sign(b.angleDeg) !== Math.sign(deg)) {
        wrong++;
        assert.notEqual(broadcastChecks(b).status, "ready", `${shot} read as ${b.shot} and marked ready for air`);
      }
    }
    assert.ok(wrong <= Math.ceil(n * 0.05), `${wrong}/${n} shots on the wrong side`);
  });
}

test("field report: mid-off drive filmed from behind the bowler is never mid-on", () => {
  for (const split of [null, "shot-first", "delivery-first"]) for (const seed of [1, 2, 3]) for (const fps of [30, 60]) {
    const b = analyse({ back: 6 }, 18, { split, seed, fps });
    if (!b) continue;
    assert.ok(b.angleDeg > 0, `${split || "continuous"}: read as ${b.shot} (${Math.round(b.angleDeg)}°)`);
    assert.doesNotMatch(b.shot, /on|leg/i);
  }
});

test("field report: square-leg shot filmed from behind the bowler is never cover", () => {
  for (const split of [null, "shot-first", "delivery-first"]) for (const seed of [1, 2, 3]) for (const fps of [30, 60]) {
    const b = analyse({ back: 6 }, -45, { split, seed, fps });
    if (!b) continue;
    assert.ok(b.angleDeg < 0, `${split || "continuous"}: read as ${b.shot} (${Math.round(b.angleDeg)}°)`);
    assert.doesNotMatch(b.shot, /cover|off|point/i);
  }
});

test("delivery track that ends just after the bounce is not logged as a shot", () => {
  // The bounce used to be read as bat contact, and the ball carrying on to the
  // stumps became a shot "behind square leg" that out-voted the real drive.
  const cam = phone({ back: 4 });
  const { pts, contactT } = play(20, 30);
  const del = film(cam, pts, 0.1, 1).filter((m) => m.t < contactT - 0.05);
  const out = analyseClipTracks({ pts: del, width: cam.W, height: cam.H },
    { cam: { f: focalFromFov(cam.W, cam.H), height: 1.6, tiltDeg: 5 }, side: "batting", hand: "right" });
  if (out.ok) assert.notEqual(out.ball.contact, true, `delivery alone produced a shot: ${out.ball.shot}`);
});


test("field report: phone at the umpire's spot, delivery hidden by the bowler — mid-on is never mid-off", () => {
  // Only the shot is tracked. A drive coming back toward a camera behind the
  // bowler grows like a delivery filmed from behind the batter; it must not
  // decide the camera end and mirror the shot.
  for (const setup of [{ back: 1.5, W: 720, H: 1280 }, { back: 1.5 }, { back: 6, W: 720, H: 1280 }]) {
    for (const [deg, name] of [[-20, "mid-on"], [20, "mid-off"], [45, "cover"], [-45, "square leg"]]) for (const seed of [1, 2, 3, 4]) {
      const b = analyse(setup, deg, { split: "shot-only", seed, noise: 0.15 });
      if (!b) continue;
      assert.equal(Math.sign(b.angleDeg), Math.sign(deg), `${name} read as ${b.shot} (camera ${b.camera.end}/${b.camera.source})`);
      assert.notEqual(b.camera.source, "clip", "camera end must not be read from the shot");
    }
  }
});

/* Camera fixed in front of the batter (phone behind the bowler's stumps). */
test("fixed camera in front of the batter: mid-off stays mid-off and mid-on stays mid-on", () => {
  let n = 0;
  for (const setup of [{ back: 6 }, { back: 1.5, W: 720, H: 1280 }]) {
    for (const [deg, name] of [[18, "mid-off"], [-18, "mid-on"], [45, "cover"], [-45, "square leg"]]) {
      for (const split of [null, "shot-first", "delivery-first", "shot-only"]) for (const seed of [1, 2, 3]) for (const fps of [30, 60]) {
        const b = analyse(setup, deg, { split, seed, fps, cameraEnd: "front", noise: 0.12 });
        if (!b) continue;
        n++;
        assert.equal(b.camera.end, "bowler");
        assert.equal(b.camera.source, "fixed");
        assert.equal(Math.sign(b.angleDeg), Math.sign(deg), `${name} (${split || "continuous"}, seed ${seed}, ${fps} fps) read as ${b.shot} (${Math.round(b.angleDeg)}°)`);
        if (name === "mid-off") assert.doesNotMatch(b.shot, /on|leg/i);
        if (name === "mid-on") assert.doesNotMatch(b.shot, /off|cover|point/i);
      }
    }
  }
  assert.ok(n >= 40, `only ${n} shots analysed`);
});

test("fixed camera in front of a left-hander: off and leg follow the batter", () => {
  let n = 0;
  for (const [deg, name] of [[18, "mid-off"], [-18, "mid-on"]]) for (const seed of [1, 2, 3]) {
    // A left-hander's off side is the other way round on the ground.
    const b = analyse({ back: 6 }, -deg, { seed, cameraEnd: "front", hand: "left" });
    if (!b) continue;
    n++;
    assert.equal(Math.sign(b.angleDeg), Math.sign(deg), `LH ${name} read as ${b.shot} (${Math.round(b.angleDeg)}°)`);
  }
  assert.ok(n >= 4, `only ${n} left-hand shots analysed`);
});
