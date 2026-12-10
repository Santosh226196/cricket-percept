// A shot must leave from the batter. Field report: a pull to mid-wicket
// (Hatfield clip, camera behind the bowler) came out as "Mid-off" and "Point":
// the tracker never saw the ball and followed a speck in mid-frame while the
// bowler ran in. These are that clip's real engine tracks.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks, shotNotFromBatter } from "../src/lib/clipAnalysis.js";

const P = (rows) => rows.map(([t, u, v, d = 4]) => ({ t, u, v, d }));
const HATFIELD = {
  width: 1280, height: 720,
  pts: P([[0.24, 954, 459], [0.28, 750, 449], [0.32, 540, 434], [0.4, 86, 346]]),
  alternatives: [
    [[0.32, 738, 446], [0.36, 494, 540], [0.4, 256, 572], [0.44, 48, 562]],
    [[0.96, 958, 460], [1.0, 694, 500], [1.04, 414, 536], [1.08, 144, 534]],
    [[1.8, 690, 144], [1.84, 799, 220], [1.92, 1014, 398], [2.0, 1246, 592]],
    [[0.88, 552, 524], [0.92, 628, 442], [0.96, 718, 358], [1.04, 909, 165]],
    [[0.24, 752, 420], [0.28, 744, 416], [0.32, 732, 416], [0.4, 711, 394, 6], [0.44, 700, 384], [0.48, 693, 379], [0.56, 676, 378],
      [0.64, 668, 368, 6], [0.68, 662, 366], [0.76, 650, 363], [0.8, 642, 364], [0.84, 638, 359, 6], [0.88, 626, 359], [0.92, 614, 360],
      [1.0, 596, 358, 8], [1.08, 579, 345, 12], [1.12, 570, 350, 6], [1.2, 552, 346, 6], [1.24, 545, 342, 14], [1.28, 547, 351]],
  ].map((rows) => ({ pts: P(rows) })),
  players: { detector: "motion", batter: [236, 236, 346, 384], swingT: 0.2, swingCentre: "motion" },
};
const OPTS = { cam: { f: 1068, height: 1.6, tiltDeg: 5 }, cameraEnd: "front", side: "batting", hand: "right", pitchLen: 20.12, ropeM: 65, fieldKey: "club" };

test("field report: a track that never left the batter gives no shot (not 'Mid-off')", () => {
  const out = analyseClipTracks(HATFIELD, OPTS);
  assert.equal(out.ok, false, out.ok ? `read as ${out.ball.shot}` : "");
  assert.match(out.reason, /not seen coming off the bat/);
});

test("a shot that starts at the batter is kept", () => {
  const ball = { contact: true, path: [{ t: 1, u: 300, v: 330, y: 0.8 }, { t: 1.04, u: 360, v: 340, y: 1 }] };
  assert.equal(shotNotFromBatter(ball, [236, 236, 346, 384]), null);
  assert.equal(shotNotFromBatter(ball, null), null);
});

test("a shot far from the batter, or deep under the ground, is refused", () => {
  const far = { contact: true, path: [{ t: 1, u: 752, v: 420, y: 0.5 }, { t: 1.1, u: 700, v: 400, y: 0.5 }] };
  assert.equal(shotNotFromBatter(far, [236, 236, 346, 384]), "far");
  const under = { contact: true, path: [{ t: 1, u: 300, v: 330, y: 0.5 }, { t: 1.1, u: 320, v: 335, y: -2.4 }] };
  assert.equal(shotNotFromBatter(under, [236, 236, 346, 384]), "underground");
  assert.equal(shotNotFromBatter({ ...far, contact: false }, [236, 236, 346, 384]), null, "only shots are checked");
});
