// oneBatter.js — the marks on the video name the same batter as the result.
// Pure: no DOM, no React.
//
// Two readings look for the batter. The overlay's own goes frame by frame and
// can take a tree, the keeper or the bowler. The analysis follows the ball to
// the person who played it. Where the analysis is sure of its batter, the
// overlay takes that one.

const iou = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h);
};
const SAME = 0.3;          // two boxes of one person overlap at least this much
const NEAR_S = 0.06;       // the batter's box is known this close to a followed frame

const boxAt = (track, t) => {
  let i = 0;
  while (i < track.length && track[i].t < t) i++;
  const a = track[i - 1], b = track[i];
  if (a && b && b.t - a.t <= 0.25) {
    const k = (t - a.t) / (b.t - a.t);
    return a.box.map((v, j) => v + (b.box[j] - v) * k);
  }
  const near = [a, b].filter(Boolean).sort((p, q) => Math.abs(p.t - t) - Math.abs(q.t - t))[0];
  return near && Math.abs(near.t - t) <= NEAR_S ? near.box : null;
};

/**
 * @param vision  the overlay's reading: { frames: [{ t, people }], roleTracks }
 * @param players the analysis's batter: { batterTrack: [{ t, box }], swing: [{ t, joints }] }
 * @returns `vision` itself when there is nothing to put right, else a copy.
 */
export function oneBatter(vision, players) {
  const track = (players?.batterTrack || []).filter((p) => Number.isFinite(p?.t) && p.box?.length === 4);
  if (!Array.isArray(vision?.frames) || track.length < 3 || players.batterUnreliable) return vision;
  const swing = (players.swing || []).filter((s) => Array.isArray(s.joints));
  const isBatter = (p) => p.role === "batsman";
  const told = vision.frames.map((f) => ({ box: boxAt(track, f.t), own: (f.people || []).find(isBatter) }));
  const both = told.filter((x) => x.box && x.own);
  // The overlay followed somebody else: its batter is wrong in the other frames too.
  const other = both.length > 0 && both.filter((x) => iou(x.box, x.own.box) > SAME).length < both.length / 2;
  let changed = false;
  const frames = vision.frames.map((f, i) => {
    const { box, own } = told[i], people = f.people || [];
    if (!box) {
      if (!own || !other) return f;
      changed = true;
      return { ...f, people: people.filter((p) => !isBatter(p)) };
    }
    if (own && iou(box, own.box) > SAME) return f;
    changed = true;
    const pose = swing.reduce((b, s) => (!b || Math.abs(s.t - f.t) < Math.abs(b.t - f.t) ? s : b), null);
    const joints = pose && Math.abs(pose.t - f.t) <= 0.03 ? pose.joints : [];
    // Nobody is both batter and bowler: the box standing on the batter goes.
    return { ...f, people: [...people.filter((p) => !isBatter(p) && !(p.box && iou(box, p.box) > SAME)),
      { role: "batsman", box, score: 0, keypoints: joints.map((j) => (j ? [j[0], j[1], 1] : [0, 0, 0])), source: "analysis" }] };
  });
  if (!changed) return vision;
  const roles = Object.fromEntries(Object.entries(vision.roleTracks || {}).filter(([, r]) => r !== "batsman"));
  return { ...vision, frames, roleTracks: { ...roles, analysis: "batsman" } };
}
