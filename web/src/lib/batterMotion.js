// batterMotion.js — the batter's footwork and bat swing in ground metres.
//
// The Python engine reports the batter's box in every checked frame and the
// bat's position around contact (a detected bat, or the fastest-moving part of
// the batter). Here those pixels become metres on the pitch, in the same world
// as the ball (batter's stumps z = 0, +z toward the bowler, +x = a right-hander's
// off side), so the 3D ground can show footwork, swing and the hit together.
// Pure: no DOM, no React.
import { batSeen } from "./batFlow.js";
import { BALL_D, PITCH_M, toWorld } from "./cricketMath.js";
import { groundDepth } from "./pitch.js";

const STRIKER_Z = 1.0;           // the batter's usual distance in front of the stumps (m)
const PERSON_H = 1.6;            // a batter in stance, top of helmet to boots (m)
const r2 = (n) => (Number.isFinite(n) ? Math.round(n * 100) / 100 : null);
const relX = (x, hand) => (hand === "left" ? -x : x);   // world → hand-relative (+ off)
const median = (a) => { const s = [...a].sort((p, q) => p - q); return s.length ? s[Math.floor(s.length / 2)] : null; };

/** Height band of the ball when the bat met it. */
export function heightBand(y) {
  if (!Number.isFinite(y)) return null;
  if (y < 0.25) return "Ground level";
  if (y < 0.55) return "Below knee";
  if (y < 0.95) return "Knee to waist";
  if (y < 1.3) return "Waist to chest";
  if (y < 1.7) return "Chest to head";
  return "Above head";
}

/** Footwork label from the move between first sight and contact (hand-relative). */
export function footworkLabel(forwardM, acrossM) {
  if (!Number.isFinite(forwardM)) return null;
  if (forwardM > 1.2) return "Down the track";
  const side = Math.abs(acrossM) >= 0.3 ? (acrossM > 0 ? " · across to off" : " · to leg") : "";
  if (forwardM > 0.3) return `Front foot${side}`;
  if (forwardM < -0.2) return `Back foot${side}`;
  return side ? `Stayed in crease${side}` : "Stayed in crease";
}

/**
 * The stride, from the feet themselves: how far the foot nearer the camera moved along the
 * pitch from the stance to the hit. Read from the row of the picture the foot stands on, so a
 * crouch or a raised bat, which change the batter's height, do not look like a step.
 * @returns null when the feet were not traced at both moments, else { forwardM, acrossM, label }:
 *   label null when the move is within what this reading can be wrong by
 */
export function strideFromFeet(swing, cam, contactT, hand = "right") {
  const feet = (swing || []).map((p) => {
    const at = [15, 16].map((k) => p.joints?.[k]).filter((q) => Array.isArray(q) && q.every(Number.isFinite));
    if (at.length < 2) return null;
    // The pose model swaps left and right when the legs overlap: the lower foot is the nearer one either way.
    const front = at[0][1] >= at[1][1] ? at[0] : at[1], depth = groundDepth(front[1], cam);
    return depth ? { dt: p.t - contactT, depth, x: (((at[0][0] + at[1][0]) / 2 - cam.cx) * depth * (cam.facing ?? 1)) / cam.f } : null;
  }).filter(Boolean);
  const start = feet.filter((p) => p.dt >= -0.6 && p.dt <= -0.3), hit = feet.filter((p) => Math.abs(p.dt) <= 0.05);
  if (start.length < 4 || hit.length < 3) return null;
  const forwardM = median(start.map((p) => p.depth)) - median(hit.map((p) => p.depth));
  const acrossM = relX(median(hit.map((p) => p.x)) - median(start.map((p) => p.x)), hand);
  const label = forwardM >= 0.4 || forwardM <= -0.4 ? footworkLabel(forwardM, acrossM) : Math.abs(forwardM) <= 0.15 ? footworkLabel(0, acrossM) : null;
  return { forwardM, acrossM, label };
}

const nearest = (list, t, key = "t") => list.reduce((b, p) => (!b || Math.abs(p[key] - t) < Math.abs(b[key] - t) ? p : b), null);

/**
 * @param players  engine result: { batter, batterTrack:[{t,box}], swing:[{t,u,v,src}] }
 * @param opts     { cam (with f, cx, cy, tiltDeg, height, facing, z0), pixelPts, contactT, hand, pitchLen }
 * @returns compact, storable motion summary or null when nothing usable was seen.
 */
export function batterMotion(players, { cam, pixelPts = [], contactT = null, hand = "right", pitchLen = PITCH_M } = {}) {
  const track = (players?.batterTrack || []).filter((b) => Array.isArray(b?.box) && b.box[3] - b.box[1] > 8 && Number.isFinite(b.t));
  if (!cam || !Number.isFinite(cam.f) || (!track.length && !players?.swing?.length)) return null;
  const centreT = Number.isFinite(contactT) ? contactT
    : track.length ? track[Math.floor(track.length / 2)].t : players.swing[0].t;

  // Depth of the batter from the camera. Best: the ball's own size at contact
  // (it is at the bat). Fallback: the batter's height in pixels.
  const ballAt = pixelPts.filter((p) => p?.d > 0 && Number.isFinite(p.t));
  const bp = nearest(ballAt, centreT);
  const refBox = track.length ? nearest(track, centreT).box : players.batter;
  const refH = refBox ? refBox[3] - refBox[1] : null;
  // A motion-found batter box covers only the parts that moved (the bat and
  // arms, not a still body), so its height says little about distance.
  const motionBox = players?.detector === "motion";
  let zcRef = bp && Math.abs(bp.t - centreT) < 0.08 ? (cam.f * BALL_D) / bp.d : null;
  if (!(zcRef > 0.5) && refH > 0 && !motionBox) zcRef = (cam.f * PERSON_H) / refH;
  // The striker stands at the crease (about 1 m in front of the stumps): with
  // the camera's position known, that distance is the best prior, and it wins
  // over a size-based guess that disagrees with it by more than 40%.
  const striker = Number.isFinite(cam.z0) ? Math.abs(cam.z0 - STRIKER_Z) : null;
  if (striker > 1 && (!(zcRef > 0.5) || zcRef / striker > 1.4 || zcRef / striker < 0.6)) zcRef = striker;
  if (!(zcRef > 0.5)) return null;
  const world = (u, v, zc, t) => toWorld({ t, u, v, d: (cam.f * BALL_D) / zc }, cam);
  const onPitch = (p) => Number.isFinite(p.x) && Number.isFinite(p.z) && Math.abs(p.x) < 4 && p.z > -3 && p.z < Math.min(8, pitchLen / 2);

  // Footwork: the feet (bottom-centre of the box) on the ground, depth scaled
  // by the box height against the reference frame. Limited to ±35% so a raised
  // bat or a crouch cannot throw the batter metres away.
  const heightsPx = track.map((b) => b.box[3] - b.box[1]).filter((h) => h > 0);
  const medH = median(heightsPx) || refH || 0;
  const stableTrack = track.filter((b) => {
    const h = b.box[3] - b.box[1];
    if (!(h > 0) || !(medH > 0)) return true;
    return h >= medH * 0.72 && h <= medH * 1.45; // drop partial/noisy boxes (bat-only/torso jumps)
  });
  // zcRef is the depth at contact (ball size or the contact-time box), so box
  // heights scale against the contact-time box, not the clip median: the
  // median frame is mid-stride and would shift every position by the stride.
  const scaleH = refH > 0 ? refH : medH;
  let path = stableTrack.map((b) => {
    const h = b.box[3] - b.box[1];
    const k = scaleH > 0 && !motionBox ? Math.max(0.75, Math.min(1.35, scaleH / h)) : 1;
    const p = world((b.box[0] + b.box[2]) / 2, b.box[3], zcRef * k, b.t);
    return { t: b.t, x: p.x, z: p.z };
  }).filter(onPitch);
  if (path.length >= 3) {                     // short median: box jitter is not footwork
    path = path.map((p, i) => {
      const w = path.slice(Math.max(0, i - 1), i + 2);
      return { t: p.t, x: median(w.map((q) => q.x)), z: median(w.map((q) => q.z)) };
    });
  }
  // Use full selected-window track: baseline = median of early stable frames,
  // contact = median of frames near contact/impact time. This avoids using a
  // noisy first frame or a wrong early "motion peak" as the contact point.
  const early = path.slice(0, Math.max(3, Math.floor(path.length * 0.25)));
  // Frames right at contact first: a ±0.35 s window takes in the stride itself
  // and reads a 0.7 m step as ~0.4 m. The wide window is only a fallback.
  const nearContact = path.filter((p) => Math.abs(p.t - centreT) <= 0.12);
  const contactWin = nearContact.length >= 2 ? nearContact : path.filter((p) => Math.abs(p.t - centreT) <= 0.35);
  const lateWin = contactWin.length >= 2 ? contactWin : path.slice(-Math.max(3, Math.floor(path.length * 0.2)));
  const medPoint = (arr) => arr.length ? { t: median(arr.map((p) => p.t)), x: median(arr.map((p) => p.x)), z: median(arr.map((p) => p.z)) } : null;
  const before = path.filter((p) => p.t <= centreT + 0.02);
  const start = medPoint(early) || before[0] || path[0] || null;
  const atContact = medPoint(lateWin) || (path.length ? nearest(path, centreT) : null);
  // Traced ankles say more than the box round the whole batter. A step they cannot settle stays unknown.
  const traced = (players?.swing || []).some((p) => p.joints?.[15] && p.joints?.[16]);
  const stride = traced && cam.height > 0 && Number.isFinite(cam.tiltDeg) ? strideFromFeet(players.swing, cam, centreT, hand) : null;
  const forwardM = stride ? stride.forwardM : start && atContact ? atContact.z - start.z : null;
  const acrossM = stride ? stride.acrossM : start && atContact ? relX(atContact.x - start.x, hand) : null;
  // Footwork reliability gate: unstable/partial boxes (bat swing inflates box) make
  // footwork direction unreliable. Prefer "unknown" over a wrong label.
  const boxWs = stableTrack.map((b) => b.box[2] - b.box[0]);
  const boxHs = stableTrack.map((b) => b.box[3] - b.box[1]);
  const medW = median(boxWs) || 0;
  const medH2 = median(boxHs) || 0;
  const wVar = medW > 0 ? (Math.max(...boxWs) - Math.min(...boxWs)) / medW : 1;
  const hVar = medH2 > 0 ? (Math.max(...boxHs) - Math.min(...boxHs)) / medH2 : 1;
  const enough = stableTrack.length >= 8 && early.length >= 3 && lateWin.length >= 2;
  const disp = Math.hypot(forwardM || 0, acrossM || 0);
  const edgeClipped = stableTrack.some((b) => b.box[0] <= 4 || b.box[1] <= 4 || b.box[2] >= 2 * cam.cx - 4 || b.box[3] >= 2 * cam.cy - 4);
  const tall = 2 * Math.max(cam.cx, cam.cy);                                 // limits hold at any video size
  const largeClose = medH2 > 0.235 * tall || (medW > 0.094 * tall && medH2 > 0.156 * tall);
  const backCameraCloseBatter = edgeClipped || largeClose;
  const footworkReliable = traced ? Boolean(stride?.label) : enough && !motionBox && wVar < 0.45 && hVar < 0.35 && !backCameraCloseBatter && (disp >= 0.18 || stableTrack.length >= 12);
  const footworkLabelSafe = !footworkReliable ? null : stride ? stride.label : footworkLabel(forwardM, acrossM);

  // Bat swing at the batter's depth.
  const raw = (players?.swing || [])
    .filter((s) => batSeen(s) && Number.isFinite(s.u) && Number.isFinite(s.v) && Number.isFinite(s.t))
    .map((s) => { const p = world(s.u, s.v, zcRef, s.t); return { t: s.t, x: p.x, y: p.y, z: p.z, u: s.u, v: s.v, src: s.src }; });
  // Scale. A model-found batter box spans the whole batter (helmet to boots),
  // so the batter is the ruler: PERSON_H metres = the box height in pixels, and
  // heights are measured up from the box bottom (the feet). That needs neither
  // the camera tilt nor its zoom, which a phone clip rarely matches.
  // Otherwise heights use the camera; with an implausible tilt they are taken
  // relative to the lowest bat position (about knee height).
  const ruler = !motionBox && track.length >= 3 && refH > 0;
  const plausible = raw.every((p) => p.y > -0.3 && p.y < 2.8);
  const vLow = Math.max(...raw.map((p) => p.v));
  let heights = plausible ? "camera" : "relative";
  let swing;
  if (ruler) {
    heights = "batter";
    swing = raw.map((p) => {
      const b = nearest(track, p.t).box;
      const pxm = (b[3] - b[1]) / PERSON_H;                    // pixels per metre at the batter
      const cu = (b[0] + b[2]) / 2;
      const feet = world(cu, b[3], zcRef, p.t);
      const side = world(cu + pxm, b[3], zcRef, p.t);           // one metre to the side, in world axes
      const ex = side.x - feet.x, ez = side.z - feet.z, en = Math.hypot(ex, ez) || 1;
      const off = (p.u - cu) / pxm;
      return { t: p.t, x: feet.x + (ex / en) * off, y: (b[3] - p.v) / pxm, z: feet.z + (ez / en) * off, src: p.src };
    });
  } else {
    swing = raw.map((p) => ({ t: p.t, x: p.x, y: plausible ? p.y : 0.35 + ((vLow - p.v) * zcRef) / cam.f, z: p.z, src: p.src }));
  }
  swing = swing.filter((p) => onPitch(p) && p.y > -0.3 && p.y < 3.2);
  // Swing speed: fastest move in the 0.25 s up to contact, frame to frame and
  // only between positions from the same source (a detected bat box and a
  // motion centroid are different points on the bat: a jump between them is
  // not speed). Detected-bat positions are used when there are enough.
  // Pose points (mid-bat from the batter's wrists) beat bat boxes, which beat motion.
  const poseN = swing.filter((p) => p.src === "pose" && p.t <= centreT + 0.05 && p.t >= centreT - 0.3).length;
  const modelPts = swing.filter((p) => p.src === (poseN >= 3 ? "pose" : "model"));
  const speedPts = modelPts.filter((p) => p.t <= centreT + 0.05 && p.t >= centreT - 0.3).length >= 3 ? modelPts : swing;
  let batMs = null;
  const down = speedPts.filter((p) => p.t <= centreT + 0.05 && p.t >= centreT - 0.3);
  for (let i = 1; i < down.length; i++) {
    const dt = down[i].t - down[i - 1].t;
    if (dt <= 0 || dt > 0.1 || down[i].src !== down[i - 1].src) continue;
    const v = Math.hypot(down[i].x - down[i - 1].x, down[i].y - down[i - 1].y, down[i].z - down[i - 1].z) / dt;
    if (v < 45 && (batMs == null || v > batMs)) batMs = v;          // > 160 km/h is noise
  }
  const s0 = swing[0], s1 = swing[swing.length - 1];
  const backliftM = swing.length >= 2 ? Math.max(...swing.filter((p) => p.t <= centreT).map((p) => p.y), s0.y) - (nearest(swing, centreT)?.y ?? s1.y) : null;
  const sweepX = swing.length >= 2 ? relX(s1.x - s0.x, hand) : null;
  const swingDir = !Number.isFinite(sweepX) ? null
    : Math.abs(sweepX) < 0.25 ? "Straight bat" : sweepX > 0 ? "Across to off side" : "Across to leg side";
  const pose = swing.filter((p) => p.src === "pose").length >= 3;
  const model = pose || swing.some((p) => p.src === "model");
  const confidence = swing.length >= 6 && model ? "High" : swing.length >= 5 || path.length >= 6 ? "Medium" : "Low";

  if (!path.length && !swing.length) return null;
  const pt = (p) => ({ t: r2(p.t), x: r2(p.x), z: r2(p.z) });
  return {
    track: path.slice(-30).map(pt),
    start: start ? pt(start) : null,
    atContact: atContact ? pt(atContact) : null,
    forwardM: r2(forwardM),
    acrossM: r2(acrossM),
    footwork: footworkLabelSafe,
    footworkReliable,
    footworkReason: footworkReliable ? null : traced ? (stride ? 'step too small to be sure of' : 'feet not seen at both moments') : (motionBox ? 'motion-only batter box' : !enough ? 'insufficient stable batter track' : wVar >= 0.9 ? 'batter box size unstable' : 'movement too small to classify'),
    swing: swing.slice(-30).map((p) => ({ t: r2(p.t), x: r2(p.x), y: r2(p.y), z: r2(p.z) })),
    batKmh: Number.isFinite(batMs) && batMs > 3 ? Math.round(batMs * 3.6) : null,
    swingDir,
    backliftM: r2(backliftM),
    src: pose ? "wrists + bat" : model ? "bat model" : swing.length ? "motion" : null,
    heights,
    contactT: Number.isFinite(centreT) ? Math.round(centreT * 1000) / 1000 : null,
    confidence,
  };
}
