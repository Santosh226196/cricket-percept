// clipAnalysis.js — pixel tracks of one clip in, one validated ball out.
// The app and the tests run this same function, so every fallback and every
// validation rule here is covered. Pure: no DOM, no React.
import { PITCH_M } from "./cricketMath.js";
import { regionForAngle, trackToWorld } from "./pitch.js";
import { analyseTracks } from "./delivery.js";
import { estimateRuns } from "./match.js";
import { camForEnd, detectCameraEnd, resolveCameraEnd } from "./cameraEnd.js";
import { cleanPixelTrack, contactTimeOf, stitchTracks } from "./trackGuard.js";
import { batterMotion } from "./batterMotion.js";
import { calibForClip } from "./stumpCalib.js";
import { gravityTrack } from "./gravityFit.js";
import { shortShot } from "./shortShot.js";
import { applyShotDirection } from "./shotFix.js";

// Bat contact happens at the striker (z ≈ 0–3 m). A shot that starts on the
// bowler's half means the clip was reconstructed from the wrong camera end.
const contactAtWrongEnd = (ball, pitchLen) => {
  if (!ball?.contact) return false;
  const s = ball.shotResult?.path?.[0] ?? ball.path?.[0];
  return Boolean(s && Number.isFinite(s.z) && s.z > pitchLen * 0.5);
};

const headingWrong = (ball) => Boolean(ball?.flight?.issues?.some((i) => i.id === "heading" && i.level === "error"));

/**
 * Net practice: the tracker often first sees the ball after it has struck a
 * side net and come back across the pitch. Then the tracked path is the
 * rebound, not the shot. Recognised in the image, where it needs no depth:
 * the tracked ball appears long after the hit (≥ 0.3 s: any real shot is
 * metres away by then) yet still beside the batter, moving sideways back
 * across the batter's line.
 * @param ball   analysed ball (path: post-contact points carrying pixel u, v)
 * @param batter batter box [x1, y1, x2, y2] in the same pixels
 * @returns true when the ball's flight is a rebound off a side net.
 */
export function sideNetRebound(ball, hitT, batter) {
  const post = (ball?.path || []).filter((p) => [p.t, p.u, p.v].every(Number.isFinite));
  if (!ball?.contact || !Number.isFinite(ball.angleDeg) || !Number.isFinite(hitT) || !batter || post.length < 5) return false;
  const p0 = post[0];
  const bw = batter[2] - batter[0], bh = batter[3] - batter[1], cu = (batter[0] + batter[2]) / 2;
  if (p0.t - hitT < 0.3) return false;
  const rel = p0.u - cu;
  const beside = Math.abs(rel) < bw * 1.5 && p0.v > batter[1] && p0.v < batter[3] + bh;
  const k = Math.min(post.length - 1, 6);
  const du = post[k].u - p0.u, dv = post[k].v - p0.v;
  const sideways = Math.abs(du) > Math.abs(dv) && Math.abs(du) > bw * 0.5;
  return beside && sideways && (rel * du < 0 || Math.abs(rel) < bw * 0.25);
}

/**
 * Was this "shot" ever the ball leaving the bat? A shot starts at the batter.
 * The tracker sometimes follows something else entirely (a speck on the
 * bowler's shirt, a bird, a car behind the ground) and the direction read
 * from it is pure noise, however confident it looks. Two checks:
 *  - in the image: the first tracked point after the hit is next to the
 *    batter's box (when the engine found the batter);
 *  - in the world: the flight never goes far (1.5 m) below the ground.
 * @returns null when the shot is believable, else a short reason
 */
export function shotNotFromBatter(ball, batter = null) {
  const post = (ball?.path || []).filter((p) => Number.isFinite(p.t));
  if (!ball?.contact || post.length < 2) return null;
  if (Array.isArray(batter) && batter.length === 4 && batter.every(Number.isFinite)) {
    const p0 = post.find((p) => Number.isFinite(p.u) && Number.isFinite(p.v));
    const bw = batter[2] - batter[0], bh = batter[3] - batter[1];
    if (p0 && bw > 0 && bh > 0) {
      const padX = Math.max(1.5 * bw, 40), padY = Math.max(0.8 * bh, 30);
      const near = p0.u > batter[0] - padX && p0.u < batter[2] + padX && p0.v > batter[1] - padY && p0.v < batter[3] + padY;
      if (!near) return "far";
    }
  }
  const lowest = Math.min(...post.map((p) => (Number.isFinite(p.y) ? p.y : 0)));
  // Depth from a phone is rough: a real ground shot can read ~0.8 m low. Only
  // a flight far below the ground is refused.
  if (lowest < -1.5) return "underground";
  return null;
}

/** The shot that made a side-net rebound: the net reverses only the sideways travel. */
function mirrorShot(ball) {
  const flip = (side) => (side === "off" ? "leg" : side === "leg" ? "off" : side);
  const deg = -ball.angleDeg, region = regionForAngle(deg);
  ball.angleDeg = deg;
  ball.shot = region;
  ball.shotFrom = "net rebound";
  if (ball.angles?.bat) ball.angles.bat = { ...ball.angles.bat, shotDeg: Math.round(deg * 10) / 10, region, shotSide: flip(ball.angles.bat.shotSide) };
  if (ball.shotResult?.direction) ball.shotResult = { ...ball.shotResult, direction: { ...ball.shotResult.direction, angleDeg: deg, region, side: flip(ball.shotResult.direction.side) } };
  if (ball.landing) ball.landing = { ...ball.landing, x: -ball.landing.x };
  // Re-run the run prediction along the corrected direction.
  const L = ball.shotResult?.launch;
  if (L && ball.runDetail?.projection) {
    ball.shotResult = { ...ball.shotResult, launch: { ...L, x: -L.x, vx: -L.vx } };
    const { fieldKey, level, ropeM, pitchLen } = ball.runDetail.projection;
    ball.runDetail = estimateRuns(ball.shotResult, { hand: ball.hand, fieldKey, level, ropeM, pitchLen });
    ball.runs = ball.batterRuns = ball.runDetail.runs;
    ball.dot = ball.runs === 0;
  }
  // A ball rolling back off a net says nothing about how high the shot went.
  if (ball.angles?.bat) ball.angles.bat = { ...ball.angles.bat, launchDeg: null, plane: null, maxHeightM: null, hangS: null };
}

const DELIVERY_KEYS = ["flight", "lengthM", "lengthZone", "line", "lineSide", "movement", "moveCm", "swingKind", "bounce", "pace", "bowlReport"];

/**
 * The delivery read from its own track, joined to a shot seen only later.
 * The engine refuses to glue a delivery and a shot across a gap (they may be
 * two balls), but the batter's swing is a witness: when the swing falls after
 * the delivery ends and before the shot track starts, both are the same ball
 * (the bowler or the bat hid it in between, or it was caught off a net).
 * Returns true when delivery data was added to `ball`.
 */
export function graftDelivery(ball, worlds, hitT, opts) {
  if (!ball?.contact || Number.isFinite(ball.lengthM) || !Number.isFinite(hitT)) return false;
  const shotStart = (ball.path || []).find((p) => Number.isFinite(p.t))?.t;
  if (!Number.isFinite(shotStart) || shotStart < hitT - 0.05) return false;
  const before = (worlds || []).filter((w) => w.length >= 6 && w[w.length - 1].t <= hitT + 0.15 && w[w.length - 1].t >= hitT - 0.6);
  if (!before.length) return false;
  const r = analyseTracks(before, { ...opts, side: "bowling" });
  if (!r.ok || !Number.isFinite(r.ball.lengthM) || !r.ball.flight?.ok) return false;
  for (const k of DELIVERY_KEYS) if (r.ball[k] !== undefined) ball[k] = r.ball[k];
  if (!ball.pace && Number.isFinite(r.ball.speed)) ball.pace = { kmh: r.ball.speed };
  ball.angles = { ...(ball.angles || {}), bowl: r.ball.angles?.bowl ?? null };
  ball.bowlReport = ball.bowlReport || r.ball.report;
  const end = before.map((w) => w[w.length - 1].t).sort((a, b) => b - a)[0];
  ball.merge = { gapS: Math.round((shotStart - end) * 100) / 100, via: "batter swing" };
  delete ball.mergeRejected;
  return true;
}

const PERSON_H = 1.6;     // batter in stance, helmet to boots (m), as batterMotion.js
const STRIKER_Z = 1.0;    // the striker's usual distance in front of the stumps (m)

/**
 * Camera zoom and tilt from the batter. A person model gives the batter's
 * whole height in pixels; the striker stands at the crease, a known distance
 * from a camera at either end. So pixels-per-metre at the batter gives the
 * focal length, and the batter's feet (on the ground) with the camera height
 * give the horizon, hence the tilt. Phone clips rarely match the default lens
 * setting (a zoomed video can be 3x off), and ball size alone cannot fix it.
 */
export function calibrateFromBatter(players, camC, height) {
  const b = players?.batter;
  if (!b || !(players.detector === "yolo" || players.detector === "hog")) return null;
  const hPx = b[3] - b[1];
  if (!(hPx > height * 0.03 && hPx < height * 0.7) || !Number.isFinite(camC.z0)) return null;
  const zb = Math.abs(camC.z0 - STRIKER_Z);
  const pxm = hPx / PERSON_H;
  const f = zb * pxm;
  const horizon = b[3] - pxm * (camC.height ?? 1.6);
  const tiltDeg = (Math.atan((camC.cy - horizon) / f) * 180) / Math.PI;
  if (!(f > 200 && f < 30000) || !(tiltDeg > -10 && tiltDeg < 45)) return null;
  return { ...camC, f, tiltDeg, calibrated: "batter" };
}

/** Ball size is no use for depth: tiny, or jumping more than 3x within the track. */
function sizeUnreliable(pts) {
  const ds = pts.map((p) => p.d).filter((d) => d > 0).sort((a, b) => a - b);
  if (ds.length < 4) return true;
  const q = (k) => ds[Math.floor((ds.length - 1) * k)];
  return q(0.5) < 4 || q(0.9) / q(0.1) > 3;
}

function runEnd(end, tracks, cam, pitchLen, opts, calib = null) {
  const camC0 = camForEnd(end, cam, pitchLen);
  const camC = camC0.calibrated === "stumps" ? camC0
    : (calib && calibrateFromBatter(calib.players, camC0, calib.height)) || camC0;
  const worlds = tracks.map((pts) => trackToWorld(pts, camC)).filter((wl) => wl.length >= 4);
  let run = { end, worlds, cam: camC, result: analyseTracks(worlds, { ...opts, pitchLen }) };
  // Measured stumps: depth from gravity (gravityFit.js) instead of from the
  // size of a ball a few pixels wide. Size depth is kept when it reads a sane
  // delivery; gravity takes over when it found nothing, no bounce, or a "hit"
  // before the ball had even bounced (it latched onto the wrong piece).
  if (camC.calibrated === "stumps") {
    // Every track: in a long clip the delivery is often not the longest one.
    for (const pts of [...tracks].sort((a, b) => b.length - a.length).slice(0, 8)) {
      const g = gravityTrack(pts, camC, { pitchLen });
      if (!g.ok) continue;
      const sb = run.result.ok ? run.result.ball : null;
      const sizeWrong = !sb || !Number.isFinite(sb.lengthM)
        || (sb.contact && Number.isFinite(contactTimeOf(sb).t) && contactTimeOf(sb).t < g.bounce.t);
      if (!sizeWrong) break;
      const gw = g.world.filter((p) => p.part !== "contact");
      const gr = analyseTracks([gw], { ...opts, pitchLen });
      if (gr.ok && Number.isFinite(gr.ball.lengthM)) {
        gr.ball.depthFrom = "gravity";
        gr.ball.gravityFit = { bounce: g.bounce, contactT: g.contactT, parts: g.parts };
        return { end, worlds: [gw], cam: camC, result: gr };
      }
    }
  }
  // A low shot of a ball too small to size: place it on the ground plane from
  // the hit on. Size-depth noise otherwise swings the direction toward the
  // camera (a square shot reads as nearly straight). Needs the calibrated camera.
  const ball = run.result.ok ? run.result.ball : null;
  // With measured stumps the ground plane is exact, so the tracked bat contact
  // is enough when the engine read no swing.
  const hitT = Number.isFinite(calib?.hitT) ? calib.hitT
    : camC.calibrated === "stumps" && ball?.contact ? contactTimeOf(ball).t : null;
  // Tried for a low shot, or when the size-based reading found nothing at all.
  const lowShot = ball ? ball.contact && !((ball.angles?.bat?.launchDeg ?? 0) > 18 || (ball.angles?.bat?.maxHeightM ?? 0) > 2.5) : true;
  if (camC.calibrated && Number.isFinite(hitT) && lowShot) {
    const after = tracks.flat().filter((p) => p.t >= hitT);
    if (after.length >= 5 && sizeUnreliable(after)) {
      const gw = tracks.map((pts) => trackToWorld(pts, camC, { groundFrom: hitT })).filter((wl) => wl.length >= 4);
      const gr = analyseTracks(gw, { ...opts, pitchLen });
      if (gr.ok && gr.ball.contact && Number.isFinite(gr.ball.angleDeg)) {
        gr.ball.shotDepth = "ground";
        // On the ground plane the ball has no height to read: launch is level,
        // and the height at the hit is unknown (not the ground it was placed on).
        const bat = gr.ball.angles?.bat;
        if (bat) gr.ball.angles.bat = { ...bat, launchDeg: 0, plane: "Along the ground", maxHeightM: null, contactHeightM: null, contactBand: null };
        run = { end, worlds: gw, cam: camC, result: gr };
      }
    }
  }
  return run;
}

/**
 * @param res      { pts, alternatives:[{pts}], width, height } from either engine
 * @param opts     { cam, cameraEnd:"auto"|"bowler"|"batter", side, hand, pitchLen, ropeM, n, ms }
 * @returns {{ ok:true, ball, worlds } | { ok:false, reason }}
 *          ball carries camera, trackClean, sampleFps, contactT and its own fallbacks.
 */
export function analyseClipTracks(res, opts = {}) {
  const general = analyseGeneral(res, opts);
  const bf = res?.batFirst;
  if (!bf?.contact || (opts.side || "bowling") !== "batting") return general;
  // The engine found the ball batter first (service/batfirst.py): a delivery
  // that reached the batter, then a shot leaving the bat. Keep the general
  // reading only when it agrees on when the bat met the ball.
  const agree = general.ok && general.ball.contact && Math.abs((general.ball.contactT ?? -99) - bf.contact.t) <= 0.15;
  if (agree) return general;
  return batFirstBall(res, bf.contact, opts) || general;
}

/**
 * Delivery through the usual validated pipeline, shot from the few frames
 * after the bat (shortShot.js), runs and ground line from the same physics
 * as every other shot (shotFix.js).
 */
function batFirstBall(res, contact, opts) {
  const pts = (res.pts || []).filter((p) => Number.isFinite(p?.t));
  const pre = pts.filter((p) => p.t < contact.t - 1e-6), post = pts.filter((p) => p.t > contact.t + 1e-6);
  if (pre.length < 4 || post.length < 2) return null;
  const del = analyseGeneral({ ...res, pts: pre, alternatives: [], batFirst: undefined }, { ...opts, side: "batting" });
  if (!del.ok || !del.cam) return null;
  const s = shortShot({ shot: post, contact, before: pre, cam: del.cam, hand: opts.hand || "right" });
  if (!s) return null;
  const { ropeM = 65, fieldKey, level, pitchLen = PITCH_M } = opts;
  const ball = applyShotDirection({ ...del.ball, contactT: contact.t },
    { angleDeg: s.angleDeg, distanceM: s.distanceM, type: s.type },
    { ropeM, fieldKey, level, pitchLen, source: "bat-first" });
  // Direction rests on the first frames after the bat; speed and distance also
  // need the image scale, which only the stump calibration measures.
  const calibrated = del.cam.calibrated === "stumps";
  const conf = calibrated && !s.speedClamped ? "Medium" : "Low";
  const seen = `ball seen for ${s.points} frame${s.points === 1 ? "" : "s"} after the bat`;
  ball.angles = {
    ...(ball.angles || {}),
    bat: { ...(ball.angles?.bat || {}), shotDeg: s.angleDeg, region: s.region, shotSide: s.side, launchDeg: s.launchDeg,
      plane: s.type === "ground" ? "Along the ground" : "In the air", confidence: conf },
  };
  ball.runDetail = {
    ...ball.runDetail,
    confidence: Math.min(ball.runDetail?.confidence ?? 1, conf === "Low" ? 0.35 : 0.6),
    reason: `${ball.runDetail?.reason || ""} · ${seen}${calibrated ? "" : " (calibrate with the stumps for speed and distance)"}`,
  };
  return {
    ok: true,
    ball: { ...ball, shortShot: s, path: post.map((p) => ({ ...p })) },
    worlds: del.worlds,
    cam: del.cam,
  };
}

function analyseGeneral(res, {
  cam = {}, cameraEnd = "auto", side = "bowling", hand = "right", pitchLen = PITCH_M, ropeM = 65, fieldKey, level, venue, n, ms,
  stumpCalib = null,
} = {}) {
  const w = res?.width, h = res?.height;
  if (!(w > 0 && h > 0)) {
    return { ok: false, reason: "Could not read the video size, so the ball cannot be placed on the pitch. Try another file." };
  }
  if (hand !== "right" && hand !== "left") return { ok: false, reason: "Choose RH or LH batter before analysing." };
  // Clean every track first: drop invalid, repeated and one-frame-jump positions.
  const main = cleanPixelTrack(res.pts, { width: w, height: h });
  if (main.pts.length < 4) {
    return { ok: false, reason: "The ball track was mostly noise. Film with the ball clearly visible against the background." };
  }
  const alts = (res.alternatives || []).map((a) => cleanPixelTrack(a?.pts, { width: w, height: h }).pts).filter((p) => p.length >= 4);
  // Join the pieces of one ball path first (bounce blur, bat hiding the ball,
  // a dropped frame): one continuous path is what the analysis reads best.
  const stitched = stitchTracks([main.pts, ...alts], { width: w, height: h });
  const tracks = stitched.joined ? stitched.tracks.filter((p) => p.length >= 4) : [main.pts, ...alts];
  // Stump calibration (stumpCalib.js) measures the camera: zoom, distance,
  // height, tilt, offset. It also fixes the end, so the clip never switches it.
  const stumpCam = calibForClip(stumpCalib, w, h);
  const camC = stumpCam || { ...cam, cx: w / 2, cy: h / 2 };
  // Batter-based camera calibration (person model only) and the hit time the
  // engine read from the batter's swing; see calibrateFromBatter.
  const pl = res.players;
  const calib = pl?.batter ? {
    players: pl, height: h,
    hitT: Number.isFinite(pl.contact?.t) ? pl.contact.t : Number.isFinite(pl.swingT) ? pl.swingT : null,
  } : null;

  // Which end was the camera? It decides left/right, so it is read only from the
  // DELIVERY: the ball shrinks toward a batter filmed from behind the bowler and
  // grows when filmed from behind the batter. The shot must never be used: a
  // drive coming back at a camera behind the bowler also grows, which would
  // mirror every label. First guess: the earliest track (the delivery comes first).
  const earliest = [...tracks].sort((a, b) => a[0].t - b[0].t)[0];
  let detected = detectCameraEnd(earliest);
  let endInfo = stumpCam ? { end: stumpCalib.end, source: "stumps", overridden: false } : resolveCameraEnd(cameraEnd, detected);
  const analysis = { side, hand, ropeM, fieldKey, level, venue, n, ms };
  // A fixed camera position is never switched by the clip or by the checks below.
  const fixed = cameraEnd === "front" || Boolean(stumpCam);
  let run = runEnd(endInfo.end, tracks, camC, pitchLen, analysis, calib);

  // Then re-read the end from every ball position before bat contact only.
  // Without enough of the delivery (the bowler hid it, or the clip starts at
  // the shot) the first guess may have come from the SHOT: a drive coming back
  // to a camera behind the bowler grows and reads as "behind the batter",
  // mirroring mid-on to mid-off. So the clip decides only from ≥0.2 s and ≥6
  // positions of delivery; otherwise the setting (default: behind the bowler).
  const ct = run.result.ok ? contactTimeOf(run.result.ball).t : null;
  const seen = new Set();
  const pre = Number.isFinite(ct)
    ? tracks.flat().filter((p) => p.t < ct - 0.02).sort((a, b) => a.t - b.t)
      .filter((p) => { const k = Math.round(p.t * 1000); if (seen.has(k)) return false; seen.add(k); return true; })
    : [];
  // ...and those positions must behave like a delivery (bounce / valid flight),
  // not the start of a shot with bat contact found too late.
  const rb = run.result.ok ? run.result.ball : null;
  // A bounce is what a shot coming at the camera does not have.
  const deliveryLike = Boolean(rb && Number.isFinite(rb.lengthM));
  const deliverySeen = pre.length >= 6 && pre[pre.length - 1].t - pre[0].t >= 0.2 && deliveryLike;
  // A separate earlier track that ends before contact is the delivery itself.
  const firstIsDelivery = tracks.length > 1 && earliest.length >= 6 && Number.isFinite(ct) && earliest[earliest.length - 1].t < ct;
  // Delivery not seen: a shot coming toward the camera looks exactly like a
  // delivery filmed from the other end, so the clip cannot decide the end.
  if (run.result.ok) {
    detected = deliverySeen ? detectCameraEnd(pre, { firstHalf: false })
      : firstIsDelivery ? detected : { end: null, confidence: "low", trend: 0 };
    const again = stumpCam ? endInfo : resolveCameraEnd(cameraEnd, detected);
    if (again.end !== endInfo.end) {
      endInfo = again;
      run = runEnd(endInfo.end, tracks, camC, pitchLen, analysis, calib);
    } else endInfo = again;
  }
  let camera = { end: endInfo.end, source: endInfo.source, overridden: endInfo.overridden, confidence: stumpCam ? "high" : detected.confidence };
  if (stumpCam) camera.summary = stumpCalib.summary;

  // Physical cross-check: the delivery must travel toward the batter. If it runs
  // the other way, try the other end; switch only when that flight is valid.
  if (!fixed && run.result.ok && headingWrong(run.result.ball)) {
    const other = endInfo.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    // Switch only to a proper delivery (bounce and length found) that heads to the
    // batter: part of a shot misread as a delivery must never flip the end.
    if (alt.result.ok && !headingWrong(alt.result.ball) && alt.result.ball.flight?.ok && Number.isFinite(alt.result.ball.lengthM)) {
      run = alt;
      camera = { end: other, source: "flight", overridden: cameraEnd !== "auto" && cameraEnd !== other, confidence: detected.confidence };
    }
  } else if (!fixed && !run.result.ok && endInfo.source !== "clip") {
    // Nothing found from an assumed end: the other end may be the real one.
    const other = endInfo.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    // Nothing was found from the assumed end; accept the other end only when its
    // delivery (≥5 positions before contact) heads to the batter with no errors.
    if (alt.result.ok && alt.result.ball.flight?.ok && !headingWrong(alt.result.ball)) {
      run = alt;
      camera = { end: other, source: "flight", overridden: cameraEnd !== "auto" && cameraEnd !== other, confidence: detected.confidence };
    }
  }

  // Physical cross-check on the shot: the bat meets the ball at the striker.
  // Shot-only clips (delivery hidden) cannot use the heading check above, and a
  // shot coming at the camera looks like a delivery from the other end; where
  // the contact lands on the pitch settles it.
  if (!fixed && run.result.ok && contactAtWrongEnd(run.result.ball, pitchLen)) {
    const other = camera.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    if (alt.result.ok && alt.result.ball.contact && !contactAtWrongEnd(alt.result.ball, pitchLen) && !headingWrong(alt.result.ball)) {
      run = alt;
      camera = { end: other, source: "contact", overridden: cameraEnd !== "auto" && cameraEnd !== other, confidence: detected.confidence };
    }
  }

  // Fixed camera but the ball says otherwise: keep the user's end, say so.
  if (fixed && run.result.ok && (headingWrong(run.result.ball) || contactAtWrongEnd(run.result.ball, pitchLen))) {
    camera = { ...camera, conflict: true };
  }

  if (!run.result.ok) {
    return {
      ok: false,
      reason: endInfo.source === "clip" || fixed ? run.result.reason
        : `${run.result.reason} If the camera was behind the batter, set it under Camera & ground settings.`,
    };
  }
  const t = main.pts.map((p) => p.t);
  const sampleFps = t.length > 1 ? (t.length - 1) / Math.max(1e-3, t[t.length - 1] - t[0]) : null;
  const ball = {
    ...run.result.ball,
    hand,
    camera,
    sampleFps: sampleFps ? Math.round(sampleFps) : null,
    contactT: contactTimeOf(run.result.ball).t,
    trackClean: main.report,
    fallbacks: [],
  };
  // Footwork and bat swing (Python engine only: it reports the batter's box
  // and the bat's position per frame), placed in the ball's own world.
  if (res.players && (res.players.batterTrack?.length || res.players.swing?.length)) {
    try {
      const move = batterMotion(res.players, {
        cam: run.cam || camForEnd(camera.end, camC, pitchLen), pixelPts: tracks.flat(), hand, pitchLen,
        // The engine centres the swing on the batter's own peak movement when the
        // ball track starts after the hit; that time is closer to contact.
        contactT: res.players.swingCentre === "motion" && Number.isFinite(res.players.swingT) ? res.players.swingT : ball.contactT,
      });
      if (move) ball.batterMove = move;
    } catch { /* footwork is extra: never lose the ball over it */ }
  }
  // Batting: refuse a "shot" that never left the batter, rather than guess a direction.
  if (side === "batting" && shotNotFromBatter(ball, res.players?.batter)) {
    return {
      ok: false,
      reason: "The ball was not seen coming off the bat: what was tracked started away from the batter, so it was not the shot. "
        + "Film with the batter and the first few metres of the shot clearly in frame (calibrate with the stumps for best results), "
        + "or enter where the ball went by hand.",
    };
  }
  if (res.players?.batter && sideNetRebound(ball, calib?.hitT, res.players.batter)) mirrorShot(ball);
  // Delivery hidden from the shot by a gap: join it through the batter's swing.
  if (pl?.detector === "yolo" || pl?.detector === "hog") {
    try { graftDelivery(ball, run.worlds, calib?.hitT, { ...analysis, pitchLen }); } catch { /* delivery is extra */ }
  }
  return { ok: true, ball, worlds: run.worlds, cam: run.cam };
}
