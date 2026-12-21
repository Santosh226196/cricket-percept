// clipAnalysis.js — pixel tracks of one clip in, one validated ball out.
// The app and the tests run this same function, so every fallback and every
// validation rule here is covered. Pure: no DOM, no React.
import { PITCH_M } from "./cricketMath.js";
import { regionForAngle, trackToWorld } from "./pitch.js";
import { analyseTracks } from "./delivery.js";
import { camForEnd, detectCameraEnd, resolveCameraEnd } from "./cameraEnd.js";
import { cleanPixelTrack, contactTimeOf, stitchTracks } from "./trackGuard.js";
import { batterMotion } from "./batterMotion.js";
import { applyPlausibilityGate } from "./plausibility.js";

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

/** World point nearest a measured time, used to check where the bat met the ball. */
function worldPointAt(worlds, t) {
  if (!Number.isFinite(t)) return null;
  let best = null;
  for (const w of worlds || []) {
    for (const p of w || []) {
      if (!Number.isFinite(p?.t) || !Number.isFinite(p?.z)) continue;
      const d = Math.abs(p.t - t);
      if (!best || d < best.d) best = { p, d };
    }
  }
  return best?.p || null;
}

function runEnd(end, tracks, cam, pitchLen, opts, calib = null) {
  const camC0 = camForEnd(end, cam, pitchLen);
  const camC = (calib && calibrateFromBatter(calib.players, camC0, calib.height)) || camC0;
  const worlds = tracks.map((pts) => trackToWorld(pts, camC)).filter((wl) => wl.length >= 4);
  let run = { end, worlds, cam: camC, result: analyseTracks(worlds, { ...opts, pitchLen }) };
  // A low shot of a ball too small to size: place it on the ground plane from
  // the hit on. Size-depth noise otherwise swings the direction toward the
  // camera (a square shot reads as nearly straight). Needs the calibrated camera.
  const hitT = calib?.hitT;
  const ball = run.result.ok ? run.result.ball : null;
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
  // A far, few-pixel ball can have a diameter that says "mid-pitch" while its
  // pixels put the bat contact at the batter's feet. Camera geometry reads that
  // contact row on the ground; when the ball then rises, the ground plane is no
  // longer a valid flight, so anchor only the contact depth to the batter and
  // keep the measured size-based shape of the shot.
  // The striker stands at the batter's end in world coordinates regardless of
  // which end the camera is at. Using pitchLen-1 for a batter-end camera put the
  // striker at the bowler's end and inverted contactFar on those clips.
  const strikerZ = STRIKER_Z;
  const sizeContact = worldPointAt(run.worlds, ball?.contactT ?? hitT);
  const contactFar = Boolean(sizeContact && Math.abs(sizeContact.z - strikerZ) > 5);
  if (camC.calibrated && Number.isFinite(hitT) && ball?.contact && contactFar) {
    const gw = tracks.map((pts) => trackToWorld(pts, camC, { groundFrom: hitT })).filter((wl) => wl.length >= 4);
    const groundContact = worldPointAt(gw, hitT);
    if (groundContact && Math.abs(groundContact.z - strikerZ) < 6) {
      const post = run.worlds.flat().filter((p) => Number.isFinite(p?.t) && Number.isFinite(p?.y) && p.t >= hitT);
      const rising = post.length >= 4 && post[post.length - 1].y - post[0].y > 0.3;
      const groundEndsOffPitch = gw.some((w) => w.some((p) => p.t >= hitT && (p.z < -2 || p.z > pitchLen + 2)));
      if (rising || groundEndsOffPitch) {
        const dz = groundContact.z - sizeContact.z;
        const shifted = run.worlds.map((w) => w.map((p) => (p.t < hitT - 0.02 ? p : { ...p, z: p.z + dz })));
        const sr = analyseTracks(shifted, { ...opts, pitchLen });
        const anchored = worldPointAt(shifted, hitT);
        if (sr.ok && sr.ball.contact && Number.isFinite(sr.ball.angleDeg)
            && anchored && Math.abs(anchored.z - strikerZ) < 6) {
          sr.ball.shotDepth = "size, contact anchored by batter camera";
          run = { end, worlds: shifted, cam: camC, result: sr };
        }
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
export function analyseClipTracks(res, {
  cam = {}, cameraEnd = "auto", side = "bowling", hand = "right", pitchLen = PITCH_M, ropeM = 65, n, ms,
  lockEnd = false,
} = {}) {
  // lockEnd: the user films from one known end (the app records from the
  // front only). Nothing may flip it: a shot coming back at the camera looks
  // like a delivery from the other end and mirrored every label.
  if (lockEnd && cameraEnd !== "bowler" && cameraEnd !== "batter") lockEnd = false;
  const w = res?.width, h = res?.height;
  if (!(w > 0 && h > 0)) {
    return { ok: false, reason: "Could not read the video size, so the ball cannot be placed on the pitch. Try another file." };
  }
  if (hand !== "right" && hand !== "left") return { ok: false, reason: "Choose RH or LH batter before analysing." };
  // Clean every track first: drop invalid, repeated and one-frame-jump positions.
  const rawPts = res?.pts;
  if (!Array.isArray(rawPts)) {
    return { ok: false, reason: `Invalid track input: expected res.pts array, got ${rawPts === null ? 'null' : typeof rawPts}.` };
  }
  if (rawPts.length < 4) {
    const bad = rawPts.filter((p) => !(p && [p.t, p.u, p.v].every(Number.isFinite))).length;
    const noise = bad ? `; ${bad} unusable, so the tracker locked onto noise, not a ball` : "";
    return { ok: false, reason: `Not enough ball positions to analyse (${rawPts.length} point${rawPts.length === 1 ? '' : 's'} provided${noise}; need at least 4).` };
  }
  const main = cleanPixelTrack(rawPts, { width: w, height: h });
  if (main.pts.length < 4) {
    const r = main.report || {};
    const detail = `kept ${r.kept ?? 0}/${r.input ?? rawPts.length} (invalid ${r.invalid ?? 0}, duplicates ${r.duplicates ?? 0}, spikes ${r.spikes ?? 0}, static ${r.staticDrops ?? 0})`;
    return { ok: false, reason: `Ball track unusable after cleaning: ${detail}.` };
  }
  const alts = (res.alternatives || []).map((a) => cleanPixelTrack(Array.isArray(a) ? a : a?.pts, { width: w, height: h }).pts)
    .filter((p) => p.length >= 4);
  // Join the pieces of one ball path first (bounce blur, bat hiding the ball,
  // a dropped frame): one continuous path is what the analysis reads best.
  const stitched = stitchTracks([main.pts, ...alts], { width: w, height: h });
  const tracks = stitched.joined ? stitched.tracks.filter((p) => p.length >= 4) : [main.pts, ...alts];
  const camC = { ...cam, cx: w / 2, cy: h / 2 };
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
  let endInfo = lockEnd ? { end: cameraEnd, source: "setting", overridden: false } : resolveCameraEnd(cameraEnd, detected);
  // The engine found the batter's swing AFTER the ball track ended: the track
  // is the delivery, lost just before the bat (camera behind the bowler).
  // It must never be re-read as a shot that starts at "contact".
  const trackIsDelivery = res?.players?.swingCentre === "after-track";
  // The batter detector can confirm a soft contact that has no sharp turn in
  // the pixel track. Use its time, but never when it says the ball never
  // reached the batter. The shot splitter still bounce-checks it.
  const measuredContact = pl && pl.ballReachedBatter !== false && Number.isFinite(pl.contact?.t)
    ? pl.contact.t
    : null;
  // A reliable person detector that says the ball never reached the batter is
  // stronger than a kink in the pixel path: that kink is a bounce, net or
  // fielder. Stop the browser half from inventing a bat contact there.
  // The same applies when the engine found no verified striker and timed no
  // swing: without a batter there is no way to time contact, so a short bowler
  // arm fragment must not turn into a shot. Unknown is not "no contact" for the
  // service, but here it must not be promoted to a measured bat strike either.
  const strikerUnverified = Boolean(pl) && (Boolean(pl.batterUnreliable) || !pl.batter);
  const timedByPerson = Number.isFinite(pl?.contact?.t) || Number.isFinite(pl?.swingT);
  const noContact = Boolean(
    (pl?.batter && pl.ballReachedBatter === false && pl.batterPick?.reliable !== false) ||
    (strikerUnverified && !timedByPerson)
  );
  const analysis = { side, hand, ropeM, n, ms, trackIsDelivery, contactT: measuredContact, noContact };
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
  if (run.result.ok && !lockEnd) {
    detected = deliverySeen ? detectCameraEnd(pre, { firstHalf: false })
      : firstIsDelivery ? detected : { end: null, confidence: "low", trend: 0 };
    const again = resolveCameraEnd(cameraEnd, detected);
    if (again.end !== endInfo.end) {
      endInfo = again;
      run = runEnd(endInfo.end, tracks, camC, pitchLen, analysis, calib);
    } else endInfo = again;
  }
  let camera = { end: endInfo.end, source: endInfo.source, overridden: endInfo.overridden, confidence: detected.confidence };

  const endWarning = [];
  // Physical cross-check: the delivery must travel toward the batter. If it runs
  // the other way, try the other end; switch only when that flight is valid.
  if (lockEnd) {
    // Fixed end: report a wrong-way flight, never switch.
    if (run.result.ok && headingWrong(run.result.ball)) {
      endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Ball direction unusual", detail: "The ball does not travel from the bowler to the batter as seen from the front camera. Check the selected section." });
    }
  } else if (run.result.ok && headingWrong(run.result.ball)) {
    const other = endInfo.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    const canSwitch = alt.result.ok && !headingWrong(alt.result.ball) && alt.result.ball.flight?.ok && Number.isFinite(alt.result.ball.lengthM);
    if (canSwitch && cameraEnd === "auto") {
      run = alt;
      camera = { end: other, source: "flight", overridden: false, confidence: detected.confidence };
    } else if (canSwitch) {
      endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Camera end may be wrong", detail: "Ball direction suggests the opposite camera end. Result kept using your selected camera setting." });
    }
  } else if (!run.result.ok && endInfo.source !== "clip") {
    // Nothing found from an assumed end: the other end may be the real one.
    const other = endInfo.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    const canSwitch = alt.result.ok && alt.result.ball.flight?.ok && !headingWrong(alt.result.ball);
    if (canSwitch && cameraEnd === "auto") {
      run = alt;
      camera = { end: other, source: "flight", overridden: false, confidence: detected.confidence };
    } else if (canSwitch) {
      endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Camera end may be wrong", detail: "Tracking fits better from the opposite camera end. Result kept using your selected camera setting." });
    }
  }

  // Physical cross-check on the shot: the bat meets the ball at the striker.
  // Shot-only clips (delivery hidden) cannot use the heading check above, and a
  // shot coming at the camera looks like a delivery from the other end; where
  // the contact lands on the pitch settles it.
  if (!lockEnd && run.result.ok && contactAtWrongEnd(run.result.ball, pitchLen)) {
    const other = camera.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    const canSwitch = alt.result.ok && alt.result.ball.contact && !contactAtWrongEnd(alt.result.ball, pitchLen) && !headingWrong(alt.result.ball);
    if (canSwitch) {
      // The bat can only meet the ball at the striker's end. A result with the
      // hit at the bowler's end is impossible and mirrors the shot, so this
      // overrides even a manual setting (the way a confident clip does), and says so.
      const manual = cameraEnd !== "auto";
      run = alt;
      camera = { end: other, source: "contact", overridden: manual, confidence: detected.confidence };
      if (manual) endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Camera end corrected", detail: `Bat contact would be at the bowler's end with the camera behind the ${cameraEnd}; analysed with the camera behind the ${other} instead.` });
    }
  }

  if (!run.result.ok) {
    // Batting shot-only windows (camera behind batter, selected around contact):
    // accept a clear post-contact shot even when delivery was not visible.
    if (side === "batting" || side === "both") {
      const battingRuns = [];
      // Height does not depend on the camera end: a ball released high that
      // only comes down is a delivery. Read from the other end it would look
      // like a "straight drive" leaving the batter, so only the end that sees
      // it as a delivery may be tried. A shot starts low and rises.
      const probe = trackToWorld(earliest, camForEnd(endInfo.end, camC, pitchLen)).map((p) => p.y).filter(Number.isFinite);
      const deliveryShape = probe.length >= 4 && probe[0] > 1.2 && probe[probe.length - 1] < probe[0] - 0.5;
      const other = endInfo.end === "batter" ? "bowler" : "batter";
      for (const end of (deliveryShape || lockEnd) ? [endInfo.end] : [endInfo.end, other]) {
        const camTry = (calib && calibrateFromBatter(calib.players, camForEnd(end, camC, pitchLen), calib.height)) || camForEnd(end, camC, pitchLen);
        const worldsTry = tracks.map((pts) => trackToWorld(pts, camTry)).filter((wl) => wl.length >= 4);
        const r = analyseTracks(worldsTry, { ...analysis, side: "batting", pitchLen });
        if (r.ok && r.ball?.contact) battingRuns.push({ end, worlds: worldsTry, cam: camTry, result: r });
      }
      battingRuns.sort((a, b) => (b.result.ball?.path?.length || 0) - (a.result.ball?.path?.length || 0));
      if (battingRuns[0]) {
        run = battingRuns[0];
        const switched = run.end !== endInfo.end;
        endInfo = { ...endInfo, end: run.end, source: switched ? "batting-shot" : (endInfo.source || "batting-shot") };
        // The label must say which end the result was actually computed for.
        camera = { end: run.end, source: endInfo.source, overridden: endInfo.overridden, confidence: switched ? "low" : detected.confidence };
      }
    }
  }
  if (!run.result.ok) {
    return {
      ok: false,
      reason: endInfo.source === "clip" || lockEnd ? run.result.reason
        : `${run.result.reason} If the camera was behind the batter, set it under Camera & ground settings.`,
    };
  }
  const t = main.pts.map((p) => p.t);
  const sampleFps = t.length > 1 ? (t.length - 1) / Math.max(1e-3, t[t.length - 1] - t[0]) : null;
  const ball = {
    ...run.result.ball,
    ...(side === "both" ? { side: "both" } : {}),
    hand,
    camera,
    sampleFps: sampleFps ? Math.round(sampleFps) : null,
    contactT: contactTimeOf(run.result.ball).t,
    trackClean: main.report,
    fallbacks: [...(endWarning || [])],
  };
  // Footwork and bat swing (Python engine only: it reports the batter's box
  // and the bat's position per frame), placed in the ball's own world.
  if (res.players && (res.players.batterTrack?.length || res.players.swing?.length)) {
    try {
      // For footwork use real ball contact time when available; fall back to swingT
      // (player motion peak) only to locate the impact window. Never invent contact.
      const moveContactT = Number.isFinite(ball.contactT) ? ball.contactT
        : (Number.isFinite(res.players.contact?.t) ? res.players.contact.t
        : (Number.isFinite(res.players.swingT) ? res.players.swingT : null));
      const move = batterMotion(res.players, {
        cam: run.cam || camForEnd(camera.end, camC, pitchLen), pixelPts: tracks.flat(), hand, pitchLen,
        contactT: moveContactT,
      });
      if (move) ball.batterMove = move;
    } catch { /* footwork is extra: never lose the ball over it */ }
  }
  if (res.players?.batter && sideNetRebound(ball, calib?.hitT, res.players.batter)) mirrorShot(ball);
  // Delivery hidden from the shot by a gap: join it through the batter's swing.
  if (pl?.detector === "yolo" || pl?.detector === "hog") {
    try { graftDelivery(ball, run.worlds, calib?.hitT, { ...analysis, pitchLen }); } catch { /* delivery is extra */ }
  }
  // Canonical plausibility gate: speed/carry/power unavailable when no pre-contact/size-depth artifact.
  // Compute preContactCount explicitly from track when contact time is known.
  // Unknown preContactCount means "not proven", not "absent" (plausibility gate respects this).
  const contactTForCount = Number.isFinite(ball.contactT) ? ball.contactT : (Number.isFinite(pl?.contact?.t) ? pl.contact.t : (Number.isFinite(pl?.swingT) ? pl.swingT : null));
  if (ball.preContactCount == null && Number.isFinite(contactTForCount)) {
    const pts = Array.isArray(ball.path) ? ball.path : [];
    ball.preContactCount = pts.filter((p) => Number.isFinite(p?.t) && p.t < contactTForCount - 0.02).length;
    ball.contactT = ball.contactT ?? contactTForCount;
  }
  const gatedBall = applyPlausibilityGate(ball, { pitchLen, warnings: [...(ball.fallbacks || []), ...(res.warnings || [])] });
  return { ok: true, ball: gatedBall, worlds: run.worlds };
}
