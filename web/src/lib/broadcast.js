// broadcast.js — keep every ball re-analysable and check it before it goes on air.
import { analyseTracks } from "./delivery.js";
import { broadcastCall, fielderForAngle } from "./match.js";
import { nameShot } from "./battingCharts.js";
import { applyWicket, validWicket } from "./clipEvents.js";
import { issue } from "./trackGuard.js";
import { cleanIssues, contactTimeOf } from "./trackGuard.js";

const r3 = (n) => (Number.isFinite(n) ? Math.round(n * 1000) / 1000 : n);

/** Thin a world track for storage (≤ max points, mm precision, first/last kept). */
export function thinWorld(world = [], max = 90) {
  const pts = (world || []).filter((p) => Number.isFinite(p?.t) && Number.isFinite(p?.x) && Number.isFinite(p?.y) && Number.isFinite(p?.z));
  if (!pts.length) return [];
  const step = Math.max(1, Math.ceil(pts.length / max));
  const out = pts.filter((_, i) => i % step === 0);
  if (out[out.length - 1] !== pts[pts.length - 1]) out.push(pts[pts.length - 1]);
  return out.map((p) => ({ t: r3(p.t), x: r3(p.x), y: r3(p.y), z: r3(p.z), d: Number.isFinite(p.d) ? Math.round(p.d * 10) / 10 : undefined }));
}

/** Fields a person set by hand; re-analysis must never overwrite them. */
const MANUAL = ["runs", "extras", "batterRuns", "extraType", "legalBall", "dot", "runsCorrected"];
/** Facts about the clip and the engine; they do not depend on the batter's hand. */
const CLIP_FIELDS = ["id", "n", "ms", "worlds", "camera", "clipKey", "sampleFps", "engine", "players", "fallbacks", "trackClean", "wicket", "scenes", "scene", "cameraMotion", "measurementsHeld"];

/**
 * Re-run the analysis of a logged ball with another batting hand (or side).
 * The measured flight is the same; only off/leg and every label built on it change.
 * @returns the updated ball, or null when the ball has no stored flight.
 */
export function reanalyseBall(ball, { hand = ball?.hand || "right", side = ball?.side, pitchLen, ropeM, fieldKey } = {}) {
  if (!ball?.worlds?.length) return null;
  const res = analyseTracks(ball.worlds, { side, hand, pitchLen, ropeM, fieldKey, id: ball.id, n: ball.n, ms: ball.ms,
    trackIsDelivery: ball.players?.swingCentre === "after-track" });
  if (!res.ok) return null;
  // Everything measured from the clip itself (not from the hand) is carried over.
  const next = { ...res.ball };
  for (const k of CLIP_FIELDS) if (k in ball) next[k] = ball[k];
  next.contactT = contactTimeOf(next).t;
  if (ball.runsCorrected || ball.extraType) {
    for (const k of MANUAL) if (k in ball) next[k] = ball[k];
  } else if (validWicket(ball.wicket)) {
    return applyWicket(next, ball.wicket);   // the detected wicket stands for any hand
  }
  const named = nameShot(next);
  named.broadcast = broadcastCall(named);
  return named;
}

// Off and leg swap when the batter's hand changes: the ball went the same way
// on the ground, so every hand-relative label is mirrored.
const MIRROR = [["Fine leg", "Third man"], ["Square leg", "Point"], ["Mid-wicket", "Cover"], ["Mid-on", "Mid-off"],
  ["Off stump", "Leg stump"], ["Outside off", "Down leg"]];
function mirrorLabel(text) {
  if (typeof text !== "string" || !text) return text;
  let out = text;
  const marks = [];
  MIRROR.forEach(([a, b], i) => {
    for (const [from, k] of [[a, `\u0000${i}a`], [b, `\u0000${i}b`]]) {
      out = out.replace(new RegExp(from, "gi"), (m) => { marks.push([k, m]); return k; });
    }
  });
  for (const [k, m] of marks) {
    const [i, side] = [Number(k.slice(1, -1)), k.slice(-1)];
    const to = MIRROR[i][side === "a" ? 1 : 0];
    const cased = m === m.toUpperCase() ? to.toUpperCase() : m[0] === m[0].toLowerCase() ? to.toLowerCase() : to;
    out = out.replace(k, cased);
  }
  return out;
}

/**
 * Change the batter's hand on one logged ball. With a stored flight the ball is
 * fully re-analysed; without one (a bowled-only ball, an old log) the
 * hand-relative labels are mirrored, which is exact for the same ground path.
 * @returns {{ ball, how: "same"|"reanalysed"|"mirrored" } | null}
 */
export function switchBallHand(ball, hand, { pitchLen, ropeM, fieldKey } = {}) {
  if (!ball || (hand !== "right" && hand !== "left")) return null;
  if ((ball.hand || "right") === hand) return { ball, how: "same" };
  // Typed in from the batter's side already: cover is cover for either hand.
  if (ball.wire) return { ball: { ...ball, hand }, how: "same" };
  if (ball.worlds?.length) {
    const next = reanalyseBall(ball, { hand, pitchLen, ropeM, fieldKey });
    if (next) return { ball: next, how: "reanalysed" };
  }
  const a = Number.isFinite(ball.angleDeg) ? -ball.angleDeg : ball.angleDeg;
  const next = {
    ...ball,
    hand,
    angleDeg: a,
    shot: Number.isFinite(a) && ball.contact && ball.shot === fielderForAngle(ball.angleDeg) ? fielderForAngle(a) : mirrorLabel(ball.shot),
    line: mirrorLabel(ball.line),
    lineSide: ball.lineSide === "off" ? "leg" : ball.lineSide === "leg" ? "off" : ball.lineSide,
    fallbacks: [...(ball.fallbacks || []).filter((f) => f.id !== "hand-mirrored"),
      issue("hand-mirrored", "ok", `Changed to a ${hand === "left" ? "left" : "right"}-hand batter`,
        "Off and leg labels were mirrored; the ball's path on the ground is unchanged.")],
  };
  // A named shot is not a mirror image: a cover drive becomes a flick, so it is
  // worked out again from the mirrored direction.
  const named = ball.shotType ? nameShot({ ...next, shotRegion: mirrorLabel(ball.shotRegion) }) : next;
  named.broadcast = broadcastCall(named);
  return { ball: named, how: "mirrored" };
}

/**
 * Which hand to analyse for. A hand the user picked always wins; in auto mode
 * the batter's stance decides, and when it was unclear the last one is kept
 * and the result says so.
 */
export function resolveHand(mode, stance, last = "right") {
  const seen = stance?.hand === "right" || stance?.hand === "left" ? stance.hand : null;
  const name = (h) => (h === "left" ? "left" : "right");
  if (mode === "right" || mode === "left") {
    return { hand: mode, source: "setting", issue: seen && seen !== mode
      ? issue("hand-mismatch", "warn", `Batter looks ${name(seen)}-handed`, `The stance reads as a ${name(seen)}-hander but ${name(mode)} hand is selected. Off and leg follow your setting.`) : null };
  }
  if (seen) return { hand: seen, source: "stance", issue: null };
  return { hand: name(last), source: "assumed", issue: issue("hand-assumed", "warn", `Batter hand unclear: ${name(last)} assumed`, "The stance could not be read. If this is wrong, change the batter on the ball's card.") };
}

/** Same clip section twice = same bytes, duration and start/end frame. */
export function clipKey(file, durationS, startSeconds = 0, endSeconds = null) {
  if (!file) return null;
  const base = `${file.size || 0}:${Number.isFinite(durationS) ? Math.round(durationS * 30) : "?"}`;
  const startFrame = Number.isFinite(startSeconds) ? Math.max(0, Math.round(startSeconds * 30)) : 0;
  const endFrame = Number.isFinite(endSeconds) ? Math.max(0, Math.round(endSeconds * 30)) : null;
  if (startFrame || endFrame != null) return `${base}:${startFrame}:${endFrame ?? ""}`;
  return base;
}

const check = (id, level, label, detail) => ({ id, level, label, detail });

/**
 * Production checks for one analysed ball. Nothing here changes the numbers;
 * it says which numbers are safe to put on screen and say on air.
 * @param ctx { pitchLen, ropeM, duplicate }
 * @returns {{ status:"ready"|"check"|"hold", checks:Array }}
 */
export function broadcastChecks(ball, { pitchLen = 20.12, ropeM = 65, duplicate = false } = {}) {
  if (!ball) return { status: "hold", checks: [] };
  // Typed in: there is no reading to check.
  if (ball.wire) return { status: "manual", checks: [check("manual", "ok", "Entered by hand", "No video was read for this ball, so it shows only what you typed.")] };
  const checks = [];
  const bowl = ball.angles?.bowl;
  const bat = ball.angles?.bat;
  const hasBowl = Number.isFinite(ball.lengthM);
  const pace = ball.side === "bowling" || ball.side === "both" ? ball.speed : ball.pace?.kmh ? Math.round(ball.pace.kmh) : null;
  const exit = ball.exitSpeed ?? (ball.side === "batting" && ball.contact ? ball.speed : null);
  const frames = (bowl?.frames?.pre || 0) + (bowl?.frames?.post || 0) + (ball.directionQuality?.frames || 0);

  // Hand and camera end decide every left/right label: always state them.
  if (ball.hand === "left" || ball.hand === "right") {
    checks.push(check("hand", "ok", `${ball.hand === "left" ? "Left" : "Right"}-hand batter`, "Off and leg side, line and shot regions use this hand."));
  } else {
    checks.push(check("hand", "warn", "Batter hand not recorded", "Labels assume a right-hander. Set RH or LH for this ball."));
  }
  if (ball.camera) {
    const c = ball.camera;
    checks.push(check("camera", c.overridden || c.source === "default" || c.source === "flight" || c.source === "contact" ? "warn" : "ok",
      `Camera ${c.end === "batter" ? "behind the batter" : "behind the bowler"}`,
      c.source === "flight" ? "Corrected from the flight: the delivery only travels toward the batter from this end. Check the camera-end setting."
        : c.source === "contact" ? "Corrected from bat contact: the bat only meets the ball at the striker's end from this camera end. Check the camera-end setting."
        : c.overridden ? "The clip shows a different end than the setting, so the clip was used. Check the camera-end setting."
        : c.source === "clip" ? "Detected from the clip."
          : c.source === "default" ? "Not visible in the clip, so behind the bowler was assumed. Set the camera end if this is wrong."
            : "From the camera-end setting (the clip did not show it clearly)."));
  } else if (ball.side) {
    checks.push(check("camera", "warn", "Camera end not recorded", "Older ball: left/right assumes the camera was behind the bowler."));
  }

  // Anything the pipeline had to fall back on is stated, never hidden.
  for (const f of ball.fallbacks || []) checks.push(check(f.id, f.level, f.label, f.detail));
  for (const f of cleanIssues(ball.trackClean)) checks.push(check(f.id, f.level, f.label, f.detail));
  for (const f of ball.flight?.issues || []) checks.push(check(f.id, f.level, f.label, f.detail));
  // Without the delivery nothing in the clip confirms the camera end, and the
  // camera end decides left/right. Never put such a direction on air unchecked.
  if (ball.contact && !ball.flight && !Number.isFinite(ball.lengthM)) {
    checks.push(check("delivery-unseen", "warn", "Delivery not seen, only the shot",
      "Off/leg side depends on the camera-end setting being right. Check the replay."));
  }
  if (ball.mergeRejected) {
    checks.push(check("merge", "warn", "Delivery and shot not joined", `Two tracks were found but the ${ball.mergeRejected}. Only one part is shown.`));
  } else if (ball.mergedTracks) {
    checks.push(check("merge", "ok", "Delivery and shot joined from two tracks", Number.isFinite(ball.merge?.gapS) ? `Gap ${Math.round(ball.merge.gapS * 1000)} ms.` : ""));
  }

  // Tracking quality. A 20 fps track still gives a usable direction/launch;
  // only a genuinely sparse track (<15 fps) is too weak to report numbers.
  if (ball.sampleFps) {
    checks.push(ball.sampleFps >= 40 ? check("fps", "ok", `${Math.round(ball.sampleFps)} frames/s tracked`, "Enough for pace and angles.")
      : ball.sampleFps >= 15 ? check("fps", "warn", `Only ${Math.round(ball.sampleFps)} frames/s tracked`, "Pace and angles are less precise. Record at 60 fps if the phone allows.")
        : check("fps", "error", `Only ${Math.round(ball.sampleFps)} frames/s tracked`, "Too few frames for reliable numbers."));
  }
  if (frames) {
    checks.push(frames >= 14 ? check("track", "ok", `${frames} ball positions tracked`, "")
      : frames >= 8 ? check("track", "warn", `Only ${frames} ball positions tracked`, "Short track: treat angles as estimates.")
        : check("track", "error", `Only ${frames} ball positions tracked`, "Too short to trust."));
  }

  // Delivery plausibility
  if (hasBowl) {
    if (Number.isFinite(pace)) {
      // A pace over a real, lens-measured distance: a slow net throw is genuine.
      if (["lens", "stumps"].includes(ball.distanceFrom) && pace >= 15 && pace < 55) checks.push(check("pace", "ok", `Pace ${pace} km/h (slow ball)`, "Measured over the camera distance read from the phone's lens."));
      else checks.push(pace >= 55 && pace <= 165 ? check("pace", "ok", `Pace ${pace} km/h`, "")
        : pace >= 40 && pace <= 175 ? check("pace", "warn", `Pace ${pace} km/h is unusual`, "Check the frame-rate setting matches the video.")
          : check("pace", "error", `Pace ${pace} km/h is not possible`, "Frame rate or tracking is wrong. Do not show pace."));
    }
    if (bowl) {
      const h = bowl.releaseHeightM;
      if (Number.isFinite(h)) checks.push(h >= 1.2 && h <= 2.9 ? check("release", "ok", `Release ${h.toFixed(2)} m`, "")
        : check("release", "warn", `Release height ${h.toFixed(2)} m is unusual`, "Camera height/tilt may be off."));
      checks.push(bowl.frames?.bounce === "projected"
        ? check("bounce", "warn", "Bounce projected", "The ball was not seen landing; length is estimated.")
        : check("bounce", "ok", "Bounce seen on video", ""));
    }
    if (ball.lengthM < -0.3 || ball.lengthM > pitchLen + 0.5) checks.push(check("length", "error", "Bounce off the pitch", "Length is not usable."));
  }

  // Shot plausibility
  if (ball.contact) {
    if (Number.isFinite(exit)) checks.push(exit <= 185 ? check("exit", "ok", `Exit speed ${exit} km/h`, "")
      : check("exit", "error", `Exit speed ${exit} km/h is not possible`, "Do not show exit speed."));
    if (Number.isFinite(ball.carry)) checks.push(ball.carry <= ropeM * 1.6 ? check("carry", "ok", `Carry ${ball.carry} m`, "")
      : check("carry", "warn", `Carry ${ball.carry} m is very long`, "Check boundary size and camera setup."));
    if (bat && Number.isFinite(bat.launchDeg) && (bat.launchDeg < -25 || bat.launchDeg > 75)) {
      checks.push(check("launch", "warn", `Launch ${bat.launchDeg}° is unusual`, "Likely a deflection or a tracking jump."));
    }
    const q = ball.directionQuality;
    if (q) {
      checks.push(q.ok ? check("direction", "ok", `Direction: ${ball.shot}`, `Off/leg ${q.lateral}, front/behind ${q.depth}.`)
        : check("direction", "warn", "Shot direction uncertain", q.lateral === "clear"
          ? `${ball.angleDeg >= 0 ? "Off" : "Leg"} side is clear; in front of or behind square is not. Commentary says only the side.`
          : "Not enough sideways movement after contact. Check the replay before showing the region."));
    }
  }

  // Player detection (Python engine): the batter first, then contact at the bat.
  const pl = ball.players;
  if (pl) {
    if (!pl.batter) {
      checks.push(check("batter", "warn", "Batter not found in the frame", "Bat contact could not be cross-checked. Keep the batter fully in shot."));
    } else {
      checks.push(check("batter", "ok", "Batter found in the frame",
        pl.detector === "yolo" ? "Person model." : pl.detector === "hog" ? "OpenCV people model." : "Motion estimate only: add PERSON_MODEL for a reliable batter box."));
      if (pl.contact && ball.contact) {
        const dt = Number.isFinite(ball.contactT) ? Math.abs(pl.contact.t - ball.contactT) : null;
        checks.push(dt == null
          ? check("contact", "warn", "Bat contact seen, timing not compared", "The tracked ball has no contact time to cross-check.")
          : dt <= 0.12
          ? check("contact", "ok", "Bat contact confirmed at the batter", Number.isFinite(pl.contact.turnDeg) ? `Ball turned ${pl.contact.turnDeg}° at the bat.` : "")
          : check("contact", "warn", "Contact time does not match", `Tracking and player detection differ by ${Math.round(dt * 1000)} ms. Check the replay.`));
      } else if (!pl.contact && ball.contact) {
        const weak = !Number.isFinite(ball.contactT) || (ball.path?.length || 0) < 8;
        checks.push(check("contact", weak ? "warn" : "ok",
          weak ? "Bat contact not confirmed by player model" : "Contact inferred from ball track",
          weak
            ? "Shot is based on ball track only. Player/bat confirmation was not available for this clip."
            : "Ball track shows a clear deflection after contact; player model did not provide a separate confirmation."));
      } else if (pl.contact && !ball.contact) {
        checks.push(check("contact", "warn", "Ball changed direction at the batter", "No shot was tracked: possible edge or pad. Check the replay."));
      } else if (!pl.ballReachedBatter && (ball.side === "bowling" || ball.side === "both")) {
        checks.push(check("contact", "warn", "Ball not seen reaching the batter", "Line at the stumps is projected."));
      }
    }
  }

  // Scoring consistency
  if (ball.runs === 6 && Number.isFinite(ball.carry) && ball.carry < ropeM * 0.85 && !ball.runsCorrected) {
    checks.push(check("runs", "warn", "Six with a short carry", `Carry ${ball.carry} m vs ${ropeM} m boundary.`));
  }
  if (ball.runs > 0 && !ball.contact && !ball.extraType) {
    checks.push(check("runs", "warn", "Runs without bat contact", "Should this be byes or leg-byes?"));
  }
  if (duplicate) checks.push(check("duplicate", "warn", "Same clip as an earlier ball", "This may be a duplicate entry."));

  const status = checks.some((c) => c.level === "error") ? "hold" : checks.some((c) => c.level === "warn") ? "check" : "ready";
  return { status, checks };
}
