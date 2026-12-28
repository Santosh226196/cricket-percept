// delivery.js — one ball in, one scored delivery out. Pure and testable.
// The delivery gate never rejects a real ball just because the batter missed it:
// a valid bowling trajectory without bat contact is a dot ball, not an error.
import { PITCH_M, bowlSpeed } from "./cricketMath.js";
import { batterPower, bowlReport, findContact, shotReport, validateBowl, validateShot } from "./pitch.js";
import { estimateRuns, isDot } from "./match.js";
import { battingAngles, bowlingAngles } from "./angles.js";
import { flightCheck, mergeCheck } from "./trackGuard.js";
import { classifyShot } from "./battingCharts.js";

/** Least-squares speed along the pitch (m/s, + = toward the bowler). */
function headingZ(pts) {
  const p = (pts || []).filter((q) => Number.isFinite(q?.t) && Number.isFinite(q?.z));
  if (p.length < 2) return 0;
  const mt = p.reduce((a, q) => a + q.t, 0) / p.length, mz = p.reduce((a, q) => a + q.z, 0) / p.length;
  let num = 0, den = 0;
  for (const q of p) { num += (q.t - mt) * (q.z - mz); den += (q.t - mt) ** 2; }
  return den > 1e-12 ? num / den : 0;
}

/**
 * Post-"contact" path that is really the delivery still coming down the pitch:
 * it starts away from the batter (> 3.5 m), keeps getting closer to the stumps,
 * and has almost no sideways speed. Whole-path test: velocities right at the
 * contact frame are blurred by depth smoothing and must not decide this.
 */
function deliveryContinuation(post) {
  const p = (post || []).filter((q) => Number.isFinite(q?.t) && Number.isFinite(q?.x) && Number.isFinite(q?.z));
  if (p.length < 2) return false;
  const a = p[0], b = p[p.length - 1], dt = b.t - a.t;
  if (!(dt > 0.03)) return false;
  // Relative motion only: absolute depth is offset whenever the camera is not
  // exactly where the model assumes.
  const lateral = Math.abs(b.x - a.x) / dt, towardStumps = (a.z - b.z) / dt;
  return towardStumps > 8 && lateral < 3;
}

const MIN_SHOT_POINTS = 5;

/** Sideways speed (m/s) over a stretch of points, from its end points. */
function lateralSpeed(pts) {
  const p = (pts || []).filter((q) => Number.isFinite(q?.t) && Number.isFinite(q?.x));
  if (p.length < 2) return 0;
  const dt = p[p.length - 1].t - p[0].t;
  return dt > 0 ? Math.abs(p[p.length - 1].x - p[0].x) / dt : 0;
}

/**
 * The ball came straight in, then left sharply sideways: a bat hit, even when
 * the depth of a slow throw is too poorly read to show it coming down the pitch.
 */
function sharpDeflection(world, contact) {
  if (contact == null || contact < 6) return false;
  const pre = world.slice(Math.max(0, contact - 8), contact + 1);
  const post = world.slice(contact, contact + 5);
  if (post.length < 4) return false;
  const vin = lateralSpeed(pre), vout = lateralSpeed(post);
  return vin < 1.5 && vout > 4 && vout > 4 * vin;
}

/** Release-high, down to the pitch, back up: the height profile of a delivery. */
function bounceShape(pts) {
  const ys = (pts || []).map((p) => p?.y).filter(Number.isFinite);
  if (ys.length < 4) return false;
  const lo = Math.min(...ys), iLo = ys.indexOf(lo);
  return ys[0] > 1.2 && lo < 0.35 && iLo > 0 && Math.max(...ys.slice(iLo)) > lo + 0.15;
}

/**
 * Starts at release height and only comes down: a delivery, whatever the
 * depth says. Height does not depend on depth from ball size, which is noise
 * for a far, few-pixel ball; a batted ball starts low or rises.
 */
function descendsFromRelease(pts) {
  const ys = (pts || []).map((p) => p?.y).filter(Number.isFinite);
  if (ys.length < 4) return false;
  return ys[0] > 1.2 && ys[ys.length - 1] < ys[0] - 0.5 && Math.max(...ys) < ys[0] + 0.15;
}

const base = ({ id, n, ms, side, hand = "right" }) => ({
  id: id ?? `${Date.now()}-${Math.random()}`,
  n,
  side,
  hand,
  ms,
  legalBall: true,
  extras: 0,
});

function bowlingFields(bowl, world, { hand = "right", contactT = null, pitchLen = PITCH_M } = {}) {
  if (!bowl) return {};
  return {
    // Physical sanity of the delivery itself (heading, release, height, jitter).
    flight: flightCheck(world, { pitchLen, contactT }),
    angles: { bowl: bowlingAngles(bowl, world, { hand, contactT }), bat: null },
    lengthM: bowl.lengthM,
    lengthZone: bowl.length.label,
    line: bowl.line.label,
    lineSide: bowl.line.side,
    movement: bowl.direction.label,
    moveCm: bowl.direction.cm,
    swingKind: bowl.direction.kind,
    bounce: { x: bowl.bounce.x, z: bowl.bounce.z, xr: bowl.bounce.xr },
  };
}

/** Batting record for a genuine shot. */
function shotBall(world, shot, { side = "batting", contact = null, bowlAngles = null, bowlData = null, hand = "right", pitchLen = PITCH_M, ropeM = 65, fieldKey, ...rest }) {
  const power = batterPower(shot);
  const runDetail = estimateRuns(shot, { ropeM, fieldKey });
  const runs = runDetail.runs;
  const post = contact == null ? world : world.slice(contact);
  const landing = shot?.path?.[shot.path.length - 1] ?? null;
  const batAngles = battingAngles(shot, post, hand);
  const shotType = classifyShot({
    angleDeg: shot.direction.angleDeg,
    shot: shot.direction.region,
    carry: shot.distance,
    shotDistance: shot.distance,
    exitSpeed: shot.exitKmh,
    directionQuality: shot.directionQuality,
    lengthM: bowlData?.lengthM,
    hand,
    angles: { bat: batAngles },
  });
  const contactT = contact != null && world[contact] ? world[contact].t : null;
  const preContactCount = Number.isFinite(contactT) ? world.filter((p) => Number.isFinite(p?.t) && p.t < contactT - 0.02).length : null;
  return {
    ...base({ ...rest, side, hand }),
    // The delivery that was hit: length, line, swing and pace stay on the record.
    ...(bowlData || {}),
    // Even without a usable delivery, the part before contact must head to the
    // batter. If it runs the other way the camera end is wrong and the shot is mirrored.
    flight: bowlData?.flight ?? (contact != null && contact >= 5 ? flightCheck(world.slice(0, contact), { pitchLen }) : null),
    speed: Math.round(shot.exitKmh),
    shot: shotType?.shot || shot.direction.region,
    shotRegion: shot.direction.region,
    shotType: shotType?.key || null,
    shotId: shotType?.id || null,
    directionQuality: shot.directionQuality ?? null,
    angleDeg: shot.direction.angleDeg,
    power: power?.score ?? null,
    powerInfo: power,
    quality: power?.quality.label ?? null,
    carry: Math.round(shot.distance),
    runs,
    batterRuns: runs,
    dot: isDot(runs),
    runDetail,
    landing: landing ? { x: landing.x, z: landing.z } : null,
    angles: { bowl: bowlAngles, bat: batAngles },
    path: post,
    report: { ...shot, path: [...post, ...shot.path] },
    shotResult: shot,
    contact: contact != null,
    contactT,
    preContactCount,
  };
}

/**
 * Analyse one tracked ball.
 * @returns {{ok:true, ball:object}|{ok:false, reason:string}}
 */
export function analyseDelivery(world, {
  side = "bowling", hand = "right", pitchLen = PITCH_M, ropeM = 65, fieldKey,
  id, n, ms, trackIsDelivery = false, contactT: contactHint = null, noContact = false,
  bounceT: bounceHint = null, landT = null, pathMeasured = false, drag, after = null,
} = {}) {
  if (!Array.isArray(world) || world.length < 4) {
    return { ok: false, reason: "Not enough tracked ball frames — record from release to the batter." };
  }

  const bowl = bowlReport(world, { hand, pitchLen, bounceT: bounceHint });
  // A shot hit back past the bowler must not cancel the ball's way in.
  const wayIn = pathMeasured && Number.isFinite(contactHint) ? world.filter((p) => p.t <= contactHint) : world;
  const bowlCheck = bowl
    // The engine saw this ball pitch: a video that starts just before that is still a delivery.
    ? validateBowl(bowl, wayIn, { pitchLen, ...(pathMeasured && Number.isFinite(bounceHint) ? { minTravel: 1 } : {}) })
    : { ok: false, reason: "No bounce found — record the ball from release to the batter." };

  const bounceT = bowl?.bounce?.t;
  let contact = findContact(world, { bounceT, contactT: contactHint, noContact });
  // A person model measured this contact against the batter: that is stronger
  // evidence than a geometric guess about where a shot-only clip begins. Keep
  // it, so a soft check with no sharp pixel kink is not pushed back to frame 0
  // (and then read as the bowler's release). The bounce gate below still runs.
  const measuredContact = Number.isFinite(contactHint) && contact != null &&
    Math.abs(world[contact].t - contactHint) <= 0.09;
  // Shot-only track: the ball was lost behind the batter and picked up again in
  // flight, so the track starts with the shot. Its "contact" (if any) is depth
  // noise mid-flight. Recognised by: not coming down the pitch on either side of
  // that point, and no delivery height profile (high at release, down to the
  // pitch, bounce). The height test also stops a wrong camera end, where the
  // delivery seems to run away from the batter, from passing as a shot.
  if (!measuredContact && !noContact && contact != null && contact >= 2 && headingZ(world.slice(0, contact + 1)) > -8 &&
    headingZ(world.slice(contact, contact + 7)) > -8 &&
    !bounceShape(world.slice(0, contact + 1)) && !sharpDeflection(world, contact) &&
    !descendsFromRelease(world.slice(0, contact + 1))) contact = 0;
  if (!noContact && contact == null && !bowlCheck.ok && headingZ(world.slice(0, 8)) > -8 && !bounceShape(world) &&
    !descendsFromRelease(world)) contact = 0;
  // The engine saw the swing after this track ended: every point is before
  // the bat, so there is no shot in it (and no contact to report).
  if (trackIsDelivery) contact = null;
  // Only the bounce of a valid delivery gates the contact (a frame or two of
  // slack for projected bounces); a low point inside a shot is not a bounce.
  const gateT = bowlCheck.ok ? bounceT : null;
  const batContact = contact != null &&
    (gateT == null || world[contact].t > gateT + 0.03) &&
    // The ball carrying on down the pitch after an unseen bounce is not a shot:
    // logging it as one reads a mid-off drive as "behind square leg".
    (pathMeasured || !deliveryContinuation(world.slice(contact, contact + 14)));
  const afterHit = batContact ? world.slice(contact) : [];
  // Speed, height and carry come from the ball in the air: once it has landed
  // the same flight no longer applies.
  const inAir = Number.isFinite(landT) ? afterHit.filter((p) => p.t <= landT) : afterHit;
  const post = inAir.length >= MIN_SHOT_POINTS ? inAir : afterHit;
  // Hit into the ground at once: too little air to read the heading from.
  const runOn = post === inAir && inAir.length < afterHit.length && landT - afterHit[0].t < 0.25
    ? afterHit.filter((p) => p.t <= afterHit[0].t + 0.6) : null;
  // A direction needs a few frames of flight: 2–4 points after "contact" are a
  // bounce tail or noise and would out-vote the real shot on another track.
  const candidate = post.length >= MIN_SHOT_POINTS ? shotReport(post, { hand, ropeM, drag, runOn, after }) : null;
  const candidateCheck = validateShot(candidate, runOn ? { minCarry: 0, minLaunch: -80 } : {});
  const shot = batContact && candidateCheck.ok ? candidate : null;
  const contactUsed = batContact ? contact : null;
  const contactT = contactUsed != null ? world[contactUsed].t : null;
  // Pace is measured on the delivery only; the shot flight must not stretch it.
  const deliveryOnly = contactUsed != null && contactUsed >= 4 ? world.slice(0, contactUsed) : world;
  const bowlAngles = bowl && bowlCheck.ok ? bowlingAngles(bowl, world, { hand, contactT }) : null;

  if (side === "batting") {
    // For batting, trust a clear post-contact path over delivery gate.
    if (shot) {
      return { ok: true, ball: shotBall(world, shot, {
        side, hand, contact: contactUsed, bowlAngles: bowlCheck.ok ? bowlAngles : null, id, n, ms, pitchLen, ropeM, fieldKey,
        bowlData: bowlCheck.ok ? { ...bowlingFields(bowl, world, { hand, contactT, pitchLen }), pace: bowlSpeed(deliveryOnly, { pitchLen }), bowlReport: bowl } : null,
      }) };
    }
    // Shot-only batting window (common when user selects around contact): if we have
    // a plausible post-contact segment, return it as a batting result.
    if (!bowlCheck.ok) {
      // Without a contact, the whole track may be read as a shot only when it
      // is not the delivery itself still coming down the pitch. Otherwise a
      // delivery cut short after the bounce is logged as a "straight drive".
      const leavesBatter = !noContact && !trackIsDelivery && world.length >= 4 && headingZ(world) > -8 &&
        !deliveryContinuation(world.slice(0, 14)) && !descendsFromRelease(world);
      const salvagePost = post.length >= 4 ? post : (leavesBatter ? world : []);
      const salvage = salvagePost.length >= 4 ? shotReport(salvagePost, { hand, ropeM, drag }) : null;
      const salvageCheck = validateShot(salvage);
      if (salvage && salvageCheck.ok) {
        return { ok: true, ball: shotBall(world, salvage, {
          side, hand, contact: contactUsed ?? 0, bowlAngles: null, id, n, ms, pitchLen, ropeM, fieldKey,
          bowlData: null,
        }) };
      }
      // Last resort for batting mode: provide a held-style ballistic estimate path
      // only when there is obvious post-contact movement; do not fake delivery.
      if (salvagePost.length >= 4) {
        const rough = shotReport(salvagePost, { hand, ropeM, drag });
        if (rough) {
          return { ok: true, ball: {
            ...shotBall(world, rough, { side, hand, contact: contactUsed ?? 0, bowlAngles: null, id, n, ms, pitchLen, ropeM, fieldKey, bowlData: null }),
            untrusted: true,
            trustReason: "Only a short piece of ball flight was tracked and no bat contact was confirmed",
          }};
        }
      }
    }
    // A real delivery with no bat contact is a dot ball, never an error. A
    // random motion clip still fails the delivery gate and logs nothing.
    if (bowlCheck.ok) {
      const runs = 0;
      return {
        ok: true,
        ball: {
          ...base({ id, n, ms, side, hand }),
          ...bowlingFields(bowl, world, { hand, contactT, pitchLen }),
          speed: null,
          shot: "NO CONTACT",
          angleDeg: null,
          power: null,
          carry: null,
          runs,
          batterRuns: 0,
          dot: true,
          contact: false,
          runDetail: {
            runs, label: "DOT BALL", confidence: .6, nearest: "–",
            reason: !batContact
              ? "No bat contact — dot ball"
              : `Bat contact detected but no trustable shot (${candidateCheck.reason}) — dot ball`,
          },
          path: world,
          report: bowl,
          shotResult: null,
        },
      };
    }
    return {
      ok: false,
      reason: `${bowlCheck.reason || "No delivery found"} — no delivery was logged.`,
    };
  }

  /* Bowling side: a valid delivery is the gate. Contact is optional. */
  if (!bowlCheck.ok) {
    return { ok: false, reason: `${bowlCheck.reason} — no delivery was logged.` };
  }
  const measured = bowlSpeed(deliveryOnly, { pitchLen });
  const power = shot ? batterPower(shot) : null;
  const runDetail = estimateRuns(shot, { ropeM, fieldKey });
  const runs = runDetail.runs;
  const ball = {
    ...base({ id, n, ms, side: "bowling", hand }),
    ...bowlingFields(bowl, world, { hand, contactT, pitchLen }),
    speed: measured ? Math.round(measured.kmh) : null,
    shot: shot ? shot.direction.region : "DOT BALL",
    directionQuality: shot?.directionQuality ?? null,
    angleDeg: shot?.direction.angleDeg ?? null,
    power: power?.score ?? null,
    powerInfo: power,
    quality: power?.quality.label ?? null,
    carry: shot ? Math.round(shot.distance) : null,
    runs,
    batterRuns: runs,
    dot: isDot(runs),
    pace: measured,
    runDetail,
    path: world,
    report: bowl,
    shotResult: shot,
    contact: Boolean(shot),
  };
  if (shot) ball.angles = { bowl: ball.angles?.bowl ?? null, bat: battingAngles(shot, world.slice(contactUsed), hand) };
  return { ok: true, ball };
}

const hasBowlData = (ball) =>
  Boolean(ball) && Number.isFinite(ball.lengthM) && Boolean(ball.lengthZone) && ball.lengthZone !== "–";

const hasShotData = (ball) =>
  Boolean(ball) && ball.contact === true && Number.isFinite(ball.angleDeg) && Number.isFinite(ball.carry);

/** Combine a delivery track with a separate shot track into one scorecard row. */
function mergeTracks(delivery, shot, side) {
  return {
    ...delivery,
    shot: shot.shot,
    shotRegion: shot.shotRegion ?? shot.shot,
    shotType: shot.shotType ?? null,
    shotId: shot.shotId ?? null,
    angleDeg: shot.angleDeg,
    directionQuality: shot.directionQuality ?? null,
    power: shot.power,
    powerInfo: shot.powerInfo,
    quality: shot.quality,
    carry: shot.carry,
    runs: shot.runs,
    batterRuns: shot.batterRuns,
    dot: shot.dot,
    runDetail: shot.runDetail,
    landing: shot.landing,
    angles: { bowl: delivery.angles?.bowl ?? null, bat: shot.angles?.bat ?? null },
    bowlReport: delivery.report?.bounce ? delivery.report : delivery.bowlReport,
    contact: true,
    exitSpeed: shot.speed,
    // Bowling screens show delivery pace; batting screens show exit speed.
    speed: side === "batting" ? shot.speed : delivery.speed,
    path: side === "bowling" ? delivery.path : shot.path,
    report: side === "bowling" ? delivery.report : shot.report,
    shotResult: shot.shotResult,
    mergedTracks: true,
  };
}

/**
 * Analyse several candidate tracks (the tracker often splits the delivery and
 * the shot after a fast deflection). The best full ball wins; if no single
 * track has both bounce and bat contact, the delivery and shot are merged.
 *
 * @param {Array<Array<{t,x,y,z}>>} worlds
 * @returns {{ok:true, ball:object}|{ok:false, reason:string}}
 */
export function analyseTracks(worlds, opts = {}) {
  if (opts.side === "both") return analyseBoth(worlds, opts);
  const side = opts.side || "bowling";
  const list = (Array.isArray(worlds) ? worlds : [])
    .filter((w) => Array.isArray(w) && w.length >= 4);
  const results = list
    .map((world) => ({ ...analyseDelivery(world, opts), world }))
    .filter((r) => r.ok);

  // A track that only contains the shot is rejected by the bowling gate but is
  // still a perfectly good batting record. Re-read those tracks in batting mode
  // so a split delivery/shot pair can be merged.
  if (side !== "batting") {
    for (const world of list) {
      const r = analyseDelivery(world, { ...opts, side: "batting" });
      if (r.ok && (r.ball.contact || (r.ball.path?.length || 0) >= 4)) results.push({ ...r, world });
    }
  }
  if (!results.length) {
    return { ok: false, reason: "No delivery found — record the ball from release through the shot." };
  }

  const shots = results.filter((r) => hasShotData(r.ball));
  const shotPts = (r) => (Array.isArray(r.ball.path) ? r.ball.path.length : 0);
  const both = results.filter((r) => hasBowlData(r.ball) && hasShotData(r.ball)).sort((a, b) => shotPts(b) - shotPts(a))[0];
  if (both) {
    // A separate track that saw much more of the shot wins over a short shot
    // tail on the delivery track, as long as both can be the same ball.
    const longer = shots.filter((r) => r !== both && shotPts(r) >= 2 * shotPts(both))
      .sort((a, b) => shotPts(b) - shotPts(a))
      .find((r) => mergeCheck(both.ball, r.ball).ok);
    if (!longer) return both;
    const mc = mergeCheck(both.ball, longer.ball);
    return { ok: true, ball: { ...mergeTracks(both.ball, longer.ball, side), merge: { gapS: mc.gapS } } };
  }

  const bowls = results.filter((r) => hasBowlData(r.ball));
  // A shot whose own track also holds the ball coming in (contact seen) beats a
  // shot-only fragment, which is often the ball coming back off a wall or net.
  const contactSeen = (r) => {
    const ct = r.ball.shotResult?.contactT ?? r.ball.contactT;
    const w = r.world || [];
    if (Number.isFinite(ct)) return w.filter((p) => p.t < ct).length >= 6;
    return w.length >= (r.ball.path?.length || 0) + 6;
  };
  const bestShot = shots.sort((a, b) => (contactSeen(b) - contactSeen(a)) || ((b.ball.carry || 0) - (a.ball.carry || 0)))[0] || null;
  const bestBowl = bowls.sort((a, b) => (b.ball.path?.length || 0) - (a.ball.path?.length || 0))[0] || null;

  if (bestShot && bestBowl) {
    // Only glue two tracks together when they can be the same ball.
    const mc = mergeCheck(bestBowl.ball, bestShot.ball);
    if (mc.ok) return { ok: true, ball: { ...mergeTracks(bestBowl.ball, bestShot.ball, side), merge: { gapS: mc.gapS } } };
    const keep = side === "batting" ? bestShot : bestBowl;
    return { ok: true, ball: { ...keep.ball, mergeRejected: mc.reason } };
  }
  if (side === "batting") return bestShot || bestBowl || results[0];
  return bestBowl || bestShot || results[0];
}


/**
 * "Both" mode: one ball read as the delivery (pace, length, line) AND the
 * shot (direction, carry, runs). The two reads are glued only when they can
 * be the same ball (mergeCheck); otherwise the side that was measured is kept
 * and the other is left empty — never filled in.
 */
function analyseBoth(worlds, opts = {}) {
  const bowl = analyseTracks(worlds, { ...opts, side: "bowling" });
  const bat = analyseTracks(worlds, { ...opts, side: "batting" });
  const mark = (ball, extra = {}) => ({ ...ball, side: "both", ...extra });
  const bowlOk = bowl.ok && hasBowlData(bowl.ball);
  const batOk = bat.ok && hasShotData(bat.ball);
  if (bowlOk && hasShotData(bowl.ball)) {
    return { ok: true, ball: mark(bowl.ball, { pace: bowl.ball.pace, exitSpeed: bowl.ball.exitSpeed ?? (batOk ? bat.ball.speed : null) }) };
  }
  if (bowlOk && batOk) {
    const mc = mergeCheck(bowl.ball, bat.ball);
    if (mc.ok) {
      const merged = mergeTracks(bowl.ball, bat.ball, "bowling");
      return { ok: true, ball: mark(merged, { merge: { gapS: mc.gapS } }) };
    }
    return { ok: true, ball: mark(bowl.ball, { mergeRejected: mc.reason }) };
  }
  if (bowlOk) return { ok: true, ball: mark(bowl.ball) };
  // Only the shot was read: its speed is the exit speed, not the delivery's pace.
  const shotOnly = () => mark(bat.ball, { exitSpeed: bat.ball.speed ?? null, speed: bat.ball.pace?.kmh ?? null });
  if (batOk) return { ok: true, ball: shotOnly() };
  if (bowl.ok) return { ok: true, ball: mark(bowl.ball) };
  if (bat.ok) return { ok: true, ball: shotOnly() };
  return bowl.reason ? bowl : bat;
}
