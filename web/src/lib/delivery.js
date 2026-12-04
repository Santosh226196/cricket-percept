// delivery.js — one ball in, one scored delivery out. Pure and testable.
// The delivery gate never rejects a real ball just because the batter missed it:
// a valid bowling trajectory without bat contact is a dot ball, not an error.
import { PITCH_M, bowlSpeed } from "./cricketMath.js";
import { batterPower, bowlReport, findContact, shotReport, validateBowl, validateShot } from "./pitch.js";
import { estimateRuns, isDot, runsFromShot } from "./match.js";
import { battingAngles, bowlingAngles } from "./angles.js";

const base = ({ id, n, ms, side }) => ({
  id: id ?? `${Date.now()}-${Math.random()}`,
  n,
  side,
  ms,
  legalBall: true,
  extras: 0,
});

function bowlingFields(bowl, world, { hand = "right", contactT = null } = {}) {
  if (!bowl) return {};
  return {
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
function shotBall(world, shot, { side = "batting", contact = null, bowlAngles = null, bowlData = null, hand = "right", ...rest }) {
  const power = batterPower(shot);
  const runs = runsFromShot(shot);
  const post = contact == null ? world : world.slice(contact);
  const landing = shot?.path?.[shot.path.length - 1] ?? null;
  return {
    ...base({ ...rest, side }),
    // The delivery that was hit: length, line, swing and pace stay on the record.
    ...(bowlData || {}),
    speed: Math.round(shot.exitKmh),
    shot: shot.direction.region,
    angleDeg: shot.direction.angleDeg,
    power: power?.score ?? null,
    powerInfo: power,
    quality: power?.quality.label ?? null,
    carry: Math.round(shot.distance),
    runs,
    batterRuns: runs,
    dot: isDot(runs),
    runDetail: estimateRuns(shot),
    landing: landing ? { x: landing.x, z: landing.z } : null,
    angles: { bowl: bowlAngles, bat: battingAngles(shot, post, hand) },
    path: post,
    report: { ...shot, path: [...post, ...shot.path] },
    shotResult: shot,
    contact: contact != null,
  };
}

/**
 * Analyse one tracked ball.
 * @returns {{ok:true, ball:object}|{ok:false, reason:string}}
 */
export function analyseDelivery(world, {
  side = "bowling", hand = "right", pitchLen = PITCH_M, ropeM = 65,
  id, n, ms,
} = {}) {
  if (!Array.isArray(world) || world.length < 4) {
    return { ok: false, reason: "Not enough tracked ball frames — record from release to the batter." };
  }

  const bowl = bowlReport(world, { hand, pitchLen });
  const bowlCheck = bowl
    ? validateBowl(bowl, world, { pitchLen })
    : { ok: false, reason: "No bounce found — record the ball from release to the batter." };

  const bounceT = bowl?.bounce?.t;
  const contact = findContact(world, { bounceT });
  // findContact already excludes the bounce; keep a small guard for projected
  // bounces that land a frame or two from the fitted time.
  const batContact = contact != null &&
    (bounceT == null || world[contact].t > bounceT + 0.03);
  const post = batContact ? world.slice(contact) : [];
  const candidate = post.length >= 3 ? shotReport(post, { hand, ropeM }) : null;
  const candidateCheck = validateShot(candidate);
  const shot = batContact && candidateCheck.ok ? candidate : null;
  const contactUsed = batContact ? contact : null;
  const contactT = contactUsed != null ? world[contactUsed].t : null;
  // Pace is measured on the delivery only; the shot flight must not stretch it.
  const deliveryOnly = contactUsed != null && contactUsed >= 4 ? world.slice(0, contactUsed) : world;
  const bowlAngles = bowl && bowlCheck.ok ? bowlingAngles(bowl, world, { hand, contactT }) : null;

  if (side === "batting") {
    if (shot) {
      return { ok: true, ball: shotBall(world, shot, {
        side, contact: contactUsed, bowlAngles, id, n, ms, hand,
        bowlData: bowlCheck.ok ? { ...bowlingFields(bowl, world, { hand, contactT }), pace: bowlSpeed(deliveryOnly, { pitchLen }), bowlReport: bowl } : null,
      }) };
    }
    // A real delivery with no bat contact is a dot ball, never an error. A
    // random motion clip still fails the delivery gate and logs nothing.
    if (bowlCheck.ok) {
      const runs = 0;
      return {
        ok: true,
        ball: {
          ...base({ id, n, ms, side }),
          ...bowlingFields(bowl, world, { hand, contactT }),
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
  const runs = runsFromShot(shot);
  const ball = {
    ...base({ id, n, ms, side: "bowling" }),
    ...bowlingFields(bowl, world, { hand, contactT }),
    speed: measured ? Math.round(measured.kmh) : null,
    shot: shot ? shot.direction.region : "DOT BALL",
    angleDeg: shot?.direction.angleDeg ?? null,
    power: power?.score ?? null,
    powerInfo: power,
    quality: power?.quality.label ?? null,
    carry: shot ? Math.round(shot.distance) : null,
    runs,
    batterRuns: runs,
    dot: isDot(runs),
    pace: measured,
    runDetail: estimateRuns(shot),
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
    angleDeg: shot.angleDeg,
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
  const side = opts.side || "bowling";
  const list = (Array.isArray(worlds) ? worlds : [])
    .filter((w) => Array.isArray(w) && w.length >= 4);
  const results = list
    .map((world) => analyseDelivery(world, opts))
    .filter((r) => r.ok);

  // A track that only contains the shot is rejected by the bowling gate but is
  // still a perfectly good batting record. Re-read those tracks in batting mode
  // so a split delivery/shot pair can be merged.
  if (side !== "batting") {
    for (const world of list) {
      const r = analyseDelivery(world, { ...opts, side: "batting" });
      if (r.ok && r.ball.contact) results.push(r);
    }
  }
  if (!results.length) {
    return { ok: false, reason: "No delivery found — record the ball from release through the shot." };
  }

  const both = results.find((r) => hasBowlData(r.ball) && hasShotData(r.ball));
  if (both) return both;

  const shots = results.filter((r) => hasShotData(r.ball));
  const bowls = results.filter((r) => hasBowlData(r.ball));
  const bestShot = shots.sort((a, b) => (b.ball.carry || 0) - (a.ball.carry || 0))[0] || null;
  const bestBowl = bowls.sort((a, b) => (b.ball.path?.length || 0) - (a.ball.path?.length || 0))[0] || null;

  if (bestShot && bestBowl) {
    return { ok: true, ball: mergeTracks(bestBowl.ball, bestShot.ball, side) };
  }
  if (side === "batting") return bestShot || bestBowl || results[0];
  return bestBowl || bestShot || results[0];
}
