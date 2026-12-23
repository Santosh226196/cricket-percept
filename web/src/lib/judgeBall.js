// judgeBall.js — from the engine's track to one ball that may be scored, or a
// stated reason why not. The same steps for a single clip, a ball cut out of a
// long video and a ball filmed live: stance → flight → wicket → checks → gate.

import { applyPlausibilityGate } from "./plausibility.js";
import { analyseClipTracks } from "./clipAnalysis.js";
import { applyWicket, wicketOnlyBall } from "./clipEvents.js";
import { broadcastCall } from "./match.js";
import { broadcastChecks, resolveHand, thinWorld } from "./broadcast.js";
import { canonicalResult } from "./canonical.js";
import { issue } from "./trackGuard.js";

const FATAL = new Set(["server-camera-moving", "track", "fps", "height", "span", "pace", "flight", "heading"]);

/** Why a track that exists is still not a delivery. */
function noDelivery(res, out) {
  const evidence = [res.pts, ...(res.alternatives || []).map((track) => (Array.isArray(track) ? track : track?.pts))]
    .filter((track) => Array.isArray(track) && track.length)
    .map((track) => {
      const times = track.map((point) => point.t).filter(Number.isFinite);
      return { count: times.length, span: times.length ? Math.max(...times) - Math.min(...times) : 0 };
    }).sort((a, b) => b.span - a.span || b.count - a.count)[0];
  const noContact = res?.players?.ballReachedBatter === false || !res?.players?.contact;
  const trackDetail = evidence
    ? ` Ball fragment tracked (${evidence.count} positions over ${evidence.span.toFixed(2)} s) but it is not enough confirmed evidence for a delivery result${noContact ? " (no confirmed bat contact / pre+post-contact path)" : ""}.`
    : "";
  const browser = res.warnings?.find((warning) => warning.id === "browser-supplement");
  const browserMessage = browser ? ` ${browser.label}: ${browser.detail}` : "";
  const serverDetail = res.serverError ? ` The analysis API was attempted but could not provide a track: ${res.serverError}.` : "";
  return `${evidence ? "Ball tracked, but not a measurable delivery." : out.reason}${trackDetail}${browserMessage}${serverDetail}`;
}

/**
 * @param res   analyseOnServer / browser scan result with a track
 * @param opts  { handMode, hand, side, cam, cameraEnd, pitchLen, ropeM, fieldKey, n, ms, clipKey,
 *                width, height, fallbacks, warnings, isDuplicate(key), window:[start,end], engine }
 * @returns {{ ok:false, reason, stance } | { ok:true, ball, held, checks, stance, confirmedContact }}
 */
export function judgeBall(res, {
  handMode = "auto", hand = "right", side = "both", cam, cameraEnd = "bowler", pitchLen, ropeM, fieldKey, n = 1, ms = 0,
  clipKey = null, width, height, fallbacks = [], warnings = [], isDuplicate = () => false, window: asked = null, engine = res.engine,
}) {
  // Auto: off and leg follow the batter's own stance, not a forgotten setting.
  const stance = resolveHand(handMode, res.players?.hand, hand);
  if (stance.issue) fallbacks.push(stance.issue);
  // One validated pipeline (lib/clipAnalysis.js): clean → camera end → world →
  // analyse → physical cross-checks. It refuses rather than guesses.
  const out = res.wicketOnly
    ? { ok: false, reason: "The ball could not be followed in this footage." }
    : analyseClipTracks(
      { ...res, width: res.width || width, height: res.height || height },
      { cam, cameraEnd, lockEnd: true, side, hand: stance.hand, pitchLen, ropeM, fieldKey, n, ms },
    );
  // What the engine saw besides the flight: camera shots, camera motion, the wicket.
  const events = { scenes: res.scenes || null, scene: res.scene || null, cameraMotion: res.cameraMotion || null };
  let ball;
  if (!out.ok) {
    // No measurable flight. A wicket the engine saw is still the ball's result.
    ball = wicketOnlyBall(res.wicket, { n, ms, side, hand: stance.hand, fallbacks });
    if (!ball) return { ok: false, reason: noDelivery(res, out), stance };
    ball = { ...ball, engine, clipKey, players: res.players || null, ...events };
  } else {
    ball = applyWicket({
      ...out.ball,
      engine,
      clipKey,
      // Python engine: batter found in frame + where the ball met the bat.
      players: res.players || null,
      fallbacks: [...fallbacks, ...out.ball.fallbacks],
      // The measured flight, so the ball can be re-analysed (e.g. other hand).
      worlds: out.worlds.slice(0, 3).map((wl) => thinWorld(wl)),
      handSource: stance.source,
      ...events,
    }, res.wicket);
  }
  if (asked) {
    const [from, to] = asked, aw = res.analysisWindow;
    if (!aw || Math.abs(Number(aw.startSeconds) - from) > 0.35 || Math.abs(Number(aw.endSeconds) - to) > 0.35) {
      const w = issue("window-mismatch", "error", "Analysis window mismatch", `Requested ${from.toFixed(2)}–${to.toFixed(2)} s but engine reported ${aw ? `${Number(aw.startSeconds).toFixed(2)}–${Number(aw.endSeconds).toFixed(2)} s` : "no analysis window"}. Restart Python service and reload web app, then analyze again.`);
      ball.fallbacks = [w, ...(ball.fallbacks || [])];
    }
  }
  const duplicate = Boolean(ball.clipKey && isDuplicate(ball.clipKey));
  let checks = broadcastChecks(ball, { pitchLen, ropeM, duplicate });
  const fatal = (checks.checks || []).filter((c) => c.level === "error" && FATAL.has(c.id));
  const weakTrack = (ball.path?.length || 0) < 10 || (ball.sampleFps || 0) < 20;
  const cameraMoving = (ball.cameraMotion?.moving === true) || (ball.fallbacks || []).some((f) => f.id === "server-camera-moving");
  let held = checks.status === "hold" || cameraMoving || weakTrack || fatal.length > 0;
  if (held) {
    ball.untrusted = true;
    // Name the real reason: any failed check, else motion/weak track.
    const errors = (checks.checks || []).filter((c) => c.level === "error").map((c) => c.label);
    ball.trustReason = fatal.map((c) => c.label).join("; ") || (cameraMoving ? "Camera moved/panned" : weakTrack ? "Weak tracking" : errors.join("; ") || "Result failed broadcast checks");
    ball.broadcast = `Result held: ${ball.trustReason}`;
    ball.directionQuality = { ...(ball.directionQuality || {}), ok: false, reason: ball.trustReason };
    ball.runDetail = { ...(ball.runDetail || {}), reason: `Unreliable result: ${ball.trustReason}. Use fixed camera and exact shot start/end.` };
  } else {
    ball.broadcast = broadcastCall(ball);
  }
  // Central plausibility gate (same object used by all panels). Apply it once:
  // re-applying to its own output would withdraw run and speed fields twice.
  ball = canonicalResult(applyPlausibilityGate(ball, { pitchLen, warnings: [...(ball.fallbacks || []), ...(checks.checks || []), ...warnings] }));
  checks = broadcastChecks(ball, { pitchLen, ropeM, duplicate });
  // The analysis and the gate can hold a result on their own (e.g. "post-contact
  // track is short"). That hold must stop the ball being logged too.
  if (ball.untrusted === true && !held) {
    held = true;
    ball.trustReason = ball.trustReason || "Result not trustworthy";
    ball.broadcast = `Result held: ${ball.trustReason}`;
  }
  const reached = ball.players?.ballReachedBatter ?? res?.players?.ballReachedBatter;
  const contactT = ball.players?.contact?.t ?? res?.players?.contact?.t;
  const missed = (ball.players ?? res?.players)?.missed === true;
  return { ok: true, ball, held, checks, stance, duplicate, confirmedContact: !missed && (reached === true || (Number.isFinite(contactT) && reached !== false)) };
}
