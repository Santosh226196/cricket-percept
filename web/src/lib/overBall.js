// overBall.js — one ball the engine cut out of a long video, analysed and judged
// exactly like a clip of a single delivery.

import { analyseOnServer, storedClip } from "./serverEngine.js";
import { judgeBall } from "./judgeBall.js";
import { issue } from "./trackGuard.js";
import { broadcastCall, isDot } from "./match.js";

/** Names a ball for good: the same video uploaded again gives the same key. */
export const overBallKey = (video, ball) => `over:${video}:${ball.at}`;

/**
 * @param ball  { clip, start, end, at } from the ball finder (times inside its own clip)
 * @param settings  what judgeBall needs, plus `video` (id of the long video)
 * @returns {Promise<{ kind:"scored"|"held"|"none", ball?, reason?, checks?, stance? }>}
 */
export async function analyseOverBall(ball, settings, { signal, analyse = analyseOnServer, now = () => performance.now() } = {}) {
  const started = now();
  const { side = "both", hand = "right", cameraEnd = "bowler" } = settings;
  const res = await analyse(storedClip(ball.clip), { signal, startSeconds: ball.start, endSeconds: ball.end, cameraEnd, hand, side, timeoutMs: 240000 });
  if (!res || res.error) return { kind: "none", reason: res?.error || "The engine gave no answer." };
  if (res.engineDiagnostic) return { kind: "none", reason: res.reason };
  if (res.partialSwingOnly) return { kind: "none", reason: `${res.reason || "Ball not tracked"}. Only the batter's movement was seen, so there is no speed or direction.` };
  const verdict = judgeBall(res, {
    ...settings, ms: Math.round(now() - started), clipKey: overBallKey(settings.video, ball), engine: `python-${res.detector || "server"}`,
    fallbacks: (res.warnings || []).map((w) => issue(w.id, w.level || "warn", w.label || "Analysis warning", w.detail || "")),
    warnings: res.warnings || [], window: [ball.start, ball.end],
  });
  if (!verdict.ok) return { kind: "none", reason: verdict.reason, stance: verdict.stance };
  const { ball: result, checks, stance } = verdict;
  result.videoAt = ball.at;
  return verdict.held
    ? { kind: "held", ball: { ...result, untrusted: true }, reason: result.trustReason, checks, stance }
    : { kind: "scored", ball: result, checks, stance };
}

/** A ball the video could not settle, with the result the user gave. Nothing else about it is known. */
export function ballByHand(found, runs, { video, hand = "right", side = "both", n = 1, id = `hand-${Date.now()}` }) {
  const out = runs === -1;
  const ball = {
    id, n, side, hand, runs, batterRuns: Math.max(0, runs), extras: 0, legalBall: true, dot: isDot(runs), wicket: null,
    runsCorrected: true, contact: false, shot: out ? "WICKET" : isDot(runs) ? "DOT BALL" : "Not measured", angleDeg: null, carry: null, speed: null, power: null,
    lengthM: null, lengthZone: "–", line: "–", movement: "–", clipKey: overBallKey(video, found), videoAt: found.at,
    runDetail: { runs, reason: "Scored by you; the video did not give a reliable result", probs: null },
  };
  return { ...ball, broadcast: broadcastCall(ball) };
}

const videoOf = (ball) => /^over:([^:]+):/.exec(ball?.clipKey || "")?.[1] ?? null;
/**
 * Adds a ball where it was bowled: a later one may already be in the log.
 * @param videos  ids of videos that were added together, in filming order
 */
export function logInOrder(log, ball, videos = []) {
  const video = videoOf(ball), place = videos.indexOf(video);
  const later = video == null ? -1 : log.findIndex((d) => (videoOf(d) === video ? d.videoAt > ball.videoAt : place >= 0 && videos.indexOf(videoOf(d)) > place));
  return later < 0 ? [...log, ball] : [...log.slice(0, later), ball, ...log.slice(later)];
}
