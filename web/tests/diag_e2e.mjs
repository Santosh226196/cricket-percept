// Replay one real service response through the exact web analysis pipeline.
import fs from 'node:fs';
import { analyseClipTracks } from '../src/lib/clipAnalysis.js';
import { canonicalResult } from '../src/lib/canonical.js';
import { fuseShot } from '../src/lib/shotFusion.js';
import { wagonShots, wagonSummary } from '../src/lib/wagon3d.js';
import { shotAngleOf, carryOf, isShot } from '../src/lib/battingCharts.js';

const file = process.argv[2] || '/private/var/folders/r5/9fhh38ld1zx8_8vxyn1bgvl40000gn/T/e2e.json';
const data = JSON.parse(fs.readFileSync(file, 'utf8'));
const a = data.analyse || {};
const res = {
  pts: a.points || [],
  alternatives: a.alternatives || [],
  width: a.width,
  height: a.height,
  players: a.players || {},
  warnings: a.warnings || [],
};
const result = analyseClipTracks(res, {
  cam: { f: 1068, height: 1.6, tiltDeg: 5, z0: 24.12, facing: -1 },
  cameraEnd: 'bowler', lockEnd: true, side: 'batting', hand: 'right',
  ropeM: 65, n: 1, ms: 0,
});
console.log('video:', data.video);
console.log('service ok:', a.ok, 'reason:', a.reason || null, 'points:', res.pts.length);
// MatchCentre treats a completed Python run that refuses to call it a delivery
// as a diagnostic, not a crashed engine: it never hands that clip to the coarser
// browser scan. Mirror that branch here so the harness cannot "fix" a refusal
// by re-reading the same pixels and guessing a shot.
if (a.ok === false && a.reason) {
  console.log('web ok: false reason: No delivery found — ' + a.reason);
  process.exit(1);
}
console.log('web ok:', result.ok, 'reason:', result.reason || null);
if (!result.ok) process.exit(1);
const ball = result.ball;
const pick = res.players.batterPick || {};
console.log('batter:', {
  box: res.players.batter,
  confidence: pick.confidence,
  reliable: pick.reliable,
  chosenReason: pick.chosen?.reason,
  contacts: res.players.contact,
  reached: res.players.ballReachedBatter,
});
console.log('ball:', {
  contact: ball.contact,
  contactT: ball.contactT,
  shot: ball.shot,
  shotType: ball.shotType,
  angleDeg: ball.angleDeg,
  carry: ball.carry,
  speed: ball.speed,
  power: ball.power,
  runs: ball.runs,
  runDetail: ball.runDetail,
  plausibility: ball.plausibility,
});
const fused = fuseShot(ball, data.shot?.ok ? data.shot : null, { modelTrusted: false });
console.log('shot model:', { ok: data.shot?.ok, label: data.shot?.label, confidence: data.shot?.confidence });
console.log('shot fusion:', fused && {
  label: fused.label, confidence: fused.confidence, source: fused.source,
  agreement: fused.agreement, model: fused.model, note: fused.note,
});
const logged = canonicalResult(ball);
const shots = wagonShots([logged], { hand: 'right', labelOf: (d) => d.shot || d.shotTypeLabel || 'Shot' });
console.log('wagon:', {
  isShot: isShot(logged),
  angle: shotAngleOf(logged),
  carry: carryOf(logged),
  lines: shots.length,
  summary: wagonSummary(shots),
  first: shots[0] && { angle: shots[0].angle, carry: shots[0].carryM, runs: shots[0].runs, label: shots[0].label },
});
