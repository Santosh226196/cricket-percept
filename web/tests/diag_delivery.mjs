import fs from 'node:fs';
import { trackToWorld } from '../src/lib/pitch.js';
import { camForEnd } from '../src/lib/cameraEnd.js';
import { bowlReport, validateBowl, findContact, shotReport, validateShot } from '../src/lib/pitch.js';
import { analyseDelivery } from '../src/lib/delivery.js';
import { calibrateFromBatter } from '../src/lib/clipAnalysis.js';
import { cleanPixelTrack, stitchTracks } from '../src/lib/trackGuard.js';

const data = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const a = data.analyse;
const w = a.width, h = a.height;
const main = cleanPixelTrack(a.points, { width: w, height: h });
const cam = camForEnd('bowler', { cx: w / 2, cy: h / 2, f: 1068, height: 1.6, tiltDeg: 5 }, 20.12);
const calCam = calibrateFromBatter(a.players, cam, h) || cam;
const world = trackToWorld(main.pts, calCam);
console.log('points kept', main.pts.length, main.report);
console.log('world');
for (const p of world) console.log(p.t.toFixed(3), p.x.toFixed(2), p.y.toFixed(2), p.z.toFixed(2));
const bowl = bowlReport(world, { hand: 'right', pitchLen: 20.12 });
const bc = validateBowl(bowl, world, { pitchLen: 20.12 });
console.log('bowl', bowl && { bounce: bowl.bounce, length: bowl.length, line: bowl.line }, 'check', bc);
const ct = a.players.contact?.t;
console.log('findContact', findContact(world, { bounceT: bowl?.bounce?.t, contactT: ct }));
for (const contact of [null, 0, 2, 3]) {
  const shot = contact == null ? null : shotReport(world.slice(contact), { hand: 'right', ropeM: 65 });
  if (shot) console.log('shot from', contact, 'check', validateShot(shot), 'dir', shot.direction, 'distance', shot.distance);
}
for (const side of ['batting', 'bowling']) {
  const r = analyseDelivery(world, { side, hand: 'right', pitchLen: 20.12, ropeM: 65, contactT: ct });
  console.log(side, r.ok ? { shot: r.ball.shot, contact: r.ball.contact, runs: r.ball.runs, reason: r.ball.runDetail?.reason } : r);
}
const gw = trackToWorld(main.pts, calCam, { groundFrom: ct });
console.log('ground world');
for (const p of gw) console.log(p.t.toFixed(3), p.x.toFixed(2), p.y.toFixed(2), p.z.toFixed(2));
const gr = analyseDelivery(gw, { side: 'batting', hand: 'right', pitchLen: 20.12, ropeM: 65, contactT: ct });
console.log('ground batting', gr.ok ? {
  shot: gr.ball.shot, contact: gr.ball.contact, contactT: gr.ball.contactT,
  angle: gr.ball.angleDeg, carry: gr.ball.carry, runs: gr.ball.runs, reason: gr.ball.runDetail?.reason,
} : gr);
