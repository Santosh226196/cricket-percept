/**
 * Shot lines for the 3D wagon wheel, built only from what was logged.
 *
 * Angle convention matches the 2D wagon wheel: 0° = straight back past the
 * bowler, + = the batter's off side. Display axes match Field3D: striker's
 * stumps at the origin, +z toward the bowler, and the broadcast view (from
 * behind the bowler) puts a right-hander's off side on screen-left (−x).
 *
 * Nothing is invented:
 *  - no measured angle → the ball is not drawn;
 *  - no measured carry → a short "direction only" stub, never a landing;
 *  - flight height comes from the tracked launch (an estimate) or the shot is
 *    drawn along the ground and marked "height not measured";
 *  - a four whose carry stops short of the rope rolls on to the rope only
 *    because the scorecard says it reached it.
 */
import { WAGON_ZONES } from "./match.js";
import { PITCH_M } from "./cricketMath.js";

export const CONTACT_H = 0.8;          // typical bat-ball contact height (m), start of each line
export const STUB_M = 9;               // length of a direction-only stub
export const RUN_COLORS = { 0: "#9fb3a6", 1: "#ffffff", 2: "#8fc4ff", 3: "#8fc4ff", 4: "#d4f24a", 5: "#d4f24a", 6: "#ffb020" };

const fin = (v) => typeof v === "number" && Number.isFinite(v);
const norm = (a) => {
  let x = a % 360;
  if (x > 180) x -= 360;
  if (x < -180) x += 360;
  return x;
};

/** Display (x, z) for a distance r along shot angle `deg`. */
export function groundPoint(deg, r, hand = "right") {
  const a = (deg * Math.PI) / 180;
  const handSign = hand === "left" ? -1 : 1;
  return { x: -handSign * Math.sin(a) * r, z: Math.cos(a) * r };
}

/**
 * The ground is drawn like a real one: the boundary circle is centred on the
 * middle of the pitch, so it is further from the striker straight down the
 * ground than behind square. The scoring rule measures carry from the striker
 * against one rope distance, so each line is scaled along its own ray: a
 * carry equal to the rope distance lands on the drawn rope in every direction.
 */
/** How far down the pitch the middle of the ground is. In a box-cricket net the
    batter plays from one end, so there it is close to the batter instead. */
export function groundCentre(ropeM = 65) {
  return (PITCH_M / 2) * Math.max(0, Math.min(1, (ropeM - 25) / 30));
}

export function boundaryRadius(ropeM = 65) {
  return Math.hypot(ropeM, groundCentre(ropeM));
}

export function boundaryDistance(deg, ropeM = 65) {
  const a = (deg * Math.PI) / 180;
  const dz = Math.cos(a), cz = groundCentre(ropeM), R = boundaryRadius(ropeM);
  // |t·(sin a, cos a) − (0, cz)| = R  →  t² − 2t·cz·cos a + cz² − R² = 0
  return dz * cz + Math.sqrt((dz * cz) ** 2 - (cz * cz - R * R));
}

function shotAngle(d) {
  for (const v of [d?.angleDeg, d?.angle, d?.direction?.angleDeg,
    d?.track?.shot?.angleDeg, d?.shotResult?.direction?.angleDeg]) {
    if (fin(v)) return v;
  }
  return null;
}

function shotCarry(d) {
  if (d?.carryUnavailable || d?.track?.shot?.carryUnavailable ||
      d?.carryUnavailableReason || d?.angles?.bat?.carryUnavailable) return null;
  for (const v of [d?.carry, d?.distance, d?.shotResult?.distance, d?.shotResult?.carry,
    d?.track?.shot?.distance]) {
    if (fin(v)) return v;
  }
  return null;
}

/** Highest point of the tracked flight, if one was logged (estimate). */
function apexOf(d) {
  const path = d?.track?.shot?.path || d?.shotResult?.path;
  if (Array.isArray(path) && path.length >= 3) {
    const ys = path.map((p) => p?.y).filter(fin);
    if (ys.length) return Math.max(...ys);
  }
  const h = d?.angles?.bat?.maxHeightM ?? d?.maxHeightM ?? d?.shotResult?.maxHeight;
  return fin(h) ? h : null;
}

/**
 * @returns {Array<{id, n, label, angle, zone, runs, carry, carryKnown, apex,
 *   heightKnown, aerial, rollTo, points: Array<{x,y,z}>, land, end, estimate}>}
 */
export function wagonShots(deliveries = [], { hand = "right", ropeM = 65, labelOf } = {}) {
  const out = [];
  deliveries.forEach((d, i) => {
    if (!d) return;
    const angle = shotAngle(d);
    if (angle == null) return;
    // A delivery that was never hit has no wagon line, whatever its angle.
    if (d.contact === false || d.shot === "NO CONTACT") return;
    const runs = fin(d.runs) ? d.runs : null;
    const carryValue = shotCarry(d);
    const carry = carryValue != null && carryValue > 0 ? carryValue : null;
    const carryKnown = carry != null;
    const apexRaw = apexOf(d);
    const heightKnown = carryKnown && fin(apexRaw);
    const apex = heightKnown ? Math.max(CONTACT_H, apexRaw) : null;
    // No measured height, but it left the ground: from the launch angle, or because a six has to fly.
    const launch = d?.angles?.bat?.launchDeg;
    const guess = !carryKnown || heightKnown ? null
      : fin(launch) && launch > 8 ? (carry * Math.tan((Math.min(launch, 70) * Math.PI) / 180)) / 4
      : runs === 6 ? carry * 0.16 : null;
    const top = heightKnown ? apex : guess != null ? Math.max(CONTACT_H, guess) : null;
    const aerial = top != null && top > 1.6;
    // A score entered by hand can say 2 for a carry past this rope: only a six is drawn over it.
    const reach = !carryKnown ? STUB_M : runs != null && runs !== 6 ? Math.min(carry, ropeM - 1) : carry;
    const scale = boundaryDistance(angle, ropeM) / ropeM;      // metres → drawn metres on this ray

    const points = [];
    const steps = 40;
    for (let k = 0; k <= steps; k++) {
      const u = k / steps;
      const r = (0.6 + (reach - 0.6) * u) * (carryKnown ? scale : 1);
      const { x, z } = groundPoint(angle, r, hand);
      let y;
      if (aerial) {
        // Parabola from the contact height through the apex to the ground.
        // Peak at mid-carry: y(0.5) = apex, y(1) = 0.
        const a = (top - CONTACT_H * 0.5) / 0.25;
        y = Math.max(0.05, CONTACT_H * (1 - u) + a * u * (1 - u));
      } else {
        y = Math.max(0.06, CONTACT_H * Math.max(0, 1 - u * 6));   // drops to the turf in the first metres
      }
      points.push({ x, y, z });
    }
    const land = points[points.length - 1];
    let rollTo = null;
    if (carryKnown && runs === 4 && carry < ropeM) {
      const p = groundPoint(angle, boundaryDistance(angle, ropeM) - 0.4, hand);
      rollTo = { x: p.x, y: 0.06, z: p.z };
    } else if (carryKnown && runs !== 6 && carry < ropeM) {
      // On to where it was fielded, or to where it would stop.
      const total = fin(d.runDetail?.stop?.s) ? d.runDetail.stop.s : fin(d.runDetail?.rollM) ? carry + d.runDetail.rollM : carry;
      if (total > carry + 1) { const p = groundPoint(angle, Math.min(total, ropeM - 1) * scale, hand); rollTo = { x: p.x, y: 0.06, z: p.z }; }
    }
    const a = norm(angle);
    out.push({
      id: d.id ?? i,
      n: labelOf?.get?.(d.id) ?? i + 1,
      label: d.shot && d.shot !== "–" ? d.shot : "Shot",
      angle,
      zone: WAGON_ZONES.find((z) => a >= z.lo && a < z.hi)?.key || "Other",
      runs,
      carry,
      carryKnown,
      apex,
      heightKnown,
      aerial,
      rollTo,
      points,
      land: carryKnown ? land : null,
      end: rollTo || land,
      offSide: a > 0,
      estimate: true,
      manual: !d.track && !d.angles,
    });
  });
  return out;
}

/** Totals for the panel: where the runs went, counted from the drawn shots. */
export function wagonSummary(shots = []) {
  const s = { shots: shots.length, runs: 0, off: 0, leg: 0, straight: 0, aerial: 0, fours: 0, sixes: 0, measuredCarry: 0 };
  for (const x of shots) {
    const r = x.runs > 0 ? x.runs : 0;
    s.runs += r;
    if (Math.abs(norm(x.angle)) < 12) s.straight += r;
    else if (x.offSide) s.off += r;
    else s.leg += r;
    if (x.aerial) s.aerial += 1;
    if (x.runs === 4) s.fours += 1;
    if (x.runs === 6) s.sixes += 1;
    if (x.carryKnown) s.measuredCarry += 1;
  }
  return s;
}

/** The nine areas of the 3D wheel (hand-relative degrees, + = off side). */
export const AREAS_3D = [
  [-150, -90, "Fine leg"], [-90, -60, "Square leg"], [-60, -30, "Mid-wicket"], [-30, -12, "Mid-on"],
  [-12, 12, "Straight"], [12, 30, "Mid-off"], [30, 60, "Cover"], [60, 90, "Point"], [90, 150, "Third man"],
];

/** Runs and shots in each area; the arc behind the keeper counts to its nearer side. */
export function zoneRuns(shots = []) {
  const areas = AREAS_3D.map(([lo, hi, name]) => ({ lo, hi, name, runs: 0, shots: 0 }));
  for (const s of shots) {
    const a = Math.max(-149.9, Math.min(149.9, norm(s.angle)));
    const z = areas.find((q) => a >= q.lo && a < q.hi);
    z.shots += 1; z.runs += s.runs > 0 ? s.runs : 0;
  }
  return areas;
}
