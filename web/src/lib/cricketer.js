/**
 * A human cricketer for the 3D views, built in code (no downloaded model).
 *
 * The body is described once, standing with the arms a little away from the
 * sides, as smooth volumes: skin, shirt, trousers, shoes, and the batter's or
 * keeper's kit. Those become one surface that bends with a skeleton of 17 bones
 * of fixed, human lengths. A pose names where the hips, shoulders, hands and
 * feet are; elbows and knees follow from the bone lengths.
 *
 * Metres. Standing figure: faces +z, y up, its left side at +x.
 */
import * as THREE from "three";

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const mix = (a, b, u) => a + (b - a) * u;
const step = (a, b, v) => { const u = clamp((v - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };

export const BODY = { height: 1.78, hip: 0.092, hipY: 0.93, shoulder: 0.18, torso: 0.51, upperArm: 0.29, foreArm: 0.26, thigh: 0.43, shin: 0.42, ankle: 0.08 };
const ARM = [0.6157, -0.788];                              // direction of the hanging left arm (x, y)
const SH_Y = BODY.hipY + BODY.torso;
const armAt = (s, d, z = 0) => [s * (BODY.shoulder + ARM[0] * d), SH_Y + ARM[1] * d, z];
/** Middle of a closed fist, from the wrist: along the hand, and towards the palm. */
const FIST = [0.078, 0.032];

/* ── volumes ───────────────────────────────────────────────────────────── */
const cap = (a, b, r1, r2 = r1, sx = 1, sz = 1) => {
  const [ax, ay, az] = [a[0] / sx, a[1], a[2] / sz], dx = b[0] / sx - ax, dy = b[1] - ay, dz = b[2] / sz - az;
  const n = dx * dx + dy * dy + dz * dz || 1e-9, k = Math.min(sx, sz, 1);
  return (x, y, z) => {
    const px = x / sx - ax, py = y - ay, pz = z / sz - az, h = Math.max(0, Math.min(1, (px * dx + py * dy + pz * dz) / n));
    return (Math.hypot(px - dx * h, py - dy * h, pz - dz * h) - r1 - (r2 - r1) * h) * k;
  };
};
const ell = (c, r) => (x, y, z) => {
  const px = (x - c[0]) / r[0], py = (y - c[1]) / r[1], pz = (z - c[2]) / r[2], k = Math.hypot(px, py, pz);
  return k < 1e-6 ? -Math.min(...r) : (k * (k - 1)) / Math.hypot(px / r[0], py / r[1], pz / r[2]);
};
const join = (list, k) => (x, y, z) => {
  let d = list[0](x, y, z);
  for (let i = 1; i < list.length; i++) { const e = list[i](x, y, z), h = Math.max(k - Math.abs(d - e), 0) / k; d = Math.min(d, e) - h * h * k * 0.25; }
  return d;
};
const both = (make) => [1, -1].flatMap(make);

/** Surface of a volume as a mesh: one point per boundary cell, pulled onto the surface. */
export function surface(f, [lo, hi], h) {
  const n = [0, 1, 2].map((i) => Math.max(2, Math.ceil((hi[i] - lo[i]) / h))), [nx, ny, nz] = n;
  const sx = nx + 1, sy = ny + 1, val = new Float32Array(sx * sy * (nz + 1)), id = (i, j, k) => i + sx * (j + sy * k);
  for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) val[id(i, j, k)] = f(lo[0] + i * h, lo[1] + j * h, lo[2] + k * h);
  const cell = new Int32Array(nx * ny * nz).fill(-1), cid = (i, j, k) => i + nx * (j + ny * k), pos = [], nor = [], idx = [];
  const e = h * 0.35, grad = (x, y, z) => { const g = [f(x + e, y, z) - f(x - e, y, z), f(x, y + e, z) - f(x, y - e, z), f(x, y, z + e) - f(x, y, z - e)], l = Math.hypot(...g) || 1; return g.map((v) => v / l); };
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = [];
    let inside = 0;
    for (let q = 0; q < 8; q++) { const v = val[id(i + (q & 1), j + ((q >> 1) & 1), k + (q >> 2))]; c.push(v); if (v < 0) inside++; }
    if (!inside || inside === 8) continue;
    let x = 0, y = 0, z = 0, m = 0;
    for (let a = 0; a < 8; a++) for (const b of [1, 2, 4]) {
      if (a & b || (c[a] < 0) === (c[a | b] < 0)) continue;
      const u = c[a] / (c[a] - c[a | b]);
      x += (a & 1) + (b === 1 ? u : 0); y += ((a >> 1) & 1) + (b === 2 ? u : 0); z += (a >> 2) + (b === 4 ? u : 0); m++;
    }
    let p = [lo[0] + (i + x / m) * h, lo[1] + (j + y / m) * h, lo[2] + (k + z / m) * h];
    const g = grad(...p), d = clamp(f(...p), -h * 0.4, h * 0.4);
    p = p.map((v, q) => v - g[q] * d);
    cell[cid(i, j, k)] = pos.length / 3; pos.push(...p); nor.push(...grad(...p));
  }
  const quad = (a, b, c, d, flip) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; if (flip) idx.push(a, c, b, a, d, c); else idx.push(a, b, c, a, c, d); };
  for (let k = 1; k < nz; k++) for (let j = 1; j < ny; j++) for (let i = 1; i < nx; i++) {
    const v = val[id(i, j, k)] < 0;
    if (v !== val[id(i + 1, j, k)] < 0) quad(cell[cid(i, j - 1, k - 1)], cell[cid(i, j, k - 1)], cell[cid(i, j, k)], cell[cid(i, j - 1, k)], !v);
    if (v !== val[id(i, j + 1, k)] < 0) quad(cell[cid(i - 1, j, k - 1)], cell[cid(i - 1, j, k)], cell[cid(i, j, k)], cell[cid(i, j, k - 1)], !v);
    if (v !== val[id(i, j, k + 1)] < 0) quad(cell[cid(i - 1, j - 1, k)], cell[cid(i, j - 1, k)], cell[cid(i, j, k)], cell[cid(i - 1, j, k)], !v);
  }
  return { pos, nor, idx };
}

/* ── skeleton ──────────────────────────────────────────────────────────── */
const L = "L", R = "R", SIDES = [[L, 1], [R, -1]];
export const BONES = ["pelvis", "spine", "chest", "neck", "head", ...SIDES.flatMap(([s]) => [`upper${s}`, `fore${s}`, `hand${s}`, `thigh${s}`, `shin${s}`, `foot${s}`])];
const BONE = Object.fromEntries(BONES.map((b, i) => [b, i]));
const REST = { pelvis: [0, BODY.hipY, 0], spine: [0, 1.1, 0], chest: [0, 1.28, 0], neck: [0, 1.49, -0.015], head: [0, 1.57, -0.008] };
const VOLUME = { pelvis: cap([-0.06, 0.96, 0], [0.06, 0.96, 0], 0.11), spine: cap([0, 1.08, 0], [0, 1.18, 0], 0.115), chest: cap([-0.08, 1.36, 0], [0.08, 1.36, 0], 0.11), neck: cap([0, 1.49, -0.015], [0, 1.55, -0.01], 0.055), head: cap([0, 1.63, 0], [0, 1.7, 0], 0.09) };
for (const [s, m] of SIDES) {
  const el = BODY.upperArm, wr = el + BODY.foreArm;
  REST[`upper${s}`] = armAt(m, 0); REST[`fore${s}`] = armAt(m, el); REST[`hand${s}`] = armAt(m, wr);
  REST[`thigh${s}`] = [m * BODY.hip, BODY.hipY, 0]; REST[`shin${s}`] = [m * BODY.hip, BODY.hipY - BODY.thigh, 0]; REST[`foot${s}`] = [m * BODY.hip, BODY.ankle, 0];
  VOLUME[`upper${s}`] = cap(armAt(m, 0.02), armAt(m, el), 0.055); VOLUME[`fore${s}`] = cap(armAt(m, el), armAt(m, wr), 0.045, 0.03); VOLUME[`hand${s}`] = cap(armAt(m, wr), armAt(m, wr + 0.12), 0.035);
  VOLUME[`thigh${s}`] = cap(REST[`thigh${s}`], REST[`shin${s}`], 0.085, 0.062); VOLUME[`shin${s}`] = cap(REST[`shin${s}`], REST[`foot${s}`], 0.062, 0.05); VOLUME[`foot${s}`] = cap(REST[`foot${s}`], [m * BODY.hip, 0.04, 0.12], 0.045);
}
/** A turned frame whose x runs along `d` and whose y leans to `p`. */
const frame = (d, p) => {
  const x = d.clone().normalize(), y = p.clone().addScaledVector(x, -p.dot(x));
  if (y.lengthSq() < 1e-8) y.set(x.y, x.z, x.x).addScaledVector(x, -(x.y * x.x + x.z * x.y + x.x * x.z));
  y.normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, x.clone().cross(y)));
};
// Each bone's own frame while standing; a pose gives the same frame turned.
const REST_AXES = Object.fromEntries(BONES.map((b) => {
  const m = b.endsWith(R) ? -1 : 1;
  if (/^(upper|fore)/.test(b)) return [b, [V(m * ARM[0], ARM[1], 0), V(0, 0, -1)]];     // the elbow points back
  if (/^hand/.test(b)) return [b, [V(m * ARM[0], ARM[1], 0), V(0, 0, 1)]];             // the thumb points forward
  if (/^(thigh|shin)/.test(b)) return [b, [V(0, -1, 0), V(0, 0, 1)]];                  // the knee points forward
  if (/^foot/.test(b)) return [b, [V(0, 0, 1), V(0, 1, 0)]];
  return [b, [V(0, 1, 0), V(1, 0, 0)]];
}));
const INVERSE = BONES.map((b) => new THREE.Matrix4().compose(V(...REST[b]), frame(...REST_AXES[b]), V(1, 1, 1)).invert());

/* ── the body and the kit ──────────────────────────────────────────────── */
const EL = BODY.upperArm, WR = EL + BODY.foreArm, HX = BODY.hip;
const fold = (x, y, z, k) => 0.0035 * k * Math.sin(y * 62 + 2.2 * Math.sin(x * 27 + z * 19)) * Math.sin(x * 21 - z * 33 + y * 9);
const along = (m, x, y) => (m * x - BODY.shoulder) * ARM[0] + (y - SH_Y) * ARM[1];        // distance down the arm

const PARTS = {
  head: { box: [[-0.1, 1.44, -0.13], [0.1, 1.8, 0.13]], h: 0.0085, bones: ["chest", "neck", "head"], f: (() => {
    const face = join([ell([0, 1.688, -0.012], [0.076, 0.093, 0.096]), ell([0, 1.612, 0.018], [0.057, 0.05, 0.068]), ell([0, 1.692, 0.062], [0.05, 0.016, 0.026]), ell([0, 1.583, 0.06], [0.025, 0.018, 0.022])], 0.035), skull = join([face, cap([0, 1.44, -0.024], [0, 1.6, -0.03], 0.056, 0.05)], 0.02);
    const eyes = both((m) => ell([m * 0.031, 1.662, 0.094], [0.018, 0.0105, 0.016]));
    const more = [cap([0, 1.66, 0.086], [0, 1.632, 0.104], 0.008, 0.014), ell([0, 1.607, 0.082], [0.022, 0.008, 0.01]), ...both((m) => ell([m * 0.077, 1.652, -0.004], [0.011, 0.03, 0.019]))];
    return (x, y, z) => { let d = skull(x, y, z); for (const e of eyes) d = Math.max(d, -e(x, y, z)); for (const e of more) { const q = e(x, y, z), h = Math.max(0.012 - Math.abs(d - q), 0) / 0.012; d = Math.min(d, q) - h * h * 0.003; } return d; };
  })(), paint: (c, x, y, z) => (y > 1.645
    ? [c.skin, c.hair, Math.min(z - 0.05, 0.0165 - Math.abs(Math.abs(x) - 0.032), 0.0042 - Math.abs(y - 1.683 + Math.abs(Math.abs(x) - 0.032) * 0.2))]
    : [c.skin, c.lips, Math.min(z - 0.06, 0.0065 - Math.hypot(x * 0.3, y - 1.607))]) },
  hair: { box: [[-0.1, 1.6, -0.14], [0.1, 1.8, 0.08]], h: 0.012, bones: ["head"], f: (() => { const s = ell([0, 1.688, -0.018], [0.082, 0.1, 0.1]); return (x, y, z) => Math.max(s(x, y, z), 1.625 - y, z - (y - 1.66) * 0.9 - 0.012); })(), paint: (c) => [c.hair, c.hair, -1] },
  arms: { sides: true, box: (m) => m > 0 ? [[0.26, 0.96, -0.08], [0.56, 1.32, 0.08]] : [[-0.56, 0.96, -0.08], [-0.26, 1.32, 0.08]], h: 0.013, bones: (s) => [`upper${s}`, `fore${s}`, `hand${s}`],
    f: (m) => { const a = join([cap(armAt(m, 0.14), armAt(m, EL), 0.047, 0.038), cap(armAt(m, EL - 0.01), armAt(m, EL + 0.08, 0.003), 0.038, 0.039), cap(armAt(m, EL + 0.08, 0.003), armAt(m, WR), 0.039, 0.026, 1, 1.08)], 0.02); return (x, y, z) => Math.max(a(x, y, z), 0.17 - along(m, x, y), along(m, x, y) - WR - 0.012); }, paint: (c) => [c.skin, c.skin, -1] },
  hands: { sides: true, box: (m) => m > 0 ? [[0.44, 0.8, -0.07], [0.66, 1.04, 0.1]] : [[-0.66, 0.8, -0.07], [-0.44, 1.04, 0.1]], h: 0.0085, bones: (s) => [`hand${s}`],
    f: (m) => {
      const at = (d, n, z) => { const p = armAt(m, WR + d, z); return [p[0] - m * 0.788 * n, p[1] - 0.6157 * n, z]; }, list = [cap(at(-0.02, 0, 0), at(0.03, 0, 0), 0.027)];
      [[0.03, 0.074], [0.01, 0.084], [-0.01, 0.078], [-0.029, 0.062]].forEach(([z, len]) => list.push(cap(at(0.03, 0, z * 0.7), at(0.09, 0.002, z), 0.019, 0.014), cap(at(0.09, 0.002, z), at(0.09 + len * 0.55, 0.012, z), 0.012, 0.0105), cap(at(0.09 + len * 0.55, 0.012, z), at(0.09 + len * 0.95, 0.034, z), 0.0105, 0.009)));
      list.push(cap(at(0.025, 0.006, 0.026), at(0.06, 0.018, 0.052), 0.017, 0.013), cap(at(0.06, 0.018, 0.052), at(0.092, 0.03, 0.058), 0.013, 0.0105));
      return join(list, 0.01);
    }, paint: (c) => [c.skin, c.skin, -1] },
  shirt: { box: [[-0.42, 0.85, -0.18], [0.42, 1.54, 0.18]], h: 0.0165, bones: ["pelvis", "spine", "chest", "upperL", "upperR"], f: (() => {
    const body = join([cap([0, 0.92, -0.008], [0, 1.02, -0.006], 0.186, 0.156, 1, 0.74), cap([0, 1.02, -0.006], [0, 1.2, 0], 0.142, 0.142, 1, 0.78), ell([0, 1.31, 0.004], [0.176, 0.19, 0.128]), ...both((m) => cap([0, 1.485, -0.022], [m * 0.14, 1.445, -0.014], 0.05, 0.062)), ...both((m) => ell([m * 0.072, 1.345, 0.062], [0.075, 0.06, 0.05]))], 0.06);
    const arm = both((m) => cap(armAt(m, 0), armAt(m, 0.3), 0.066, 0.07, 1, 0.96)), neck = ell([0, 1.53, 0.012], [0.07, 0.075, 0.074]);
    const collar = (x, y, z) => Math.hypot(Math.hypot(x, z + 0.012) - 0.069, (y - 1.484 + (z + 0.012) * 0.32) * 0.75) - 0.013;
    return (x, y, z) => {
      let d = body(x, y, z);
      arm.forEach((a, i) => { const m = i ? -1 : 1, t = along(m, x, y), q = Math.max(a(x, y, z), t - 0.222), h = Math.max(0.045 - Math.abs(d - q), 0) / 0.045; d = Math.min(d, q) - (t < 0.15 ? h * h * 0.011 : 0); });
      d = Math.min(Math.max(d, -neck(x, y, z)), collar(x, y, z));
      return Math.max(d + fold(x, y, z, 1.25 - step(1.1, 1.4, y)), 0.885 + 0.02 * Math.abs(x) - y);
    };
  })(), paint: (c, x, y, z) => {
    const t = Math.max(along(1, x, y), along(-1, x, y)), across = Math.abs(x);
    if (across > 0.2 && t > 0.06) return [c.shirt, c.trim, t - 0.196];
    if (y > 1.4) return [c.shirt, c.trim, Math.min(y - 1.452, 0.093 - Math.hypot(x, z + 0.012))];
    return [c.shirt, c.panel, Math.min(across - 0.128, 1.32 - y)];
  } },
  trousers: { box: [[-0.24, 0.06, -0.18], [0.24, 1.08, 0.17]], h: 0.0175, bones: ["pelvis", "thighL", "thighR", "shinL", "shinR"], f: (() => {
    const hips = join([ell([0, 0.985, -0.008], [0.156, 0.12, 0.112]), ...both((m) => ell([m * 0.072, 0.925, -0.05], [0.082, 0.09, 0.078]))], 0.05);
    const leg = both((m) => join([cap([m * 0.086, 0.91, 0.002], [m * HX, 0.51, 0.006], 0.085, 0.066), cap([m * HX, 0.5, 0.006], [m * HX, 0.3, -0.012], 0.066, 0.064), cap([m * HX, 0.3, -0.01], [m * (HX + 0.002), 0.09, -0.004], 0.063, 0.058)], 0.03));
    return (x, y, z) => { const q = Math.min(leg[0](x, y, z), leg[1](x, y, z)), d = hips(x, y, z), h = Math.max(0.05 - Math.abs(d - q), 0) / 0.05; return Math.max(Math.min(d, q) - h * h * 0.0125 + fold(x, y, z, 0.7 + 1.3 * step(0.25, 0.1, y) + 0.8 * step(0.14, 0.02, Math.abs(y - 0.5))), 0.075 - y, y - 1.05); };
  })(), paint: (c, x, y, z) => [c.trousers, c.stripe, Math.min(Math.abs(x) - 0.115, 0.013 - Math.abs(z + 0.002))] },
  shoes: { sides: true, box: (m) => m > 0 ? [[0.02, -0.02, -0.12], [0.17, 0.14, 0.21]] : [[-0.17, -0.02, -0.12], [-0.02, 0.14, 0.21]], h: 0.0115, bones: (s) => [`foot${s}`],
    f: (m) => { const s = join([cap([m * HX, 0.046, -0.045], [m * (HX + 0.008), 0.034, 0.13], 0.046, 0.036), cap([m * HX, 0.1, -0.012], [m * HX, 0.05, 0.05], 0.044, 0.04), cap([m * (HX + 0.012), 0.02, 0.05], [m * (HX + 0.01), 0.02, 0.13], 0.044, 0.04, 1, 1)], 0.03); return (x, y, z) => Math.max(s(x, y, z), 0.002 - y, y - 0.112); },
    paint: (c, x, y, z) => (y < 0.032 ? [c.shoe, c.sole, 0.02 - y] : [c.shoe, c.trim, Math.min(0.008 - Math.abs(y - 0.058 + z * 0.25), 0.05 - Math.abs(z - 0.02))]) },
  capHat: { box: [[-0.11, 1.67, -0.14], [0.11, 1.82, 0.2]], h: 0.01, bones: ["head"], f: (() => {
    const dome = ell([0, 1.7, -0.014], [0.087, 0.096, 0.107]), brim = ell([0, 1.706, 0.098], [0.07, 0.009, 0.078]);
    return (x, y, z) => Math.min(Math.max(dome(x, y, z), 1.697 - y), Math.max(brim(x, y + (x * x) * 2.4 + Math.max(0, z - 0.09) * 0.12, z), 0.05 - z));
  })(), paint: (c, x, y, z) => [c.cap, c.trim, Math.min(z, 0.015 - Math.hypot(x, y - 1.748))] },
  helmet: { box: [[-0.14, 1.53, -0.17], [0.14, 1.84, 0.22]], h: 0.0115, bones: ["head"], f: (() => {
    const shell = ell([0, 1.69, -0.008], [0.107, 0.128, 0.13]), inner = ell([0, 1.67, 0.02], [0.082, 0.11, 0.105]), peak = ell([0, 1.722, 0.118], [0.088, 0.011, 0.066]);
    return (x, y, z) => Math.min(Math.max(shell(x, y, z), -Math.max(inner(x, y, z), y - 1.7), 1.575 - y, Math.min(z - 0.04, 1.715 - y)), Math.max(peak(x, y + x * x * 1.8, z), 0.06 - z));
  })(), paint: (c, x, y, z) => [c.helmet, c.trim, Math.min(z, 0.015 - Math.hypot(x, y - 1.77))] },
  pads: { sides: true, box: (m) => m > 0 ? [[-0.02, 0.05, -0.08], [0.21, 0.72, 0.16]] : [[-0.21, 0.05, -0.08], [0.02, 0.72, 0.16]], h: 0.0135, bones: (s) => [`shin${s}`],
    f: (m) => {
      const x0 = m * HX, body = join([cap([x0, 0.12, 0.022], [x0, 0.42, 0.024], 0.078, 0.092, 1, 0.92), cap([x0, 0.43, 0.03], [x0, 0.62, 0.044], 0.09, 0.08, 1, 0.85)], 0.03);
      const rolls = [0.445, 0.49, 0.535].map((y) => cap([x0 - 0.062, y, 0.075], [x0 + 0.062, y, 0.075], 0.032, 0.032, 1, 1.15));
      return (x, y, z) => {
        const q = x - x0, groove = y < 0.42 || y > 0.565 ? 0.0055 * (1 - Math.min(1, Math.abs(Math.sin(q * 74)) * 2.2)) * step(0.02, 0.06, z) : 0;
        let d = body(x, y, z) + groove;
        for (const r of rolls) { const e = r(x, y, z), h = Math.max(0.012 - Math.abs(d - e), 0) / 0.012; d = Math.min(d, e) - h * h * 0.003; }
        return Math.max(d, -(z + 0.02 + (y > 0.5 ? (y - 0.5) * 0.5 : 0)), y - 0.655 + q * q * 5, 0.085 - y);
      };
    }, paint: (c, x, y, z) => [c.pad, c.strap, Math.min(0.012 - z, 0.017 - Math.min(Math.abs(y - 0.2), Math.abs(y - 0.385)))] },
  gloves: { sides: true, box: (m) => m > 0 ? [[0.38, 0.8, -0.08], [0.64, 1.12, 0.11]] : [[-0.64, 0.8, -0.08], [-0.38, 1.12, 0.11]], h: 0.0095, bones: (s) => [`hand${s}`],
    f: (m) => {
      const at = (d, n, z) => { const p = armAt(m, WR + d); return [p[0] - m * 0.788 * n, p[1] - 0.6157 * n, z]; };
      const list = [cap(at(-0.07, 0, 0), at(-0.005, -0.002, 0), 0.046, 0.041), cap(at(0.02, -0.004, 0.022), at(0.05, -0.006, 0.026), 0.034, 0.03), cap(at(0.02, -0.004, -0.02), at(0.05, -0.006, -0.026), 0.034, 0.03)];
      const [gd, gn] = FIST, r = 0.036, turn = [[-2.35, 0.021], [-1.2, 0.0205], [0, 0.02], [1.2, 0.0185], [2.2, 0.016]];
      // Four padded fingers closed round the handle.
      const fingers = [0.041, 0.0145, -0.012, -0.0375].flatMap((z) => turn.slice(1).map(([a, q], i) => { const [b, p] = turn[i]; return cap(at(gd + r * Math.cos(b), gn + r * Math.sin(b), z), at(gd + r * Math.cos(a), gn + r * Math.sin(a), z), p, q, 1, 0.82); }));
      const palm = join(list, 0.03), thumb = join([cap(at(0.02, 0.02, 0.04), at(0.045, 0.055, 0.062), 0.023, 0.021), cap(at(0.045, 0.055, 0.062), at(0.085, 0.066, 0.062), 0.021, 0.017)], 0.01);
      return (x, y, z) => { let d = palm(x, y, z); for (const g of [...fingers, thumb]) { const e = g(x, y, z), h = Math.max(0.006 - Math.abs(d - e), 0) / 0.006; d = Math.min(d, e) - h * h * 0.0015; } return d; };
    }, paint: (c, x, y) => [c.glove, c.trim, WR - 0.028 - Math.max(along(1, x, y), along(-1, x, y))] },
  mitts: { sides: true, box: (m) => m > 0 ? [[0.38, 0.72, -0.1], [0.7, 1.12, 0.14]] : [[-0.7, 0.72, -0.1], [-0.38, 1.12, 0.14]], h: 0.012, bones: (s) => [`hand${s}`],
    f: (m) => {
      const at = (d, n, z) => { const p = armAt(m, WR + d); return [p[0] - m * 0.788 * n, p[1] - 0.6157 * n, z]; };
      const list = [cap(at(-0.09, 0, 0), at(0, 0, 0), 0.056, 0.045), ell(at(0.07, 0.004, 0), [0.052, 0.062, 0.064])];
      [0.048, 0.017, -0.015, -0.046].forEach((z, i) => list.push(cap(at(0.08, 0.004, z), at(0.19 - Math.abs(i - 1.4) * 0.014, 0.028, z * 1.12), 0.024, 0.018)));
      list.push(cap(at(0.03, 0.01, 0.045), at(0.12, 0.03, 0.095), 0.026, 0.019), cap(at(0.05, 0.012, 0.055), at(0.1, 0.022, 0.07), 0.016, 0.014));
      return join(list, 0.012);
    }, paint: (c, x, y) => [c.glove, c.trim, WR - 0.035 - Math.max(along(1, x, y), along(-1, x, y))] },
};
const WEAR = { fielder: ["head", "hair", "arms", "hands", "shirt", "trousers", "shoes", "capHat"], keeper: ["head", "hair", "arms", "shirt", "trousers", "shoes", "capHat", "pads", "mitts"], batter: ["head", "hair", "arms", "shirt", "trousers", "shoes", "helmet", "pads", "gloves"] };

export const KITS = {
  batting: { name: "#ffd84a", shirt: "#1f5fae", panel: "#16457f", trim: "#f2c230", trousers: "#1c4f93", stripe: "#f2c230", helmet: "#12294a", cap: "#12294a", pad: "#f3f4f1", strap: "#23303d", glove: "#f1f2ee", shoe: "#f4f5f3", sole: "#c9ced2" },
  fielding: { name: "#fff3dc", shirt: "#c0461d", panel: "#8f3012", trim: "#f6e7c8", trousers: "#a63a15", stripe: "#f6e7c8", helmet: "#3a1a10", cap: "#5b1f0f", pad: "#f3f4f1", strap: "#3a1a10", glove: "#e9b23a", shoe: "#f4f5f3", sole: "#c9ced2" },
};
const SKINS = ["#a8714b", "#8a5636", "#c08a60", "#6f432a", "#b67d55"];

/* ── one mesh per kind of player ───────────────────────────────────────── */
const shapes = new Map(), painted = new Map();
/** Points, bones and shade of one part; the same for every player who wears it. */
function shape(name, detail) {
  const key = `${name}|${detail}`;
  if (shapes.has(key)) return shapes.get(key);
  const part = PARTS[name], out = { pos: [], nor: [], idx: [], bi: [], bw: [], shade: [] };
  for (const [s, m] of part.sides ? SIDES : [[null, 1]]) {
    const f = part.sides ? part.f(m) : part.f, names = part.sides ? part.bones(s) : part.bones;
    const g = surface(f, part.sides ? part.box(m) : part.box, part.h * detail), base = out.pos.length / 3;
    for (let i = 0; i < g.pos.length; i += 3) {
      const [x, y, z] = [g.pos[i], g.pos[i + 1], g.pos[i + 2]];
      const near = names.filter((b) => names.length === 1 || !(b.endsWith(x > 0 ? R : L) && /^(upper|thigh|shin)/.test(b) && (Math.abs(x) > 0.03 || y < 0.84)))
        .map((b) => [BONE[b], VOLUME[b](x, y, z)]).sort((a, b) => a[1] - b[1]).slice(0, 4);
      const w = near.map(([, d]) => Math.exp((near[0][1] - d) / 0.021)), sum = w.reduce((a, b) => a + b, 0);
      for (let q = 0; q < 4; q++) { out.bi.push(near[q]?.[0] ?? 0); out.bw.push((w[q] ?? 0) / sum); }
      // Folds and hollows are a little darker, as in real light.
      const open = clamp(f(x + g.nor[i] * 0.03, y + g.nor[i + 1] * 0.03, z + g.nor[i + 2] * 0.03) / 0.03, 0, 1);
      out.shade.push(0.72 + 0.28 * open);
    }
    for (const v of g.pos) out.pos.push(v); for (const v of g.nor) out.nor.push(v); for (const v of g.idx) out.idx.push(v + base);
  }
  shapes.set(key, out);
  return out;
}

/** Ready-made pieces (eyes, face guard) that ride on the head. */
function onHead(geo, colour, out) {
  const g = geo.index ? geo.toNonIndexed() : geo, c = new THREE.Color(colour), base = out.pos.length / 3, n = g.attributes.position.count;
  for (const v of g.attributes.position.array) out.pos.push(v); for (const v of g.attributes.normal.array) out.nor.push(v);
  for (let i = 0; i < n; i++) { out.idx.push(base + i); out.bi.push(BONE.head, 0, 0, 0); out.bw.push(1, 0, 0, 0); out.col.push(c.r, c.g, c.b); out.col2.push(0, 0, 0); out.edge.push(-1); out.cloth.push(0); }
}

export function playerGeometry(role = "fielder", { kit = "fielding", tone = 0, detail = 1 } = {}) {
  const key = [role, kit, tone % SKINS.length, detail].join("|");
  if (painted.has(key)) return painted.get(key);
  const skin = SKINS[tone % SKINS.length], colours = { ...KITS[kit], skin, lips: new THREE.Color(skin).lerp(new THREE.Color("#7a2f2c"), 0.4).getStyle(), hair: "#17110d" };
  const c = Object.fromEntries(Object.entries(colours).map(([k, v]) => [k, new THREE.Color(v)])), out = { pos: [], nor: [], idx: [], bi: [], bw: [], col: [], col2: [], edge: [], cloth: [] };
  for (const name of WEAR[role]) {
    const s = shape(name, detail), base = out.pos.length / 3;
    for (const k of ["pos", "nor", "bi", "bw"]) for (const v of s[k]) out[k].push(v);
    for (const v of s.idx) out.idx.push(v + base);
    s.shade.forEach((d, i) => { const [a, b, e] = PARTS[name].paint(c, s.pos[i * 3], s.pos[i * 3 + 1], s.pos[i * 3 + 2]); out.col.push(a.r * d, a.g * d, a.b * d); out.col2.push(b.r * d, b.g * d, b.b * d); out.edge.push(e); out.cloth.push(name === "shirt" ? 1 : 0); });
  }
  for (const m of [1, -1]) {
    onHead(new THREE.SphereGeometry(0.0125, 12, 8).scale(1.1, 0.56, 1).translate(m * 0.031, 1.662, 0.0745), "#d9d3cb", out);
    onHead(new THREE.SphereGeometry(0.0066, 10, 8).scale(1, 0.95, 1).translate(m * 0.031, 1.662, 0.0815), "#1c120c", out);
  }
  if (role === "batter") {
    const bar = (pts, r = 0.0032) => onHead(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map((p) => V(...p))), 18, r, 5, false), "#aeb6bd", out);
    [[1.682, 0.150], [1.655, 0.158], [1.626, 0.158], [1.597, 0.150]].forEach(([y, z]) => bar([[-0.101, y, 0.035], [-0.075, y, z * 0.76], [0, y, z], [0.075, y, z * 0.76], [0.101, y, 0.035]]));
    [-0.034, 0.034].forEach((x) => bar([[x, 1.71, 0.148], [x, 1.655, 0.151], [x, 1.597, 0.142]]));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(out.pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(out.nor, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(out.col, 3));
  g.setAttribute("trim", new THREE.Float32BufferAttribute(out.col2, 3)); g.setAttribute("edge", new THREE.Float32BufferAttribute(out.edge, 1)); g.setAttribute("cloth", new THREE.Float32BufferAttribute(out.cloth, 1));
  g.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(out.bi, 4)); g.setAttribute("skinWeight", new THREE.Float32BufferAttribute(out.bw, 4)); g.setIndex(out.idx);
  g.boundingSphere = new THREE.Sphere(V(0, 0.9, 0), 1.4);
  painted.set(key, g);
  return g;
}

export const SHIRT_NAME = "CRICCROSS";
let nameMap = null;
/** The team name as it is printed on the shirts: white where there is ink. */
function shirtName() {
  if (nameMap || typeof document === "undefined") return nameMap;
  const c = document.createElement("canvas"); c.width = 1024; c.height = 192;
  const g = c.getContext("2d"); g.fillStyle = "#000"; g.fillRect(0, 0, 1024, 192);
  g.fillStyle = "#fff"; g.textAlign = "center"; g.textBaseline = "middle"; g.font = "900 168px 'Arial Narrow', Arial, system-ui, sans-serif";
  g.setTransform(Math.min(1.25, 980 / g.measureText(SHIRT_NAME).width), 0, 0, 1, 512, 102); g.fillText(SHIRT_NAME, 0, 0);
  nameMap = new THREE.CanvasTexture(c); nameMap.anisotropy = 8;
  return nameMap;
}
/** Where the name sits on the standing figure: middle height and size in metres. */
export const NAME_AT = { front: { y: 1.33, w: 0.27, h: 0.07 }, back: { y: 1.36, w: 0.31, h: 0.088 } };

/** Cloth and skin. Each point carries two colours and its distance to the line between them, so trims stay sharp. */
export function playerMaterial(kit = "fielding") {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.82 }), map = shirtName();
  if (map) m.defines = { ...m.defines, SHIRT_NAME: "" };
  m.onBeforeCompile = (s) => {
    s.uniforms.nameMap = { value: map }; s.uniforms.nameInk = { value: new THREE.Color(KITS[kit].name) };
    const at = ({ y, w, h }, dir) => `vec2(${dir}vBody.x / ${w.toFixed(3)} + 0.5, (vBody.y - ${y.toFixed(3)}) / ${h.toFixed(3)} + 0.5)`;
    s.vertexShader = `attribute vec3 trim; attribute float edge; attribute float cloth; varying vec3 vTrim; varying float vEdge; varying vec4 vBody;\n${s.vertexShader}`.replace("#include <color_vertex>", "#include <color_vertex>\nvTrim = trim; vEdge = edge; vBody = vec4(position, cloth);");
    s.fragmentShader = `varying vec3 vTrim; varying float vEdge; varying vec4 vBody; uniform sampler2D nameMap; uniform vec3 nameInk;\n${s.fragmentShader}`.replace("#include <color_fragment>", `float soft = max(fwidth(vEdge), 1e-5);
      diffuseColor.rgb *= mix(vColor.rgb, vTrim, smoothstep(-soft, soft, vEdge));
      #ifdef SHIRT_NAME
        vec2 nameUv = vBody.z > 0.0 ? ${at(NAME_AT.front, "")} : ${at(NAME_AT.back, "-")};
        float ink = texture2D(nameMap, nameUv).r * step(0.5, vBody.w) * step(0.0, nameUv.x) * step(nameUv.x, 1.0) * step(0.0, nameUv.y) * step(nameUv.y, 1.0);
        diffuseColor.rgb = mix(diffuseColor.rgb, nameInk, ink);
      #endif`);
  };
  return m;
}

/* ── posing ────────────────────────────────────────────────────────────── */
/** Middle joint of a two-bone limb; an end out of reach is brought to where the limb ends. */
export function bend(from, to, a, b, pole) {
  const d = to.clone().sub(from), far = d.length() || 1e-6, n = clamp(far, Math.abs(a - b) + 0.02, (a + b) * 0.998);
  d.divideScalar(far);
  const p = pole.clone().addScaledVector(d, -pole.dot(d)); if (p.lengthSq() < 1e-8) p.set(-d.y, d.x, 0.01); p.normalize();
  const u = (a * a - b * b + n * n) / (2 * n), h = Math.sqrt(Math.max(0, a * a - u * u));
  return { mid: from.clone().addScaledVector(d, u).addScaledVector(p, h), end: from.clone().addScaledVector(d, n), pole: p };
}

/**
 * @param t target: { hips, shoulders: Vector3 (middles), hipLeft, shoulderLeft: directions to the figure's left,
 *   look: direction of the face, feet: {L,R: {at, toe}}, knees: {L,R: pole}, elbows: {L,R: pole},
 *   hands: {L,R: {at, dir?, thumb?}} (wrists), or bat: {at, dir} held in both fists, lead: "L"|"R" the upper hand }
 * @returns bone name → { p, q }
 */
export function solve(t) {
  const out = {}, put = (b, p, d, y) => { out[b] = { p, q: frame(d, y) }; };
  const hips = t.hips.clone(), up0 = t.shoulders.clone().sub(hips).normalize();
  const side = (v, up) => v.clone().addScaledVector(up, -v.dot(up)).normalize();
  // Feet stay on the ground: hips too high for the legs come down.
  const hipL = side(t.hipLeft, V(0, 1, 0));
  for (const [s, m] of SIDES) {
    const h = hips.clone().addScaledVector(hipL, m * BODY.hip), a = t.feet[s].at, flat = Math.hypot(h.x - a.x, h.z - a.z), leg = (BODY.thigh + BODY.shin) * 0.995;
    hips.y = Math.min(hips.y, a.y + Math.sqrt(Math.max(0.05, leg * leg - flat * flat)));
  }
  let chest = hips.clone().addScaledVector(up0, BODY.torso);
  const shoulderAt = (s, m) => { const up = chest.clone().sub(hips).normalize(); return chest.clone().addScaledVector(side(t.shoulderLeft, up), m * BODY.shoulder); };
  const wrists = {}, grip = {};
  for (let round = 0; round < 3; round++) {
    const pull = V();
    for (const [s, m] of SIDES) {
      const from = shoulderAt(s, m);
      if (t.bat) {
        // The upper hand sits at the top of the handle, the other below it.
        const on = t.bat.at.clone().addScaledVector(t.bat.dir, s === t.lead ? 0.005 : 0.105), d = on.clone().sub(from); d.addScaledVector(t.bat.dir, -d.dot(t.bat.dir));
        if (d.lengthSq() < 1e-4) d.set(0, 0, 1); d.normalize();
        const n = d.clone().cross(t.bat.dir).multiplyScalar(m);
        wrists[s] = on.addScaledVector(d, -FIST[0]).addScaledVector(n, -FIST[1]); grip[s] = { dir: d, thumb: t.bat.dir };
      } else wrists[s] = t.hands[s].at;
      const d = wrists[s].clone().sub(from), over = d.length() - (BODY.upperArm + BODY.foreArm) * 0.985;
      if (over > 0) pull.addScaledVector(d.normalize(), over * 0.75);
    }
    if (pull.lengthSq() < 1e-6) break;
    chest.add(pull.clampLength(0, 0.12)); chest = hips.clone().add(chest.sub(hips).setLength(BODY.torso));
  }
  const up = chest.clone().sub(hips).normalize(), left = side(t.shoulderLeft, up), hipSide = side(t.hipLeft, V(0, 1, 0)), upP = V(0, 1, 0).lerp(up, 0.45).normalize();
  put("pelvis", hips, upP, side(hipSide, upP));
  put("spine", hips.clone().addScaledVector(up, 0.17), upP.clone().lerp(up, 0.6).normalize(), hipSide.clone().add(left));
  put("chest", hips.clone().addScaledVector(up, REST.chest[1] - BODY.hipY), up, left);
  const neckAt = chest.clone().addScaledVector(up, 0.05), front = left.clone().cross(up);
  // The face turns towards what it watches, as far as a neck can.
  const look = t.look.clone().normalize(), turn = front.angleTo(look), most = 1.35;
  if (turn > most) look.copy(front.clone().lerp(look, most / turn).normalize());
  const neckUp = up.clone().lerp(V(0, 1, 0), 0.5).normalize();
  neckAt.addScaledVector(front, -0.015); put("neck", neckAt, neckUp, left.clone().add(V(0, 1, 0).cross(look)));
  const headUp = V(0, 1, 0).addScaledVector(look, -look.y * 0.8).lerp(up, 0.15).normalize();
  put("head", neckAt.clone().addScaledVector(neckUp, 0.08), headUp, headUp.clone().cross(look));
  for (const [s, m] of SIDES) {
    const from = chest.clone().addScaledVector(left, m * BODY.shoulder), arm = bend(from, wrists[s], BODY.upperArm, BODY.foreArm, t.elbows[s]), fore = arm.end.clone().sub(arm.mid), h = grip[s] || t.hands[s];
    put(`upper${s}`, from, arm.mid.clone().sub(from), arm.pole); put(`fore${s}`, arm.mid, fore, arm.pole);
    // A hand holding the bat stays on it, even where the arm is a finger's width short.
    put(`hand${s}`, t.bat ? wrists[s] : arm.end, h.dir || fore, h.thumb || arm.pole.clone().negate());
    const hip = hips.clone().addScaledVector(hipSide, m * BODY.hip), leg = bend(hip, t.feet[s].at, BODY.thigh, BODY.shin, t.knees[s]);
    put(`thigh${s}`, hip, leg.mid.clone().sub(hip), leg.pole); put(`shin${s}`, leg.mid, leg.end.clone().sub(leg.mid), leg.pole);
    const toe = t.feet[s].toe.clone().normalize(); put(`foot${s}`, leg.end, toe, V(0, 1, 0).addScaledVector(toe, -toe.y));
  }
  return out;
}

const sym = (x, y, z) => ({ L: V(x, y, z), R: V(-x, y, z) });
const pose = (o) => ({ hipLeft: V(1, 0, 0), shoulderLeft: V(1, 0, 0), look: V(0, -0.04, 1), knees: sym(0.25, 0, 1), elbows: sym(0.6, -0.1, -0.9), ...o });
const feet = (x, z = 0, out = 0.25) => ({ L: { at: V(x, BODY.ankle, z), toe: V(out, 0, 1) }, R: { at: V(-x, BODY.ankle, z), toe: V(-out, 0, 1) } });
/** One hand round the top of the handle; the bat hangs along `dir`. */
const carried = (x, y, z, dir, m = -1) => {
  const at = V(x, y, z), down = dir.clone().normalize(), d = V(0, -0.3, 1).addScaledVector(down, -V(0, -0.3, 1).dot(down)).normalize(), n = d.clone().cross(down).multiplyScalar(m);
  return { carry: { at, dir: down }, hand: { at: at.clone().addScaledVector(d, -FIST[0]).addScaledVector(n, -FIST[1]), dir: d, thumb: down } };
};
const palms = (x, y, z) => ({ L: { at: V(x, y, z), dir: V(0.05, -1, 0.35), thumb: V(1, 0, 0.1) }, R: { at: V(-x, y, z), dir: V(-0.05, -1, 0.35), thumb: V(-1, 0, 0.1) } });
/** How players stand in the field; they face +z. */
export const STANCES = {
  // Crouched, weight on the toes, as the ball is bowled.
  ready: () => pose({ hips: V(0, 0.76, -0.13), shoulders: V(0, 1.13, 0.22), feet: feet(0.25), hands: { L: { at: V(0.19, 0.67, 0.36) }, R: { at: V(-0.19, 0.67, 0.36) } } }),
  // Walking in from the deep.
  walk: () => pose({ hips: V(0, 0.9, 0), shoulders: V(0, 1.4, 0.07), feet: { L: { at: V(0.1, BODY.ankle, 0.2), toe: V(0.12, 0.1, 1) }, R: { at: V(-0.1, 0.13, -0.24), toe: V(-0.12, -0.45, 1) } }, hands: { L: { at: V(0.27, 0.93, 0.08) }, R: { at: V(-0.26, 0.96, 0.24) } } }),
  slip: () => pose({ hips: V(0, 0.68, -0.16), shoulders: V(0, 1.02, 0.22), feet: feet(0.27), hands: palms(0.055, 0.66, 0.44), look: V(0, 0, 1) }),
  keeper: () => pose({ hips: V(0, 0.46, -0.17), shoulders: V(0, 0.84, 0.17), feet: feet(0.24, 0, 0.45), knees: sym(0.55, 0.1, 1), hands: palms(0.07, 0.42, 0.42), look: V(0, 0.12, 1) }),
  // Just after letting the ball go.
  bowler: () => pose({ hips: V(0, 0.82, 0), shoulders: V(0.03, 1.25, 0.26), shoulderLeft: V(0.86, 0.05, -0.5), feet: { L: { at: V(0.09, BODY.ankle, 0.26), toe: V(0.1, 0, 1) }, R: { at: V(-0.13, 0.26, -0.42), toe: V(-0.1, -0.8, 0.6) } }, hands: { L: { at: V(0.4, 1.02, -0.2) }, R: { at: V(0.12, 0.8, 0.5) } } }),
  hold: () => pose({ hips: V(0, 0.92, 0), shoulders: V(0, 1.42, 0.02), feet: feet(0.13), hands: { L: { at: V(0.26, 0.9, 0.05) }, R: { at: V(-0.26, 0.9, 0.05) } } }),
};
/** A batter at the crease who is not on strike: upright, bat grounded beside the foot. */
export function restingBatter() {
  const held = carried(-0.29, 0.86, 0.12, V(-0.08, -1, 0.16));
  return pose({ carry: held.carry, hips: V(0, 0.92, 0), shoulders: V(0, 1.42, 0.03), feet: feet(0.13), hands: { L: { at: V(0.26, 0.9, 0.05) }, R: held.hand } });
}
/** One moment of a run; `phase` counts strides (two steps each). */
export function runningPose(phase, { bat = false } = {}) {
  const a = phase * Math.PI * 2, foot = (o, x) => { const s = Math.sin(a + o), c = Math.cos(a + o); return { at: V(x, BODY.ankle + 0.03 + Math.max(0, c) * 0.34 + Math.max(0, -s) * 0.12, s * 0.42 - 0.02), toe: V(0, -Math.max(0, -s) * 1.1 - Math.max(0, c) * 0.4, 1) }; };
  const hand = (o, x) => { const s = Math.sin(a + o); return { at: V(x, 1.08 + s * 0.13, 0.16 + s * 0.27) }; };
  const held = bat ? carried(-0.27, 0.98 + Math.sin(a) * 0.08, 0.26 + Math.sin(a) * 0.16, V(-0.05, -0.62 - Math.sin(a) * 0.12, 1)) : null;
  return pose({ carry: held?.carry, hips: V(0, 0.87 + 0.025 * Math.cos(a * 2), 0), shoulders: V(0, 1.35, 0.17), hipLeft: V(1, 0, -0.16 * Math.sin(a)), shoulderLeft: V(1, 0, 0.26 * Math.sin(a)), feet: { L: foot(0, 0.07), R: foot(Math.PI, -0.07) }, hands: { L: hand(Math.PI, 0.24), R: held?.hand || hand(0, -0.24) }, elbows: sym(0.45, -0.3, -1), knees: sym(0.05, 0.1, 1) });
}

/** Waiting for the ball, side on, bat behind the back foot. Seen by the bowler at +z. */
export function battingStance(hand = "right", { x = 0, z = 0 } = {}) {
  const m = hand === "left" ? -1 : 1, P = (a, b, c) => V(x + m * a, b, z + c), D = (a, b, c) => V(m * a, b, c), lead = m > 0 ? L : R, rear = m > 0 ? R : L;
  const at = P(-0.2, 0.86, -0.06), tip = P(-0.12, 0.05, -0.32);
  return { hips: P(0.14, 0.8, -0.02), shoulders: P(-0.06, 1.27, 0), hipLeft: V(-0.05, 0, m), shoulderLeft: V(-0.1, 0, m), look: D(-0.35, -0.06, 1), lead,
    feet: { [lead]: { at: P(0.02, BODY.ankle, 0.2), toe: D(-1, 0, 0.35) }, [rear]: { at: P(0.04, BODY.ankle, -0.22), toe: D(-1, 0, 0.02) } },
    knees: { L: D(-1, 0, 0.05), R: D(-1, 0, 0.05) }, elbows: { [lead]: D(-0.3, 0.1, 1), [rear]: D(0.5, -0.4, -0.9) }, bat: { at, dir: tip.sub(at).normalize() } };
}

/**
 * The traced batter in the round. The video gives across and up; how far each
 * joint is nearer or farther is worked out from the bone lengths (a shoulder
 * line that looks short is turned away) and is an estimate, not a measurement.
 */
export function tracedBatter(replay, { hand = "right", z = 1, poseAt }) {
  const m = hand === "left" ? -1 : 1, lead = m > 0 ? L : R, rear = m > 0 ? R : L, off = -m;
  const J = { L: { sh: 5, el: 7, hip: 11, knee: 13, foot: 15 }, R: { sh: 6, el: 8, hip: 12, knee: 14, foot: 16 } };
  const across = (j, a, b, wide) => { const p = j[a], q = j[b]; return p && q ? clamp((p[0] - q[0]) / wide, -0.96, 0.96) : null; };
  const gone = (j, a, b, len) => { const p = j[a], q = j[b]; return p && q ? Math.sqrt(Math.max(0, len * len - (p[0] - q[0]) ** 2 - (p[1] - q[1]) ** 2)) : null; };
  // Turn and stride read off single frames shake; they are averaged over about 0.1 s.
  const raw = replay.frames.map(({ t, joints: j }) => ({ t, v: [across(j, 5, 6, 0.36), across(j, 11, 12, 0.24), ...[lead, rear].map((s) => { const a = gone(j, J[s].hip, J[s].knee, BODY.thigh), b = gone(j, J[s].knee, J[s].foot, BODY.shin); return a == null || b == null ? null : clamp((a + b) * 0.5, 0.1, 0.36); })] }));
  const calm = (t, i, other) => { let w = 0, sum = 0; for (const r of raw) { if (r.v[i] == null) continue; const k = Math.exp(-0.5 * ((r.t - t) / 0.05) ** 2) + 1e-7; w += k; sum += r.v[i] * k; } return w ? sum / w : other; };
  const body = z - 0.14, P = (p, dz = 0) => V(p[0], p[1], body + dz);
  return (t, ball = null) => {
    const time = clamp(t, replay.from, replay.to), p = poseAt(replay, t), j = p.joints, mid = (a, b) => (j[a] && j[b] ? [(j[a][0] + j[b][0]) / 2, (j[a][1] + j[b][1]) / 2] : j[a] || j[b]);
    const seen = mid(5, 6), low = mid(11, 12) || (seen ? [seen[0], seen[1] - BODY.torso] : [p.hands[0] + m * 0.3, 0.85]), high = seen || [low[0] + off * 0.08, low[1] + BODY.torso];
    const hips = P(low), shoulders = P(high); if (shoulders.y < hips.y + 0.15) shoulders.y = hips.y + 0.15;
    const line = (i) => { const s = calm(time, i, 0); return V(s, 0, m * Math.sqrt(1 - s * s)); };
    const foot = (s, i, way) => { const a = j[J[s].foot] || [low[0], BODY.ankle], back = s === rear; return { at: V(a[0], Math.max(BODY.ankle, a[1]), body + way * calm(time, i, 0.2)), toe: V(off, 0, back ? 0.05 : 0.45) }; };
    const knee = (s) => { const k = j[J[s].knee], h = j[J[s].hip], a = j[J[s].foot]; return V(off * 0.35 + (k && h && a ? (k[0] - (h[0] + a[0]) / 2) * 6 : 0), 0, s === lead ? 0.25 : 0.05); };
    const elbow = (s) => { const e = j[J[s].el], h = j[J[s].sh]; return e && h ? V((e[0] - (h[0] + p.hands[0]) / 2) * 5, (e[1] - (h[1] + p.hands[1]) / 2) * 5, s === lead ? 0.35 : -0.35) : V(off * 0.2, -0.5, s === lead ? 0.5 : -0.5); };
    const head = V(high[0], high[1] + 0.25, body), look = ball ? V(ball.x, ball.y, Math.max(ball.z, z + 0.4)).sub(head).normalize() : V(off * 0.3, -0.1, 1);
    return { hips, shoulders, hipLeft: line(1), shoulderLeft: line(0), look, lead, feet: { [lead]: foot(lead, 2, 1), [rear]: foot(rear, 3, -1) }, knees: { L: knee(L), R: knee(R) }, elbows: { L: elbow(L), R: elbow(R) }, bat: { at: V(p.hands[0], p.hands[1], z + (p.out || 0)), dir: V(...(p.dir || [Math.cos(p.bat), Math.sin(p.bat), 0])).normalize() } };
  };
}

const SWING = "#ff7a1a";          // the bat's path: apart from the blue delivery and the yellow shot

/**
 * The path of the bat's end as a band, two corners for each moment of batPath(): bright where
 * the video shows the bat, faint where it was hidden. z is where the hands are drawn.
 */
export function swingBand(path, z = 1) {
  if (!(path?.length > 2)) return null;
  const geo = new THREE.BufferGeometry(), idx = [], rgb = new THREE.Color(SWING).toArray();
  const glow = path.map((_, i) => { const near = path.slice(Math.max(0, i - 3), i + 4); return near.filter((q) => q.seen).length / near.length; });
  geo.setAttribute("position", new THREE.Float32BufferAttribute(path.flatMap((q) => [q.inner, q.toe].flatMap(([x, y, d]) => [x, Math.max(0.05, y), z + d])), 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(glow.flatMap((g) => [...rgb, 0.08 + 0.24 * g, ...rgb, 0.42 + 0.53 * g]), 4));
  for (let i = 0; i + 1 < path.length; i++) idx.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
  geo.setIndex(idx);
  const band = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  band.frustumCulled = false;
  return band;
}

/** A bat 0.85 m long and 10.8 cm wide. The origin is between the hands; it points along +y. */
export function batMesh() {
  const g = new THREE.Group(), m = (c, r = 0.7) => new THREE.MeshStandardMaterial({ color: c, roughness: r });
  const add = (geo, mat, y) => { const o = new THREE.Mesh(geo, mat); o.position.y = y; o.castShadow = true; g.add(o); return o; };
  // Blade: flat face, rounded edges, a spine down the back, a rounded toe.
  const half = [[0, 0.02], [0.03, 0.018], [0.054, 0.008], [0.054, -0.006], [0.03, -0.018], [0, -0.034]], ring = [...half, ...half.slice(1, -1).reverse().map(([x, z]) => [-x, z])];
  const rows = [[0.2, 0.3, 0.55], [0.235, 0.62, 0.7], [0.27, 0.92, 0.8], [0.32, 1, 0.85], [0.6, 1, 1.12], [0.74, 1, 1], [0.785, 0.97, 0.75], [0.8, 0.8, 0.6]], pos = [], idx = [], n = ring.length;
  rows.forEach(([y, w, d]) => ring.forEach(([x, z]) => pos.push(x * w, y, z * d)));
  for (let r = 0; r < rows.length - 1; r++) for (let i = 0; i < n; i++) { const a = r * n + i, b = r * n + ((i + 1) % n); idx.push(a, a + n, b, b, a + n, b + n); }
  for (const r of [0, rows.length - 1]) { pos.push(0, rows[r][0], 0); const c = pos.length / 3 - 1; for (let i = 0; i < n; i++) { const a = r * n + i, b = r * n + ((i + 1) % n); idx.push(...(r ? [a, c, b] : [a, b, c])); } }
  const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); geo.setIndex(idx);
  const flat = geo.toNonIndexed(); flat.computeVertexNormals(); geo.dispose();
  const willow = m("#e3c08a", 0.6); willow.side = THREE.DoubleSide; add(flat, willow, 0);
  add(new THREE.BoxGeometry(0.075, 0.13, 0.0015), m("#1f5fae"), 0.42).position.z = 0.0195;
  add(new THREE.CylinderGeometry(0.0165, 0.0165, 0.27, 12), m("#c4222b", 0.9), 0.09); add(new THREE.CylinderGeometry(0.02, 0.02, 0.012, 12), m("#a01b23", 0.9), -0.046);
  return g;
}

/**
 * A player for a scene. `group` holds the figure; `set(target)` poses it.
 * @param detail 1 for a close look; larger is coarser and lighter.
 */
export function createPlayer({ role = "fielder", kit = role === "batter" ? "batting" : "fielding", tone = 0, detail = 1, stance = null, shadow = false } = {}) {
  const group = new THREE.Group(), mesh = new THREE.SkinnedMesh(playerGeometry(role, { kit, tone, detail }), playerMaterial(kit));
  const bones = BONES.map(() => new THREE.Bone()); bones.forEach((b) => mesh.add(b));
  mesh.bind(new THREE.Skeleton(bones, INVERSE.map((q) => q.clone())), new THREE.Matrix4());
  mesh.castShadow = shadow; mesh.boundingSphere = new THREE.Sphere(V(0, 0.9, 0), 1.5); group.add(mesh);
  const bat = role === "batter" ? batMesh() : null; if (bat) { mesh.frustumCulled = false; group.add(bat); }
  const x = V(), y = V(), face = V(), turn = new THREE.Matrix4();
  const set = (target) => {
    const s = solve(target);
    BONES.forEach((b, i) => { bones[i].position.copy(s[b].p); bones[i].quaternion.copy(s[b].q); });
    const grip = target.bat || target.carry;
    if (bat && grip) {
      y.copy(grip.dir); face.set(0, 0, 1).addScaledVector(y, -y.z); if (face.lengthSq() < 1e-4) face.set(1, 0, 0); face.normalize(); x.crossVectors(y, face);
      bat.position.copy(grip.at); bat.quaternion.setFromRotationMatrix(turn.makeBasis(x, y, face));
    }
    return s;
  };
  if (stance) set(typeof stance === "string" ? STANCES[stance]() : stance);
  return { group, mesh, bat, set };
}

/** The stance that suits a fielding position. */
export const stanceFor = (name = "", role = "", far = 0) => (role === "keeper" || /keeper/i.test(name) ? "keeper" : role === "bowler" || /^bowler/i.test(name) ? "bowler" : /slip|gully|leg slip/i.test(name) ? "slip" : far > 45 ? "walk" : "ready");

/** Real size near the camera; farther away players are drawn larger, evenly, so the field can still be read. */
export const sizeFromAfar = (group, camera, from = 34) => { const k = Math.max(1, camera.position.distanceTo(group.position) / from); group.scale.setScalar(k); return k; };

/**
 * Where the batter stands in a drawing, from the point where bat met ball.
 * One camera tells the batter's distance only roughly (it can come out behind
 * the stumps); the contact point is firmer, so the batter stands beside it at
 * the measured sideways gap, kept within reach of the bat. Pitch metres,
 * +x a right-hander's off side. `shift` moves the traced footwork, `swing` the
 * traced bat, by the same step, so both keep their measured shape.
 */
export function standBeside(contact, move, hand = "right") {
  const at = move?.atContact, ok = (p) => Number.isFinite(p?.x) && Number.isFinite(p?.z);
  if (!ok(contact)) return ok(at) ? { x: at.x, z: clamp(at.z, 0.3, 4), shift: { x: 0, z: clamp(at.z, 0.3, 4) - at.z }, swing: { x: 0, y: 0, z: clamp(at.z, 0.3, 4) - at.z } } : null;
  const leg = hand === "left" ? 1 : -1, gap = ok(at) ? clamp((at.x - contact.x) * leg, 0.4, 1) : 0.55;
  const x = contact.x + leg * gap, z = clamp(contact.z - 0.15, 0.3, 6), t = move?.contactT ?? at?.t;
  const hit = (move?.swing || []).filter((p) => ok(p) && Number.isFinite(p.y)).reduce((b, p) => (!b || Math.abs(p.t - t) < Math.abs(b.t - t) ? p : b), null);
  return { x, z, shift: ok(at) ? { x: x - at.x, z: z - at.z } : { x: 0, z: 0 }, swing: hit ? { x: contact.x - hit.x, y: Number.isFinite(contact.y) ? contact.y - hit.y : 0, z: contact.z - hit.z } : { x: 0, y: 0, z: 0 } };
}

/** Soft dark patch under a player's feet. */
export function footShade(r = 0.42) {
  const o = new THREE.Mesh(new THREE.CircleGeometry(r, 24), new THREE.MeshBasicMaterial({ color: "#000000", transparent: true, opacity: 0.26, depthWrite: false }));
  o.rotation.x = -Math.PI / 2; o.position.y = 0.042;
  return o;
}

/* ── the wicket ────────────────────────────────────────────────────────── */
/** Laws of Cricket: three stumps, 22.86 cm wide overall and 71.1 cm high, about 3.6 cm thick; two bails. */
export const WICKET = { width: 0.2286, height: 0.711, radius: 0.018, bail: 0.1095 };
export const STUMP_X = [-1, 0, 1].map((i) => i * (WICKET.width / 2 - WICKET.radius));
export function wicketMesh({ colour = "#e9cf9f" } = {}) {
  const g = new THREE.Group(), wood = () => new THREE.MeshStandardMaterial({ color: colour, roughness: 0.55 }), { radius: r, height: h } = WICKET;
  for (const x of STUMP_X) { const s = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 0.94, h, 14), wood()); s.position.set(x, h / 2, 0); s.castShadow = true; g.add(s); }
  for (const s of [-1, 1]) { const b = new THREE.Mesh(new THREE.CylinderGeometry(0.0085, 0.0085, WICKET.bail - 0.012, 8), wood()); b.rotation.z = Math.PI / 2; b.position.set(s * STUMP_X[2] / 2, h + 0.005, 0); b.castShadow = true; g.add(b); }
  return g;
}
