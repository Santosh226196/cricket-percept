/**
 * A full ground round the rope: two tiers of stands with every seat taken, boards,
 * flags and floodlights. The people are instanced and moved on the graphics chip, so
 * thousands of them cost a few draw calls and no work per frame here.
 * Scenery only: nothing in it comes from the video.
 */
import * as THREE from "three";

const TAU = Math.PI * 2;
const SHIRTS = ["#d0fd20", "#d0fd20", "#2f7de1", "#1b4fae", "#f26a2e", "#f4f4f1", "#f4f4f1", "#e23d4b", "#f7c72f", "#25323b", "#7d3fc4"];
const SKIN = ["#8a5a3c", "#a9744f", "#c68e65", "#e0b48c", "#6b432c"];

/** Rows of seats, inside out: { r, y } of each step. */
export function standRows(R) {
  const rows = [], tier = (n, r0, y0, up, back) => { for (let i = 0; i < n; i++) rows.push({ r: r0 + i * back, y: y0 + i * up, tier: r0 === R + 5.5 ? 0 : 1 }); };
  tier(9, R + 5.5, 1.3, 0.55, 0.95);
  tier(8, R + 5.5 + 9 * 0.95 + 0.6, 1.3 + 9 * 0.55 + 2.2, 0.8, 0.95);
  return rows;
}

/** Where everybody stands: aisles stay free, and a big ground seats them a little wider. */
export function seatPlan(R, budget = 8000, random = Math.random) {
  const rows = standRows(R), length = rows.reduce((a, w) => a + TAU * w.r, 0);
  const pitch = Math.max(0.68, length / budget), size = Math.min(1.7, Math.max(1.05, pitch / 0.62)), seats = [];
  for (const { r, y } of rows) {
    const n = Math.floor((TAU * r) / pitch), off = random();
    for (let i = 0; i < n; i++) {
      const a = ((i + off + (random() - 0.5) * 0.25) / n) * TAU, aisle = Math.abs(((a / TAU) * 24 + 0.5) % 1 - 0.5) * (TAU / 24) * r;
      if (aisle < 0.55) continue;
      seats.push({ a, r, y, size: size * (0.92 + random() * 0.16) });
    }
  }
  return { seats, pitch, size };
}

/** Boxes and a head as one shape; `part` 1 = skin, `arm` 1 = goes up with a cheer. */
function personGeometry() {
  const pos = [], nor = [], part = [], arm = [];
  const put = (g, skin, isArm) => {
    const f = g.index ? g.toNonIndexed() : g;
    pos.push(...f.attributes.position.array); nor.push(...f.attributes.normal.array);
    for (let i = 0; i < f.attributes.position.count; i++) { part.push(skin); arm.push(isArm); }
    g.dispose(); if (f !== g) f.dispose();
  };
  put(new THREE.BoxGeometry(0.42, 0.62, 0.24).translate(0, 0.5, 0), 0, 0);
  put(new THREE.IcosahedronGeometry(0.14, 0).translate(0, 0.98, 0), 1, 0);
  for (const s of [-1, 1]) put(new THREE.BoxGeometry(0.09, 0.56, 0.09).rotateZ(-s * 0.3).translate(s * 0.33, 1.04, 0), 1, 1);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute("part", new THREE.Float32BufferAttribute(part, 1)); g.setAttribute("arm", new THREE.Float32BufferAttribute(arm, 1));
  return g;
}

function boardTexture(words, back, ink) {
  const c = document.createElement("canvas"); c.width = 1024; c.height = 64;
  const g = c.getContext("2d"); g.fillStyle = back; g.fillRect(0, 0, 1024, 64);
  g.fillStyle = ink; g.font = "italic 800 46px system-ui, sans-serif"; g.textBaseline = "middle"; g.textAlign = "center";
  words.forEach((w, i) => g.fillText(w, ((i + 0.5) / words.length) * 1024, 35));
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; t.anisotropy = 4;
  return t;
}

/**
 * @returns {{ group, tick(seconds, cheer, word), dispose() }}  cheer 0 (waiting) to 1 (a six)
 */
export function createStadium({ R, z = 0, people = 8000 }) {
  const group = new THREE.Group(); group.position.z = z;
  const rows = standRows(R), textures = [], uniforms = { uTime: { value: 0 }, uCheer: { value: 0.12 } };
  const add = (geo, m, y = 0) => { const o = new THREE.Mesh(geo, m); o.position.y = y; group.add(o); return o; };

  /* the steps they stand on, and the wall behind the last row */
  const concrete = new THREE.MeshLambertMaterial({ color: "#59645f", side: THREE.DoubleSide });
  for (const tier of [0, 1]) {
    const mine = rows.filter((w) => w.tier === tier), line = [new THREE.Vector2(mine[0].r - 0.5, tier ? mine[0].y - 1.5 : 0)];
    for (const w of mine) line.push(new THREE.Vector2(w.r - 0.5, w.y), new THREE.Vector2(w.r + 0.45, w.y));
    const last = mine[mine.length - 1];
    line.push(new THREE.Vector2(last.r + 0.5, last.y + 1.6));
    add(new THREE.LatheGeometry(line, 96), concrete);
  }
  add(new THREE.RingGeometry(R + 0.2, R + 6, 128).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: "#1f3a22" }), 0.025);

  /* boards at the rope and along the front of the upper tier: seen from inside */
  const words = boardTexture(["CRICCROSS", "CRICCROSS", "CRICCROSS"], "#0b0f0c", "#d0fd20"), loud = { FOUR: boardTexture(["FOUR!", "4", "FOUR!", "4"], "#d0fd20", "#020202"), SIX: boardTexture(["SIX!", "6", "SIX!", "6"], "#d0fd20", "#020202") };
  textures.push(words, loud.FOUR, loud.SIX);
  const boards = [[R + 4.2, 0.55, 1.1], [rows.find((w) => w.tier).r - 0.56, rows.find((w) => w.tier).y - 0.85, 1.3]].map(([r, y, h]) => {
    const m = new THREE.MeshBasicMaterial({ map: words, side: THREE.BackSide, toneMapped: false });
    const o = add(new THREE.CylinderGeometry(r, r, h, 96, 1, true), m, y);
    // The inside of a tube shows its picture mirrored, so the picture is turned round first.
    const uv = o.geometry.attributes.uv, n = Math.max(3, Math.round((TAU * r) / (h * 16)));
    for (let i = 0; i < uv.count; i++) uv.setX(i, (1 - uv.getX(i)) * n);
    return m;
  });

  /* the crowd, in sectors so the ones behind the camera are skipped */
  const { seats } = seatPlan(R, people), base = personGeometry(), SECTORS = 10;
  const crowdMat = new THREE.MeshLambertMaterial({ color: "#ffffff" });
  crowdMat.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, uniforms);
    s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>
      attribute float part; attribute float arm; attribute float seed; attribute vec3 skin;
      uniform float uTime; uniform float uCheer;`)
      .replace("#include <color_vertex>", "#include <color_vertex>\n vColor.rgb = mix(vColor.rgb, skin, part);")
      .replace("#include <begin_vertex>", `#include <begin_vertex>
      float keen = fract(seed * 7.31), beat = uTime * (4.5 + 2.5 * keen) + seed * 40.0;
      // Louder: more of them have their arms up. Someone always has.
      float up = smoothstep(keen - 0.12, keen + 0.12, uCheer * 1.15 - 0.1);
      transformed.y = mix(transformed.y, 0.76 + (transformed.y - 0.76) * (0.04 + 0.96 * up), arm);
      transformed.x += arm * up * sin(beat) * 0.12 * max(0.0, transformed.y - 0.8) * 4.0;
      transformed.x += sin(uTime * 1.3 + seed * 20.0) * 0.03 * transformed.y;
      transformed.y += up * uCheer * abs(sin(beat * 0.7)) * 0.32;`);
  };
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0), at = new THREE.Vector3(), scale = new THREE.Vector3(), colour = new THREE.Color();
  const crowds = [];
  for (let k = 0; k < SECTORS; k++) {
    const mine = seats.filter((s) => Math.min(SECTORS - 1, Math.floor((((s.a % TAU) + TAU) % TAU / TAU) * SECTORS)) === k);
    const geo = new THREE.BufferGeometry(), seed = new Float32Array(mine.length), skin = new Float32Array(mine.length * 3);
    for (const name of ["position", "normal", "part", "arm"]) geo.setAttribute(name, base.attributes[name]);
    const mesh = new THREE.InstancedMesh(geo, crowdMat, mine.length);
    mine.forEach((s, i) => {
      at.set(Math.sin(s.a) * s.r, s.y, Math.cos(s.a) * s.r); q.setFromAxisAngle(UP, s.a + Math.PI); scale.setScalar(s.size);
      mesh.setMatrixAt(i, m4.compose(at, q, scale));
      // Supporters sit together: one side of the ground is mostly lime, the other mostly blue.
      const home = Math.sin(s.a) < 0 ? "#d0fd20" : "#2f7de1";
      mesh.setColorAt(i, colour.set(Math.random() < 0.34 ? home : SHIRTS[(Math.random() * SHIRTS.length) | 0]).multiplyScalar(0.75 + Math.random() * 0.3));
      seed[i] = Math.random(); colour.set(SKIN[(Math.random() * SKIN.length) | 0]).toArray(skin, i * 3);
    });
    geo.setAttribute("seed", new THREE.InstancedBufferAttribute(seed, 1)); geo.setAttribute("skin", new THREE.InstancedBufferAttribute(skin, 3));
    mesh.computeBoundingSphere(); group.add(mesh); crowds.push(mesh);
  }

  /* flags held up in the crowd */
  const cloth = new THREE.PlaneGeometry(1.5, 0.9, 8, 1).translate(0.75, 2.6, 0), pole = new THREE.CylinderGeometry(0.03, 0.03, 2.4, 5).translate(0, 1.9, 0);
  const flagMat = new THREE.MeshBasicMaterial({ color: "#ffffff", side: THREE.DoubleSide });
  flagMat.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, uniforms);
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nuniform float uTime; uniform float uCheer;")
      .replace("#include <begin_vertex>", `#include <begin_vertex>
      float at0 = instanceMatrix[3][0] + instanceMatrix[3][2];
      transformed.z += sin(position.x * 3.4 - uTime * (4.0 + 5.0 * uCheer) + at0) * 0.17 * position.x;`);
  };
  const flags = 44, cloths = new THREE.InstancedMesh(cloth, flagMat, flags), poles = new THREE.InstancedMesh(pole, new THREE.MeshLambertMaterial({ color: "#c9cfcc" }), flags);
  for (let i = 0; i < flags; i++) {
    const w = rows[2 + ((i * 5) % (rows.length - 3))], a = ((i + 0.5) / flags) * TAU;
    at.set(Math.sin(a) * w.r, w.y, Math.cos(a) * w.r); q.setFromAxisAngle(UP, a + Math.PI); scale.setScalar(R > 50 ? 1.7 : 1.15); m4.compose(at, q, scale);
    cloths.setMatrixAt(i, m4); poles.setMatrixAt(i, m4); cloths.setColorAt(i, colour.set(["#d0fd20", "#2f7de1", "#f26a2e", "#f4f4f1"][i % 4]));
  }
  cloths.computeBoundingSphere(); poles.computeBoundingSphere(); group.add(cloths, poles); crowds.push(cloths, poles);

  /* floodlights */
  const steel = new THREE.MeshLambertMaterial({ color: "#7d8884" }), lamp = new THREE.MeshBasicMaterial({ color: "#fffbe8", toneMapped: false, fog: false });
  const top = rows[rows.length - 1].y, far = rows[rows.length - 1].r + 3;
  for (const a of [0.72, Math.PI - 0.72, Math.PI + 0.72, -0.72]) {
    const mast = new THREE.Group(), h = top + 9 + R * 0.12;
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.6, h, 8), steel); post.position.y = h / 2;
    const head = new THREE.Mesh(new THREE.BoxGeometry(7, 4, 0.5), steel); head.position.y = h + 1.6;
    const bulbs = new THREE.InstancedMesh(new THREE.CircleGeometry(0.42, 12), lamp, 24); crowds.push(bulbs);
    for (let i = 0; i < 24; i++) bulbs.setMatrixAt(i, m4.makeTranslation(-2.8 + (i % 6) * 1.12, h + 0.25 + Math.floor(i / 6) * 0.9, 0.28));
    mast.add(post, head, bulbs); mast.position.set(Math.sin(a) * far, 0, Math.cos(a) * far); mast.lookAt(0, 0, 0); group.add(mast);
  }

  let level = 0.12, shown = "";
  return {
    group, count: seats.length,
    /** `word`: "FOUR" or "SIX" on the boards while it is being celebrated. */
    tick(seconds, cheer = 0.12, word = "") {
      level += (cheer - level) * (cheer > level ? 0.12 : 0.03);
      uniforms.uTime.value = seconds; uniforms.uCheer.value = level;
      if (word !== shown) { shown = word; for (const m of boards) m.map = loud[word] || words; }
      for (const t of textures) t.offset.x = (seconds * (shown ? 0.12 : 0.02)) % 1;
    },
    dispose() { crowds.forEach((c) => c.dispose()); textures.forEach((t) => t.dispose()); base.dispose(); },
  };
}

/** Fewer people where the screen and the chip are small. */
export const crowdSize = () => (typeof window !== "undefined" && Math.min(window.innerWidth, window.innerHeight) < 600 ? 4200 : 8000);
