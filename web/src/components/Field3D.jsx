import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PITCH_M, STUMP_W } from "../lib/cricketMath";
import { HALF_PITCH_W, regionForAngle } from "../lib/pitch";
import { fielderForAngle } from "../lib/match";
import { getField, fielderMetres } from "../lib/field";
import "./Field3D.css";

/* Every view sits on the bowler's side of the pitch, so the striker's end is
   always at the TOP of the screen — the same way the broadcast wagon wheel is
   drawn. The bowler is at the bottom, the keeper behind the striker at the top. */
const VIEWS = {
  bowler: { pos: [0, 26, 46], target: [0, 0, 6] },
  batting: { pos: [-26, 32, 44], target: [0, 0, 6] },
  top: { pos: [0, 80, 40], target: [0, 0, 6] },
};

/* A realistic default field, metres from the striker's stumps.
   +x = off side for a right-hander, +z = toward the bowler. */
const GROUND_FIELDERS = [
  { n: "Keeper", x: 0, z: -2 },
  { n: "Slip", x: 1.8, z: -2.4 },
  { n: "Gully", x: 7, z: .5 },
  { n: "Point", x: 22, z: 5 },
  { n: "Cover", x: 20, z: 16 },
  { n: "Mid-off", x: 9, z: 27 },
  { n: "Mid-on", x: -9, z: 27 },
  { n: "Mid-wicket", x: -20, z: 16 },
  { n: "Square leg", x: -22, z: 5 },
  { n: "Fine leg", x: -10, z: -32 },
  { n: "Third man", x: 14, z: -32 },
];

const ZONES = [
  [-90, -60, "Square leg", "#b98cff"], [-60, -30, "Mid-wicket", "#7bd389"],
  [-30, -12, "Mid-on", "#5da9e9"], [-12, 12, "Straight", "#7bd389"],
  [12, 30, "Mid-off", "#5da9e9"], [30, 60, "Cover", "#ffd166"], [60, 90, "Point", "#f4a261"],
];

/* ── procedural, hand-painted-style textures (no downloads, offline safe) ── */
function grassTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 512;
  const g = c.getContext("2d");
  g.fillStyle = "#2f6b3c"; g.fillRect(0, 0, 512, 512);
  for (let y = 0; y < 512; y += 64) {
    g.fillStyle = (y / 64) % 2 ? "rgba(255,255,255,.035)" : "rgba(0,40,10,.055)";
    g.fillRect(0, y, 512, 64);                       // mowing stripes
  }
  for (let i = 0; i < 18000; i++) {
    const x = Math.random() * 512, y = Math.random() * 512;
    g.fillStyle = Math.random() > .5 ? "rgba(190,230,150,.10)" : "rgba(8,40,16,.12)";
    g.fillRect(x, y, 2, 3);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(5, 5);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function pitchTexture() {
  const c = document.createElement("canvas"); c.width = 256; c.height = 512;
  const g = c.getContext("2d");
  g.fillStyle = "#c3a074"; g.fillRect(0, 0, 256, 512);
  for (let i = 0; i < 9000; i++) {
    g.fillStyle = Math.random() > .5 ? "rgba(255,240,200,.09)" : "rgba(90,60,30,.10)";
    g.fillRect(Math.random() * 256, Math.random() * 512, 3, 2);
  }
  g.strokeStyle = "rgba(92,62,34,.28)"; g.lineWidth = 1.5;   // cracks and scuffs
  for (let i = 0; i < 26; i++) {
    const x = Math.random() * 256, y = Math.random() * 512;
    g.beginPath(); g.moveTo(x, y);
    g.lineTo(x + (Math.random() - .5) * 24, y + Math.random() * 40); g.stroke();
  }
  for (const y of [40, 460]) {                               // footmarks at the creases
    for (let i = 0; i < 14; i++) {
      g.fillStyle = "rgba(80,54,30,.22)";
      g.beginPath(); g.ellipse(40 + Math.random() * 176, y + Math.random() * 24, 5, 9, 0, 0, 7); g.fill();
    }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function labelSprite(text, color = "#eaf2f7", size = 44, scale = 8) {
  // The canvas grows with the text so long labels are never clipped.
  const font = `700 ${size}px system-ui, sans-serif`;
  const probe = document.createElement("canvas").getContext("2d"); probe.font = font;
  const w = Math.max(320, Math.ceil(probe.measureText(text).width + 28));
  const c = document.createElement("canvas"); c.width = w; c.height = 80;
  const g = c.getContext("2d");
  g.font = font;
  g.textAlign = "center"; g.textBaseline = "middle";
  g.lineWidth = 7; g.strokeStyle = "rgba(6,16,22,.85)"; g.strokeText(text, w / 2, 40);
  g.fillStyle = color; g.fillText(text, w / 2, 40);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  s.scale.set(scale * (w / 320), scale / 4, 1);
  return s;
}

/** Ground sector between two angles (0° = straight down the ground, +° = off side).
 *  `sign` mirrors the sector into the broadcast view (off side on the left for a
 *  right-hander), matching the wagon-wheel field map. */
function sector(rInner, rOuter, lo, hi, color, sign = 1) {
  const verts = [], n = 18;
  for (let i = 0; i < n; i++) {
    const a0 = ((lo + (hi - lo) * i / n) * Math.PI) / 180;
    const a1 = ((lo + (hi - lo) * (i + 1) / n) * Math.PI) / 180;
    const p = (r, a) => [sign * r * Math.sin(a), 0, r * Math.cos(a)];
    verts.push(...p(rInner, a0), ...p(rOuter, a0), ...p(rOuter, a1));
    verts.push(...p(rInner, a0), ...p(rOuter, a1), ...p(rInner, a1));
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: .16, side: THREE.DoubleSide, depthWrite: false,
  }));
}

/** Low-poly player built from primitives; faces the bowler (+z).
 *  The bat sits on the off side, which is screen-left for a right-hander in the
 *  broadcast (bowler-end) camera. */
function player({ batting, hand, batRef }) {
  const g = new THREE.Group();
  const kit = batting
    ? { shirt: "#1d4e89", pants: "#f4f7fa", helm: "#16305a", glove: "#e5383b" }
    : { shirt: "#a33030", pants: "#e8edf2", helm: "#e8edf2", glove: "#333" };
  const mat = (c) => new THREE.MeshStandardMaterial({ color: c, roughness: .8 });
  const box = (w, h, d, c, x, y, z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat(c));
    m.position.set(x, y, z); g.add(m); return m;
  };
  box(.46, .72, .3, kit.shirt, 0, 1.15, 0);             // torso
  box(.42, .62, .34, kit.pants, -.14, .42, .02);        // pads
  box(.42, .62, .34, kit.pants, .14, .42, .02);
  box(.26, .28, .26, kit.helm, 0, 1.66, .02);           // helmet
  box(.14, .44, .14, kit.shirt, -.33, 1.14, .02);       // arms
  box(.14, .44, .14, kit.shirt, .33, 1.14, .02);
  const side = batting ? (hand === "right" ? -1 : 1) : 1;
  const bat = new THREE.Mesh(new THREE.CylinderGeometry(.035, .048, .92, 8), mat("#a9743f"));
  bat.position.set(side * .48, .82, .3); bat.rotation.z = side * .45;
  g.add(bat); if (batRef) batRef.current = bat;
  const glove = new THREE.Mesh(new THREE.SphereGeometry(.09, 10, 8), mat(kit.glove));
  glove.position.set(side * .36, 1.02, .16); g.add(glove);
  return g;
}

/** 3D cricket ground in the style of a textured, game-ready street pitch. */
export default function Field3D({ mode, report, points = [], ropeM = 65, hand = "right", power = null, score = null, runs = 0, deliveries = [], batterMove = null, hitHeight = null, hitBand = null, projection = null }) {
  // Shot view with a run projection: only fielders, direction and the projected
  // path are drawn. Everything else stays off the ground.
  const clean = mode === "batter" && Array.isArray(projection?.path) && projection.path.length > 1;
  const hit = Number.isFinite(hitHeight) ? { height: hitHeight, band: hitBand } : null;
  const mountRef = useRef(null);
  const controlsRef = useRef(null);
  const batRef = useRef(null);
  const groundRef = useRef(null);
  // Batting balls open on the batter's view of the shot.
  const viewRef = useRef(mode === "batter" ? "shot" : "bowler");
  const [view, setView] = useState(viewRef.current);
  const [showZones, setShowZones] = useState(false);
  const [showFielders, setShowFielders] = useState(true);
  const [placing, setPlacing] = useState(false);
  const [custom, setCustom] = useState([]);
  const [fielderName, setFielderName] = useState("Fielder");
  viewRef.current = view;

  const handSign = hand === "left" ? -1 : 1;

  /** Batter close-up: low, in front and to the off side, on the contact spot. */
  const batterCam = () => {
    const c = batterMove?.atContact;
    const z = Number.isFinite(c?.z) ? c.z : 1.2, x = Number.isFinite(c?.x) ? -c.x : 0;
    // Stand on the side away from the shot so the arrow never covers the batter.
    const deg = report?.direction?.angleDeg;
    const shotDisplayX = Number.isFinite(deg) ? -handSign * Math.sin((deg * Math.PI) / 180) : -handSign;
    const side = shotDisplayX >= 0 ? -1 : 1;
    return { pos: [x + side * 4.6, 3.4, z + 5.8], target: [x, .8, z] };
  };
  const presetFor = (v) => (v === "shot" ? shotCam() : v === "close" ? batterCam() : VIEWS[v]);

  /**
   * Shot camera from the batter: behind and above the striker, looking down the
   * line the ball was hit, so the shot reads the way the batter played it.
   */
  const shotCam = () => {
    const deg = report?.direction?.angleDeg ?? 0;
    const a = (deg * Math.PI) / 180;
    const d = Math.min(ropeM * .9, Math.max(12, report?.distance || 24));
    const dir = [-handSign * Math.sin(a), Math.cos(a)];          // shot direction on screen axes
    const c = report?.path?.[0];
    const cx = Number.isFinite(c?.x) && c.z < PITCH_M / 2 ? -c.x : 0;
    const cz = Number.isFinite(c?.z) && c.z < PITCH_M / 2 ? c.z : 1;
    const back = 9;
    return {
      pos: [cx - dir[0] * back, 5.5, cz - dir[1] * back],
      target: [cx + dir[0] * d * .55, 0, cz + dir[1] * d * .55],
    };
  };

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;
    const textures = [];

    // Broadcast orientation: the wagon map is viewed from behind the bowler, so
    // a right-hander's off side is on screen-left. Fielders/zones are stored
    // hand-relative (+ = off), while measured ball paths are physical (+x = a
    // right-hander's off side); mirror both into that view.
    const zoneSign = -handSign;
    const fieldX = (x) => -handSign * x;
    const pathX = (x) => -x;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0a1620");
    scene.fog = new THREE.Fog("#0a1620", ropeM * 1.05, ropeM * 2.8);
    const camera = new THREE.PerspectiveCamera(50, 1, .1, 700);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = .08;
    controls.maxPolarAngle = Math.PI / 2.03;
    controls.minDistance = 4; controls.maxDistance = ropeM * 2.4;
    controls.enabled = !placing;                         // tap-to-place vs orbit
    controlsRef.current = controls;
    const preset = presetFor(viewRef.current);
    camera.position.set(...preset.pos);
    controls.target.set(...preset.target); controls.update();

    scene.add(new THREE.HemisphereLight("#e6f2e2", "#1a3324", 1.35));
    const sun = new THREE.DirectionalLight("#fff3d6", 1.7);
    sun.position.set(-28, 48, 18); scene.add(sun);
    const solid = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: .9, ...extra });

    /* ground + painted markings */
    const grass = grassTexture(); textures.push(grass);
    const ground = new THREE.Mesh(new THREE.CircleGeometry(ropeM + 12, 128),
      new THREE.MeshStandardMaterial({ map: grass, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2; ground.position.y = -.04; scene.add(ground);
    groundRef.current = ground;

    const line = (radius, color, y = .02, opacity = 1) => {
      const m = new THREE.Mesh(new THREE.TorusGeometry(radius, .035, 4, 160),
        new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity }));
      m.rotation.x = -Math.PI / 2; m.position.set(0, y, PITCH_M / 2); scene.add(m);
    };
    line(ropeM, "#f7fbff");                               // boundary line
    line(27.43, "#f7fbff", .015, .45);                    // 30-yard circle
    line(ropeM - .9, "#eaf2f7", .05);                     // inner rope line

    /* rope + posts */
    const rope = new THREE.Mesh(new THREE.TorusGeometry(ropeM, .075, 8, 160), solid("#f7fbff", { emissive: "#5a7180" }));
    rope.rotation.x = -Math.PI / 2; rope.position.y = .12; scene.add(rope);
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      const p = new THREE.Mesh(new THREE.CylinderGeometry(.05, .06, .55, 6), solid("#d7e0e7"));
      p.position.set(Math.sin(a) * ropeM, .27, PITCH_M / 2 + Math.cos(a) * ropeM);
      scene.add(p);
    }

    /* pitch: dirt strip, creases, stumps */
    const dirt = pitchTexture(); textures.push(dirt);
    const pitch = new THREE.Mesh(new THREE.BoxGeometry(HALF_PITCH_W * 2, .07, PITCH_M),
      new THREE.MeshStandardMaterial({ map: dirt, roughness: 1 }));
    pitch.position.set(0, .005, PITCH_M / 2); scene.add(pitch);
    [0, 1.22, PITCH_M - 1.22, PITCH_M].forEach((z) => {
      const c = new THREE.Mesh(new THREE.BoxGeometry(HALF_PITCH_W * 2, .015, .06),
        new THREE.MeshBasicMaterial({ color: "#fffdef" }));
      c.position.set(0, .05, z); scene.add(c);
    });
    [0, PITCH_M].forEach((z) => {
      [-STUMP_W, 0, STUMP_W].forEach((x) => {
        const s = new THREE.Mesh(new THREE.CylinderGeometry(.026, .026, .72, 8), solid("#f7fbff"));
        s.position.set(x, .4, z); scene.add(s);
      });
      const bail = new THREE.Mesh(new THREE.CylinderGeometry(.012, .012, STUMP_W * 2, 6), solid("#e8c15a"));
      bail.rotation.x = Math.PI / 2; bail.position.set(0, .73, z); scene.add(bail);
    });

    /* street-ground props: scoreboard, floodlights, fence, hoardings */
    // No sightscreen box behind the bowler: it sat between the bowler/shot
    // cameras and the pitch and hid the ball's path as a dark panel.
    const boardCanvas = document.createElement("canvas"); boardCanvas.width = 512; boardCanvas.height = 256;
    const bg = boardCanvas.getContext("2d");
    bg.fillStyle = "#10202c"; bg.fillRect(0, 0, 512, 256);
    bg.fillStyle = "#7bd389"; bg.font = "700 54px system-ui"; bg.textAlign = "center";
    bg.fillText("CRICKET", 256, 70);
    bg.fillStyle = "#eaf2f7"; bg.font = "800 92px system-ui";
    bg.fillText(score ? `${score.runs}/${score.wickets}` : "0/0", 256, 168);
    bg.fillStyle = "#8fa3b5"; bg.font = "500 34px system-ui";
    bg.fillText(score ? `${score.overs} ov · RR ${score.runRate.toFixed(1)}` : "0.0 ov", 256, 218);
    const boardTex = new THREE.CanvasTexture(boardCanvas); boardTex.colorSpace = THREE.SRGBColorSpace;
    textures.push(boardTex);
    const board = new THREE.Mesh(new THREE.PlaneGeometry(9, 4.5), new THREE.MeshBasicMaterial({ map: boardTex }));
    board.position.set(-ropeM + 5, 3, PITCH_M / 2 + 14); board.lookAt(0, 3, PITCH_M / 2); scene.add(board);

    for (let i = 0; i < 4; i++) {
      const a = Math.PI / 4 + i * Math.PI / 2;
      const x = Math.sin(a) * (ropeM - 4), z = PITCH_M / 2 + Math.cos(a) * (ropeM - 4);
      const tower = new THREE.Mesh(new THREE.CylinderGeometry(.22, .38, 17, 8), solid("#5c6b75"));
      tower.position.set(x, 8.5, z); scene.add(tower);
      const lamps = new THREE.Mesh(new THREE.BoxGeometry(3.5, 1.6, .5),
        solid("#fff3cf", { emissive: "#fff0c0", emissiveIntensity: 1.1 }));
      lamps.position.set(x, 17, z); lamps.lookAt(0, 2, PITCH_M / 2); scene.add(lamps);
    }
    for (let i = 0; i < 60; i++) {
      const a = (i / 60) * Math.PI * 2;
      const p = new THREE.Mesh(new THREE.CylinderGeometry(.035, .045, 2.2, 5), solid("#8899a4"));
      p.position.set(Math.sin(a) * (ropeM + 5), 1.1, PITCH_M / 2 + Math.cos(a) * (ropeM + 5));
      scene.add(p);
      if (i % 2 === 0) {
        const rail = new THREE.Mesh(new THREE.BoxGeometry(2.15, .05, .05), solid("#8899a4"));
        rail.position.set(Math.sin(a + .05) * (ropeM + 5), 1.4, PITCH_M / 2 + Math.cos(a + .05) * (ropeM + 5));
        rail.rotation.y = -a; scene.add(rail);
      }
    }
    for (let i = 0; i < 12; i++) {                          // advertising hoardings
      const a = (i / 12) * Math.PI * 2 + .1;
      const h = new THREE.Mesh(new THREE.BoxGeometry(8, .95, .18),
        solid(["#1d4e89", "#a33030", "#7bd389", "#e8c15a"][i % 4]));
      h.position.set(Math.sin(a) * (ropeM + 2.5), .5, PITCH_M / 2 + Math.cos(a) * (ropeM + 2.5));
      h.rotation.y = -a; scene.add(h);
    }

    /* players */
    const batter = player({ batting: true, hand, batRef });
    const atHit = mode === "batter" && batterMove?.atContact;
    // Batting view: the batter stands where the video placed them at contact.
    if (atHit && Number.isFinite(atHit.x) && Number.isFinite(atHit.z)) batter.position.set(pathX(atHit.x), 0, atHit.z);
    else batter.position.set(hand === "right" ? -.3 : .3, 0, .9);
    scene.add(batter);

    if (mode === "batter" && batterMove && !clean) {
      /* footwork: where the batter's feet went, first sight → contact */
      const steps = (batterMove.track || []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.z));
      if (steps.length > 1) {
        const pts = steps.map((p) => new THREE.Vector3(pathX(p.x), .09, p.z));
        scene.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), Math.max(8, pts.length * 3), .05, 6, false),
          new THREE.MeshBasicMaterial({ color: "#5da9e9" })));
        const foot = (p, r) => {
          const m = new THREE.Mesh(new THREE.CircleGeometry(r, 20), new THREE.MeshBasicMaterial({ color: "#5da9e9" }));
          m.rotation.x = -Math.PI / 2; m.position.copy(p); m.position.y = .1; scene.add(m);
        };
        foot(pts[0], .16); foot(pts[pts.length - 1], .24);
      }
      if (batterMove.footwork) {
        const t = labelSprite(batterMove.footwork + (Number.isFinite(batterMove.forwardM) ? ` · ${batterMove.forwardM >= 0 ? "+" : ""}${batterMove.forwardM.toFixed(1)} m` : ""), "#5da9e9", 34, 1.5);
        const c = batterMove.atContact || steps[steps.length - 1];
        if (c) { t.position.set(pathX(c.x), .3, c.z + 1.1); scene.add(t); }
      }
      /* bat swing: backlift → contact */
      const sw = (batterMove.swing || []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
      if (sw.length > 1) {
        const pts = sw.map((p) => new THREE.Vector3(pathX(p.x), Math.max(.05, p.y), p.z));
        // Drawn over the batter model so the swing is never hidden by the body.
        const onTop = (m) => { m.renderOrder = 10; scene.add(m); return m; };
        onTop(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), Math.max(12, pts.length * 3), .045, 6, false),
          new THREE.MeshBasicMaterial({ color: "#ffd166", depthTest: false, transparent: true, opacity: .95 })));
        pts.forEach((p, i) => {
          const d = onTop(new THREE.Mesh(new THREE.SphereGeometry(i === pts.length - 1 ? .09 : .05, 10, 8),
            new THREE.MeshBasicMaterial({ color: "#ffd166", depthTest: false, transparent: true })));
          d.position.copy(p);
        });
        if (batterMove.batKmh) {
          const t = labelSprite(`Bat ~${batterMove.batKmh} km/h`, "#ffd166", 34, 1.5);
          const top = pts.reduce((a, b) => (b.y > a.y ? b : a), pts[0]);
          t.position.set(top.x, top.y + .35, top.z); scene.add(t);
        }
      }
    }
    const bowler = player({ batting: false, hand });
    bowler.position.set(.4, 0, PITCH_M + 1.4); bowler.rotation.y = Math.PI; scene.add(bowler);

    /* fielding zones and wagon-wheel spokes for batting analysis */
    const battingDeliveries = deliveries.filter((d) => Number.isFinite(d?.angleDeg) || d?.shotResult?.direction);
    if (showZones && (mode === "batter" || battingDeliveries.length)) {
      ZONES.forEach(([lo, hi, name, color]) => {
        scene.add(sector(6, ropeM * .9, lo, hi, color, zoneSign));
        const mid = (lo + hi) / 2, r = ropeM * .68, a = (mid * Math.PI) / 180;
        const tag = labelSprite(name, color, 38);
        tag.position.set(zoneSign * r * Math.sin(a), 1.2, r * Math.cos(a)); scene.add(tag);
      });
    }
    if (mode === "batter" && !clean && battingDeliveries.length) {
      battingDeliveries.slice(-6).forEach((d) => {
        const deg = d.angleDeg ?? d.shotResult?.direction?.angleDeg ?? 0;
        const a = (deg * Math.PI) / 180;
        const len = Math.min(ropeM * .85, Math.max(10, d.carry || 20));
        const col = d.runs >= 6 ? "#e5383b" : d.runs >= 4 ? "#ffd166" : d.runs > 0 ? "#7bd389" : "#5da9e9";
        const x = -handSign * Math.sin(a) * len;
        const pts = [new THREE.Vector3(0, .12, .6), new THREE.Vector3(x, .12, Math.cos(a) * len)];
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: .7 })));
        const runsTag = labelSprite(`${d.runs === -1 ? "W" : d.runs}`, col, 30, 2.6);
        runsTag.position.set(x, 1, Math.cos(a) * len); scene.add(runsTag);
      });
    }

    /* fielders: realistic default positions + any points the user taps */
    if (showFielders) {
      const fielder = (x, z, name, color) => {
        const g = new THREE.Group();
        const body = new THREE.Mesh(new THREE.CylinderGeometry(.16, .21, 1.05, 8), solid(color));
        body.position.y = .55; g.add(body);
        const head = new THREE.Mesh(new THREE.SphereGeometry(.15, 10, 8), solid("#e8c9a0"));
        head.position.y = 1.23; g.add(head);
        if (name) {
          const tag = labelSprite(name, color, 32, 4.4);
          tag.position.y = 1.75; g.add(tag);
        }
        g.position.set(x, 0, z); scene.add(g);
      };
      if (clean) {
        // The projection's own field, so the fielder who stops the ball is one of them.
        getField(projection.fieldKey).fielders.forEach((f) => {
          const m = fielderMetres(f, "right");
          const hit = projection.fielder?.name === f.name;
          fielder(fieldX(m.x), m.z, hit ? f.name : "", hit ? "#ffd166" : "#d7e0e7");
        });
      } else GROUND_FIELDERS.forEach((f, i) => {
        fielder(fieldX(f.x), f.z, f.n, i === 0 ? "#e5383b" : "#d7e0e7");
      });
      custom.forEach((p) => fielder(p.x, p.z, p.n, "#ffd166"));
    }

    /* clear end labels so the orientation is unmistakable */
    const strikerTag = labelSprite("STRIKER", "#7bd389", 38, 6.4);
    // Batting balls are viewed from behind the striker: the tag would block the view.
    strikerTag.position.set(0, 2.7, .4); if (mode !== "batter") scene.add(strikerTag);
    const bowlerTag = labelSprite("BOWLER", "#e5383b", 38, 6.4);
    bowlerTag.position.set(0, 2.7, PITCH_M - .3); if (!clean) scene.add(bowlerTag);
    const offTag = labelSprite("OFF SIDE", "#7bd389", 34, 6.8);
    offTag.position.set(zoneSign * ropeM * .40, 1.4, PITCH_M / 2); scene.add(offTag);
    const legTag = labelSprite("LEG SIDE", "#ffd166", 34, 6.8);
    legTag.position.set(-zoneSign * ropeM * .40, 1.4, PITCH_M / 2); scene.add(legTag);

    /* ball movement projected onto the ground (red line) and swing trail */
    const srcPts = report?.path ?? points ?? [];
    const groundPts = srcPts
      .filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.z))
      .map((p) => new THREE.Vector3(pathX(p.x), .1, p.z));
    // Batting view: no flight trail, only the contact → landing arrow below.
    if (mode !== "batter" && groundPts.length > 1) {
      scene.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(groundPts),
        new THREE.LineBasicMaterial({ color: "#e5383b" })
      ));
      const startDot = new THREE.Mesh(new THREE.CircleGeometry(.22, 16), new THREE.MeshBasicMaterial({ color: "#e5383b" }));
      startDot.rotation.x = -Math.PI / 2;
      startDot.position.copy(groundPts[0]); startDot.position.y = .11; scene.add(startDot);
    }
    if (mode === "bowler" && srcPts.length > 1) {
      // Blue line shows deviation/swing at bounce height along the path.
      const swingPts = srcPts.map((p) => new THREE.Vector3(pathX(p.x), Math.max(.08, p.y || .08), p.z));
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(swingPts),
        new THREE.LineBasicMaterial({ color: "#5da9e9", transparent: true, opacity: .95 })));
      const release = srcPts[0], end = srcPts[srcPts.length - 1];
      const straight = [new THREE.Vector3(pathX(release.x), .1, release.z), new THREE.Vector3(pathX(release.x), .1, end.z)];
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(straight),
        new THREE.LineDashedMaterial({ color: "#f7fbff", dashSize: .5, gapSize: .35, transparent: true, opacity: .7 }).clone()));
      scene.children[scene.children.length - 1].computeLineDistances();
    }

    /* completed runs: red lane lines between the two creases */
    if (runs > 0 && !clean) {
      const lanes = Math.min(runs, 3);
      for (let i = 0; i < lanes; i++) {
        const x = (i - (lanes - 1) / 2) * .6;
        const a = new THREE.Vector3(x, .13, 1.4), b = new THREE.Vector3(x, .13, PITCH_M - 1.4);
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
          new THREE.LineBasicMaterial({ color: "#e5383b" })));
        scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), b, 1.4, 0xe5383b, .55, .3));
      }
      const tag = labelSprite(`${runs} RUN${runs === 1 ? "" : "S"}`, "#e5383b", 40, 7);
      tag.position.set(0, 1.4, PITCH_M / 2); scene.add(tag);
    }

    /* measured flight */
    const raw = report?.path ?? points;
    const valid = raw.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
    const tube = (pts, color, radius = .085) => {
      if (pts.length < 2) return;
      const curve = new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(pathX(p.x), Math.max(.07, p.y), p.z)));
      scene.add(new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(12, pts.length * 2), radius, 6, false),
        solid(color, { emissive: color, emissiveIntensity: .28 })));
    };
    if (mode === "bowler" && report?.bounce) {
      tube(valid.filter((p) => p.t <= report.bounce.t), "#e5383b");
      tube([report.bounce, ...valid.filter((p) => p.t > report.bounce.t)], "#ffd166");
    } else if (mode !== "batter") tube(valid, "#e5383b");

    const marker = (p, color, r = .28) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12),
        solid(color, { emissive: color, emissiveIntensity: .6 }));
      m.position.set(pathX(p.x), Math.max(.14, p.y ?? 0), p.z); scene.add(m);
    };
    if (mode === "bowler" && report?.bounce) marker(report.bounce, "#ff3b3b");
    if (mode === "batter" && !clean && report?.path?.length) {
      const land = report.path[report.path.length - 1];
      const ring = new THREE.Mesh(new THREE.TorusGeometry(.9, .06, 6, 32), new THREE.MeshBasicMaterial({ color: "#ffd166" }));
      ring.rotation.x = -Math.PI / 2; ring.position.set(pathX(land.x), .08, land.z); scene.add(ring);
    }

    if (clean) {
      /* projected shot: arc while in the air, solid line along the ground,
         the shadow of the whole path on the grass for the direction, and the
         fielder's run to the ball */
      const p = projection;
      const color = p.label === "CAUGHT?" ? "#f472b6" : p.runs >= 6 ? "#e5383b" : p.runs >= 4 ? "#f8fafc" : p.runs > 0 ? "#ffd166" : "#94a3b8";
      const v = (q, y) => new THREE.Vector3(fieldX(q.x), y ?? Math.max(.08, q.y ?? 0), q.z);
      const air = p.path.filter((q) => q.phase === "air");
      const ground = p.path.filter((q) => q.phase === "ground");
      if (air.length > 1) {
        const arc = [...air, ground[0] || air[air.length - 1]].map((q) => v(q));
        scene.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(arc), Math.max(16, arc.length * 3), .1, 8, false),
          solid(color, { emissive: color, emissiveIntensity: .45 })));
        const shadow = new THREE.Line(new THREE.BufferGeometry().setFromPoints(arc.map((q) => new THREE.Vector3(q.x, .1, q.z))),
          new THREE.LineDashedMaterial({ color, dashSize: .9, gapSize: .6, transparent: true, opacity: .8 }));
        shadow.computeLineDistances(); scene.add(shadow);
      }
      if (ground.length > 1) {
        const pts = ground.map((q) => v(q, .12));
        scene.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), Math.max(12, pts.length * 2), .16, 8, false),
          solid(color, { emissive: color, emissiveIntensity: .45 })));
      }
      if (!p.rope && ground.length) {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(.9, .07, 6, 32), new THREE.MeshBasicMaterial({ color }));
        ring.rotation.x = -Math.PI / 2; ring.position.copy(v(p.landing, .1)); scene.add(ring);
      }
      const end = p.rope || p.fielder?.at || p.stop;
      if (end) {
        const dot = new THREE.Mesh(new THREE.SphereGeometry(.4, 16, 12), solid(color, { emissive: color, emissiveIntensity: .7 }));
        dot.position.copy(v(end, .4)); scene.add(dot);
        const word = p.label === "CAUGHT?" ? "CAUGHT?" : p.runs === 0 ? "DOT" : p.runs >= 4 ? p.label : `${p.runs} RUN${p.runs === 1 ? "" : "S"}`;
        const tag = labelSprite(`${word} · ${Math.round(p.total)} m`, color, 40, 7);
        tag.position.copy(v(end, 3.2)); scene.add(tag);
      }
      if (p.fielder) {
        const run = new THREE.Line(new THREE.BufferGeometry().setFromPoints([v(p.fielder.from, .14), v(p.fielder.at, .14)]),
          new THREE.LineDashedMaterial({ color: "#ffd166", dashSize: .6, gapSize: .4 }));
        run.computeLineDistances(); scene.add(run);
      }
      const bat = new THREE.Mesh(new THREE.SphereGeometry(.32, 16, 12), solid("#7bd389", { emissive: "#7bd389", emissiveIntensity: .6 }));
      bat.position.copy(v(p.path[0], .2)); scene.add(bat);

      /* shot angle: faint straight-down-the-ground reference and an arc to the shot */
      const deg = Number(p.angleDeg);
      if (Number.isFinite(deg)) {
        const o = v(p.path[0], .11), R = 12;
        const at = (a) => new THREE.Vector3(o.x + fieldX(Math.sin(a)) * R, .11, o.z + Math.cos(a) * R);
        const ref = new THREE.Line(new THREE.BufferGeometry().setFromPoints([o, at(0)]),
          new THREE.LineDashedMaterial({ color: "#f7fbff", dashSize: .5, gapSize: .4, transparent: true, opacity: .6 }));
        ref.computeLineDistances(); scene.add(ref);
        const a1 = (deg * Math.PI) / 180, n = 24;
        const arc = Array.from({ length: n + 1 }, (_, i) => at((a1 * i) / n));
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(arc), new THREE.LineBasicMaterial({ color: "#f7fbff" })));
        const t = labelSprite(`${Math.abs(Math.round(deg))}° ${deg >= 0 ? "off" : "leg"}`, "#f7fbff", 40, 5);
        t.position.copy(at(a1 / 2)).setY(1.2); t.position.add(new THREE.Vector3(fieldX(Math.sin(a1 / 2)) * 2, 0, Math.cos(a1 / 2) * 2)); scene.add(t);
      }
    } else if (mode === "batter" && report?.direction) {
      const deg = report.direction.angleDeg;
      const a = (deg * Math.PI) / 180;
      const land = report.path?.[report.path.length - 1];
      const dist = Math.min(ropeM * .9, Math.max(8, report.distance || 25));
      // Arrow starts at the measured contact point (always at the striker's end).
      const c0 = report.path?.[0];
      const from = c0 && Number.isFinite(c0.x) && Number.isFinite(c0.z) && c0.z < PITCH_M / 2
        ? new THREE.Vector3(pathX(c0.x), .2, c0.z)
        : new THREE.Vector3(0, .2, .6);
      // Direction comes from the shot angle only (same rule as the wagon lines
      // and the region label); the landing point only sets the length.
      const reach = land && Number.isFinite(land.x)
        ? Math.hypot(pathX(land.x) - from.x, land.z - from.z) : dist;
      const to = Number.isFinite(a)
        ? from.clone().add(new THREE.Vector3(-handSign * Math.sin(a), 0, Math.cos(a)).multiplyScalar(Math.max(4, reach)))
        : new THREE.Vector3(pathX(land?.x ?? 0), .35, land?.z ?? dist);
      const vec = to.clone().sub(from);
      const len = Math.max(4, vec.length());
      const dir = vec.clone().normalize();
      // Contact line: a solid shaft along the ground from the contact point to
      // the landing spot, capped with an arrowhead pointing the shot direction.
      const head = Math.min(3, len * .3), shaftLen = len - head;
      const red = solid("#e5383b", { emissive: "#e5383b", emissiveIntensity: .45 });
      const up = new THREE.Vector3(0, 1, 0);
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(.12, .12, shaftLen, 12), red);
      shaft.quaternion.setFromUnitVectors(up, dir);
      shaft.position.copy(from).addScaledVector(dir, shaftLen / 2); scene.add(shaft);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(.75, head, 18), red);
      cone.quaternion.setFromUnitVectors(up, dir);
      cone.position.copy(from).addScaledVector(dir, shaftLen + head / 2); scene.add(cone);
      const contactDot = new THREE.Mesh(new THREE.SphereGeometry(.32, 16, 12),
        solid("#7bd389", { emissive: "#7bd389", emissiveIntensity: .6 }));
      contactDot.position.copy(from); scene.add(contactDot);

      /* ball height at the hit: the ball where the bat met it, a pole to the ground */
      const hY = Number.isFinite(hit?.height) ? hit.height : (Number.isFinite(c0?.y) ? c0.y : null);
      if (Number.isFinite(hY) && hY > .05) {
        const hb = new THREE.Mesh(new THREE.SphereGeometry(.11, 18, 14), new THREE.MeshBasicMaterial({ color: "#f7fbff", depthTest: false, transparent: true }));
        hb.renderOrder = 11; hb.position.set(from.x, hY, from.z); scene.add(hb);
        const pole = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(from.x, .05, from.z), new THREE.Vector3(from.x, hY, from.z)]),
          new THREE.LineDashedMaterial({ color: "#f7fbff", dashSize: .12, gapSize: .08, depthTest: false, transparent: true }));
        pole.renderOrder = 11; pole.computeLineDistances(); scene.add(pole);
        const ht = labelSprite(`Hit ${hY.toFixed(2)} m${hit?.band ? ` · ${hit.band.toLowerCase()}` : ""}`, "#f7fbff", 34, 1.5);
        ht.position.set(from.x, hY + .3, from.z + .25); scene.add(ht);
      }

      // Highlight the fielder nearest the landing point (angle fallback).
      let target, hx, hz;
      if (land && Number.isFinite(land.x)) {
        const lx = pathX(land.x);
        const nearest = GROUND_FIELDERS
          .map((f) => ({ ...f, sx: fieldX(f.x), d: Math.hypot(lx - fieldX(f.x), land.z - f.z) }))
          .sort((p, q) => p.d - q.d)[0];
        target = nearest.n; hx = nearest.sx; hz = nearest.z;
      } else {
        target = fielderForAngle(deg);
        const fp = GROUND_FIELDERS.find((f) => f.n === target);
        if (fp) { hx = fieldX(fp.x); hz = fp.z; }
        else { hx = -handSign * Math.sin(a) * len * .7; hz = Math.cos(a) * len * .7; }
      }
      const ring = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.45, 36), new THREE.MeshBasicMaterial({ color: "#ffd166", side: THREE.DoubleSide }));
      ring.rotation.x = -Math.PI / 2; ring.position.set(hx, .09, hz); scene.add(ring);
      const tag = labelSprite(`${target} fields`, "#ffd166", 34, 5.5);
      tag.position.set(hx, 2.2, hz); scene.add(tag);
    } else if (mode === "bowler" && report?.bounce && valid.length) {
      const from = new THREE.Vector3(pathX(valid[0].x), .35, valid[0].z);
      const to = new THREE.Vector3(pathX(report.bounce.x), .35, report.bounce.z);
      const d = to.clone().sub(from);
      if (d.length() > .5) scene.add(new THREE.ArrowHelper(d.clone().normalize(), from, Math.min(d.length(), 25), 0x5da9e9, 2, 1));
    }

    /* tap on the ground to point a fielder */
    const raycaster = new THREE.Raycaster();
    const onPick = (event) => {
      if (!placing || !groundRef.current) return;
      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1
      );
      raycaster.setFromCamera(ndc, camera);
      const hit = raycaster.intersectObject(groundRef.current)[0];
      if (hit) setCustom((c) => [...c, { x: hit.point.x, z: hit.point.z, n: fielderName }]);
    };
    renderer.domElement.addEventListener("pointerdown", onPick);

    /* resize + render loop */
    const resize = () => {
      const w = mount.clientWidth, h = mount.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize); ro.observe(mount); resize();
    let raf;
    const animate = () => {
      raf = requestAnimationFrame(animate);
      const t = performance.now() / 1000;
      if (batRef.current) batRef.current.rotation.z = (hand === "right" ? 1 : -1) * (.45 + Math.sin(t * 1.3) * .12);
      controls.update(); renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(raf); ro.disconnect(); controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onPick);
      groundRef.current = null;
      scene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m.dispose());
      });
      textures.forEach((t) => t.dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) mount.removeChild(renderer.domElement);
      controlsRef.current = null; batRef.current = null;
    };
  }, [report, points, ropeM, mode, hand, showZones, score, runs, showFielders, placing, custom, deliveries, fielderName, batterMove, hitHeight, hitBand, projection, clean]);

  // The shot camera only makes sense for batting; fall back to the broadcast view.
  useEffect(() => {
    if (mode !== "batter" && (view === "shot" || view === "close")) setView("bowler");
  }, [mode, view]);

  useEffect(() => {
    const cam = controlsRef.current?.object;
    const ctl = controlsRef.current;
    if (!cam || !ctl) return;
    const p = presetFor(view);
    if (!p) return;
    const fromP = cam.position.clone(), fromT = ctl.target.clone();
    const toP = new THREE.Vector3(...p.pos), toT = new THREE.Vector3(...p.target);
    let raf; const start = performance.now();
    const ease = (t) => 1 - Math.pow(1 - t, 3);
    const step = (now) => {
      const t = Math.min(1, (now - start) / 650);
      const e = ease(t);
      cam.position.lerpVectors(fromP, toP, e);
      ctl.target.lerpVectors(fromT, toT, e);
      ctl.update();
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [view, report, ropeM, hand, batterMove]);

  const batting = mode === "batter";
  return (
    <div className="f3d-shell">
      {/* Controls live above the canvas — never on top of the ground. */}
      <div className="f3d-bar" role="toolbar" aria-label="3D ground controls">
        {Object.keys(VIEWS).map((key) => (
          <button key={key} className={view === key ? "on" : ""} onClick={() => setView(key)}>
            {key === "top" ? "Top" : key === "bowler" ? "Bowler" : "Batting"}
          </button>
        ))}
        {batting && <button className={view === "shot" ? "on" : ""} onClick={() => setView("shot")}>Batter view</button>}
        {batting && <button className={view === "close" ? "on" : ""} onClick={() => setView("close")}>Batter close-up</button>}
        <button className={showZones ? "on" : ""} onClick={() => setShowZones((v) => !v)}>Zones</button>
        <button className={showFielders ? "on" : ""} onClick={() => setShowFielders((v) => !v)}>Fielders</button>
        <select aria-label="Fielder name" value={fielderName} onChange={(e) => setFielderName(e.target.value)}>
          {["Fielder", "Short third", "Deep third", "Fine leg", "Deep fine leg", "Square leg", "Deep square leg", "Mid-wicket", "Long-on", "Long-off", "Cover", "Point", "Third man"].map((n) => <option key={n}>{n}</option>)}
        </select>
        <button className={placing ? "on" : ""} onClick={() => setPlacing((v) => !v)}>
          {placing ? `Tap to place ${fielderName}…` : "Place fielder"}
        </button>
        {custom.length > 0 && <button onClick={() => setCustom([])}>Clear placed</button>}
      </div>

      <div className="f3d">
        {batting && power && !clean && (
          <div className="f3d-hud" style={{ "--c": power.color }}>
            <b>{power.score}<small>/100</small></b>
            <span>{power.label}</span>
            <span>{power.quality.label}</span>
            <span>{report?.direction?.region ?? "–"} · {Math.round(report?.distance ?? 0)} m</span>
            {Number.isFinite(hit?.height) && <span>Hit at {hit.height.toFixed(2)} m{hit.band ? ` · ${hit.band}` : ""}</span>}
            {batterMove?.footwork && <span>{batterMove.footwork}</span>}
            {batterMove?.batKmh ? <span>Bat ~{batterMove.batKmh} km/h{batterMove.swingDir ? ` · ${batterMove.swingDir.toLowerCase()}` : ""}</span> : null}
          </div>
        )}

        {clean && (() => {
          const p = projection, deg = Number(p.angleDeg);
          const word = p.label === "CAUGHT?" ? "Caught?" : p.runs === 0 ? "Dot ball" : p.runs >= 4 ? p.label : `${p.runs} run${p.runs === 1 ? "" : "s"}`;
          return (
            <div className="f3d-hud f3d-shotdata" style={{ "--c": "#ffd166" }}>
              <b>{word}</b>
              {Number.isFinite(deg) && <span>{regionForAngle(deg)} · <strong>{Math.abs(Math.round(deg))}° {deg >= 0 ? "off side" : "leg side"}</strong></span>}
              <span>Carry {Math.round(p.carry)} m · on the ground to {Math.round(p.total)} m</span>
              <span>Exit {Math.round(p.exitKmh)} km/h · launch {Math.round(p.launchDeg)}° · max {p.maxHeight} m</span>
              {p.fielder && <span>{p.fielder.name} gets it at {p.fielder.atT} s</span>}
            </div>
          );
        })()}
        <div ref={mountRef} className="f3d-canvas" />
        {clean ? (
          <div className="f3d-legend">
            <span><i style={{ background: "#7bd389" }} /> bat</span>
            <span><i style={{ background: "#f7fbff" }} /> angle from straight</span>
            <span><i style={{ background: "#ffd166" }} /> ball in the air (dashed = its line on the ground)</span>
            <span><i style={{ background: "#ffd166" }} /> projected roll</span>
            <span><i style={{ background: "#ffd166" }} /> fielder's run</span>
          </div>
        ) : (
        <div className="f3d-legend">
          <span><i style={{ background: "#7bd389" }} /> {batting ? "contact" : "release"}</span>
          <span><i style={{ background: "#e5383b" }} /> {batting ? "shot direction" : "before bounce"}</span>
          {batting && <span><i style={{ background: "#f7fbff" }} /> ball at hit</span>}
          {batting && batterMove?.track?.length > 1 && <span><i style={{ background: "#5da9e9" }} /> footwork</span>}
          {batting && batterMove?.swing?.length > 1 && <span><i style={{ background: "#ffd166" }} /> bat swing</span>}
          {batting ? <span><i style={{ background: "#ffd166" }} /> landing</span>
            : <span><i style={{ background: "#ffd166" }} /> after bounce</span>}
          {!batting && <span><i style={{ background: "#5da9e9" }} /> swing path / dashed = straight</span>}
          {runs > 0 && <span><i style={{ background: "#e5383b", borderRadius: 2 }} /> {runs} run ground line</span>}
          <span><i style={{ background: "#ffd166" }} /> placed fielder</span>
        </div>
        )}
      </div>
    </div>
  );
}
