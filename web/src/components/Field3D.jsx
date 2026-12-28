import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PITCH_M } from "../lib/cricketMath";
import { groundCentre } from "../lib/wagon3d";
import { placedField } from "../lib/field";
import { HALF_PITCH_W } from "../lib/pitch";
import { fielderForAngle } from "../lib/match";
import { flightPointAt } from "../lib/track3d";
import { battingStance, createPlayer, footShade, sizeFromAfar, stanceFor, standBeside, swingBand, tracedBatter, wicketMesh } from "../lib/cricketer";
import { batPath, batterReplay, poseAt } from "../lib/batterPose";
import { ballFlight } from "../lib/flight3d";
import { drawLoop } from "../lib/drawLoop.js";

/* Every view sits on the bowler's side of the pitch, so the striker's end is
   always at the TOP of the screen — the same way the broadcast wagon wheel is
   drawn. The bowler is at the bottom, the keeper behind the striker at the top. */
const VIEWS = {
  bowler: { pos: [0, 26, 46], target: [0, 0, 6] },
  batting: { pos: [-26, 32, 44], target: [0, 0, 6] },
  top: { pos: [0, 80, 40], target: [0, 0, 6] },
};

/* The chosen field, metres from the striker's stumps.
   +x = off side for a right-hander, +z = toward the bowler. */
const groundFielders = (key, ropeM) => placedField(key, ropeM).fielders.filter((f) => f.role !== "bowler").map((f) => {
  const a = (f.angle * Math.PI) / 180;
  return { n: f.name, x: Math.sin(a) * f.distance, z: Math.cos(a) * f.distance };
});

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

/** 3D cricket ground in the style of a textured, game-ready street pitch. */
export default function Field3D({ mode, report, points = [], ropeM = 65, fieldKey = "medium", hand = "right", power = null, score = null, runs = 0, deliveries = [], batterMove = null, ball = null, hitHeight = null, hitBand = null, pathSource = "3D path estimate" }) {
  const hit = Number.isFinite(hitHeight) ? { height: hitHeight, band: hitBand } : null;
  // Carry is only known when the analysis measured it; otherwise the 3D view
  // must show the launch direction only, never a landing at a 20 m default.
  const carryKnown = report?.carryKnown !== false && Number.isFinite(report?.distance);
  const mountRef = useRef(null);
  const controlsRef = useRef(null);
  const groundRef = useRef(null);
  const replayBallRef = useRef(null);
  const replayShadowRef = useRef(null);
  const replayProgressRef = useRef(0);
  const [replayProgress, setReplayProgress] = useState(0);
  const [replaying, setReplaying] = useState(false);
  // Batting balls open on the batter's view of the shot.
  const viewRef = useRef(mode === "batter" ? "shot" : "bowler");
  const [view, setView] = useState(viewRef.current);
  const [showZones, setShowZones] = useState(mode === "batter");
  const [showFielders, setShowFielders] = useState(true);
  const [placing, setPlacing] = useState(false);
  const [custom, setCustom] = useState([]);
  const [fielderName, setFielderName] = useState("Fielder");
  viewRef.current = view;
  replayProgressRef.current = replayProgress;

  const flightPath = report?.path?.length ? report.path : points;
  const replayPath = flightPath.filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.y) && Number.isFinite(p?.z));
  const replayStart = Number.isFinite(replayPath[0]?.t) ? replayPath[0].t : 0;
  const replayEnd = Number.isFinite(replayPath[replayPath.length - 1]?.t) ? replayPath[replayPath.length - 1].t : 0;
  const replayDuration = replayPath.length > 1
    ? Math.max(.6, replayEnd > replayStart ? replayEnd - replayStart : (replayPath.length - 1) / 30)
    : 0;

  useEffect(() => {
    if (!replaying || replayDuration <= 0) return undefined;
    const started = performance.now() - replayProgressRef.current * replayDuration * 1000;
    let raf;
    const step = (now) => {
      const progress = Math.min(1, (now - started) / (replayDuration * 1000));
      replayProgressRef.current = progress;
      setReplayProgress(progress);
      if (progress >= 1) setReplaying(false);
      else raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [replaying, replayDuration]);

  const handSign = hand === "left" ? -1 : 1;

  /** Batter close-up: low, in front and to the off side, on the contact spot. */
  const contactAt = report?.path?.[0];
  const stand = mode === "batter" ? standBeside(contactAt && contactAt.z < PITCH_M / 2 ? contactAt : null, batterMove, hand) : null;
  // The same traced batter as in the shot report, held at the moment of the hit.
  const traced = useMemo(() => (mode === "batter" && ball ? batterReplay(ball, ballFlight(ball, { hand, ropeM }), { hand }) : null), [mode, ball, hand, ropeM]);
  const batterCam = () => {
    const c = stand;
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
    const men = groundFielders(fieldKey, ropeM);
    const pathX = (x) => -x;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#080a08");
    scene.fog = new THREE.Fog("#080a08", ropeM * 1.2, ropeM * 3.4);
    const camera = new THREE.PerspectiveCamera(45, 1, .1, 700);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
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

    scene.add(new THREE.HemisphereLight("#f4fbff", "#2a4a2f", 0.95));
    const sun = new THREE.DirectionalLight("#fff1cc", 1.55);
    sun.position.set(-32, 58, 22);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.camera.left = -90; sun.shadow.camera.right = 90;
    sun.shadow.camera.top = 90; sun.shadow.camera.bottom = -90;
    sun.shadow.camera.near = 1; sun.shadow.camera.far = 180;
    scene.add(sun);
    const fill = new THREE.DirectionalLight("#d7ecff", 0.45);
    fill.position.set(35, 25, -10); scene.add(fill);
    const solid = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: .82, metalness: .05, ...extra });

    /* ground + painted markings */
    const grass = grassTexture(); textures.push(grass);
    const ground = new THREE.Mesh(new THREE.CircleGeometry(ropeM + 12, 128),
      new THREE.MeshStandardMaterial({ map: grass, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2; ground.position.y = -.04; ground.receiveShadow = true; scene.add(ground);
    groundRef.current = ground;

    // Soft horizon/sky dome for depth.
    const sky = new THREE.Mesh(
      new THREE.SphereGeometry(ropeM * 2.6, 32, 16),
      new THREE.MeshBasicMaterial({ color: "#0a0d0a", side: THREE.BackSide, fog: false })
    );
    sky.position.set(0, -8, groundCentre(ropeM));
    scene.add(sky);

    const line = (radius, color, y = .02, opacity = 1, width = .035) => {
      const m = new THREE.Mesh(new THREE.TorusGeometry(radius, width, 4, 160),
        new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity }));
      m.rotation.x = -Math.PI / 2; m.position.set(0, y, groundCentre(ropeM)); scene.add(m);
    };
    line(ropeM, "#f7fbff", .02, 1, .045);                 // boundary line
    if (ropeM >= 55) line(27.43, "#f7fbff", .015, .55, .03);                // 30-yard circle
    line(ropeM - .9, "#eaf2f7", .05, .35, .02);            // inner rope line

    /* rope + posts */
    const rope = new THREE.Mesh(new THREE.TorusGeometry(ropeM, .075, 8, 160), solid("#f7fbff", { emissive: "#5a7180" }));
    rope.rotation.x = -Math.PI / 2; rope.position.y = .12; scene.add(rope);
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      const p = new THREE.Mesh(new THREE.CylinderGeometry(.05, .06, .55, 6), solid("#d7e0e7"));
      p.position.set(Math.sin(a) * ropeM, .27, groundCentre(ropeM) + Math.cos(a) * ropeM);
      scene.add(p);
    }

    /* pitch: dirt strip, creases, stumps */
    const dirt = pitchTexture(); textures.push(dirt);
    const pitch = new THREE.Mesh(new THREE.BoxGeometry(HALF_PITCH_W * 2, .07, PITCH_M),
      new THREE.MeshStandardMaterial({ map: dirt, roughness: .95, metalness: .02 }));
    pitch.position.set(0, .005, PITCH_M / 2); pitch.receiveShadow = true; scene.add(pitch);
    [0, 1.22, PITCH_M - 1.22, PITCH_M].forEach((z) => {
      const c = new THREE.Mesh(new THREE.BoxGeometry(HALF_PITCH_W * 2, .015, .06),
        new THREE.MeshBasicMaterial({ color: "#fffdef" }));
      c.position.set(0, .05, z); scene.add(c);
    });
    [0, PITCH_M].forEach((z) => {
      const w = wicketMesh(); w.position.set(0, .04, z); scene.add(w);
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
    board.position.set(-ropeM + 5, 3, groundCentre(ropeM) + 14); board.lookAt(0, 3, groundCentre(ropeM)); scene.add(board);

    for (let i = 0; i < 4; i++) {
      const a = Math.PI / 4 + i * Math.PI / 2;
      const x = Math.sin(a) * (ropeM + 9), z = groundCentre(ropeM) + Math.cos(a) * (ropeM + 9);
      const tower = new THREE.Mesh(new THREE.CylinderGeometry(.22, .38, 17, 8), solid("#5c6b75"));
      tower.position.set(x, 8.5, z); scene.add(tower);
      const lamps = new THREE.Mesh(new THREE.BoxGeometry(3.5, 1.6, .5),
        solid("#fff3cf", { emissive: "#fff0c0", emissiveIntensity: 1.1 }));
      lamps.position.set(x, 17, z); lamps.lookAt(0, 2, groundCentre(ropeM)); scene.add(lamps);
    }
    for (let i = 0; i < 60; i++) {
      const a = (i / 60) * Math.PI * 2;
      const p = new THREE.Mesh(new THREE.CylinderGeometry(.035, .045, 2.2, 5), solid("#8899a4"));
      p.position.set(Math.sin(a) * (ropeM + 5), 1.1, groundCentre(ropeM) + Math.cos(a) * (ropeM + 5));
      scene.add(p);
      if (i % 2 === 0) {
        const rail = new THREE.Mesh(new THREE.BoxGeometry(2.15, .05, .05), solid("#8899a4"));
        rail.position.set(Math.sin(a + .05) * (ropeM + 5), 1.4, groundCentre(ropeM) + Math.cos(a + .05) * (ropeM + 5));
        rail.rotation.y = -a; scene.add(rail);
      }
    }
    for (let i = 0; i < 12; i++) {                          // advertising hoardings
      const a = (i / 12) * Math.PI * 2 + .1;
      const h = new THREE.Mesh(new THREE.BoxGeometry(8, .95, .18),
        solid(["#1d4e89", "#a33030", "#7bd389", "#e8c15a"][i % 4]));
      h.position.set(Math.sin(a) * (ropeM + 2.5), .5, groundCentre(ropeM) + Math.cos(a) * (ropeM + 2.5));
      h.rotation.y = -a; scene.add(h);
    }

    /* players */
    const people = [];
    const player = createPlayer({ role: "batter", shadow: true, stance: battingStance(hand) }), batter = player.group;
    // Batting view: beside the point where the bat met the ball.
    if (stand) batter.position.set(pathX(stand.x), 0, stand.z);
    else batter.position.set(hand === "right" ? .45 : -.45, 0, 1);
    const hitAt = traced?.contact && Number.isFinite(contactAt?.x) && Number.isFinite(contactAt?.z) ? traced.contact : null, path = hitAt ? batPath(traced) : [];
    if (hitAt) {
      // Moved as one piece, so the bat meets the ball where this view draws the hit.
      batter.position.set(pathX(contactAt.x) - hitAt.x, 0, contactAt.z - hitAt.z);
      player.set(tracedBatter(traced, { hand, z: hitAt.z, poseAt })(hitAt.t, hitAt));
      const band = swingBand(path, hitAt.z);
      if (band) { band.position.copy(batter.position); scene.add(band); }
    }
    scene.add(batter); people.push(batter);

    if (mode === "batter" && batterMove) {
      /* footwork: where the batter's feet went, first sight → contact */
      const steps = (batterMove.track || []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.z)).map((p) => ({ ...p, x: p.x + (stand?.shift.x || 0), z: p.z + (stand?.shift.z || 0) }));
      if (steps.length > 1) {
        const pts = steps.map((p) => new THREE.Vector3(pathX(p.x), .09, p.z));
        scene.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), Math.max(8, pts.length * 3), .025, 6, false),
          new THREE.MeshBasicMaterial({ color: "#5da9e9" })));
        const foot = (p, r) => {
          const m = new THREE.Mesh(new THREE.CircleGeometry(r, 20), new THREE.MeshBasicMaterial({ color: "#5da9e9" }));
          m.rotation.x = -Math.PI / 2; m.position.copy(p); m.position.y = .1; scene.add(m);
        };
        foot(pts[0], .16); foot(pts[pts.length - 1], .24);
      }
      if (batterMove.footwork) {
        const t = labelSprite(batterMove.footwork + (Number.isFinite(batterMove.forwardM) ? ` · ${batterMove.forwardM >= 0 ? "+" : ""}${batterMove.forwardM.toFixed(1)} m` : ""), "#5da9e9", 34, 1.5);
        const c = stand || steps[steps.length - 1];
        if (c) { t.position.set(pathX(c.x), .3, c.z + 1.1); scene.add(t); }
      }
      /* bat swing: backlift → contact */
      const sw = (batterMove.swing || []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).map((p) => (stand ? { ...p, x: p.x + stand.swing.x, y: p.y + stand.swing.y, z: p.z + stand.swing.z } : p));
      if (path.length > 2) {
        if (batterMove.batKmh) { const t = labelSprite(`Bat ~${batterMove.batKmh} km/h`, "#ff7a1a", 34, 1.5); t.position.set(batter.position.x + hitAt.x, 2.5, contactAt.z); scene.add(t); }
      } else if (sw.length > 1) {
        const pts = sw.map((p) => new THREE.Vector3(pathX(p.x), Math.max(.05, p.y), p.z));
        // Drawn over the batter model so the swing is never hidden by the body.
        const onTop = (m) => { m.renderOrder = 10; scene.add(m); return m; };
        // Joined only where the video shows the bat from one frame to the next.
        const runs = [[pts[0]]];
        pts.slice(1).forEach((p, i) => { if (sw[i + 1].t - sw[i].t > .06) runs.push([p]); else runs[runs.length - 1].push(p); });
        runs.filter((r) => r.length > 1).forEach((r) => onTop(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(r), Math.max(12, r.length * 3), .018, 6, false),
          new THREE.MeshBasicMaterial({ color: "#ffd166", depthTest: false, transparent: true, opacity: .95 }))));
        pts.forEach((p, i) => {
          const d = onTop(new THREE.Mesh(new THREE.SphereGeometry(i === pts.length - 1 ? .036 : .022, 10, 8),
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
    const bowler = createPlayer({ tone: 3, stance: "bowler", shadow: true }).group;
    bowler.position.set(.4, 0, PITCH_M + 1.4); bowler.rotation.y = Math.PI; scene.add(bowler); people.push(bowler);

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
    if (mode === "batter" && battingDeliveries.length) {
      battingDeliveries.slice(-6).forEach((d) => {
        // A wagon line needs a measured carry; without it the 20 m default
        // would invent a landing spot.
        if (!Number.isFinite(d.carry) || d.carry <= 0) return;
        const deg = d.angleDeg ?? d.shotResult?.direction?.angleDeg ?? 0;
        const a = (deg * Math.PI) / 180;
        const len = Math.min(ropeM * .85, Math.max(10, d.carry));
        const col = d.runs >= 6 ? "#e5383b" : d.runs >= 4 ? "#ffd166" : d.runs > 0 ? "#7bd389" : "#5da9e9";
        const x = -handSign * Math.sin(a) * len;
        const pts = [new THREE.Vector3(0, .12, .6), new THREE.Vector3(x, .12, Math.cos(a) * len)];
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: .7 })));
        const runsTag = labelSprite(`${d.runs === -1 ? "W" : d.runs}`, col, 30, 2.6);
        runsTag.position.set(x, 1, Math.cos(a) * len); scene.add(runsTag);
      });
    }

    /* the chosen field + any points the user taps */
    if (showFielders) {
      const fielder = (x, z, name, color) => {
        const stance = stanceFor(name, "", Math.hypot(x, z)), g = createPlayer({ role: stance === "keeper" ? "keeper" : "fielder", tone: Math.round(Math.abs(x * 3 + z)), detail: 1.6, stance }).group;
        g.add(footShade());
        const tag = labelSprite(name, color, 32, 4.4);
        tag.position.y = 2.15; g.add(tag);
        g.position.set(x, 0, z); g.lookAt(0, 0, 0); scene.add(g); people.push(g);
      };
      men.forEach((f, i) => {
        fielder(fieldX(f.x), f.z, f.n, i === 0 ? "#e5383b" : "#d7e0e7");
      });
      custom.forEach((p) => fielder(p.x, p.z, p.n, "#ffd166"));
    }

    /* clear end labels so the orientation is unmistakable */
    const strikerTag = labelSprite("STRIKER", "#7bd389", 38, 6.4);
    // Batting balls are viewed from behind the striker: the tag would block the view.
    strikerTag.position.set(0, 2.7, .4); if (mode !== "batter") scene.add(strikerTag);
    const bowlerTag = labelSprite("BOWLER", "#e5383b", 38, 6.4);
    bowlerTag.position.set(0, 2.7, PITCH_M - .3); scene.add(bowlerTag);
    const offTag = labelSprite("OFF SIDE", "#7bd389", 34, 6.8);
    offTag.position.set(zoneSign * ropeM * .40, 1.4, groundCentre(ropeM)); scene.add(offTag);
    const legTag = labelSprite("LEG SIDE", "#ffd166", 34, 6.8);
    legTag.position.set(-zoneSign * ropeM * .40, 1.4, groundCentre(ropeM)); scene.add(legTag);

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
    if (runs > 0) {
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
      tube(valid.filter((p) => p.t <= report.bounce.t), "#e5383b", .085);
      tube([report.bounce, ...valid.filter((p) => p.t > report.bounce.t)], "#ffd166", .085);
    } else if (mode === "batter") {
      // Realistic shot arc (actual tracked/reconstructed path) plus the direction arrow below.
      tube(valid, "#ff7a63", .06);
      if (groundPts.length > 1) {
        scene.add(new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(groundPts),
          new THREE.LineDashedMaterial({ color: "#ffb3a8", dashSize: .45, gapSize: .28, transparent: true, opacity: .75 })
        ));
        scene.children[scene.children.length - 1].computeLineDistances();
      }
    } else {
      tube(valid, "#e5383b", .085);
    }

    const marker = (p, color, r = .28) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12),
        solid(color, { emissive: color, emissiveIntensity: .6 }));
      m.position.set(pathX(p.x), Math.max(.14, p.y ?? 0), p.z); scene.add(m);
    };
    if (valid.length > 1) {
      const replayBall = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 16),
        solid("#f7fbff", { emissive: "#5da9e9", emissiveIntensity: .8, roughness: .45, metalness: .1 }));
      replayBall.castShadow = true;
      replayBallRef.current = replayBall;
      scene.add(replayBall);

      // Ball shadow on ground for depth/readability.
      const shadow = new THREE.Mesh(
        new THREE.CircleGeometry(1, 20),
        new THREE.MeshBasicMaterial({ color: "#000", transparent: true, opacity: .28, depthWrite: false })
      );
      shadow.rotation.x = -Math.PI / 2;
      shadow.position.set(pathX(valid[0].x), .07, valid[0].z);
      replayShadowRef.current = shadow;
      scene.add(shadow);
    }
    if (mode === "bowler" && report?.bounce) marker(report.bounce, "#ff3b3b");
    if (mode === "batter" && carryKnown && report?.path?.length) {
      const land = report.path[report.path.length - 1];
      const ring = new THREE.Mesh(new THREE.TorusGeometry(.9, .06, 6, 32), new THREE.MeshBasicMaterial({ color: "#ffd166" }));
      ring.rotation.x = -Math.PI / 2; ring.position.set(pathX(land.x), .08, land.z); scene.add(ring);
    }

    if (mode === "batter" && report?.direction) {
      const deg = report.direction.angleDeg;
      const a = (deg * Math.PI) / 180;
      const land = report.path?.[report.path.length - 1];
      const dist = carryKnown ? Math.min(ropeM * .9, Math.max(8, report.distance || 25)) : 6;
      // Arrow starts at the measured contact point (always at the striker's end).
      const c0 = report.path?.[0];
      const from = c0 && Number.isFinite(c0.x) && Number.isFinite(c0.z) && c0.z < PITCH_M / 2
        ? new THREE.Vector3(pathX(c0.x), .2, c0.z)
        : new THREE.Vector3(0, .2, .6);
      // Direction comes from the shot angle only (same rule as the wagon lines
      // and the region label); the landing point only sets the length. Without
      // a measured carry, keep it a short direction indicator, not a landing.
      const reach = carryKnown && land && Number.isFinite(land.x)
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
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(.06, .06, shaftLen, 12), red);
      shaft.quaternion.setFromUnitVectors(up, dir);
      shaft.position.copy(from).addScaledVector(dir, shaftLen / 2); scene.add(shaft);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(.42, head, 18), red);
      cone.quaternion.setFromUnitVectors(up, dir);
      cone.position.copy(from).addScaledVector(dir, shaftLen + head / 2); scene.add(cone);
      const contactDot = new THREE.Mesh(new THREE.SphereGeometry(.075, 16, 12),
        solid("#7bd389", { emissive: "#7bd389", emissiveIntensity: .6 }));
      contactDot.position.copy(from); scene.add(contactDot);

      /* ball height at the hit: the ball where the bat met it, a pole to the ground */
      const hY = Number.isFinite(hit?.height) ? hit.height : (Number.isFinite(c0?.y) ? c0.y : null);
      if (Number.isFinite(hY) && hY > .05) {
        const hb = new THREE.Mesh(new THREE.SphereGeometry(.045, 18, 14), new THREE.MeshBasicMaterial({ color: "#f7fbff", depthTest: false, transparent: true }));
        hb.renderOrder = 11; hb.position.set(from.x, hY, from.z); scene.add(hb);
        const pole = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(from.x, .05, from.z), new THREE.Vector3(from.x, hY, from.z)]),
          new THREE.LineDashedMaterial({ color: "#f7fbff", dashSize: .12, gapSize: .08, depthTest: false, transparent: true }));
        pole.renderOrder = 11; pole.computeLineDistances(); scene.add(pole);
        const ht = labelSprite(`Hit ${hY.toFixed(2)} m${hit?.band ? ` · ${hit.band.toLowerCase()}` : ""}`, "#f7fbff", 34, 1.5);
        ht.position.set(from.x, hY + .3, from.z + .25); scene.add(ht);
      }

      // Highlight the fielder nearest the landing point (angle fallback).
      // Without a known carry there is no landing, so no fielder claim either.
      if (carryKnown && men.length > 1 && runs < 4) {
        let target, hx, hz;
        if (land && Number.isFinite(land.x)) {
          const lx = pathX(land.x);
          const nearest = men
            .map((f) => ({ ...f, sx: fieldX(f.x), d: Math.hypot(lx - fieldX(f.x), land.z - f.z) }))
            .sort((p, q) => p.d - q.d)[0];
          target = nearest.n; hx = nearest.sx; hz = nearest.z;
        } else {
          target = fielderForAngle(deg);
          const fp = men.find((f) => f.n === target);
          if (fp) { hx = fieldX(fp.x); hz = fp.z; }
          else { hx = -handSign * Math.sin(a) * len * .7; hz = Math.cos(a) * len * .7; }
        }
        const ring = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.45, 36), new THREE.MeshBasicMaterial({ color: "#ffd166", side: THREE.DoubleSide }));
        ring.rotation.x = -Math.PI / 2; ring.position.set(hx, .09, hz); scene.add(ring);
        const tag = labelSprite(`${target} fields`, "#ffd166", 34, 5.5);
        tag.position.set(hx, 2.2, hz); scene.add(tag);
      }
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
    // Names keep a steady size on screen instead of filling it when the camera is close.
    const names = [], spot = new THREE.Vector3(); scene.traverse((o) => { if (o.isSprite) names.push([o, o.scale.clone()]); });
    const sizeNames = () => names.forEach(([o, base]) => { const d = camera.position.distanceTo(o.getWorldPosition(spot)); o.scale.copy(base).multiplyScalar(Math.max(.12, Math.min(1, d / 26)) / (people.includes(o.parent) ? o.parent.scale.x : 1)); });
    const animate = () => {
      if (replayBallRef.current) {
        const p = flightPointAt(valid, replayProgressRef.current);
        if (p) {
          replayBallRef.current.position.set(pathX(p.x), Math.max(.05, p.y), p.z);
          // Close to real size near the camera, larger from afar so it can be followed.
          const size = Math.max(.05, camera.position.distanceTo(replayBallRef.current.position) * .0072); replayBallRef.current.scale.setScalar(size);
          if (replayShadowRef.current) {
            replayShadowRef.current.position.set(pathX(p.x), .071, p.z);
            const h = Math.max(.16, p.y);
            const s = 1 + Math.min(1.8, h * 0.45);
            replayShadowRef.current.scale.set(s * size, s * size, 1);
            replayShadowRef.current.material.opacity = Math.max(0.08, 0.3 - h * 0.03);
          }
        }
      }
      controls.update(); people.forEach((g) => sizeFromAfar(g, camera, 30)); sizeNames(); renderer.render(scene, camera);
    };
    animate();
    const stopDrawing = drawLoop(mount, animate);

    return () => {
      stopDrawing(); ro.disconnect(); controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onPick);
      groundRef.current = null; replayBallRef.current = null; replayShadowRef.current = null;
      scene.traverse((o) => {
        o.skeleton?.dispose(); o.geometry?.dispose();
        if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m.dispose());
      });
      textures.forEach((t) => t.dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) mount.removeChild(renderer.domElement);
      controlsRef.current = null;
    };
  }, [report, points, ropeM, fieldKey, mode, hand, showZones, score, runs, showFielders, placing, custom, deliveries, fielderName, batterMove, traced, hitHeight, hitBand]);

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
        {replayPath.length > 1 && (
          <div className="f3d-replay" role="group" aria-label="Ball flight replay">
            <span>{pathSource}</span>
            <button type="button" onClick={() => {
              if (replaying) setReplaying(false);
              else {
                const next = replayProgress >= 1 ? 0 : replayProgress;
                replayProgressRef.current = next;
                setReplayProgress(next);
                setReplaying(true);
              }
            }}>{replaying ? "Pause flight" : replayProgress >= 1 ? "Replay flight" : "Play flight"}</button>
            <input type="range" min="0" max="1000" value={Math.round(replayProgress * 1000)}
              aria-label="Ball flight position"
              onChange={(event) => {
                const progress = Number(event.target.value) / 1000;
                replayProgressRef.current = progress;
                setReplayProgress(progress);
                setReplaying(false);
              }} />
            <output>{(replayDuration * replayProgress).toFixed(2)} / {replayDuration.toFixed(2)} s</output>
          </div>
        )}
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
        {batting && power && (
          <div className="f3d-hud" style={{ "--c": power.color }}>
            <b>{power.score}<small>/100</small></b>
            <span>{power.label}</span>
            <span>{power.quality.label}</span>
            <span>{report?.direction?.region ?? "–"}{carryKnown ? ` · ${Math.round(report.distance)} m` : " · carry unavailable"}</span>
            {Number.isFinite(hit?.height) && <span>Hit at {hit.height.toFixed(2)} m{hit.band ? ` · ${hit.band}` : ""}</span>}
            {batterMove?.footwork && <span>{batterMove.footwork}</span>}
            {batterMove?.batKmh ? <span>Bat ~{batterMove.batKmh} km/h{batterMove.swingDir ? ` · ${batterMove.swingDir.toLowerCase()}` : ""}</span> : null}
          </div>
        )}

        <div ref={mountRef} className="f3d-canvas" />
        <div className="f3d-legend">
          <span><i style={{ background: "#7bd389" }} /> {batting ? "contact" : "release"}</span>
          <span><i style={{ background: "#e5383b" }} /> {batting ? "shot direction" : "before bounce"}</span>
          {batting && <span><i style={{ background: "#f7fbff" }} /> ball at hit</span>}
          {batting && batterMove?.track?.length > 1 && <span><i style={{ background: "#5da9e9" }} /> footwork</span>}
          {batting && (traced?.contact || batterMove?.swing?.length > 1) && <span><i style={{ background: traced?.contact ? "#ff7a1a" : "#ffd166" }} /> bat flow</span>}
          {batting ? (carryKnown ? <span><i style={{ background: "#ffd166" }} /> landing</span> : null)
            : <span><i style={{ background: "#ffd166" }} /> after bounce</span>}
          {!batting && <span><i style={{ background: "#5da9e9" }} /> swing path / dashed = straight</span>}
          {runs > 0 && <span><i style={{ background: "#e5383b", borderRadius: 2 }} /> {runs} run ground line</span>}
          <span><i style={{ background: "#ffd166" }} /> placed fielder</span>
        </div>
      </div>
    </div>
  );
}
