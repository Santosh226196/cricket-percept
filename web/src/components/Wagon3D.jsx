import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PITCH_M, STUMP_W } from "../lib/cricketMath";
import { HALF_PITCH_W } from "../lib/pitch";
import { RUN_COLORS, boundaryDistance, boundaryRadius, groundPoint, wagonShots, wagonSummary } from "../lib/wagon3d";

/* 3D wagon wheel: every logged shot drawn on a stadium ground from its
   measured direction and carry. Broadcast view = behind the bowler, so the
   striker's end is at the top of the screen, as on the 2D wagon wheel. */

const MID = PITCH_M / 2;
const ZONES = [
  [-150, -90, "Fine leg"], [-90, -60, "Square leg"], [-60, -30, "Mid-wicket"], [-30, -12, "Mid-on"],
  [-12, 12, "Straight"], [12, 30, "Mid-off"], [30, 60, "Cover"], [60, 90, "Point"], [90, 150, "Third man"],
];

function stripeTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 1024;
  const g = c.getContext("2d");
  const stripes = 16;
  for (let i = 0; i < stripes; i++) {
    g.fillStyle = i % 2 ? "#2f7a3d" : "#2a6e37";
    g.fillRect(0, (i * 1024) / stripes, 1024, 1024 / stripes);
  }
  for (let i = 0; i < 26000; i++) {
    g.fillStyle = Math.random() > .5 ? "rgba(200,240,160,.07)" : "rgba(5,35,12,.09)";
    g.fillRect(Math.random() * 1024, Math.random() * 1024, 2, 3);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

function pitchTexture() {
  const c = document.createElement("canvas"); c.width = 128; c.height = 512;
  const g = c.getContext("2d");
  g.fillStyle = "#c9a878"; g.fillRect(0, 0, 128, 512);
  for (let i = 0; i < 5000; i++) {
    g.fillStyle = Math.random() > .5 ? "rgba(255,240,200,.1)" : "rgba(90,60,30,.12)";
    g.fillRect(Math.random() * 128, Math.random() * 512, 2, 2);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function crowdTexture() {
  const c = document.createElement("canvas"); c.width = 1024; c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = "#39434d"; g.fillRect(0, 0, 1024, 64);
  const cols = ["#d9dde2", "#1d4e89", "#e5383b", "#ffd166", "#7bd389", "#f4a261", "#2b2d42"];
  for (let i = 0; i < 2600; i++) {
    g.fillStyle = cols[(Math.random() * cols.length) | 0];
    g.globalAlpha = .55 + Math.random() * .4;
    g.fillRect(Math.random() * 1024, Math.random() * 64, 3, 4);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = THREE.RepeatWrapping; t.repeat.set(6, 1);
  return t;
}

function boardTexture() {
  const c = document.createElement("canvas"); c.width = 1024; c.height = 48;
  const g = c.getContext("2d");
  const cols = ["#0d3b66", "#e5383b", "#1b998b", "#f4a261"];
  for (let i = 0; i < 8; i++) {
    g.fillStyle = cols[i % cols.length]; g.fillRect(i * 128, 0, 128, 48);
    g.fillStyle = "rgba(255,255,255,.92)"; g.font = "700 22px system-ui, sans-serif";
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(i % 2 ? "CRICKET PERCEPT" : "LOCAL AI", i * 128 + 64, 25);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = THREE.RepeatWrapping; t.repeat.set(10, 1);
  return t;
}

function labelSprite(text, color = "#eaf2f7", scale = 5) {
  const font = "700 40px system-ui, sans-serif";
  const probe = document.createElement("canvas").getContext("2d"); probe.font = font;
  const w = Math.max(160, Math.ceil(probe.measureText(text).width + 30));
  const c = document.createElement("canvas"); c.width = w; c.height = 72;
  const g = c.getContext("2d"); g.font = font; g.textAlign = "center"; g.textBaseline = "middle";
  g.lineWidth = 7; g.strokeStyle = "rgba(6,16,22,.85)"; g.strokeText(text, w / 2, 36);
  g.fillStyle = color; g.fillText(text, w / 2, 36);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  s.scale.set(scale * (w / 160), scale * (72 / 160), 1); s.renderOrder = 20;
  return s;
}

const VIEWS = (R) => ({
  broadcast: { pos: [0, R * .62, MID + R * 1.25], target: [0, 0, MID * .55] },
  top: { pos: [0, R * 2.05, MID + .01], target: [0, 0, MID] },
  batter: { pos: [0, 4.2, -9], target: [0, 1, 26] },
  side: { pos: [-R * 1.2, R * .45, MID], target: [0, 0, MID] },
});

export default function Wagon3D({ deliveries = [], hand = "right", ropeM = 65, labelOf }) {
  const mountRef = useRef(null);
  const tipRef = useRef(null);
  const ctlRef = useRef(null);
  const meshesRef = useRef([]);
  const ballRef = useRef(null);
  const flyRef = useRef(null);
  const [view, setView] = useState("broadcast");
  const [runFilter, setRunFilter] = useState("all");
  const [zones, setZones] = useState(true);
  const [selected, setSelected] = useState(null);
  const [replayKey, setReplayKey] = useState(0);

  const allShots = useMemo(() => wagonShots(deliveries, { hand, ropeM, labelOf }), [deliveries, hand, ropeM, labelOf]);
  const shots = useMemo(() => allShots.filter((s) => {
    if (runFilter === "all") return true;
    if (runFilter === "air") return s.aerial;
    if (runFilter === "2-3") return s.runs === 2 || s.runs === 3;
    return String(s.runs) === runFilter;
  }), [allShots, runFilter]);
  const summary = useMemo(() => wagonSummary(allShots), [allShots]);
  const R = boundaryRadius(ropeM);
  const filters = [
    ["all", "All"], ["0", "Dots"], ["1", "1s"], ["2-3", "2s/3s"], ["4", "4s"], ["6", "6s"], ["air", "In the air"],
  ].filter(([k]) => k === "all" || allShots.some((s) => (k === "air" ? s.aerial : k === "2-3" ? s.runs === 2 || s.runs === 3 : String(s.runs) === k)));

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;
    const textures = [];
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#7fb0d6");
    scene.fog = new THREE.Fog("#9cc3e0", R * 2.2, R * 4.5);
    const camera = new THREE.PerspectiveCamera(42, 1, .1, R * 8);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));   // light on an 8 GB laptop
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = .08;
    controls.maxPolarAngle = Math.PI * .495;
    controls.minDistance = 5; controls.maxDistance = R * 3;
    const v = VIEWS(R)[view] || VIEWS(R).broadcast;
    camera.position.set(...v.pos); controls.target.set(...v.target); controls.update();
    ctlRef.current = controls;

    /* light: afternoon sun + sky fill + floodlight towers */
    scene.add(new THREE.HemisphereLight("#eef7ff", "#2d5a33", .9));
    const sun = new THREE.DirectionalLight("#fff0d0", 1.7);
    sun.position.set(-R * .6, R * 1.1, MID + R * .4);
    sun.target.position.set(0, 0, MID); scene.add(sun.target);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -R * 1.2, right: R * 1.2, top: R * 1.2, bottom: -R * 1.2, near: 1, far: R * 4 });
    scene.add(sun);
    const mat = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: .85, metalness: .05, ...extra });

    /* ground: mown outfield inside the rope, darker run-off and stands outside */
    const grass = stripeTexture(); textures.push(grass);
    const field = new THREE.Mesh(new THREE.CircleGeometry(R + 4, 160), mat("#ffffff", { map: grass, roughness: 1 }));
    field.rotation.x = -Math.PI / 2; field.position.set(0, 0, MID); field.receiveShadow = true; scene.add(field);
    const apron = new THREE.Mesh(new THREE.RingGeometry(R + 4, R + 11, 160, 1), mat("#24592f", { roughness: 1 }));
    apron.rotation.x = -Math.PI / 2; apron.position.set(0, -.01, MID); apron.receiveShadow = true; scene.add(apron);

    const ring = (radius, color, width, y = .03, opacity = 1) => {
      const m = new THREE.Mesh(new THREE.RingGeometry(radius - width / 2, radius + width / 2, 200, 1),
        new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, side: THREE.DoubleSide, depthWrite: false }));
      m.rotation.x = -Math.PI / 2; m.position.set(0, y, MID); scene.add(m); return m;
    };
    ring(27.43, "#ffffff", .16, .03, .7);                          // 30-yard circle (from the pitch middle)
    // Boundary rope: a padded cushion, not a painted line.
    const rope = new THREE.Mesh(new THREE.TorusGeometry(R, .16, 10, 220), mat("#f4f7fa", { emissive: "#3b4a55", emissiveIntensity: .25 }));
    rope.rotation.x = -Math.PI / 2; rope.position.set(0, .16, MID); rope.castShadow = true; scene.add(rope);

    /* advertising boards and a stepped stand behind them */
    const boards = boardTexture(); textures.push(boards);
    const board = new THREE.Mesh(new THREE.CylinderGeometry(R + 7, R + 7, 1.1, 160, 1, true),
      mat("#ffffff", { map: boards, side: THREE.DoubleSide, emissive: "#ffffff", emissiveMap: boards, emissiveIntensity: .35 }));
    board.position.set(0, .55, MID); scene.add(board);
    const crowd = crowdTexture(); textures.push(crowd);
    for (let tier = 0; tier < 4; tier++) {
      const r0 = R + 13 + tier * 6, h = 3.2 + tier * 3.4;
      const step = new THREE.Mesh(new THREE.CylinderGeometry(r0 + 6, r0, 3.4, 96, 1, true),
        mat("#ffffff", { map: crowd, side: THREE.DoubleSide, roughness: 1 }));
      step.position.set(0, h, MID); scene.add(step);
    }
    const roof = new THREE.Mesh(new THREE.RingGeometry(R + 30, R + 42, 96, 1), mat("#d6dde3", { side: THREE.DoubleSide }));
    roof.rotation.x = -Math.PI / 2; roof.position.set(0, 18.5, MID); scene.add(roof);

    /* floodlight towers */
    [45, 135, 225, 315].forEach((deg) => {
      const a = (deg * Math.PI) / 180, r = R + 36;
      const x = Math.sin(a) * r, z = MID + Math.cos(a) * r;
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(.5, .9, 44, 8), mat("#9aa5ae"));
      pole.position.set(x, 22, z); scene.add(pole);
      const head = new THREE.Mesh(new THREE.BoxGeometry(7, 4, .8),
        new THREE.MeshStandardMaterial({ color: "#ffffff", emissive: "#fff8e1", emissiveIntensity: 1.2 }));
      head.position.set(x, 45, z); head.lookAt(0, 0, MID); scene.add(head);
    });

    /* pitch, creases, stumps */
    const dirt = pitchTexture(); textures.push(dirt);
    const pitch = new THREE.Mesh(new THREE.BoxGeometry(HALF_PITCH_W * 2, .05, PITCH_M + 2.4), mat("#ffffff", { map: dirt, roughness: .95 }));
    pitch.position.set(0, .02, MID); pitch.receiveShadow = true; scene.add(pitch);
    [0, 1.22, PITCH_M - 1.22, PITCH_M].forEach((z) => {
      const c = new THREE.Mesh(new THREE.BoxGeometry(HALF_PITCH_W * 2 + 1.2, .012, .05), new THREE.MeshBasicMaterial({ color: "#ffffff" }));
      c.position.set(0, .05, z); scene.add(c);
    });
    [0, PITCH_M].forEach((z) => [-STUMP_W, 0, STUMP_W].forEach((x) => {
      const s = new THREE.Mesh(new THREE.CylinderGeometry(.024, .024, .71, 8), mat("#f2e6c9"));
      s.position.set(x, .38, z); s.castShadow = true; scene.add(s);
    }));

    /* the striker: a simple figure so the lines start somewhere readable */
    const striker = new THREE.Group();
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(.24, .9, 4, 10), mat("#1d4e89")); body.position.y = 1.05;
    const head = new THREE.Mesh(new THREE.SphereGeometry(.17, 14, 10), mat("#16305a")); head.position.y = 1.78;
    const legs = new THREE.Mesh(new THREE.BoxGeometry(.42, .7, .3), mat("#f4f7fa")); legs.position.y = .36;
    [body, head, legs].forEach((m) => { m.castShadow = true; striker.add(m); });
    striker.position.set(hand === "left" ? .45 : -.45, 0, .9); scene.add(striker);

    /* fielding zones (hand-relative, mirrored like the 2D wagon wheel) */
    if (zones) {
      ZONES.forEach(([lo, hi, name], i) => {
        const verts = [], n = 20, r0 = 6;
        for (let k = 0; k < n; k++) {
          const a0 = lo + ((hi - lo) * k) / n, a1 = lo + ((hi - lo) * (k + 1)) / n;
          const p = (deg, r) => { const q = groundPoint(deg, r, hand); return [q.x, .04, q.z]; };
          const rr = (deg) => 0.97 * boundaryDistance(deg, ropeM);
          verts.push(...p(a0, r0), ...p(a0, rr(a0)), ...p(a1, rr(a1)), ...p(a0, r0), ...p(a1, rr(a1)), ...p(a1, r0));
        }
        const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
        scene.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
          color: i % 2 ? "#ffffff" : "#0b2d16", transparent: true, opacity: .07, side: THREE.DoubleSide, depthWrite: false,
        })));
        const mid = (lo + hi) / 2, q = groundPoint(mid, R * .72, hand);
        const tag = labelSprite(name, "#eaf2f7", 3.4); tag.position.set(q.x, 1.6, q.z); scene.add(tag);
      });
    }

    /* shot lines */
    const meshes = [];
    shots.forEach((s, idx) => {
      const col = new THREE.Color(RUN_COLORS[s.runs] || "#7bd389");
      const curve = new THREE.CatmullRomCurve3(s.points.map((p) => new THREE.Vector3(p.x, p.y, p.z)));
      const radius = s.carryKnown ? (s.aerial ? .1 : .13) : .08;
      const geo = new THREE.TubeGeometry(curve, 80, radius, 8, false);
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        color: col, emissive: col, emissiveIntensity: .55, roughness: .4, transparent: true, opacity: s.carryKnown ? .95 : .6,
      }));
      m.castShadow = s.aerial;
      m.userData = { shot: s, total: geo.index.count, delay: idx * 0.12 };
      geo.setDrawRange(0, 0);
      scene.add(m); meshes.push(m);
      if (s.rollTo) {
        const a = s.points[s.points.length - 1];
        const roll = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(a.x, .08, a.z), new THREE.Vector3(s.rollTo.x, .08, s.rollTo.z)]),
          new THREE.LineDashedMaterial({ color: col, dashSize: 1.2, gapSize: .8, transparent: true, opacity: .85 }));
        roll.computeLineDistances(); scene.add(roll);
      }
      if (s.land) {
        const mark = new THREE.Mesh(new THREE.RingGeometry(.35, .6, 24), new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide }));
        mark.rotation.x = -Math.PI / 2; mark.position.set(s.land.x, .07, s.land.z); scene.add(mark);
      }
      if (s.runs >= 4 || s.runs === 6) {
        const e = s.end, tag = labelSprite(String(s.runs), RUN_COLORS[s.runs], 3);
        tag.position.set(e.x, 2.4, e.z); scene.add(tag);
      }
    });
    meshesRef.current = meshes;

    /* the ball that flies along a selected or the latest shot */
    const ball = new THREE.Mesh(new THREE.SphereGeometry(.28, 18, 14), new THREE.MeshStandardMaterial({ color: "#c1121f", roughness: .5 }));
    ball.castShadow = true; ball.visible = false; scene.add(ball); ballRef.current = ball;
    const shadow = new THREE.Mesh(new THREE.CircleGeometry(.32, 20), new THREE.MeshBasicMaterial({ color: "#000", transparent: true, opacity: .3, depthWrite: false }));
    shadow.rotation.x = -Math.PI / 2; shadow.visible = false; scene.add(shadow);
    const startFly = (s) => {
      if (!s) return;
      flyRef.current = { curve: new THREE.CatmullRomCurve3([...s.points, ...(s.rollTo ? [s.rollTo] : [])].map((p) => new THREE.Vector3(p.x, p.y, p.z))), t0: performance.now(), dur: 900 + Math.min(1800, (s.carry || 9) * 25) };
    };
    startFly(shots.find((s) => s.id === selected) || shots[shots.length - 1]);

    /* hover tooltip + click to select */
    const ray = new THREE.Raycaster(); const ndc = new THREE.Vector2();
    const pick = (e) => {
      const r = renderer.domElement.getBoundingClientRect();
      ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      return ray.intersectObjects(meshes, false)[0]?.object?.userData?.shot || null;
    };
    const onMove = (e) => {
      const tip = tipRef.current; if (!tip) return;
      const s = pick(e);
      if (!s) { tip.style.display = "none"; renderer.domElement.style.cursor = ""; return; }
      renderer.domElement.style.cursor = "pointer";
      const r = mount.getBoundingClientRect();
      tip.style.display = "block";
      tip.style.left = `${e.clientX - r.left + 12}px`; tip.style.top = `${e.clientY - r.top + 12}px`;
      tip.textContent = `Ball ${s.n} · ${s.label} · ${s.zone} · ${s.runs == null ? "runs ?" : s.runs === -1 ? "W" : `${s.runs} run${s.runs === 1 ? "" : "s"}`}`
        + (s.carryKnown ? ` · ${Math.round(s.carry)} m carry` : " · carry not measured")
        + (s.heightKnown ? ` · peak ${s.apex.toFixed(1)} m (est.)` : "");
    };
    const onClick = (e) => { const s = pick(e); if (s) { setSelected(s.id); startFly(s); } };
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("click", onClick);

    const resize = () => {
      const w = mount.clientWidth || 640, h = Math.max(320, Math.min(620, w * .62));
      renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize); ro.observe(mount);

    const t0 = performance.now();
    let raf;
    const tick = (now) => {
      const el = (now - t0) / 1000;
      for (const m of meshes) {
        const u = Math.min(1, Math.max(0, (el - m.userData.delay) / .9));
        const count = Math.floor((m.userData.total / 6) * (1 - Math.pow(1 - u, 3))) * 6;
        m.geometry.setDrawRange(0, count);
      }
      const f = flyRef.current;
      if (f) {
        const u = Math.min(1, (now - f.t0) / f.dur);
        const p = f.curve.getPointAt(u);
        ball.visible = shadow.visible = true;
        ball.position.copy(p); shadow.position.set(p.x, .06, p.z);
        const k = 1 + Math.min(2, p.y * .2); shadow.scale.set(k, k, 1);
        if (u >= 1 && now - f.t0 > f.dur + 1500) { ball.visible = shadow.visible = false; flyRef.current = null; }
      }
      controls.update(); renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf); ro.disconnect(); controls.dispose();
      renderer.domElement.removeEventListener("pointermove", onMove);
      renderer.domElement.removeEventListener("click", onClick);
      scene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m.map?.dispose?.(); m.dispose(); });
      });
      textures.forEach((t) => t.dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) mount.removeChild(renderer.domElement);
      meshesRef.current = []; ballRef.current = null; ctlRef.current = null; flyRef.current = null;
    };
    // `view` and `selected` are applied by the effects below without a rebuild.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shots, hand, ropeM, zones, replayKey, R]);

  /* highlight the selected shot, dim the rest */
  useEffect(() => {
    for (const m of meshesRef.current) {
      const on = selected == null || m.userData.shot.id === selected;
      m.material.opacity = on ? (m.userData.shot.carryKnown ? .95 : .6) : .18;
      m.material.emissiveIntensity = selected != null && on ? 1 : .55;
    }
  }, [selected, shots]);

  /* smooth camera moves between presets */
  useEffect(() => {
    const ctl = ctlRef.current; if (!ctl) return;
    const cam = ctl.object, p = VIEWS(R)[view]; if (!p) return;
    const fromP = cam.position.clone(), fromT = ctl.target.clone();
    const toP = new THREE.Vector3(...p.pos), toT = new THREE.Vector3(...p.target);
    const start = performance.now(); let raf;
    const step = (now) => {
      const t = Math.min(1, (now - start) / 700), e = 1 - Math.pow(1 - t, 3);
      cam.position.lerpVectors(fromP, toP, e); ctl.target.lerpVectors(fromT, toT, e); ctl.update();
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [view, R]);

  const pct = (x) => (summary.runs ? Math.round((x / summary.runs) * 100) : 0);
  const sel = allShots.find((s) => s.id === selected) || null;
  const noCarry = allShots.filter((s) => !s.carryKnown).length;

  return (
    <div className="w3d">
      <div className="w3d-bar" role="toolbar" aria-label="3D wagon wheel controls">
        <div className="mc-seg mc-seg-sm" role="group" aria-label="Camera">
          {[["broadcast", "Broadcast"], ["top", "Top"], ["side", "Side-on"], ["batter", "Batter"]].map(([k, l]) => (
            <button key={k} type="button" className={view === k ? "on" : ""} aria-pressed={view === k} onClick={() => setView(k)}>{l}</button>
          ))}
        </div>
        <div className="mc-seg mc-seg-sm" role="group" aria-label="Filter shots">
          {filters.map(([k, l]) => (
            <button key={k} type="button" className={runFilter === k ? "on" : ""} aria-pressed={runFilter === k} onClick={() => { setRunFilter(k); setSelected(null); }}>{l}</button>
          ))}
        </div>
        <label className="w3d-check"><input type="checkbox" checked={zones} onChange={(e) => setZones(e.target.checked)} /> Zones</label>
        <button type="button" className="w3d-btn" onClick={() => setReplayKey((k) => k + 1)}>↻ Replay</button>
      </div>

      <div className="w3d-stage" ref={mountRef}>
        <div className="w3d-tip" ref={tipRef} role="tooltip" />
        {!allShots.length && (
          <p className="w3d-empty">No hit with a measured direction yet. Analyse a batting (or Both) clip with bat contact and the shot appears here.</p>
        )}
      </div>

      <div className="w3d-legend">
        {[0, 1, 2, 3, 4, 6].map((r) => (
          <span key={r}><i style={{ background: RUN_COLORS[r] }} />{r === 0 ? "Dot" : r}</span>
        ))}
        <span><i className="w3d-dash" />Roll to the rope (scorecard 4)</span>
        <span><i className="w3d-thin" />Direction only (carry not measured)</span>
      </div>

      {allShots.length > 0 && (
        <div className="w3d-stats">
          <div><b>{summary.shots}</b><span>shots</span></div>
          <div><b>{summary.runs}</b><span>runs</span></div>
          <div><b>{pct(summary.off)}%</b><span>off side</span></div>
          <div><b>{pct(summary.leg)}%</b><span>leg side</span></div>
          <div><b>{pct(summary.straight)}%</b><span>straight</span></div>
          <div><b>{summary.fours}/{summary.sixes}</b><span>4s / 6s</span></div>
          <div><b>{summary.aerial}</b><span>in the air</span></div>
        </div>
      )}

      {sel && (
        <p className="mc-note">
          Ball {sel.n}: {sel.label} into {sel.zone}
          {sel.carryKnown ? `, ${Math.round(sel.carry)} m carry` : ", carry not measured"}
          {sel.heightKnown ? `, peak about ${sel.apex.toFixed(1)} m` : ", height not measured"}.{" "}
          <button type="button" className="mc-linkbtn" onClick={() => setSelected(null)}>Show all</button>
        </p>
      )}
      <p className="mc-note">
        Direction and carry are measured from the tracked ball; flight height comes from the tracked launch and is an estimate.
        {noCarry ? ` ${noCarry} shot${noCarry === 1 ? " has" : "s have"} no measured carry and ${noCarry === 1 ? "is" : "are"} drawn as a short direction line only.` : ""}
        {" "}Drag to orbit, scroll to zoom, click a line for details.
      </p>
    </div>
  );
}
