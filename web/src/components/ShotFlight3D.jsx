import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PITCH_M } from "../lib/cricketMath";
import { HALF_PITCH_W } from "../lib/pitch";
import { ballFlight, fieldersOnGround, flightAt, playToShow, runnerAt } from "../lib/flight3d";
import { batPath, batterReplay, poseAt } from "../lib/batterPose";
import { STANCES, battingStance, createPlayer, footShade, restingBatter, runningPose, sizeFromAfar, stanceFor, swingBand, tracedBatter, wicketMesh } from "../lib/cricketer";
import { boundaryRadius, groundCentre } from "../lib/wagon3d";
import { labelSprite, pitchTexture, stripeTexture } from "./Wagon3D";
import { drawLoop } from "../lib/drawLoop.js";
import { ballTravel, cheerAt } from "../lib/ballTravel.js";
import { createStadium, crowdSize } from "../lib/stadium.js";
import { crowdSoundOn, hush, roar, setCrowdSound } from "../lib/crowdSound.js";
import BallTravel from "./BallTravel";
import { useFullScreen } from "../lib/useFullScreen.js";

const COLORS = { bowl: "#8fc7ff", shot: "#ffd23f", roll: "#ffffff" };
const CAMERAS = [["follow", "Follow"], ["field", "All players"], ["batter", "Batter"], ["runs", "Runners"], ["broadcast", "Broadcast"], ["side", "Side"], ["top", "Top"]];

/** One ball in 3D: its tracked flight, played back in real time or slower. */
export default function ShotFlight3D({ ball, hand = "right", ropeM = 65, fieldKey, play: estimate = null }) {
  const mountRef = useRef(null), apiRef = useRef(null), barRef = useRef(null);
  const calm = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  const [picked, setView] = useState(null);
  const [playing, setPlaying] = useState(!calm);
  const [speed, setSpeed] = useState(0.5);
  const [failed, setFailed] = useState(false);
  const play = useMemo(() => playToShow(ball, estimate), [ball, estimate]), runsRef = useRef(null);
  const flight = useMemo(() => ballFlight(ball, { hand, ropeM, play }), [ball, hand, ropeM, play]);
  const travel = useMemo(() => ballTravel(ball, flight, { ropeM, play }), [ball, flight, ropeM, play]);
  const distRef = useRef(null), dotRef = useRef(null), armed = useRef(true);
  const boxRef = useRef(null), [full, toggleFull] = useFullScreen(boxRef);
  const [sound, setSound] = useState(crowdSoundOn);
  const replay = useMemo(() => batterReplay(ball, flight, { hand }), [ball, flight, hand]);
  // Until there is a ball to follow, the whole bowling side is shown.
  const view = picked || (flight ? "follow" : "field");
  const live = useRef({}); live.current = { view, playing, speed };

  useEffect(() => { setPlaying(!calm); armed.current = true; return hush; }, [flight, calm]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return undefined;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch { setFailed(true); return undefined; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    mount.appendChild(renderer.domElement);
    const R = boundaryRadius(ropeM), MID = groundCentre(ropeM), scene = new THREE.Scene();
    // Evening sky, lighter at the horizon: a plain black one looked like a missing picture.
    const sky = document.createElement("canvas"); sky.width = 2; sky.height = 128;
    const air = sky.getContext("2d"), shadeOf = air.createLinearGradient(0, 0, 0, 128);
    shadeOf.addColorStop(0, "#0b0f14"); shadeOf.addColorStop(0.45, "#2b3a45"); shadeOf.addColorStop(1, "#2b3a45");
    air.fillStyle = shadeOf; air.fillRect(0, 0, 2, 128);
    const skyMap = new THREE.CanvasTexture(sky); skyMap.colorSpace = THREE.SRGBColorSpace;
    scene.background = skyMap;
    scene.fog = new THREE.Fog("#2b3a45", R * 3 + 20, R * 8 + 60);
    const camera = new THREE.PerspectiveCamera(42, 1, 0.5, R * 8 + 80);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495; controls.minDistance = 3; controls.maxDistance = R * 3;
    controls.enableZoom = false;                               // the page scrolls; zoom with the camera buttons
    scene.add(new THREE.HemisphereLight("#ffffff", "#5b7f58", 1.6));
    const sun = new THREE.DirectionalLight("#fff4dc", 1.8); sun.position.set(-30, 60, 46); scene.add(sun);
    // Real shadows round the pitch; players farther out get a soft patch instead.
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
    sun.target.position.set(0, 0, 9); scene.add(sun.target); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.normalBias = 0.02; sun.shadow.bias = -0.0004;
    Object.assign(sun.shadow.camera, { left: -15, right: 15, top: 15, bottom: -15, near: 20, far: 130 });
    const mat = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.9, ...extra });
    const flat = (color, extra = {}) => new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, ...extra });
    const lay = (geo, m, y, z = MID, x = 0) => { const o = new THREE.Mesh(geo, m); o.rotation.x = -Math.PI / 2; o.position.set(x, y, z); scene.add(o); return o; };

    lay(new THREE.CircleGeometry(R * 3.5, 64), mat("#1c261b"), -0.03);
    lay(new THREE.CircleGeometry(R, 128), mat("#ffffff", { map: stripeTexture() }), 0).receiveShadow = true;
    lay(new THREE.RingGeometry(R - 0.35, R + 0.35, 160), flat("#ffffff"), 0.04);
    if (ropeM >= 55) lay(new THREE.RingGeometry(27.35, 27.5, 128), flat("#ffffff", { transparent: true, opacity: 0.6 }), 0.03);
    lay(new THREE.PlaneGeometry(HALF_PITCH_W * 2, PITCH_M + 2.4), mat("#ffffff", { map: pitchTexture() }), 0.02, PITCH_M / 2).receiveShadow = true;
    [0, 1.22, PITCH_M - 1.22, PITCH_M].forEach((z) => lay(new THREE.PlaneGeometry(HALF_PITCH_W * 2, 0.06), flat("#ffffff"), 0.035, z));
    [0, PITCH_M].forEach((z) => { const w = wicketMesh(); w.position.set(0, 0.02, z); scene.add(w); });
    const stadium = createStadium({ R, z: MID, people: crowdSize() }); scene.add(stadium.group);
    const offX = hand === "left" ? 1 : -1;
    const sides = [];
    [["Off side", offX], ["Leg side", -offX]].forEach(([text, s]) => { const l = labelSprite(text, "#ffffff", 5); l.position.set(s * R * 0.58, 0.8, MID + R * 0.52); scene.add(l); sides.push(l); });

    /* The batter. Traced from the video when the engine saw the body; otherwise
       standing in the stance, with no invented swing. */
    const zc = replay?.contact?.z ?? 1;
    const batter = createPlayer({ role: "batter", shadow: true }); scene.add(batter.group);
    const traced = replay ? tracedBatter(replay, { hand, z: zc, poseAt }) : null;
    if (!traced) batter.set(battingStance(hand, { x: -offX * 0.45, z: zc }));
    /* The path of the bat's end: bright where the video shows the bat, faint where it was hidden. */
    const path = replay ? batPath(replay) : [];
    const band = swingBand(path, zc); if (band) scene.add(band);
    /* The two batters' runs. A replay of the score, not something seen in the video. */
    const after = flight?.after, partner = createPlayer({ role: "batter", tone: 3, shadow: true }); scene.add(partner.group);
    const laneA = -offX * 1.3, laneB = offX * 1.3, endB = PITCH_M - 1;
    const stand = traced ? null : battingStance(hand, { x: -offX * 0.45, z: zc }).hips;
    const still = (who, x, z, way) => { who.group.position.set(x, 0, z); who.group.rotation.set(0, way > 0 ? 0 : Math.PI, 0); who.set(restingBatter()); };
    let from = null, stood = null;
    const pose = (t, seen) => {
      const going = after?.lengths && t > after.go;
      if (!going) {
        if (stood !== "crease") { batter.group.position.set(0, 0, 0); batter.group.rotation.set(0, 0, 0); if (!traced) batter.set(battingStance(hand, { x: -offX * 0.45, z: zc })); still(partner, laneB, endB, -1); stood = "crease"; from = null; }
        if (traced) batter.set(traced(t, seen));
        return;
      }
      from ||= traced ? traced(after.go, null).hips.clone() : stand.clone();
      const u = Math.min(1, (t - after.go) / 0.7), ease = u * u * (3 - 2 * u);
      const a = runnerAt(after, t), b = runnerAt(after, t, { from: endB, to: 1.2 });
      if (!a.running) { if (stood !== "home") { still(batter, laneA, a.z, a.z > PITCH_M / 2 ? -1 : 1); still(partner, laneB, b.z, b.z > PITCH_M / 2 ? -1 : 1); stood = "home"; } return; }
      stood = "run";
      batter.group.position.set(from.x + (laneA - from.x) * ease, 0, a.z + (from.z - 1.2) * (1 - ease));
      batter.group.rotation.set(0, a.way > 0 ? 0 : Math.PI, 0); batter.set(runningPose(a.metres / 2.7, { bat: true }));
      partner.group.position.set(laneB, 0, b.z); partner.group.rotation.set(0, b.way > 0 ? Math.PI : 0, 0); partner.set(runningPose(b.metres / 2.7 + 0.5, { bat: true }));
    };
    pose(0, null);

    /* The chosen field. Placed from the field setup, not seen in the video. */
    const men = fieldersOnGround(fieldKey, { hand, ropeM }).map((f, i) => {
      const far = Math.hypot(f.x, f.z), stance = stanceFor(f.name, f.role, far), near = Math.hypot(f.x, f.z - 6) < 15;
      const man = createPlayer({ role: stance === "keeper" ? "keeper" : "fielder", tone: i, detail: far < 12 ? 1 : 1.6, stance, shadow: near }), g = man.group;
      const tag = labelSprite(f.name, "#ffffff", 1.1); tag.position.y = stance === "keeper" ? 1.5 : stance === "slip" ? 1.75 : 2.1; tag.userData.base = tag.scale.clone();
      g.add(tag); if (!near) g.add(footShade());
      const home = new THREE.Vector3(f.x + (f.role === "bowler" ? -offX * 0.9 : 0), 0, f.z);   // beside the stumps
      g.position.copy(home); g.lookAt(0, 0, 0); scene.add(g);
      return { ...f, g, home, tag, man, stance };
    });

    let ballMesh = null, halo = null, shade = null, tubes = [];
    const metres = [];
    const pts = flight?.points || [];
    const at = (key) => flight?.marks.find((m) => m.key === key)?.t ?? null;
    const batT = at("bat");
    // When the ball reached the batter without being hit, that moment is marked too.
    const passed = flight && batT == null && (ball?.missed || ball?.players?.missed) ? pts.find((p) => p.z <= 1.1) || pts[pts.length - 1] : null;
    const callT = batT ?? passed?.t ?? null;
    const call = callT != null ? labelSprite(batT != null ? "Bat meets ball" : "No contact", batT != null ? "#ffe27a" : "#ffb4a8", 0.62) : null;
    if (call) { const c = flightAt(pts, callT); call.position.set(c.x, 2.05, c.z); call.visible = false; scene.add(call); }
    if (flight) {
      ["bowl", "shot", "roll"].forEach((phase) => {
        const first = pts.findIndex((p) => p.phase === phase);
        if (first < 0) return;
        const own = pts.filter((p) => p.phase === phase);
        const seg = phase === "bowl" && batT != null ? [...own, pts[own.length]].filter(Boolean) : first > 0 && phase === "roll" ? [pts[first - 1], ...own] : own;
        if (seg.length < 2) return;
        const N = 120, a = seg[0].t, b = seg[seg.length - 1].t;
        const curve = new THREE.CurvePath();
        for (let k = 0; k < N; k++) {
          const p = flightAt(seg, a + ((b - a) * k) / N), q = flightAt(seg, a + ((b - a) * (k + 1)) / N);
          curve.add(new THREE.LineCurve3(new THREE.Vector3(p.x, p.y, p.z), new THREE.Vector3(q.x, q.y, q.z)));
        }
        // Even steps in time, so the drawn line ends exactly at the ball.
        const line = { getPointAt: (u) => { const p = flightAt(seg, a + (b - a) * u); return new THREE.Vector3(p.x, p.y, p.z); } };
        curve.getPointAt = line.getPointAt; curve.getPoint = line.getPointAt;
        const geo = new THREE.TubeGeometry(curve, N, 1, 8, false);
        const base = geo.attributes.position.array.slice(), centre = [];
        for (let k = 0; k <= N; k++) centre.push(line.getPointAt(k / N));
        const mesh = new THREE.Mesh(geo, flat(COLORS[phase], { transparent: phase === "roll", opacity: phase === "roll" ? 0.7 : 1 }));
        mesh.frustumCulled = false; scene.add(mesh);
        tubes.push({ mesh, geo, base, centre, N, a, b, w: 0 });
      });
      const ring = (t, color, r) => { if (t == null) return; const p = flightAt(pts, t); lay(new THREE.RingGeometry(r * 0.6, r, 32), flat(color, { transparent: true, opacity: 0.9 }), 0.05, p.z, p.x); };
      ring(at("bounce"), COLORS.bowl, 0.32); ring(at("land"), COLORS.shot, 0.9);
      // How far from the bat: a line across the ball's way every few metres, shown as it gets there.
      for (const m of travel?.marks || []) {
        const from0 = flightAt(pts, travel.batT), way = Math.atan2(m.x - from0.x, m.z - from0.z), len = Math.hypot(m.x - from0.x, m.z - from0.z);
        const verts = [], half = Math.min(0.34, 2.6 / len);
        for (let k = 0; k <= 12; k++) for (const w of [-0.07, 0.07]) { const a = way - half + (2 * half * k) / 12; verts.push(from0.x + Math.sin(a) * (len + w), 0.045, from0.z + Math.cos(a) * (len + w)); }
        const geo = new THREE.BufferGeometry(), idx = []; geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
        for (let k = 0; k < 12; k++) idx.push(k * 2, k * 2 + 1, k * 2 + 2, k * 2 + 1, k * 2 + 3, k * 2 + 2);
        geo.setIndex(idx);
        const arc = new THREE.Mesh(geo, flat("#ffffff", { transparent: true, opacity: 0.75, depthWrite: false })), tag = labelSprite(`${m.m} m`, "#d9f36b", 1.35);
        const out = (a) => Math.abs(from0.x + Math.sin(a) * len), side = out(way + half) >= out(way - half) ? way + half * 1.25 : way - half * 1.25;   // clear of the pitch
        tag.position.set(from0.x + Math.sin(side) * len, 0.5, from0.z + Math.cos(side) * len); tag.userData.base = tag.scale.clone();
        arc.visible = tag.visible = false; scene.add(arc, tag); metres.push({ t: m.t, arc, tag });
      }
      ballMesh = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), mat("#d7e84a", { emissive: "#a8bb1f", emissiveIntensity: 0.5 })); scene.add(ballMesh);
      halo = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0, depthWrite: false })); scene.add(halo);
      shade = lay(new THREE.CircleGeometry(1, 24), flat("#000000", { transparent: true, opacity: 0.28, depthWrite: false }), 0.045);
    }

    // Once it is picked up, the ball comes back to the stumps.
    const all = after?.back ? [...pts, ...after.back] : pts, total = flight?.total ?? 0;

    // The fielder who gets to it, and what it is worth.
    const taker = flight?.fielded ? men.find((f) => f.name === flight.fielded.name) : null;
    const takeAt = taker ? flightAt(pts, flight.fielded.t) : null;
    const runText = play ? (flight?.fielded?.caught ? "catch chance" : play.out ? "out" : play.runs === 0 ? "no run" : `${play.runs} run${play.runs === 1 ? "" : "s"}`) : "";
    const result = play && flight ? labelSprite(taker ? `${taker.name}: ${travel ? `${Math.round(travel.total)} m, ` : ""}${runText}` : play.runs === 4 ? "Four" : play.runs === 6 ? "Six" : runText[0].toUpperCase() + runText.slice(1), "#d9f36b", 1.7) : null;
    if (result) { result.userData.base = result.scale.clone(); result.visible = false; scene.add(result); }
    if (taker) {                                                // a ring marks who goes for it
      const spot = new THREE.Mesh(new THREE.RingGeometry(0.62, 0.78, 40), flat("#d9f36b", { transparent: true, opacity: 0.95 }));
      spot.rotation.x = -Math.PI / 2; spot.position.y = 0.05; taker.g.add(spot);
    }
    const moveField = (t) => {
      for (const f of men) {
        if (f === taker && batT != null) {
          const go = batT + (f.role === "bowler" ? 0.9 : 0.6), u = Math.max(0, Math.min(1, (t - go) / Math.max(0.2, flight.fielded.t - go)));
          f.g.position.set(f.home.x + (takeAt.x - f.home.x) * u, 0, f.home.z + (takeAt.z - f.home.z) * u);
          const way = Math.hypot(takeAt.x - f.home.x, takeAt.z - f.home.z), run = u > 0 && u < 1 && way > 0.8;
          if (run) { f.g.lookAt(takeAt.x, 0, takeAt.z); f.man.set(runningPose((way * u) / 2.7)); }
          else if (f.running) { f.man.set(STANCES[f.stance === "keeper" ? "keeper" : "ready"]()); f.g.lookAt(0, 0, 0); }
          f.running = run;
        }
        // Far players are drawn a little larger, so the field can be read.
        const d = camera.position.distanceTo(f.g.position), k = sizeFromAfar(f.g, camera);
        f.tag.scale.copy(f.tag.userData.base).multiplyScalar((Math.max(1, d / 22) * (live.current.view === "field" ? 1.35 : 1)) / k);
        f.g.visible = d > 2.5;
      }
      if (result) {
        const e = pts[pts.length - 1]; result.visible = t >= flight.duration - 0.02 && !["field", "top"].includes(live.current.view);     // there the read-out says it, clear of the names
        const d = camera.position.distanceTo(result.position); result.position.set(e.x, 2.6 + d * 0.07, e.z);
        result.scale.copy(result.userData.base).multiplyScalar(Math.max(1, d / 18));
      }
    };

    const end = flight?.points[flight.points.length - 1] || { x: 0, y: 0, z: MID };
    // From the side of the pitch, moving with the batter who played the shot.
    const runners = () => {
      const z = stood === "crease" || !stood ? zc : batter.group.position.z, look = Math.max(5, Math.min(PITCH_M - 5, z * 0.75 + PITCH_M / 8));
      return [[offX * Math.max(8.5, 7 / (Math.tan((21 * Math.PI) / 180) * camera.aspect)), 2.7, look + 0.1], [0, 0.8, look]];
    };
    const place = (name, p, t) => {
      if (name === "runs" || (name === "follow" && after?.lengths && t > flight.duration + 0.5)) return runners();
      if (name === "field") { const k = Math.max(1, 1.28 / camera.aspect); return [[0, R * 1.32 * k, MID + R * 1.86 * k], [0, 0, MID + R * 0.06]]; }
      if (name === "top") return [[0, R * 2.3, MID + 0.1], [0, 0, MID]];
      const far = Math.max(12, Math.hypot(end.x, end.z));
      if (name === "batter") { const x = replay ? poseAt(replay, t).hands[0] : -offX * 0.3; return [[x - offX * 0.25, 1.75, zc + 4.7], [x, 1.05, zc]]; }   // from the bowler's end, as the video is filmed
      if (name === "side") return [[-offX * Math.max(15, far * 0.9), 5 + far * 0.12, Math.max(6, end.z * 0.5)], [0, 1, Math.max(6, end.z * 0.5)]];
      if (name === "broadcast") return [[0, 10 + far * 0.35, PITCH_M + 12 + far * 0.55], [end.x * 0.35, 0, Math.min(end.z * 0.3, 14)]];
      // Follow: behind the bowler's arm for the delivery, then back and up with the shot.
      const out = batT != null && t > batT ? Math.hypot(p.x, p.z) : 0;
      if (!out) { const k = Math.max(0, Math.min(1, (p.z - 1) / 10)); return [[p.x * 0.35 - offX * (0.8 + k * 1.4), 1.8 + k * 1.2, 7.5 + k * 9.5], [p.x * 0.75, 0.9, 1 + k * 1.5]]; }
      return [[p.x * 0.35 - offX * 0.8, 1.8 + out * 0.45, Math.max(7.5, p.z + 6.5 + out * 0.55)], [p.x * 0.75, Math.max(0.8, p.y * 0.6), p.z * 0.8]];
    };

    const resize = () => { const w = mount.clientWidth || 480, h = mount.closest(".is-full") ? Math.max(120, mount.clientHeight) : Math.max(280, Math.min(460, w * 0.78)); renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); };
    resize(); const ro = new ResizeObserver(resize); ro.observe(mount);
    let cheered = false;
    const started = performance.now();
    let t = calm && flight ? total : 0, last = performance.now(), held = false, snap = true, lastView = null;
    controls.addEventListener("start", () => { held = true; });
    apiRef.current = { seek: (v) => { t = v; held = false; }, release: () => { held = false; }, time: () => t };
    const tick = (now) => {
      const dt = Math.min(0.1, (now - last) / 1000); last = now;
      const { view: v, playing: on, speed: k } = live.current;
      // Slow down around the moment the ball reaches the bat.
      const slow = callT != null && Math.abs(t - callT) < 0.14 ? 0.3 : 1;
      if (flight && on) { t += dt * k * slow; if (t > total + 2.4 * k) t = 0; }
      const shown = flight ? Math.min(t, total) : 0;
      const p = flight ? flightAt(all, shown) : { x: 0, y: 1, z: 6 };
      if (v !== lastView) { held = false; lastView = v; }
      if (!held) {
        const [pos, tar] = place(v, p, shown), ease = snap ? 1 : 1 - Math.exp(-dt * 3.2); snap = false;
        camera.position.lerp(new THREE.Vector3(...pos), ease); controls.target.lerp(new THREE.Vector3(...tar), ease);
      }
      if (flight) {
        const near = camera.position.distanceTo(ballMesh.position.set(p.x, p.y, p.z));
        const size = Math.max(0.055, near * 0.0085); ballMesh.scale.setScalar(size);
        shade.position.set(p.x, 0.045, p.z); shade.scale.setScalar(size * 1.1);
        for (const s of tubes) {
          const w = Math.max(0.02, camera.position.distanceTo(s.centre[Math.floor(s.N / 2)]) * 0.0032);
          if (Math.abs(w - s.w) > s.w * 0.08) {               // keep the line a steady width on screen
            const arr = s.geo.attributes.position.array, row = 9;
            for (let i = 0; i < arr.length / 3; i++) { const c = s.centre[Math.floor(i / row)]; arr[i * 3] = c.x + (s.base[i * 3] - c.x) * w; arr[i * 3 + 1] = c.y + (s.base[i * 3 + 1] - c.y) * w; arr[i * 3 + 2] = c.z + (s.base[i * 3 + 2] - c.z) * w; }
            s.geo.attributes.position.needsUpdate = true; s.w = w;
          }
          const u = Math.max(0, Math.min(1, (shown - s.a) / Math.max(1e-6, s.b - s.a)));
          s.geo.setDrawRange(0, Math.floor(u * s.N) * 48);
        }
        pose(shown, batT != null && shown > batT + 0.5 ? null : p);
        const since = batT != null ? shown - batT : -9;
        if (band) { band.visible = shown > path[0].t && shown < path[path.length - 1].t + 0.6; band.geometry.setDrawRange(0, 6 * Math.max(0, path.filter((q) => q.t <= shown).length - 1)); }
        if (call) {
          call.visible = shown >= callT - 0.01 && shown < callT + 0.4;
          for (const f of men) if (f.role === "keeper" || /keeper/i.test(f.name)) f.tag.visible = !call.visible;     // both stand at the stumps
        }
        halo.material.opacity = since >= 0 && since < 0.18 ? 0.6 * (1 - since / 0.18) : 0;
        if (batT != null) { const c = flightAt(pts, batT); halo.position.set(c.x, c.y, c.z); halo.scale.setScalar(0.08 + Math.max(0, since) * 2.2); }
        if (runsRef.current) {
          const n = after?.lengths && shown > after.go ? runnerAt(after, shown).done : 0, over = play?.runs >= 4 && shown >= flight.duration - 0.02;
          const text = over ? (play.runs === 6 ? "SIX" : "FOUR") : after?.lengths && play.runs < 4 && shown > after.go ? `${n} run${n === 1 ? "" : "s"}` : "";
          if (runsRef.current.textContent !== text) { runsRef.current.textContent = text; runsRef.current.hidden = !text; }
        }
        for (const m of metres) {
          m.arc.visible = m.tag.visible = shown >= m.t;
          if (m.tag.visible) m.tag.scale.copy(m.tag.userData.base).multiplyScalar(Math.max(1, camera.position.distanceTo(m.tag.position) / 18));
        }
        if (distRef.current) {
          const hitYet = travel && shown >= travel.batT, pace = ball?.pace?.kmh;
          const text = hitYet ? `${travel.metresAt(shown).toFixed(travel.total < 10 ? 1 : 0)} m` : !hitYet && Number.isFinite(pace) && (batT == null || shown < batT) ? "Delivery" : "";
          const more = hitYet ? (shown >= travel.endT - 0.01 ? { six: "over the rope", four: "to the rope", caught: `to ${travel.by}, ${runText}`, fielded: `to ${travel.by}, ${runText}`, stopped: "stopped" }[travel.end] : `${Math.round(travel.speedAt(shown))} km/h`) : text ? `${Math.round(pace)} km/h` : "";
          const [a, b] = distRef.current.children;
          if (a.textContent !== text) a.textContent = text;
          if (b.textContent !== more) b.textContent = more;
          distRef.current.hidden = !text;
        }
        if (dotRef.current && travel) dotRef.current.style.left = `${(100 * travel.metresAt(shown)) / dotRef.current.dataset.max}%`;
        // The ground answers when the ball is done: once for a new ball, and again when you play it back yourself.
        const over = travel && shown >= travel.endT - 0.02;
        if (over && !cheered && armed.current && live.current.playing) { const loud = play?.runs >= 4 ? 1 : play?.runs >= 1 ? 0.45 : 0; if (loud) { roar(loud); armed.current = false; } }
        cheered = Boolean(over);
        if (barRef.current && document.activeElement !== barRef.current) barRef.current.value = String(shown);
      }
      moveField(shown);
      for (const l of sides) l.visible = camera.position.distanceTo(l.position) > R * 0.9;
      const big = travel && shown >= travel.endT - 0.02 ? { four: "FOUR", six: "SIX" }[travel.end] || "" : "";
      stadium.tick(calm ? 0 : (now - started) / 1000, flight ? cheerAt(travel, shown, { ropeM, runs: play?.runs, duration: flight.duration }) : 0.2, big);
      controls.update(); renderer.render(scene, camera);
    };
    const stopDrawing = drawLoop(mount, tick);
    return () => {
      stopDrawing(); ro.disconnect(); controls.dispose(); apiRef.current = null;
      scene.traverse((o) => { o.skeleton?.dispose(); o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.dispose(); } });
      stadium.dispose(); skyMap.dispose(); renderer.dispose(); renderer.domElement.remove();
    };
  }, [flight, replay, ball, hand, ropeM, calm, fieldKey, play, travel]);

  const seek = (t) => { setPlaying(false); apiRef.current?.seek(t); if (barRef.current) barRef.current.value = String(t); };
  if (failed) return <p className="sr-note">3D needs WebGL, which this browser has turned off. The 2D wheel shows the same shot.</p>;
  return (
    <div className={`sf3${full ? " is-full" : ""}`} ref={boxRef}>
      <div className="sf3-stage" ref={mountRef} role="img" aria-label="3D view of the ball's flight">
        {!flight && <p>No ball flight to show yet.</p>}
        <div className="sf3-dist" ref={distRef} hidden><b /><span /></div>
        <b className="sf3-runs" ref={runsRef} hidden />
        <button type="button" className="fs-btn" aria-pressed={full} onClick={toggleFull}>{full ? "Exit full screen" : "Full screen"}</button>
      </div>
      <div className="sf3-row">
        <div className="sr-seg" role="group" aria-label="Camera">
          {CAMERAS.map(([k, l]) => <button key={k} type="button" aria-pressed={view === k} onClick={() => { setView(k); apiRef.current?.release(); }}>{l}</button>)}
        </div>
      </div>
      {flight && (
        <>
          <div className="sf3-row sf3-play">
            <button type="button" className="sf3-go" aria-label={playing ? "Pause" : "Play"} onClick={() => { apiRef.current?.release(); armed.current = true; if (playing) hush(); setPlaying((v) => !v); }}>{playing ? "❚❚" : "▶"}</button>
            <input ref={barRef} type="range" min="0" max={flight.total} step="0.005" defaultValue="0" aria-label="Move through the flight" onChange={(e) => seek(+e.target.value)} />
            <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="Playback speed">
              <option value="0.25">¼ speed</option><option value="0.5">½ speed</option><option value="1">Real time</option>
            </select>
            <button type="button" className="sf3-sound" aria-pressed={sound} onClick={() => { const on = !sound; setSound(on); setCrowdSound(on); armed.current = on; }}>{sound ? "Crowd sound on" : "Crowd sound off"}</button>
          </div>
          <BallTravel travel={travel} ball={ball} hasShot={flight.hasShot} ropeM={ropeM} dotRef={dotRef} />
          <div className="sf3-row sf3-marks">
            {flight.marks.map((m) => <button key={m.key} type="button" onClick={() => seek(m.t)}>{m.label} <b>{m.t.toFixed(2)} s</b></button>)}
          </div>
          <p className="sr-note"><i className="sf3-key" style={{ background: "#3f8fd8" }} />Delivery{flight.hasShot ? <><i className="sf3-key" style={{ background: COLORS.shot }} />Shot{flight.rolled ? " and estimated bounce and roll" : ""}</> : ""}. {flight.hasDelivery ? "Positions come from the tracked ball; " : "The delivery was not in view; "}flight after the last tracked frame is calculated. {replay ? `The batter’s body and bat follow the video as seen from the bowler’s end; ${replay.batSeen > 0.3 ? "the orange band is the path of the bat’s end, faint where the video hid the bat and its way is worked out" : "the bat was not found, so it follows the forearms"}${replay.contact ? ", and at contact it runs from the hands to the ball" : ""}. How far each joint is towards or away from the camera is worked out from body proportions, not measured. The fielders come from the field setup.` : "The batter’s movement was not traced, so the figure waits in a stance. The fielders come from the field setup."}{flight.after?.lengths ? " The batters’ running and the throw replay the score; they are not seen in the video." : ""} The stadium and its crowd are scenery.</p>
        </>
      )}
    </div>
  );
}
