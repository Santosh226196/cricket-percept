import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PITCH_M, STUMP_W } from "../lib/cricketMath";
import { HALF_PITCH_W } from "../lib/pitch";
import { ballFlight, fieldersOnGround, flightAt } from "../lib/flight3d";
import { BAT_M, LIMBS, batterReplay, poseAt } from "../lib/batterPose";
import { boundaryRadius } from "../lib/wagon3d";
import { labelSprite, pitchTexture, stripeTexture } from "./Wagon3D";

const MID = PITCH_M / 2;
const COLORS = { bowl: "#8fc7ff", shot: "#ffd23f", roll: "#ffffff" };
const CAMERAS = [["follow", "Follow ball"], ["batter", "Batter"], ["broadcast", "Broadcast"], ["side", "Side"], ["top", "Top"]];

/** One ball in 3D: its tracked flight, played back in real time or slower. */
export default function ShotFlight3D({ ball, hand = "right", ropeM = 65, fieldKey, play = null }) {
  const mountRef = useRef(null), apiRef = useRef(null), barRef = useRef(null);
  const calm = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  const [view, setView] = useState("follow");
  const [playing, setPlaying] = useState(!calm);
  const [speed, setSpeed] = useState(0.5);
  const [failed, setFailed] = useState(false);
  const flight = useMemo(() => ballFlight(ball, { hand, ropeM, play }), [ball, hand, ropeM, play]);
  const replay = useMemo(() => batterReplay(ball, flight, { hand }), [ball, flight, hand]);
  const live = useRef({}); live.current = { view, playing, speed };

  useEffect(() => { setPlaying(!calm); }, [flight, calm]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return undefined;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch { setFailed(true); return undefined; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    mount.appendChild(renderer.domElement);
    const R = boundaryRadius(ropeM), scene = new THREE.Scene();
    scene.background = new THREE.Color("#dfe9ee");
    scene.fog = new THREE.Fog("#dfe9ee", R * 1.6, R * 4);
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, R * 8);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495; controls.minDistance = 3; controls.maxDistance = R * 3;
    controls.enableZoom = false;                               // the page scrolls; zoom with the camera buttons
    scene.add(new THREE.HemisphereLight("#ffffff", "#5b7f58", 1.6));
    const sun = new THREE.DirectionalLight("#fff4dc", 1.8); sun.position.set(-30, 60, 40); scene.add(sun);
    const mat = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.9, ...extra });
    const flat = (color, extra = {}) => new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, ...extra });
    const lay = (geo, m, y, z = MID, x = 0) => { const o = new THREE.Mesh(geo, m); o.rotation.x = -Math.PI / 2; o.position.set(x, y, z); scene.add(o); return o; };

    lay(new THREE.CircleGeometry(R * 3.5, 64), mat("#7fa27a"), -0.03);
    lay(new THREE.CircleGeometry(R, 128), mat("#ffffff", { map: stripeTexture() }), 0);
    lay(new THREE.RingGeometry(R - 0.35, R + 0.35, 160), flat("#ffffff"), 0.04);
    lay(new THREE.RingGeometry(27.35, 27.5, 128), flat("#ffffff", { transparent: true, opacity: 0.6 }), 0.03);
    lay(new THREE.PlaneGeometry(HALF_PITCH_W * 2, PITCH_M + 2.4), mat("#ffffff", { map: pitchTexture() }), 0.02);
    [0, 1.22, PITCH_M - 1.22, PITCH_M].forEach((z) => lay(new THREE.PlaneGeometry(HALF_PITCH_W * 2, 0.06), flat("#ffffff"), 0.035, z));
    [0, PITCH_M].forEach((z) => [-STUMP_W, 0, STUMP_W].forEach((x) => {
      const s = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.71, 8), mat("#f2e6c9")); s.position.set(x, 0.36, z); scene.add(s);
    }));
    const offX = hand === "left" ? 1 : -1;
    [["Off side", offX], ["Leg side", -offX]].forEach(([text, s]) => { const l = labelSprite(text, "#ffffff", 5); l.position.set(s * R * 0.62, 1.5, MID); scene.add(l); });

    /* The batter. Traced from the video when the engine saw the body; otherwise
       a still figure for scale, with no invented swing. */
    const man = new THREE.Group(); scene.add(man);
    const UP = new THREE.Vector3(0, 1, 0);
    const rod = (r, color, parent = man) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 1, 10), mat(color)); parent.add(m); return m; };
    const ballOf = (r, color) => { const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), mat(color)); man.add(m); return m; };
    const span = (m, a, b) => {
      m.visible = Boolean(a && b); if (!m.visible) return;
      const d = b.clone().sub(a), n = Math.max(1e-3, d.length());
      m.position.copy(a).addScaledVector(d, 0.5); m.scale.y = n; m.quaternion.setFromUnitVectors(UP, d.divideScalar(n));
    };
    const arms = "#2f6fb3", legs = "#f7f9fb";
    const limbs = LIMBS.map((_, i) => rod(i < 4 ? 0.055 : 0.085, i < 4 ? arms : legs));
    const joints = LIMBS.map(([, b], i) => ballOf(i % 2 ? 0.06 : i < 4 ? 0.055 : 0.085, i < 4 ? (i % 2 ? "#f7f9fb" : arms) : legs));
    const torso = rod(0.17, "#2f6fb3"), chest = ballOf(0.17, "#2f6fb3"), hips = ballOf(0.165, "#f7f9fb"), head = ballOf(0.135, "#17324d");
    const bat = new THREE.Group(); man.add(bat);
    const handle = rod(0.018, "#22303c", bat); handle.scale.y = 0.3; handle.position.y = 0.12;
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.108, 0.56, 0.05), mat("#e2bd86")); blade.position.y = 0.55; bat.add(blade);
    const REST = [null, null, null, null, null, [-0.17, 1.42], [0.17, 1.42], [-0.24, 1.18], [0.2, 1.18], [-0.2, 0.98], [-0.12, 0.96], [-0.11, 0.92], [0.11, 0.92], [-0.13, 0.5], [0.13, 0.5], [-0.14, 0.08], [0.14, 0.08]];
    const zc = replay?.contact?.z ?? 1;
    const pose = (t) => {
      const mirror = hand === "left" ? -1 : 1, bx = -offX * 0.45;
      const p = replay ? poseAt(replay, t) : { joints: REST.map((j) => j && [bx + mirror * j[0], j[1]]), hands: [bx - mirror * 0.16, 0.97], bat: -Math.PI / 2 - mirror * 0.25 };
      // Left and right limbs sit a little apart in depth so they can be told apart; that depth is not measured.
      const zBody = zc - 0.3, v = (k) => { const j = p.joints[k]; return j && new THREE.Vector3(j[0], j[1], zBody + (k > 4 ? (k % 2 ? 0.09 : -0.09) : 0)); };
      const mid = (a, b) => (a && b ? a.clone().add(b).multiplyScalar(0.5) : a || b);
      const grip = new THREE.Vector3(p.hands[0], p.hands[1], zc);
      LIMBS.forEach(([a, b], i) => {
        const A = v(a), B = b === 9 || b === 10 ? (v(b) || (v(a) && grip.clone())) : v(b);
        if (B && (b === 9 || b === 10)) B.z = zc - 0.02;       // the hands hold the bat, in front of the body
        span(limbs[i], A, B); joints[i].visible = Boolean(B); if (B) joints[i].position.copy(B);
      });
      const top = mid(v(5), v(6)), low = mid(v(11), v(12));
      span(torso, low, top); chest.visible = Boolean(top); hips.visible = Boolean(low);
      if (top) chest.position.copy(top); if (low) hips.position.copy(low);
      const face = [0, 1, 2, 3, 4].map(v).filter(Boolean);
      head.visible = Boolean(face.length || top);
      if (face.length) head.position.copy(face.reduce((q, w) => q.add(w), new THREE.Vector3()).divideScalar(face.length)); else if (top) head.position.copy(top).y += 0.3;
      bat.position.copy(grip); bat.scale.setScalar(BAT_M / 0.83);
      bat.quaternion.setFromUnitVectors(UP, new THREE.Vector3(Math.cos(p.bat), Math.sin(p.bat), 0));
    };
    pose(0);

    /* The chosen field. Placed from the field setup, not seen in the video. */
    const kit = { keeper: "#b45309", bowler: "#7c3aed" };
    const men = fieldersOnGround(fieldKey, { hand, ropeM }).map((f) => {
      const g = new THREE.Group(), color = kit[f.role] || "#c2410c";
      const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.55, 4, 10), mat(color)); body.position.y = 1.12;
      const top = new THREE.Mesh(new THREE.SphereGeometry(0.135, 14, 10), mat("#17324d")); top.position.y = 1.7;
      const leg = [-0.11, 0.11].map((x) => { const l = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.8, 8), mat("#f7f9fb")); l.position.set(x, 0.4, 0); return l; });
      const tag = labelSprite(f.name, "#ffffff", 1.1); tag.position.y = 2.25; tag.userData.base = tag.scale.clone();
      g.add(body, top, ...leg, tag);
      const home = new THREE.Vector3(f.x + (f.role === "bowler" ? -offX * 0.9 : 0), 0, f.z);   // beside the stumps
      g.position.copy(home); g.lookAt(0, 0, 0); scene.add(g);
      return { ...f, g, home, tag, body };
    });

    let ballMesh = null, halo = null, shade = null, tubes = [];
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
      ballMesh = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), mat("#d7e84a", { emissive: "#a8bb1f", emissiveIntensity: 0.5 })); scene.add(ballMesh);
      halo = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0, depthWrite: false })); scene.add(halo);
      shade = lay(new THREE.CircleGeometry(1, 24), flat("#000000", { transparent: true, opacity: 0.28, depthWrite: false }), 0.045);
    }

    // The fielder who gets to it, and what it is worth.
    const taker = flight?.fielded ? men.find((f) => f.name === flight.fielded.name) : null;
    const takeAt = taker ? flightAt(pts, flight.fielded.t) : null;
    const runText = play ? (flight?.fielded?.caught ? "catch chance" : play.runs === 0 ? "no run" : `${play.runs} run${play.runs === 1 ? "" : "s"}`) : "";
    const result = play && flight ? labelSprite(taker ? `${taker.name}: ${runText}` : play.runs === 4 ? "Four" : play.runs === 6 ? "Six" : runText, "#d9f36b", 1.7) : null;
    if (result) { result.userData.base = result.scale.clone(); result.visible = false; scene.add(result); }
    if (taker) taker.body.material.color.set("#5d7a12");
    const moveField = (t) => {
      for (const f of men) {
        if (f === taker && batT != null) {
          const go = batT + (f.role === "bowler" ? 0.9 : 0.6), u = Math.max(0, Math.min(1, (t - go) / Math.max(0.2, flight.fielded.t - go)));
          f.g.position.set(f.home.x + (takeAt.x - f.home.x) * u, 0, f.home.z + (takeAt.z - f.home.z) * u);
          if (u > 0 && u < 1) f.g.lookAt(takeAt.x, 0, takeAt.z);
        }
        // Far players are drawn a little larger, so the field can be read.
        const d = camera.position.distanceTo(f.g.position), k = Math.max(1, d / 34);
        f.g.scale.setScalar(k); f.tag.scale.copy(f.tag.userData.base).multiplyScalar(Math.max(1, d / 22) / k);
        f.g.visible = d > 2.5;
      }
      if (result) {
        const e = pts[pts.length - 1]; result.visible = t >= flight.duration - 0.02;
        const d = camera.position.distanceTo(result.position); result.position.set(e.x, 2.6 + d * 0.07, e.z);
        result.scale.copy(result.userData.base).multiplyScalar(Math.max(1, d / 18));
      }
    };

    const end = flight?.points[flight.points.length - 1] || { x: 0, y: 0, z: MID };
    const place = (name, p, t) => {
      if (name === "top") return [[0, R * 2.3, MID + 0.1], [0, 0, MID]];
      const far = Math.max(12, Math.hypot(end.x, end.z));
      if (name === "batter") { const x = replay ? poseAt(replay, t).hands[0] : -offX * 0.3; return [[x + offX * 1.1, 1.5, zc + 4.6], [x, 0.95, zc]]; }
      if (name === "side") return [[-offX * Math.max(15, far * 0.9), 5 + far * 0.12, Math.max(6, end.z * 0.5)], [0, 1, Math.max(6, end.z * 0.5)]];
      if (name === "broadcast") return [[0, 10 + far * 0.35, PITCH_M + 12 + far * 0.55], [end.x * 0.35, 0, Math.min(end.z * 0.3, 14)]];
      // Follow: behind the bowler's arm for the delivery, then back and up with the shot.
      const out = batT != null && t > batT ? Math.hypot(p.x, p.z) : 0;
      if (!out) { const k = Math.max(0, Math.min(1, (p.z - 1) / 10)); return [[p.x * 0.35 - offX * (0.8 + k * 1.4), 1.8 + k * 1.2, 7.5 + k * 9.5], [p.x * 0.75, 0.9, 1 + k * 1.5]]; }
      return [[p.x * 0.35 - offX * 0.8, 1.8 + out * 0.45, Math.max(7.5, p.z + 6.5 + out * 0.55)], [p.x * 0.75, Math.max(0.8, p.y * 0.6), p.z * 0.8]];
    };

    const resize = () => { const w = mount.clientWidth || 480, h = Math.max(280, Math.min(460, w * 0.78)); renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); };
    resize(); const ro = new ResizeObserver(resize); ro.observe(mount);
    let t = calm && flight ? flight.duration : 0, last = performance.now(), raf, held = false, snap = true, lastView = null;
    controls.addEventListener("start", () => { held = true; });
    apiRef.current = { seek: (v) => { t = v; held = false; }, release: () => { held = false; }, time: () => t };
    const tick = (now) => {
      const dt = Math.min(0.1, (now - last) / 1000); last = now;
      const { view: v, playing: on, speed: k } = live.current;
      // Slow down around the moment the ball reaches the bat.
      const slow = callT != null && Math.abs(t - callT) < 0.14 ? 0.3 : 1;
      if (flight && on) { t += dt * k * slow; if (t > flight.duration + 2.4 * k) t = 0; }
      const shown = flight ? Math.min(t, flight.duration) : 0;
      const p = flight ? flightAt(pts, shown) : { x: 0, y: 1, z: 6 };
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
        pose(shown);
        const since = batT != null ? shown - batT : -9;
        if (call) call.visible = shown >= callT - 0.01 && shown < callT + 0.4;
        halo.material.opacity = since >= 0 && since < 0.18 ? 0.6 * (1 - since / 0.18) : 0;
        if (batT != null) { const c = flightAt(pts, batT); halo.position.set(c.x, c.y, c.z); halo.scale.setScalar(0.08 + Math.max(0, since) * 2.2); }
        if (barRef.current && document.activeElement !== barRef.current) barRef.current.value = String(shown);
      }
      moveField(shown);
      controls.update(); renderer.render(scene, camera); raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf); ro.disconnect(); controls.dispose(); apiRef.current = null;
      scene.traverse((o) => { o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.dispose(); } });
      renderer.dispose(); renderer.domElement.remove();
    };
  }, [flight, replay, ball, hand, ropeM, calm, fieldKey, play]);

  const seek = (t) => { setPlaying(false); apiRef.current?.seek(t); if (barRef.current) barRef.current.value = String(t); };
  if (failed) return <p className="sr-note">3D needs WebGL, which this browser has turned off. The 2D wheel shows the same shot.</p>;
  return (
    <div className="sf3">
      <div className="sf3-stage" ref={mountRef} role="img" aria-label="3D view of the ball's flight">
        {!flight && <p>No ball flight to show yet.</p>}
      </div>
      <div className="sf3-row">
        <div className="sr-seg" role="group" aria-label="Camera">
          {CAMERAS.map(([k, l]) => <button key={k} type="button" aria-pressed={view === k} onClick={() => { setView(k); apiRef.current?.release(); }}>{l}</button>)}
        </div>
      </div>
      {flight && (
        <>
          <div className="sf3-row sf3-play">
            <button type="button" className="sf3-go" aria-label={playing ? "Pause" : "Play"} onClick={() => { apiRef.current?.release(); setPlaying((v) => !v); }}>{playing ? "❚❚" : "▶"}</button>
            <input ref={barRef} type="range" min="0" max={flight.duration} step="0.005" defaultValue="0" aria-label="Move through the flight" onChange={(e) => seek(+e.target.value)} />
            <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="Playback speed">
              <option value="0.25">¼ speed</option><option value="0.5">½ speed</option><option value="1">Real time</option>
            </select>
          </div>
          <div className="sf3-row sf3-marks">
            {flight.marks.map((m) => <button key={m.key} type="button" onClick={() => seek(m.t)}>{m.label} <b>{m.t.toFixed(2)} s</b></button>)}
          </div>
          <p className="sr-note"><i className="sf3-key" style={{ background: "#3f8fd8" }} />Delivery{flight.hasShot ? <><i className="sf3-key" style={{ background: COLORS.shot }} />Shot{flight.rolled ? " and estimated roll" : ""}</> : ""}. {flight.hasDelivery ? "Positions come from the tracked ball; " : "The delivery was not in view; "}flight after the last tracked frame is calculated. {replay ? `The batter’s body and bat follow the video as seen from the bowler’s end; ${replay.batSeen > 0.3 ? "the bat was found in the frames and is filled in where it was hidden" : "the bat was not found, so it follows the forearms"}${replay.contact ? ", and at contact it runs from the hands to the ball" : ""}. Depth is not measured. The fielders come from the field setup.` : "The batter’s movement was not traced, so the figure stands still. The fielders come from the field setup."}</p>
        </>
      )}
    </div>
  );
}
