// Every fallback must be visible, and validation must not cry wolf on a clean ball.
import test from "node:test";
import assert from "node:assert/strict";
import { BALL_D } from "../src/lib/cricketMath.js";
import { trackToWorld } from "../src/lib/pitch.js";
import { analyseTracks } from "../src/lib/delivery.js";
import { camForEnd, detectCameraEnd, resolveCameraEnd } from "../src/lib/cameraEnd.js";
import { cleanIssues, cleanPixelTrack, contactTimeOf, flightCheck, mergeCheck } from "../src/lib/trackGuard.js";
import { broadcastChecks, clipKey, reanalyseBall, thinWorld } from "../src/lib/broadcast.js";
import { analyseClipWithFallback, analyseOnServer, SERVER_ANALYSIS_TIMEOUT_MS } from "../src/lib/serverEngine.js";
import { analyseClipTracks } from "../src/lib/clipAnalysis.js";

const G = 9.81, R = BALL_D / 2, DT = 1 / 60;
const BASE = { f: 1068, height: 1.6, tiltDeg: 5, cx: 640, cy: 360 };

function flight(shotDeg = 45) {
  const pts = [], tb = (20.12 - 6) / 30, vy0 = (R - 2.2 + 0.5 * G * tb * tb) / tb;
  for (let t = 0; t < tb; t += DT) pts.push({ t, x: 0.25 - 0.2 * (t / tb), y: 2.2 + vy0 * t - 0.5 * G * t * t, z: 20.12 - 30 * t });
  const vUp = -(vy0 - G * tb) * 0.55, tc = 0.13;
  for (let s = DT; s < tc; s += DT) pts.push({ t: tb + s, x: 0.05, y: R + vUp * s - 0.5 * G * s * s, z: 6 - 30 * s });
  const c = { t: tb + tc, x: 0.05, y: R + vUp * tc - 0.5 * G * tc * tc, z: 6 - 30 * tc };
  pts.push(c);
  const a = (shotDeg * Math.PI) / 180, vh = 26 * Math.cos(0.21), vy = 26 * Math.sin(0.21);
  for (let i = 1; i <= 30; i++) { const s = i * DT; pts.push({ t: c.t + s, x: c.x + Math.sin(a) * vh * s, y: c.y + vy * s - 0.5 * G * s * s, z: c.z + Math.cos(a) * vh * s }); }
  return pts;
}
function project(p, cam) {
  const th = (cam.tiltDeg * Math.PI) / 180, fwd = (p.z - cam.z0) * cam.facing, xc = p.x * cam.facing, dy = p.y - cam.height;
  const yc = dy * Math.cos(th) + fwd * Math.sin(th), zc = -dy * Math.sin(th) + fwd * Math.cos(th);
  return { t: p.t, u: cam.cx + (xc * cam.f) / zc, v: cam.cy - (yc * cam.f) / zc, d: (cam.f * BALL_D) / zc };
}
function noisy(marks, amount = 0.08, seed = 7) {
  let s = seed;
  const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647 - 0.5; };
  return marks.map((m) => ({ ...m, d: m.d * (1 + amount * 2 * rnd()), u: m.u + rnd(), v: m.v + rnd() }));
}
/** Full app flow: clean → camera end → world → analyse → checks. */
function pipeline(end, { forceEnd = null, marks = null } = {}) {
  const raw = marks || noisy(flight().map((p) => project(p, camForEnd(end, BASE))));
  const clean = cleanPixelTrack(raw, { width: 1280, height: 720 });
  const used = forceEnd || resolveCameraEnd("auto", detectCameraEnd(clean.pts)).end;
  const world = trackToWorld(clean.pts, camForEnd(used, BASE));
  const r = analyseTracks([world], { side: "batting", hand: "right" });
  const ball = r.ok ? { ...r.ball, camera: { end: used, source: "clip" }, trackClean: clean.report, sampleFps: 60 } : null;
  return { r, ball, clean, checks: ball && broadcastChecks(ball) };
}

/* ── cleaning ───────────────────────────────────────── */
test("cleaning drops invalid, repeated and one-frame-jump positions", () => {
  const pts = Array.from({ length: 20 }, (_, i) => ({ t: i / 60, u: 100 + i * 10, v: 300 - i * 4, d: 10 }));
  const dirty = [...pts];
  dirty[5] = { ...dirty[5], u: 900, v: 50 };           // tracker jumped for one frame
  dirty.push({ t: NaN, u: 1, v: 1, d: 1 }, { ...pts[3] }, { t: 0.5, u: 5000, v: 10, d: 8 });
  const { pts: out, report } = cleanPixelTrack(dirty, { width: 1280, height: 720 });
  assert.equal(report.spikes, 1);
  assert.equal(report.duplicates, 1);
  assert.equal(report.invalid, 2);
  assert.equal(report.reordered, true);
  assert.equal(out.length, 19);
  assert.ok(out.every((p, i) => i === 0 || p.t > out[i - 1].t));
});

test("cleaning keeps a sharp change of direction (bat contact is not a spike)", () => {
  const pts = [];
  for (let i = 0; i < 10; i++) pts.push({ t: i / 60, u: 600 + i * 2, v: 200 + i * 20, d: 10 });
  for (let i = 1; i < 10; i++) pts.push({ t: (9 + i) / 60, u: 618 + i * 25, v: 380 - i * 15, d: 10 });
  assert.equal(cleanPixelTrack(pts).report.spikes, 0);
});

test("cleaning issues escalate with how much was thrown away", () => {
  assert.deepEqual(cleanIssues({ input: 40, invalid: 0, duplicates: 0, spikes: 1, maxGapS: 0.03 }), []);
  assert.equal(cleanIssues({ input: 40, invalid: 3, duplicates: 2, spikes: 0, maxGapS: 0.03 })[0].level, "warn");
  assert.equal(cleanIssues({ input: 40, invalid: 12, duplicates: 0, spikes: 0, maxGapS: 0.03 })[0].level, "error");
  assert.equal(cleanIssues({ input: 40, invalid: 0, duplicates: 0, spikes: 0, maxGapS: 0.4 })[0].id, "gap");
});

/* ── no false alarms on clean balls ─────────────────── */
for (const end of ["bowler", "batter"]) {
  test(`clean ball filmed from behind the ${end}: no errors raised`, () => {
    const { r, ball, checks } = pipeline(end);
    assert.equal(r.ok, true, r.reason);
    assert.equal(ball.flight.ok, true, JSON.stringify(ball.flight.issues));
    const errors = checks.checks.filter((c) => c.level === "error");
    assert.deepEqual(errors, []);
    assert.notEqual(checks.status, "hold");
  });
}

/* ── wrong camera end is caught, not mirrored silently ─ */
test("wrong camera end: the delivery heading flags it as an error", () => {
  const { ball, checks } = pipeline("bowler", { forceEnd: "batter" });
  if (!ball) return;                                   // refusing is fine; a ready mirror is not
  assert.ok(ball.flight?.issues.some((i) => i.id === "heading" && i.level === "error"), JSON.stringify(ball.flight));
  assert.equal(checks.status, "hold");
});

test("camera set to bowler but filmed from batter, weak size cue: corrected, or never ready", () => {
  const marks = flight(45).map((p) => project(p, camForEnd("batter", BASE))).map((m) => ({ ...m, d: 12 * Math.pow(m.d / 12, 0.3) }));
  const out = analyseClipTracks({ pts: marks, width: 1280, height: 720 }, { cam: BASE, cameraEnd: "bowler", side: "batting", hand: "right" });
  if (!out.ok) return;
  const status = broadcastChecks(out.ball).status;
  if (out.ball.angleDeg > 0) {
    assert.equal(out.ball.camera.end, "batter");
  } else {
    assert.notEqual(status, "ready", "a mirrored shot must never be ready for air");
  }
});

test("flight correction: wrong setting, clear delivery, the other end is used", () => {
  // Real ball sizes: the delivery is clear, so the end is read from the clip.
  const marks = noisy(flight(45).map((p) => project(p, camForEnd("batter", BASE))));
  const out = analyseClipTracks({ pts: marks, width: 1280, height: 720 }, { cam: BASE, cameraEnd: "bowler", side: "batting", hand: "right" });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.camera.end, "batter");
  assert.equal(out.ball.camera.overridden, true);
  assert.ok(out.ball.angleDeg > 0, `off side expected, got ${out.ball.angleDeg}`);
  assert.equal(broadcastChecks(out.ball).checks.find((c) => c.id === "camera").level, "warn");
});

for (const [setting, real] of [["batter", "bowler"], ["bowler", "batter"]]) {
  test(`no size cue, camera set to ${setting} but filmed from ${real}: never ready for air`, () => {
    const marks = flight(45).map((p) => project(p, camForEnd(real, BASE))).map((m) => ({ ...m, d: 12 }));
    const out = analyseClipTracks({ pts: marks, width: 1280, height: 720 }, { cam: BASE, cameraEnd: setting, side: "batting", hand: "right" });
    if (!out.ok) return;                                 // refusing is fine
    if (out.ball.angleDeg < 0) assert.notEqual(broadcastChecks(out.ball).status, "ready", "a mirrored shot must never be ready");
  });
}

test("clip pipeline: right end, clean track, cover drive reads off side", () => {
  const marks = noisy(flight(45).map((p) => project(p, camForEnd("batter", BASE))));
  const out = analyseClipTracks({ pts: marks, width: 1280, height: 720 }, { cam: BASE, cameraEnd: "bowler", side: "batting", hand: "right" });
  assert.equal(out.ok, true, out.reason);
  assert.equal(out.ball.camera.end, "batter");
  assert.ok(out.ball.angleDeg > 20 && out.ball.angleDeg < 70, `${out.ball.angleDeg}`);
  assert.ok(out.worlds.length >= 1);
});

test("clip pipeline reads server alternatives returned as point arrays", () => {
  const primary = Array.from({ length: 4 }, (_, i) => ({ t: 3 + i / 30, u: 100 + i, v: 200, d: 4 }));
  const alternative = noisy(flight(45).map((p) => project(p, camForEnd("bowler", BASE))));
  const out = analyseClipTracks({ pts: primary, alternatives: [alternative], width: 1280, height: 720 },
    { cam: BASE, cameraEnd: "bowler", side: "batting", hand: "right" });
  assert.equal(out.ok, true, out.reason);
  assert.ok(out.ball.lengthZone);
});

test("clip pipeline refuses unknown video size, noise and a missing hand", () => {
  const marks = flight(45).map((p) => project(p, camForEnd("bowler", BASE)));
  assert.match(analyseClipTracks({ pts: marks, width: 0, height: 0 }).reason, /video size/);
  assert.match(analyseClipTracks({ pts: [{ t: NaN }], width: 1280, height: 720 }).reason, /noise/);
  assert.match(analyseClipTracks({ pts: marks, width: 1280, height: 720 }, { hand: "" }).reason, /RH or LH/);
});

test("no verified striker: a short bowler-arm track cannot become a shot", () => {
  // IMG_3338 / IMG_3343: the engine found only the near bowler and refused.
  // With no batter and no timed swing there is no way to time bat contact, so a
  // 0.1 s arm fragment must not be promoted to a "flick" at frame 0.
  const pts = Array.from({ length: 7 }, (_, i) => ({
    t: i / 60, u: 826 + i * 2, v: 2495 + i * 16, d: 35,
  }));
  const players = {
    detector: "yolo", batter: null, batterUnreliable: true,
    batterPick: { reliable: false }, ballReachedBatter: false,
    contact: null, swingT: null,
  };
  const out = analyseClipTracks({ pts, width: 2160, height: 3840, players },
    { cam: BASE, cameraEnd: "bowler", lockEnd: true, side: "batting", hand: "right" });
  assert.equal(out.ok, false, out.reason);
  assert.ok(!out.ball?.contact, "a bat contact was invented without a striker");
});

test("flight check: heading, release and lateral limits", () => {
  const good = Array.from({ length: 20 }, (_, i) => ({ t: i / 60, x: 0.2, y: 2 - i * 0.08, z: 19 - i * 0.5 }));
  assert.equal(flightCheck(good).ok, true);
  assert.deepEqual(flightCheck(good).issues, []);
  const away = good.map((p) => ({ ...p, z: 20.12 - p.z }));
  assert.equal(flightCheck(away).issues.find((i) => i.id === "heading").level, "error");
  const mid = good.map((p) => ({ ...p, z: p.z - 12 }));
  assert.ok(flightCheck(mid).issues.some((i) => i.id === "release-z" && i.level === "warn"));
  const wide = good.map((p) => ({ ...p, x: 5 }));
  assert.ok(flightCheck(wide).issues.some((i) => i.id === "lateral"));
  assert.equal(flightCheck(good.slice(0, 3)).ok, false);
});

/* ── merging ────────────────────────────────────────── */
test("merge check: only tracks that can be one ball are joined", () => {
  const delivery = { path: [{ t: 0, z: 20 }, { t: 0.6, z: 1 }], report: { bounce: { t: 0.45 } } };
  assert.equal(mergeCheck(delivery, { path: [{ t: 0.65, z: 1.5 }] }).ok, true);
  assert.match(mergeCheck(delivery, { path: [{ t: 0.3, z: 1.5 }] }).reason, /before the bounce/);
  assert.match(mergeCheck(delivery, { path: [{ t: 1.5, z: 1.5 }] }).reason, /after the delivery/);
  assert.match(mergeCheck(delivery, { path: [{ t: 0.65, z: 12 }] }).reason, /not at the batter/);
  assert.equal(mergeCheck(delivery, { path: [] }).ok, false);
});

/* ── fallbacks are always shown ─────────────────────── */
test("assumed camera end, missing hand and engine fallbacks are warnings", () => {
  const res = broadcastChecks({
    side: "bowling", lengthM: 6, speed: 128,
    camera: { end: "bowler", source: "default" },
    fallbacks: [{ id: "engine", level: "warn", label: "Python engine failed, browser scan used", detail: "timeout" }],
  });
  const by = Object.fromEntries(res.checks.map((c) => [c.id, c.level]));
  assert.equal(by.camera, "warn");
  assert.equal(by.hand, "warn");
  assert.equal(by.engine, "warn");
  assert.equal(res.status, "check");
});

test("changing the hand keeps the clip facts (players, fallbacks, contact time)", () => {
  const { r } = pipeline("bowler");
  const players = { batter: [1, 2, 3, 4], contact: { t: 0.6 }, ballReachedBatter: true };
  const fallbacks = [{ id: "engine", level: "warn", label: "x", detail: "" }];
  const world = trackToWorld(cleanPixelTrack(noisy(flight().map((p) => project(p, camForEnd("bowler", BASE))))).pts, camForEnd("bowler", BASE));
  const ball = { ...r.ball, worlds: [thinWorld(world)], players, fallbacks, contactT: contactTimeOf(r.ball).t };
  const left = reanalyseBall(ball, { hand: "left" });
  assert.deepEqual(left.players, players);
  assert.deepEqual(left.fallbacks, fallbacks);
  assert.ok(Number.isFinite(left.contactT));
  assert.ok(Math.abs(left.contactT - ball.contactT) < 0.05);
});

/* ── engine client says why it failed ───────────────── */
test("engine client returns a reason for every failure", async () => {
  const real = globalThis.fetch;
  const blob = new Blob(["x"], { type: "video/mp4" });
  try {
    globalThis.fetch = async () => new Response(JSON.stringify({ ok: false, reason: "No ball track found in the clip." }), { status: 200 });
    assert.match((await analyseOnServer(blob)).error, /No ball track/);
    globalThis.fetch = async () => new Response("oops", { status: 500 });
    assert.match((await analyseOnServer(blob)).error, /500/);
    globalThis.fetch = async () => { throw new TypeError("network"); };
    assert.match((await analyseOnServer(blob)).error, /not reachable/);
    globalThis.fetch = async () => new Response(JSON.stringify({ ok: true, points: [1, 2, 3, 4].map((t) => ({ t, u: 1, v: 1, d: 5 })), width: 0, height: 0 }));
    assert.match((await analyseOnServer(blob)).error, /video size/);
    assert.match((await analyseOnServer(null)).error, /no video/);
  } finally { globalThis.fetch = real; }
});

test("server analysis sends the selected clip-window start time", async () => {
  const real = globalThis.fetch;
  const blob = new Blob(["video"], { type: "video/mp4" });
  let requestUrl = "";
  try {
    globalThis.fetch = async (url) => {
      requestUrl = url;
      return new Response(JSON.stringify({ ok: false, reason: "No track" }), { status: 200 });
    };
    await analyseOnServer(blob, { startSeconds: 12.5 });
    assert.equal(requestUrl, "/analyse-clip?start_seconds=12.5");
  } finally { globalThis.fetch = real; }
});

test("server analysis waits beyond the former 45-second cancellation", () => {
  assert.equal(SERVER_ANALYSIS_TIMEOUT_MS, 90000);
});

test("different selected windows from one upload have distinct delivery keys", () => {
  const file = { size: 1024 };
  assert.notEqual(clipKey(file, 36, 0), clipKey(file, 36, 12.5));
  assert.equal(clipKey(file, 36, 0), clipKey(file, 36, 0.01));
});

test("Python delivery diagnostics are kept without a coarser browser rescan", async () => {
  const real = globalThis.fetch;
  const blob = new Blob(["video"], { type: "video/mp4" });
  let scanned = false;
  try {
    globalThis.fetch = async () => new Response(JSON.stringify({
      ok: false, reason: "Batter detection unreliable: no person at the striker end.",
      points: Array.from({ length: 8 }, (_, i) => ({ t: i / 30, u: 100 + i, v: 200 + i, d: 6 })),
      width: 720, height: 1280, detector: "yolo",
    }), { status: 200 });
    const result = await analyseClipWithFallback(blob, async () => {
      scanned = true;
      return { pts: [{ t: 0, u: 4, v: 5, d: 6 }] };
    }, { shouldSupplement: () => true });
    assert.equal(scanned, false);
    assert.equal(result.engineDiagnostic, true);
    assert.equal(result.serverError, undefined);
    assert.match(result.reason, /no person at the striker end/);
  } finally { globalThis.fetch = real; }
});

test("failed API analysis preserves warnings when browser fallback finds no track", async () => {
  const real = globalThis.fetch;
  const blob = new Blob(["video"], { type: "video/mp4" });
  const warnings = [
    { id: "server-model", level: "warn", label: "Ball model not used", detail: "motion fallback" },
    { id: "server-camera-moving", level: "error", label: "TV camera zoomed or panned", detail: "Pan 26% of the frame." },
  ];
  try {
    globalThis.fetch = async () => new Response(JSON.stringify({
      ok: false, reason: "No ball track found in the clip.", warnings,
    }), { status: 200 });
    const result = await analyseClipWithFallback(blob, async () => null);
    assert.equal(result.error, "No ball track found in the clip.");
    assert.deepEqual(result.warnings, warnings);
    assert.deepEqual(result.serverWarnings, warnings);
  } finally { globalThis.fetch = real; }
});

test("automatic clip analysis posts directly to the API and falls back on failure", async () => {
  const real = globalThis.fetch;
  const blob = new Blob(["video"], { type: "video/mp4" });
  const requests = [];
  const browserTrack = { pts: [{ t: 0, u: 10, v: 20, d: 4 }], width: 640, height: 480 };
  try {
    globalThis.fetch = async (url, options) => {
      requests.push({ url, options });
      return new Response(JSON.stringify({ ok: false, reason: "No ball track found." }), { status: 503 });
    };
    const result = await analyseClipWithFallback(blob, async () => browserTrack);
    // The upload is tried once; a service that cannot keep it gets the video directly.
    assert.deepEqual(requests.map((request) => request.url), ["/clip", "/analyse-clip"]);
    assert.equal(requests[1].options.method, "POST");
    assert.equal(requests[1].options.body, blob);
    assert.equal(result.engine, "browser");
    assert.equal(result.serverError, "No ball track found.");
    assert.deepEqual(result.pts, browserTrack.pts);
  } finally { globalThis.fetch = real; }
});

test("successful but unusable server track is supplemented by browser detections", async () => {
  const real = globalThis.fetch;
  const blob = new Blob(["video"], { type: "video/mp4" });
  const serverPoints = Array.from({ length: 10 }, (_, i) => ({ t: 3 + i / 30, u: 400 + i, v: 600 + i * 10, d: 24 }));
  const browserPoints = Array.from({ length: 24 }, (_, i) => ({ t: 2 + i / 30, u: 200 + i * 3, v: 400 + i * 5, d: 8 }));
  let scanned = false;
  try {
    globalThis.fetch = async () => new Response(JSON.stringify({
      ok: true, detector: "yolo", points: serverPoints, alternatives: [], width: 720, height: 1280,
    }), { status: 200 });
    const result = await analyseClipWithFallback(blob, async () => {
      scanned = true;
      return { pts: browserPoints, alternatives: [], width: 720, height: 1280 };
    }, { shouldSupplement: (server) => server.pts.length < 20 });
    assert.equal(scanned, true);
    assert.deepEqual(result.pts, serverPoints);
    assert.deepEqual(result.alternatives.map((track) => track.pts), [browserPoints]);
    assert.equal(result.engine, "python-yolo+browser");
  } finally { globalThis.fetch = real; }
});

test("shot-only clip from the wrong end: bat contact at the striker corrects the camera end", () => {
  // The clip starts at the shot (no delivery seen): only where the bat met the
  // ball can say which end the camera was at.
  const a = (60 * Math.PI) / 180, vh = 24 * Math.cos(0.3), vy = 24 * Math.sin(0.3);
  const shot = Array.from({ length: 30 }, (_, i) => {
    const s = i * DT;
    return { t: s, x: 0.1 + Math.sin(a) * vh * s, y: 0.8 + vy * s - 0.5 * G * s * s, z: 1.2 + Math.cos(a) * vh * s };
  });
  const marks = noisy(shot.map((p) => project(p, camForEnd("batter", BASE))), 0.03);
  const out = analyseClipTracks({ pts: marks, width: 1280, height: 720 }, { cam: BASE, cameraEnd: "bowler", side: "batting", hand: "right" });
  if (!out.ok) return;                                   // refusing is fine
  assert.ok(out.ball.contact);
  const start = out.ball.shotResult?.path?.[0] ?? out.ball.path?.[0];
  assert.ok(start.z < 10, `contact must be at the striker, got z=${start.z}`);
  assert.equal(out.ball.camera.end, "batter");
  assert.ok(out.ball.angleDeg > 0, `off side expected, got ${out.ball.angleDeg}`);
});

test("front-only app (lockEnd): the camera end is never flipped to the back", () => {
  // Same clip that the unlocked pipeline re-reads as "behind the batter".
  const marks = noisy(flight(45).map((p) => project(p, camForEnd("batter", BASE))));
  const out = analyseClipTracks({ pts: marks, width: 1280, height: 720 },
    { cam: BASE, cameraEnd: "bowler", lockEnd: true, side: "batting", hand: "right" });
  if (!out.ok) return;                                   // refusing is fine; flipping is not
  assert.equal(out.ball.camera.end, "bowler");
  assert.notEqual(out.ball.camera.source, "contact");
});

test("front-only app (lockEnd): a front clip keeps its own reading", () => {
  const marks = noisy(flight(45).map((p) => project(p, camForEnd("bowler", BASE))));
  const locked = analyseClipTracks({ pts: marks, width: 1280, height: 720 },
    { cam: BASE, cameraEnd: "bowler", lockEnd: true, side: "batting", hand: "right" });
  const free = analyseClipTracks({ pts: marks, width: 1280, height: 720 },
    { cam: BASE, cameraEnd: "bowler", side: "batting", hand: "right" });
  assert.equal(locked.ok, free.ok);
  if (locked.ok && free.ok && free.ball.camera.end === "bowler") assert.equal(locked.ball.angleDeg, free.ball.angleDeg);
});
