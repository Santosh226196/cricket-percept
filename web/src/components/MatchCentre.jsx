import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { PITCH_M, focalFromFov } from "../lib/cricketMath";
import { scanVideo } from "../lib/scanVideo";
import { tacticalAnalysis } from "../lib/analytics";
import { broadcastCall, isDot, lastOverAnalysis, matchStats, oversWithBalls } from "../lib/match";
import { compactTrack, fixReversedShot, view3D } from "../lib/track3d";
import { heightBand } from "../lib/batterMotion";
import { broadcastChecks, clipKey, switchBallHand, thinWorld } from "../lib/broadcast";
import { analyseOnServer, serverEngineInfo } from "../lib/serverEngine";
import { hashBlob, clipCacheGet, clipCacheSet } from "../lib/analysisCache";
import { issue } from "../lib/trackGuard";
import { analyseClipTracks } from "../lib/clipAnalysis";
import { applyWicket, resolveWicket, wicketOnlyBall } from "../lib/clipEvents";
import BroadcastChecks from "./BroadcastChecks";
import CameraGuide from "./CameraGuide";
import StumpCalibration from "./StumpCalibration";
import { ballsFromDeliveries, blankBall, toDelivery } from "../lib/liveBall";
import { applyShotDirection } from "../lib/shotFix";
import ShotProjection from "./ShotProjection";
import GameView from "./GameView";
import { grabBatter } from "../lib/batterCard";
import WagonField from "./WagonField";
import LiveAnalyticsPanel from "./LiveAnalyticsPanel";
import RemoteDock from "./RemoteDock";
import DeliveryInsight from "./DeliveryInsight";
import BallTracking from "./BallTracking";
import BattingCharts from "./BattingCharts";
import BatterPoseCard from "./BatterPoseCard";
import PlayerTracker from "./PlayerTracker";
import { analyseBatterPose } from "../lib/poseRunner";
import "./MatchCentre.css";

const Field3D = lazy(() => import("./Field3D"));
const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");

const loadLog = () => {
  try {
    const log = JSON.parse(localStorage.getItem("cricket-match-log") || "[]");
    // Older balls may have been logged with the camera end reversed (bat
    // contact placed at the bowler's end); turn those shots the right way round.
    return Array.isArray(log) ? log.map((d) => fixReversedShot(d)) : [];
  }
  catch { return []; }
};

const CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const makeCode = () => {
  const bytes = new Uint8Array(6);
  if (window.crypto?.getRandomValues) window.crypto.getRandomValues(bytes);
  else for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
  return [...bytes].map((n) => CODE_CHARS[n % CODE_CHARS.length]).join("");
};

/** Each Match Centre instance owns its room, so laptops never share a phone. */
const remoteCode = () => {
  try {
    const saved = sessionStorage.getItem("cricket-remote-code");
    if (saved && /^[A-Z0-9]{4,8}$/.test(saved)) return saved;
    const code = makeCode();
    sessionStorage.setItem("cricket-remote-code", code);
    return code;
  } catch { return makeCode(); }
};

const COMPACT_QUERY = "(max-width: 1024px), (pointer: coarse)";
/** Where you play and how good the fielders are: kept between visits. */
const loadRunSettings = () => {
  try {
    const v = JSON.parse(localStorage.getItem("cricket-run-settings") || "{}");
    return { venue: v.venue === "nets" ? "nets" : "open", level: ["street", "club", "pro"].includes(v.level) ? v.level : "club" };
  } catch { return { venue: "open", level: "club" }; }
};

const isCompactNow = () => typeof window !== "undefined" && !!window.matchMedia?.(COMPACT_QUERY).matches;

/** Phones and tablets get a single-column, one-thing-at-a-time layout. */
function useCompact() {
  const [compact, setCompact] = useState(isCompactNow);
  useEffect(() => {
    const mq = window.matchMedia?.(COMPACT_QUERY);
    if (!mq) return undefined;
    const on = () => setCompact(mq.matches);
    mq.addEventListener ? mq.addEventListener("change", on) : mq.addListener(on);
    return () => (mq.removeEventListener ? mq.removeEventListener("change", on) : mq.removeListener(on));
  }, []);
  return compact;
}

const VIDEO_EXT = /\.(mp4|m4v|mov|webm|3gp|3gpp|mkv|avi)$/i;
const isVideoFile = (f) => !!f && ((f.type || "").startsWith("video/") || VIDEO_EXT.test(f.name || ""));
/** Live in-page camera only works on https / localhost; native capture works everywhere. */
/** What to do when the camera does not open, by the browser's error name. */
function cameraHelp(e) {
  const ua = typeof navigator !== "undefined" ? navigator.userAgent : "";
  const mac = /Macintosh/.test(ua) && !/Mobile/.test(ua);
  switch (e?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera blocked. Click the camera icon in the address bar (or the lock icon), set Camera to Allow, then tap Live camera again."
        + (mac ? " On a Mac also turn your browser on in System Settings → Privacy & Security → Camera." : "");
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera found on this device. Plug one in, or use Record a ball / Choose a video.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy in another app (Zoom, FaceTime, Teams, another tab). Close it there and tap Live camera again.";
    case "Insecure":
      return "Live camera needs a secure page. On this computer open http://localhost:5173. On a phone use Record a ball (it opens the phone's camera app), or open the app over https.";
    default:
      return `Camera did not open${e?.message ? `: ${e.message}` : ""}. Use Record a ball or Choose a video instead.`;
  }
}

const liveCameraAvailable = () => typeof window !== "undefined" && window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;

/** Live-match style ball-by-ball analysis, including dot balls. */
export default function MatchCentre() {
  const videoRef = useRef(null);
  const camVideoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);

  const compact = useCompact();
  const [src, setSrc] = useState(null);
  const [ready, setReady] = useState(false);
  // Phones usually record 60 fps; the value only caps the sampling rate.
  const [fps, setFps] = useState(() => (isCompactNow() ? 60 : 30));
  const [tab, setTab] = useState("field");               // compact layout: field | balls | insights | lab
  const [showRemote, setShowRemote] = useState(false);   // desktop: phone remote is opt-in
  const resultRef = useRef(null);
  const [selId, setSelId] = useState(null);              // ball opened from the per-ball list
  const [view3dMode, setView3dMode] = useState("auto");  // auto | bowler | batter
  const [hand, setHand] = useState("right");
  // Batting is the primary mode: shot direction, runs and the wagon wheel first.
  const [side, setSide] = useState(() => {
    try { return localStorage.getItem("cricket-side") === "bowling" ? "bowling" : "batting"; } catch { return "batting"; }
  });                                                     // batting | bowling
  const [cam, setCam] = useState({ f: 1068, height: 1.6, tiltDeg: 5, z0: PITCH_M + 4, facing: -1 });
  // Stump calibration: measured camera for this tripod position (lib/stumpCalib.js).
  const [stumpCalib, setStumpCalib] = useState(() => {
    try { return JSON.parse(localStorage.getItem("cricket-stump-calib") || "null"); } catch { return null; }
  });
  const [calibFrom, setCalibFrom] = useState(null);      // null | "clip" | "live": which video the taps are on
  const [rerun, setRerun] = useState(0);                 // re-analyse the open clip (after calibrating on it)
  const rerunRef = useRef(false);
  const [cameraEnd, setCameraEnd] = useState("front");   // front (fixed, in front of the batter) | auto | bowler | batter
  const [engine, setEngine] = useState("auto");          // auto (Python when running) | browser
  const [engineUsed, setEngineUsed] = useState("");
  const srcBlobRef = useRef(null);
  const [rope, setRope] = useState(65);
  const [pitchLen, setPitchLen] = useState(PITCH_M);
  const [cameraState, setCameraState] = useState("off");
  const [recordSecs, setRecordSecs] = useState(6);
  const [autoGo, setAutoGo] = useState(false);           // guide: record by itself once green (opt-in)
  const [recordLeft, setRecordLeft] = useState(0);
  const [camError, setCamError] = useState("");
  const [busy, setBusy] = useState(false);
  const [pct, setPct] = useState(0);
  const [status, setStatus] = useState("idle");
  const [validation, setValidation] = useState("");
  const [current, setCurrent] = useState(null);        // full current delivery + path
  const [deliveries, setDeliveries] = useState(loadLog);
  const [view, setView] = useState("field");            // field | 3d | bounce
  const [fieldKey, setFieldKey] = useState("attacking");
  const [runSettings, setRunSettings] = useState(loadRunSettings);
  const { venue, level } = runSettings;
  const setVenue = (v) => setRunSettings((r) => ({ ...r, venue: v }));
  const setLevel = (v) => setRunSettings((r) => ({ ...r, level: v }));
  const [calcOpen, setCalcOpen] = useState(false);
  const [powerplay, setPowerplay] = useState(false);
  const [remoteState, setRemoteState] = useState("idle");
  const [remoteCodeValue, setRemoteCodeValue] = useState(remoteCode);
  const [voice, setVoice] = useState(true);
  const voiceRef = useRef(true);
  voiceRef.current = voice;

  const speak = (text) => {
    if (!voiceRef.current || !text || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.02;
    window.speechSynthesis.speak(u);
  };

  useEffect(() => {
    try { localStorage.setItem("cricket-match-log", JSON.stringify(deliveries)); } catch { /* disabled */ }
  }, [deliveries]);
  useEffect(() => {
    try { localStorage.setItem("cricket-side", side); } catch { /* disabled */ }
  }, [side]);
  useEffect(() => {
    try { localStorage.setItem("cricket-run-settings", JSON.stringify(runSettings)); } catch { /* disabled */ }
  }, [runSettings]);
  useEffect(() => {
    try { localStorage.setItem("cricket-stump-calib", JSON.stringify(stumpCalib)); } catch { /* disabled */ }
  }, [stumpCalib]);

  // Free the previous clip's memory (matters on phones recording ball after ball).
  useEffect(() => () => { if (src) URL.revokeObjectURL(src); }, [src]);

  /* ───────── camera ───────── */
  const stopCamera = () => {
    clearInterval(recorderRef.current?._ticker);
    if (recorderRef.current) recorderRef.current.onstop = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (camVideoRef.current) camVideoRef.current.srcObject = null;
    setCameraState("off");
    setRecordLeft(0);
  };

  const startCamera = async () => {
    setCamError("");
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setCamError(cameraHelp({ name: "Insecure" }));
      return;
    }
    if (streamRef.current) { setCameraState("live"); return; }   // already open
    setCameraState("starting");
    // iPhone asks once for the motion sensor (used to check the phone is level).
    try { if (typeof DeviceMotionEvent !== "undefined" && DeviceMotionEvent.requestPermission) DeviceMotionEvent.requestPermission().catch(() => {}); } catch { /* not offered */ }
    try {
      let stream;
      try {
        // Back camera on phones, HD when offered.
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false,
        });
      } catch (e) {
        // Blocked is final; anything else (an old webcam, odd driver) gets a plain request.
        if (e?.name === "NotAllowedError" || e?.name === "SecurityError") throw e;
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      streamRef.current = stream;
      setCamError("");
      setCameraState("live");
    } catch (e) {
      setCameraState("off");
      setCamError(cameraHelp(e));
    }
  };

  useEffect(() => {
    if ((cameraState === "live" || cameraState === "recording") && camVideoRef.current && streamRef.current) {
      camVideoRef.current.srcObject = streamRef.current;
      camVideoRef.current.play().catch(() => {});
    }
  }, [cameraState, src]);

  useEffect(() => () => {
    clearInterval(recorderRef.current?._ticker);
    streamRef.current?.getTracks().forEach((t) => t.stop());
  }, []);

  const recordBall = () => {
    const stream = streamRef.current;
    if (!stream || !window.MediaRecorder) { setCamError("Recording not supported here."); return; }
    const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    const mime = types.find((t) => MediaRecorder.isTypeSupported(t));
    let rec;
    try { rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined); }
    catch { rec = new MediaRecorder(stream); }
    chunksRef.current = [];
    rec.ondataavailable = (e) => { if (e.data?.size) chunksRef.current.push(e.data); };
    rec.onstop = () => {
      clearInterval(rec._ticker);
      const blob = new Blob(chunksRef.current, { type: rec.mimeType || "video/webm" });
      // The camera stays open for the next ball; this ball is analysed below it.
      setCameraState(streamRef.current ? "live" : "off");
      setReady(false);
      srcBlobRef.current = blob;
      setSrc(URL.createObjectURL(blob));
    };
    recorderRef.current = rec;
    rec.start(200);
    setCameraState("recording");
    setRecordLeft(recordSecs);
    const t0 = Date.now();
    rec._ticker = setInterval(() => {
      const left = Math.max(0, recordSecs - (Date.now() - t0) / 1000);
      setRecordLeft(left);
      if (left <= 0 && rec.state !== "inactive") rec.stop();
    }, 100);
  };

  const onFile = (e) => {
    const f = e.target.files?.[0];
    e.target.value = "";                                  // allow picking / recording again
    if (!isVideoFile(f)) {
      if (f) { setStatus("invalid"); setValidation("That file is not a video. Record or choose a video clip."); }
      return;
    }
    if (cameraState !== "off") stopCamera();
    setReady(false);
    setCurrent(null);
    setStatus("idle");
    srcBlobRef.current = f;
    setSrc(URL.createObjectURL(f));
  };

  /** A clip sent by the paired phone enters the exact same analysis pipeline. */
  const onPhoneClip = (blob, meta = {}) => {
    if (!blob) return;
    if (cameraState !== "off") stopCamera();
    if (meta.hand === "left" || meta.hand === "right") setHand(meta.hand);
    if (meta.side === "batting" || meta.side === "bowling") setSide(meta.side);
    setReady(false);
    setCurrent(null);
    setSrc(URL.createObjectURL(blob));
    setRemoteState("analysing");
    srcBlobRef.current = blob;
  };

  /** A shot tried on the run calculator, logged like a hand-entered ball. */
  const logCalcBall = (p) => {
    const row = toDelivery(blankBall({
      runs: p.runs, speed: Math.round(p.exitKmh), note: "Run calculator",
      shot: { angle: p.angleDeg, distance: Math.round(p.carry), height: p.launchDeg > 10 ? "air" : "ground", power: null },
    }), deliveries.length, { hand });
    row.side = "batting";
    row.runDetail = { runs: p.runs, label: p.label, reason: `Run calculator: ${p.reason}`, confidence: p.confidence, projection: p };
    setDeliveries((log) => [...log, row]);
    setCurrent(null);
  };

  const addManualBall = (ball) => {
    const row = toDelivery(ball, deliveries.length, { hand });
    setDeliveries((log) => [...log, row]);
    setCurrent(null);
  };

  const importBalls = (rows) => {
    const next = (rows || []).map((b, i) => toDelivery(b, i, { hand })).filter(Boolean);
    setDeliveries(next);
    setCurrent(null);
  };

  const clearBalls = () => {
    if (!deliveries.length) return;
    if (!window.confirm("Clear every delivery, score and wagon-wheel shot for this match?")) return;
    setDeliveries([]);
    setCurrent(null);
  };

  /** Rotate the pairing room without reloading the Match Centre. */
  const newRemoteRoom = () => {
    const code = makeCode();
    try { sessionStorage.setItem("cricket-remote-code", code); } catch { /* storage disabled */ }
    setRemoteCodeValue(code);
    setRemoteState("idle");
  };

  /* ───────── automatic delivery analysis ───────── */
  useEffect(() => {
    if (!src || !ready) return;
    const ctl = new AbortController();
    let cancelled = false;
    setBusy(true); setPct(0); setStatus("scanning"); setValidation(""); setCurrent(null);
    const started = performance.now();

    const dur = videoRef.current?.duration;
    // Native camera clips can be longer than one ball: scan up to 20 s. Phones
    // decode slower, so play at 2x there to keep every frame of the flight.
    const rate = compact ? 2 : 4;
    // Recorded blobs often report no duration: scan the whole live clip, never a guessed 8 s.
    const maxSeconds = Number.isFinite(dur) && dur > 0 ? Math.min(dur, 20) : Math.min(20, Math.max(8, recordSecs + 2));
    const fallbacks = [];
    if (Number.isFinite(dur) && dur > 20) fallbacks.push(issue("truncated", "warn", "Only the first 20 s analysed", "Trim the clip to one delivery."));
    const browserScan = () => scanVideo(videoRef.current, {
      fps, rate, maxSeconds,
      maxFrames: Math.ceil(maxSeconds * 75),
      timeoutMs: Math.round((maxSeconds / rate) * 1000 * 2.5) + 6000,
      signal: ctl.signal, onProgress: (p) => !cancelled && setPct(p),
    }).then((res) => {
      if (res?.stoppedEarly) fallbacks.push(issue("scan-stopped", "warn", "Scan stopped early", "The phone was too slow to read the whole clip; the end of the flight may be missing."));
      return res ? { ...res, engine: "browser" } : null;
    });

    // Python engine first when it is running: every frame, YOLO when configured.
    const getTrack = async () => {
      // Reuse the exact pixel track from an earlier upload of the same bytes,
      // so the same clip always gives the same report (no re-scan, no drift).
      const clipHash = await hashBlob(srcBlobRef.current).catch(() => null);
      const cachedTrack = clipCacheGet(clipHash);
      if (cachedTrack && !cancelled) {
        setPct(1);
        for (const w of cachedTrack.warnings || []) fallbacks.push(issue(w.id, w.level || "warn", w.label, w.detail || ""));
        return { ...cachedTrack, engine: cachedTrack.engine || "cached" };
      }
      if (engine !== "browser") {
        const info = await serverEngineInfo({ signal: ctl.signal });
        if (info && !cancelled) {
          setPct(0.15);
          const res = await analyseOnServer(srcBlobRef.current, { signal: ctl.signal });
          if (res && !res.error) {
            for (const w of res.warnings || []) fallbacks.push(issue(w.id, w.level || "warn", w.label, w.detail || ""));
            const out = { ...res, engine: `python-${res.detector}` };
            clipCacheSet(clipHash, out);
            return out;
          }
          if (res?.verdict && !cancelled) return { verdict: res.error };
          // Never a silent switch: the checks say the Python engine was not used and why.
          fallbacks.push(issue("engine", "warn", "Python engine failed, browser scan used", `${res?.error || "no result"}. Browser tracking samples fewer frames.`));
        }
      }
      const r = await browserScan();
      if (r) clipCacheSet(clipHash, r);
      return r;
    };

    getTrack().then((res) => {
      if (cancelled) return;
      const ms = Math.round(performance.now() - started);
      if (!res) { setStatus("none"); setBusy(false); return; }
      if (res.verdict) { setStatus("invalid"); setValidation(res.verdict); setBusy(false); return; }
      setEngineUsed(res.engine);
      const v = videoRef.current;
      // One validated pipeline (lib/clipAnalysis.js): clean → camera end → world →
      // analyse → physical cross-checks. It refuses rather than guesses.
      const out = res.wicketOnly
        ? { ok: false, reason: "The ball could not be followed in this footage." }
        : analyseClipTracks(
          { ...res, width: res.width || v?.videoWidth, height: res.height || v?.videoHeight },
          { cam, cameraEnd, side, hand, pitchLen, ropeM: rope, fieldKey, level, venue, n: deliveries.length + 1, ms, stumpCalib },
        );
      // What the engine saw besides the flight: camera shots, camera motion, the wicket.
      const events = { scenes: res.scenes || null, scene: res.scene || null, cameraMotion: res.cameraMotion || null };
      let ball;
      if (!out.ok) {
        // No measurable flight. A wicket the engine saw is still the ball's result.
        ball = wicketOnlyBall(res.wicket, { n: deliveries.length + 1, ms, side, hand, fallbacks });
        if (!ball) {
          setStatus("invalid"); setValidation(out.reason); setBusy(false);
          return;
        }
        ball = { ...ball, engine: res.engine, clipKey: clipKey(srcBlobRef.current, dur), players: res.players || null, ...events };
      } else {
        ball = applyWicket({
          ...out.ball,
          engine: res.engine,
          clipKey: clipKey(srcBlobRef.current, dur),
          // Python engine: batter found in frame + where the ball met the bat.
          players: res.players || null,
          fallbacks: [...fallbacks, ...out.ball.fallbacks],
          // The measured flight, so the ball can be re-analysed (e.g. other hand).
          worlds: out.worlds.slice(0, 3).map((wl) => thinWorld(wl)),
          ...events,
        }, res.wicket);
      }
      const checks = broadcastChecks(ball, { pitchLen, ropeM: rope, duplicate: deliveries.some((d) => d.clipKey && d.clipKey === ball.clipKey) });
      ball.broadcast = broadcastCall(ball);
      // The player tracker reads the clip and the ball's pixel path from the shown delivery.
      if (ball.side === "batting") {
        ball.clipUrl = src;
        ball.trackPts = (res.pts || []).filter((p) => Number.isFinite(p.t) && Number.isFinite(p.u) && Number.isFinite(p.v))
          .map((p) => ({ t: p.t, u: p.u, v: p.v }));
      }
      setCurrent(ball);
      setSelId(null);
      setView3dMode("auto");
      // Keep a small copy of the flight so the 3D ground can replay this ball later.
      const row = { ...ball, track: compactTrack(ball), path: undefined, report: undefined, shotResult: undefined, bowlReport: undefined };
      // For the player tracker: the clip and the ball's pixel path through it.
      if (ball.side === "batting") {
        row.clipUrl = src;
        row.trackPts = (res.pts || []).filter((p) => Number.isFinite(p.t) && Number.isFinite(p.u) && Number.isFinite(p.v))
          .map((p) => ({ t: p.t, u: p.u, v: p.v }));
      }
      // Re-analysed after calibrating on this clip: replace its ball, never log it twice.
      const again = rerunRef.current;
      rerunRef.current = false;
      setDeliveries((log) => (again && log.length && log[log.length - 1].clipKey === ball.clipKey ? [...log.slice(0, -1), row] : [...log, row]));
      // The batter's body at the shot (MediaPipe Pose, in this browser): stance,
      // footwork, head and backlift. Runs after the result is shown.
      if (ball.side === "batting") {
        const id = ball.id, clipUrl = src;
        // At the shot; with no contact, when the ball reached the batter (end of the delivery).
        const lastT = (res.pts || []).reduce((m, p) => (Number.isFinite(p.t) && p.t > m ? p.t : m), -Infinity);
        const tc = ball.contactT ?? ball.players?.contact?.t ?? (Number.isFinite(lastT) ? lastT + 0.1 : undefined);
        const near = (res.pts || []).reduce((b, p) => (Number.isFinite(tc) && (!b || Math.abs(p.t - tc) < Math.abs(b.t - tc)) ? p : b), null);
        const setPose = (pose) => {
          setDeliveries((log) => log.map((d) => (d.id === id ? { ...d, pose } : d)));
          setCurrent((c) => (c?.id === id ? { ...c, pose } : c));
        };
        setPose({ pending: true });
        analyseBatterPose(clipUrl, {
          contactT: tc, hint: near ? { u: near.u, v: near.v } : null, box: ball.players?.batter || null,
          cameraEnd: ball.camera?.end || "bowler", hand: ball.hand, signal: ctl.signal,
        }).then((pose) => { if (!cancelled) setPose(pose || { error: "No batter found" }); })
          .catch((e) => { if (!cancelled && e?.name !== "AbortError") setPose({ error: e?.message || "Pose model unavailable" }); });
      }
      // Your real batter for the game replay: a small picture at the shot.
      if (ball.side === "batting" && ball.runDetail?.projection) {
        const id = ball.id, clipUrl = src;
        grabBatter(clipUrl, ball.contactT ?? ball.players?.contact?.t, ball.players?.batter || null).then((img) => {
          if (!img || cancelled) return;
          setDeliveries((log) => log.map((d) => (d.id === id ? { ...d, batterImg: img } : d)));
          setCurrent((c) => (c?.id === id ? { ...c, batterImg: img } : c));
        });
      }
      setStatus("done"); setBusy(false);
      setRemoteState("done");
      const player = videoRef.current;
      if (player) {
        player.currentTime = 0;
        player.play().catch(() => {});
      }
      // Numbers on hold are not read out on air; the runs still are.
      speak(checks.status === "hold" ? (ball.runs === -1 ? "Wicket" : `${ball.runs > 0 ? ball.runs : "No"} run${ball.runs === 1 ? "" : "s"}`) : ball.broadcast);
    }).catch((e) => {
      if (cancelled || e.name === "AbortError") return;
      setStatus("none"); setBusy(false);
    });
    return () => { cancelled = true; ctl.abort(); };
    // Analyse once per source. Changing the view controls (hand, scope, side)
    // must not silently analyse the same clip again and log a duplicate ball.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, ready, rerun]);

  const latest = current || (deliveries.length ? deliveries[deliveries.length - 1] : null);

  const setRuns = (runs) => {
    const source = current || latest;
    if (!source) return;
    const next = { ...resolveWicket(source, runs), runs, extras: 0, batterRuns: runs > 0 ? runs : 0, legalBall: true, runsCorrected: true,
      dot: isDot(runs), shot: isDot(runs) ? "DOT BALL" : source.wicket && !source.contact && runs !== -1 ? "NO CONTACT" : source.shot,
      runDetail: { ...(source.runDetail || {}), reason: "Corrected manually" } };
    next.broadcast = broadcastCall(next);
    setCurrent(next);
    setDeliveries((log) => log.map((d, i) => (i === log.length - 1 ? { ...resolveWicket(d, runs), runs, extras: 0, batterRuns: runs > 0 ? runs : 0, legalBall: true, dot: runs === 0, runsCorrected: true, extraType: undefined } : d)));
  };

  /** Correct the latest ball's shot direction from a tap on the ground. */
  const [dirOpen, setDirOpen] = useState(false);
  useEffect(() => { setDirOpen(false); }, [latest?.id]);
  const setDirection = (target) => {
    const source = current || latest;
    if (!source) return;
    const base = current ? { ...current, track: compactTrack(current) } : source;
    const next = applyShotDirection(base, target, { ropeM: rope, fieldKey, level, pitchLen });
    next.broadcast = broadcastCall(next);
    if (current) setCurrent(next);
    setDeliveries((log) => log.map((d, i) => (i === log.length - 1
      ? { ...next, path: undefined, report: undefined, shotResult: undefined, bowlReport: undefined }
      : d)));
    setDirOpen(false);
  };

  const setExtra = (type) => {
    const source = current || latest;
    if (!source) return;
    const illegal = type === "Wide" || type === "No-ball";
    const next = { ...source, runs: 1, extras: 1, batterRuns: 0, extraType: type, legalBall: !illegal, dot: false,
      runDetail: { ...(source.runDetail || {}), reason: `${type} · 1 extra` } };
    next.broadcast = broadcastCall(next);
    setCurrent(next);
    setDeliveries((log) => log.map((d, i) => i === log.length - 1 ? { ...d, runs: 1, extras: 1, batterRuns: 0, extraType: type, legalBall: !illegal, dot: false } : d));
  };

  /* ───────── scorecard maths (pure, tested) ───────── */
  const stats = useMemo(() => matchStats(deliveries), [deliveries]);
  const lastOver = useMemo(() => lastOverAnalysis(deliveries), [deliveries]);
  const analysis = useMemo(() => tacticalAnalysis(deliveries, { hand }), [deliveries, hand]);
  const liveBalls = useMemo(() => ballsFromDeliveries(deliveries, hand), [deliveries, hand]);
  const overDone = stats.balls > 0 && stats.balls % 6 === 0;
  const overs = useMemo(() => oversWithBalls(deliveries), [deliveries]);
  const labelOf = useMemo(() => {
    const m = new Map();
    overs.forEach((o) => o.balls.forEach((b) => m.set(b.d.id, b.label)));
    return m;
  }, [overs]);
  const selected = (selId && (current?.id === selId ? current : deliveries.find((d) => d.id === selId))) || latest;
  const scene3d = useMemo(() => view3D(selected, { hand: selected?.hand || hand, want: view3dMode }), [selected, hand, view3dMode]);
  const anyBounce = deliveries.some((d) => d.bounce);
  const openBall = (id, nextTab) => { setSelId(id); setView3dMode("auto"); if (nextTab) setTab(nextTab); };

  /** Correct one ball's batter hand: re-run its analysis so every label follows. */
  // Bat direction from the player tracker, kept on the delivery for the wagon wheel.
  const setTrackedBat = (id, info) => {
    const angleDeg = info?.angleDeg ?? null;
    const apply = (d) => (d.id === id && (d.trackedBat?.angleDeg ?? null) !== angleDeg
      ? { ...d, trackedBat: info ? { angleDeg, t: info.t } : null } : d);
    setDeliveries((log) => log.map(apply));
    setCurrent((c) => (c && c.id === id ? apply(c) : c));
  };
  const setBallHand = (id, nextHand) => {
    const src0 = current?.id === id ? current : deliveries.find((d) => d.id === id);
    if (!src0 || (src0.hand || "right") === nextHand) return;
    const res = switchBallHand(src0, nextHand, { pitchLen, ropeM: rope, fieldKey, level, venue });
    if (!res) return;
    const next = res.ball;
    // The latest ball is the batter on strike now: the main RH/LH setting (and
    // the charts filtered by it) follows, so the corrected ball is not hidden.
    const isLatest = current?.id === id || deliveries[deliveries.length - 1]?.id === id;
    if (isLatest) setHand(nextHand);
    if (current?.id === id) setCurrent(next);
    setDeliveries((log) => log.map((d) => (d.id === id
      ? { ...next, track: res.how === "mirrored" ? d.track : compactTrack(next), path: undefined, report: undefined, shotResult: undefined, bowlReport: undefined }
      : d)));
  };
  // Charts are drawn for one batter hand at a time, so off/leg never mixes.
  const handBalls = useMemo(() => deliveries.filter((d) => (d.hand || hand) === hand), [deliveries, hand]);
  const otherHand = deliveries.length - handBalls.length;
  const checksFor = (d) => broadcastChecks(d, { pitchLen, ropeM: rope,
    duplicate: Boolean(d?.clipKey) && deliveries.some((o) => o.id !== d.id && o.clipKey === d.clipKey) });
  const handNote = otherHand > 0 && (
    <p className="mc-note mc-handnote">Showing {handBalls.length} {hand === "left" ? "left" : "right"}-hand ball{handBalls.length === 1 ? "" : "s"}. {otherHand} {hand === "left" ? "right" : "left"}-hand ball{otherHand === 1 ? " is" : "s are"} hidden. Switch the batter to see them.</p>
  );
  const handFix = (d) => (
    <div className="mc-handfix">
      <span>Batter for this ball</span>
      <div className="mc-seg mc-seg-sm" role="group" aria-label="Batter hand for this ball">
        {["right", "left"].map((h) => (
          <button key={h} type="button" className={(d.hand || "right") === h ? "on" : ""} aria-pressed={(d.hand || "right") === h}
            title={d.worlds?.length ? "Re-analyse this ball for this batter" : "Mirror off/leg labels for this batter"}
            onClick={() => setBallHand(d.id, h)}>{h === "right" ? "RH" : "LH"}</button>
        ))}
      </div>
      {d.pose && <BatterPoseCard pose={d.pose} hand={d.hand || "right"} onSwitchHand={(h) => setBallHand(d.id, h)} />}
      {d.clipUrl && d.side === "batting" && (
        <PlayerTracker src={d.clipUrl} ballPts={d.trackPts || []} contactT={d.contactT ?? d.players?.contact?.t}
          hand={d.hand || "right"} onBatAngle={(info) => setTrackedBat(d.id, info)} />
      )}
    </div>
  );

  // On a phone the result is below the video: bring it into view once analysed.
  useEffect(() => {
    if (compact && status === "done") {
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [compact, status]);

  /* ───────── shared building blocks ───────── */
  const cancelRecording = () => {
    clearInterval(recorderRef.current?._ticker);
    if (recorderRef.current?.state !== "inactive") { recorderRef.current.onstop = null; recorderRef.current.stop(); }
    setCameraState("live");
  };
  const replay = () => { const v = videoRef.current; if (v) { v.currentTime = 0; v.play().catch(() => {}); } };
  const camOpen = cameraState === "live" || cameraState === "recording";

  /** Save (or remove) the stump calibration; a clip open now is read again with it. */
  const saveCalib = (r) => {
    setStumpCalib(r ? { ok: r.ok, cam: r.cam, end: r.end, width: r.width, height: r.height, summary: r.summary, distanceM: r.distanceM, at: Date.now() } : null);
    const onClip = calibFrom === "clip";
    setCalibFrom(null);
    if (onClip && src && ready) { rerunRef.current = true; setRerun((n) => n + 1); }
  };
  const stumpBlock = (from) => (calibFrom === from ? (
    <StumpCalibration videoRef={from === "live" ? camVideoRef : videoRef} pitchLen={pitchLen} current={stumpCalib}
      onSave={saveCalib} onClose={() => setCalibFrom(null)} />
  ) : (
    <div className={`sc-status ${stumpCalib ? "on" : "off"}`}>
      {stumpCalib ? <span>✓ Calibrated: {stumpCalib.summary}.</span>
        : <span>Not calibrated: length, line and shot direction are estimates. Tap the stumps once for accurate readings.</span>}
      <button onClick={() => { if (from === "clip") videoRef.current?.pause(); setCalibFrom(from); }}>
        {stumpCalib ? "Calibrate again" : "Calibrate with stumps"}
      </button>
    </div>
  ));

  const liveCamera = (
    <div className="mc-live">
      <CameraGuide videoRef={camVideoRef} active={cameraState === "live"}
        end={cameraEnd === "batter" ? "batter" : "bowler"} onEnd={(e) => setCameraEnd(e === "bowler" ? "front" : e)}
        onGo={recordBall} autoStart={autoGo} onAutoStart={setAutoGo}>
        <video ref={camVideoRef} muted playsInline autoPlay />
        {cameraState === "recording" && <div className="cg-rec-dot" aria-hidden="true" />}
      </CameraGuide>
      <div className="mc-cam-bar">
        {cameraState === "recording" ? (
          <><span className="mc-rec">● REC {recordLeft.toFixed(1)}s</span>
            <button onClick={cancelRecording}>Cancel</button></>
        ) : (
          <><button className="go" onClick={recordBall}>● Record one ball ({recordSecs}s)</button>
            <button onClick={stopCamera}>Close camera</button></>
        )}
      </div>
      {cameraState === "live" && stumpBlock("live")}
    </div>
  );

  const clipPlayer = src && (
    <video ref={videoRef} src={src} muted playsInline controls preload="auto" className="mc-video"
      onError={() => {
        setBusy(false);
        setStatus("invalid");
        setValidation("This browser can't play that video. Record again with the camera, or export the clip as MP4 (H.264).");
      }}
      onLoadedMetadata={(e) => {
        setReady(true);
        setCam((c) => ({ ...c, f: focalFromFov(e.target.videoWidth, e.target.videoHeight) }));
      }} />
  );

  const analysisState = (
    <>
      {busy && <div className="mc-progress"><i style={{ width: `${pct * 100}%` }} /></div>}
      {status === "none" && !busy && <p className="mc-warn">No ball found. Film from behind the bowler with the phone held steady, then try again.</p>}
      {status === "invalid" && !busy && <p className="mc-warn">{validation}</p>}
    </>
  );

  const scoreGrid = (
    <div className="mc-score">
      <div><b>{stats.runs}/{stats.wickets}</b><span>RUNS / WKTS</span></div>
      <div><b>{stats.overs}</b><span>OVERS · {stats.events} EVENTS</span></div>
      <div><b>{fmt(stats.runRate, 2)}</b><span>RUN RATE</span></div>
      <div><b>{stats.dots}</b><span>DOT BALLS</span></div>
      <div><b>{stats.fours} / {stats.sixes}</b><span>4s / 6s</span></div>
      <div><b>{stats.extras}</b><span>EXTRAS</span></div>
      <div><b>{stats.avgMs || "–"}<small> ms</small></b><span>AVG ANALYSIS</span></div>
    </div>
  );

  const sideSeg = (
    <div className="mc-seg" role="group" aria-label="What to analyse">
      <button className={`mc-primary-mode${side === "batting" ? " on" : ""}`} aria-pressed={side === "batting"} onClick={() => setSide("batting")}>🏏 Batting</button>
      <button className={side === "bowling" ? "on" : ""} aria-pressed={side === "bowling"} onClick={() => setSide("bowling")}>Bowling</button>
    </div>
  );

  const correction = latest && (
    <>
      {latest.runs !== -1 && !latest.extraType && (
        <div className="mc-dirfix">
          <button className={dirOpen ? "on" : ""} onClick={() => setDirOpen((v) => !v)}>
            {dirOpen ? "Close" : latest.directionSet ? "Change shot direction" : Number.isFinite(latest.angleDeg) ? "Wrong direction? Tap where the ball went" : "No direction? Tap where the ball went"}
          </button>
          {dirOpen && (
            <ShotProjection key={`dir-${latest.id}`} calculator hand={latest.hand || hand} ropeM={rope} pitchLen={pitchLen}
              fieldKey={fieldKey} level={level} title="Where did the ball go?" useLabel="Use this direction"
              initial={{
                angleDeg: Number.isFinite(latest.angleDeg) ? latest.angleDeg : 0,
                distanceM: latest.runDetail?.projection?.total ?? (latest.carry > 0 ? latest.carry : 25),
                type: latest.runDetail?.projection?.launchDeg > 10 ? "lofted" : "ground",
              }}
              onUse={(_, target) => setDirection(target)} />
          )}
        </div>
      )}
      <div className="mc-runs">
        {[0, 1, 2, 3, 4, 6].map((r) => (
          <button key={r} className={latest.runs === r ? "on" : ""} onClick={() => setRuns(r)}>{r === 0 ? "DOT" : r}</button>
        ))}
        <button className="mc-wicket" onClick={() => setRuns(-1)}>W</button>
      </div>
      <div className="mc-runs mc-extras" aria-label="Correct this delivery as an extra">
        {[["Wide", "WD"], ["No-ball", "NB"], ["Bye", "B"], ["Leg-bye", "LB"]].map(([type, label]) => (
          <button key={type} className={latest.extraType === type ? "on" : ""} onClick={() => setExtra(type)} title={type}>{label}</button>
        ))}
      </div>
    </>
  );

  const oversBlock = (
    <div className="mc-overs">
      {stats.perOver.length ? stats.perOver.map((o) => (
        <div key={o.over}><b>{o.over}</b><span>{o.runs} runs</span><span>{o.dots} dots</span>{o.wickets ? <span>{o.wickets} wkt</span> : null}</div>
      )) : <p className="mc-note">No completed over yet.</p>}
    </div>
  );

  const lastOverNote = overDone && (
    <p className="mc-note">
      Last over: {lastOver.runs} runs, {lastOver.dots} dots
      {lastOver.avgSwingCm != null ? `, avg swing ${lastOver.avgSwingCm} cm` : ""}
      {lastOver.avgSpeed ? `, avg speed ${lastOver.avgSpeed} km/h` : ""}.
    </p>
  );

  const mapBlock = latest && (
    <>
      <div className="mc-map-head">
        {!compact && <h2>Wagon wheel + fielding map · {hand === "left" ? "left-hander" : "right-hander"}</h2>}
        <div className="mc-seg">
          <button className={view === "field" ? "on" : ""} onClick={() => setView("field")}>Wagon</button>
          <button className={view === "3d" ? "on" : ""} onClick={() => setView("3d")}>3D ground</button>
          {anyBounce && (
            <button className={view === "bounce" ? "on" : ""} onClick={() => setView("bounce")}>Pitch map</button>
          )}
        </div>
      </div>
      {view !== "3d" && handNote}
      {view === "3d" ? (
        <div className="mc-3d">
          <div className="mc-3d-head">
            <span>Ball {labelOf.get(selected?.id) || deliveries.length} · {selected?.runs === -1 ? "W" : selected?.dot ? "dot" : `${selected?.runs} run${selected?.runs === 1 ? "" : "s"}`}{scene3d?.synthetic ? " · rebuilt from angles" : ""}</span>
            {scene3d?.has?.bowl && scene3d?.has?.shot && (
              <div className="mc-seg mc-seg-sm">
                <button className={scene3d.mode === "bowler" ? "on" : ""} onClick={() => setView3dMode("bowler")}>Delivery</button>
                <button className={scene3d.mode === "batter" ? "on" : ""} onClick={() => setView3dMode("batter")}>Shot</button>
              </div>
            )}
          </div>
          {scene3d ? (
            <Suspense fallback={<p className="mc-note">Loading 3D ground…</p>}>
              <Field3D key={`${selected?.id}-${scene3d.mode}`} mode={scene3d.mode}
                report={scene3d.report} points={scene3d.points} ropeM={rope} hand={selected?.hand || hand}
                power={selected?.powerInfo} score={stats} runs={selected?.runs > 0 ? selected.runs : 0}
                deliveries={deliveries.filter((d) => (d.hand || hand) === (selected?.hand || hand))}
                batterMove={selected?.batterMove || null}
                hitHeight={selected?.angles?.bat?.contactHeightM ?? null}
                hitBand={selected?.angles?.bat?.contactBand || heightBand(selected?.angles?.bat?.contactHeightM)}
                projection={scene3d.mode === "batter" ? selected?.runDetail?.projection || null : null} />
            </Suspense>
          ) : <p className="mc-note">This ball has no tracked flight (entered by hand). Pick an analysed ball from the ball list to see it in 3D.</p>}
        </div>
      ) : view === "bounce" && anyBounce ? (
        <BounceHeat deliveries={handBalls} />
      ) : (
        <WagonField shots={handBalls} deliveries={handBalls} hand={hand} ropeM={rope}
          fieldKey={fieldKey} powerplay={powerplay} selectedId={(selected?.hand || hand) === hand ? selected?.id : null} />
      )}
    </>
  );

  const trackingBlock = latest && (
    <>
    {handNote}
    <BallTracking key={hand} deliveries={handBalls} selected={(selected?.hand || hand) === hand ? selected : null} hand={hand} ropeM={rope}
      labelOf={labelOf} onSelect={(id) => openBall(id)} />
    </>
  );

  const battingBlock = latest && (
    <>
    {handNote}
    <BattingCharts deliveries={handBalls} selected={(selected?.hand || hand) === hand ? selected : null}
      hand={hand} ropeM={rope} labelOf={labelOf} />
    </>
  );

  const analysisBlock = (
    <div className="mc-analysis">
      <div className="mc-analysis-head">
        <h2>Tactical analysis</h2>
        <span>{analysis.headline}</span>
      </div>
      <div className="mc-proj">
        {analysis.projections.map((p) => (
          <div key={p.key} className={`mc-proj-card ${p.key}`}>
            <b>{p.value}<small>{p.unit}</small></b>
            <span>{p.label}</span>
            <i>{p.method}</i>
          </div>
        ))}
      </div>
      <div className="mc-plans">
        <div><h3>Model insights</h3><ul>{analysis.insights.map((line) => <li key={line}>{line}</li>)}</ul></div>
        <div><h3>Bowling plan</h3><ul>{analysis.bowlingPlan.map((line) => <li key={line}>{line}</li>)}</ul></div>
        <div><h3>Best combinations</h3><ul>{analysis.bowlingCombos.map((line) => <li key={line}>{line}</li>)}</ul></div>
        <div><h3>Batting plan</h3><ul>{analysis.battingPlan.map((line) => <li key={line}>{line}</li>)}</ul></div>
        <div><h3>Field plan</h3><p>{analysis.fieldPlan}</p></div>
      </div>
      <p className="mc-note">
        Local form model, trained on this match only — not a cloud service. The
        same output slots can later read LightGBM (runs), XGBoost (wicket risk)
        and player-contribution models without changing the UI.
      </p>
    </div>
  );

  const runSettingsBar = (
    <>
      <label>Where you play <select value={venue} onChange={(e) => setVenue(e.target.value)}>
        <option value="open">Open ground / street</option>
        <option value="nets">Nets</option>
      </select></label>
      <label>Fielders <select value={level} onChange={(e) => setLevel(e.target.value)}>
        <option value="street">Street / gully</option>
        <option value="club">Club</option>
        <option value="pro">Professional</option>
      </select></label>
    </>
  );
  /** Game-style replay of a batting ball; your real batter plays it first when the clip is open. */
  const gameFor = (b) => (b?.side === "batting" && b?.runDetail?.projection ? (
    <GameView key={`game-${b.id}`} projection={b.runDetail.projection} hand={b.hand || hand}
      fieldKey={b.runDetail.projection.fieldKey || fieldKey} batterImg={b.batterImg || null}
      clipSrc={b.id === latest?.id && src && status === "done" ? src : null}
      contactT={b.contactT ?? b.players?.contact?.t} />
  ) : null);
  const projectionFor = (b) => (b?.runDetail?.projection ? (
    <ShotProjection projection={b.runDetail.projection} hand={b.hand || hand} ropeM={b.runDetail.projection.ropeM || rope}
      pitchLen={b.runDetail.projection.pitchLen || pitchLen} fieldKey={b.runDetail.projection.fieldKey || fieldKey}
      level={b.runDetail.projection.level || level}
      title={venue === "nets" ? "Shot projection · as if in a match" : "Shot projection"} />
  ) : null);
  const calcToggle = (
    <button className="mcx-link" onClick={() => setCalcOpen((v) => !v)} aria-expanded={calcOpen}>
      {calcOpen ? "Hide run calculator" : "Run calculator: drag a shot on the ground"}
    </button>
  );
  const calcBlock = calcOpen ? (
    <ShotProjection calculator hand={hand} ropeM={rope} pitchLen={pitchLen} fieldKey={fieldKey}
      level={level} onLevel={setLevel} onUse={logCalcBall} />
  ) : null;
  const venueTip = venue === "nets"
    ? <>In the nets, film from behind the bowler (or side-on), with the batter and the first 2–3 m of the shot in frame. The net stops the ball, so the rest of the shot is <b>projected</b> onto a full ground.</>
    : <>Stand behind the bowler, hold the phone steady in landscape and keep the batter and as much of the shot in frame as you can.</>;

  const labBlock = (
    <LiveAnalyticsPanel
      balls={liveBalls}
      hand={hand}
      fieldKey={fieldKey}
      onFieldKey={setFieldKey}
      powerplay={powerplay}
      onPowerplay={setPowerplay}
      ropeM={rope}
      onAddBall={addManualBall}
      onImportBalls={importBalls}
      onClearBalls={clearBalls}
    />
  );

  if (compact) {
    const liveOk = liveCameraAvailable();
    const recordLabel = (text, cls) => (
      <label className={cls}>
        <input type="file" accept="video/*" capture="environment" onChange={onFile} hidden />
        {text}
      </label>
    );
    return (
      <div className="mc mcx">
        <header className="mcx-head">
          <h1>Match centre</h1>
          <div className="mcx-head-actions">
            <button aria-label={voice ? "Mute commentary" : "Turn commentary on"} onClick={() => setVoice((v) => !v)}>{voice ? "🔊" : "🔇"}</button>
            <button onClick={() => { if (!deliveries.length || window.confirm("Start a new match? The current ball log is cleared.")) { setDeliveries([]); setCurrent(null); setSrc(null); } }}>New match</button>
          </div>
        </header>

        <div className="mcx-score" aria-label="Score">
          <div><b>{stats.runs}/{stats.wickets}</b><span>Score</span></div>
          <div><b>{stats.overs}</b><span>Overs</span></div>
          <div><b>{fmt(stats.runRate, 2)}</b><span>Run rate</span></div>
          <div><b>{stats.dots}</b><span>Dots</span></div>
        </div>

        {overs.length > 0 && (
          <div className="mcx-over" aria-label="This over">
            <span>Over {overs[overs.length - 1].over}</span>
            <div>
              {overs[overs.length - 1].balls.map((b) => (
                <button key={b.d.id ?? b.index} className={`chip c-${b.chip === "W" ? "w" : /^[46]$/.test(b.chip) ? "b" : /[a-z]/.test(b.chip) ? "x" : b.chip === "•" ? "d" : "r"}`}
                  onClick={() => openBall(b.d.id, "balls")} title={`Ball ${b.label}`}>{b.chip}</button>
              ))}
            </div>
            <b>{overs[overs.length - 1].runs}</b>
          </div>
        )}

        <section className="mcx-card">
          <div className="mcx-setup">
            {sideSeg}
            <div className="mc-seg" role="group" aria-label="Batter">
              <button className={hand === "right" ? "on" : ""} onClick={() => setHand("right")}>RH bat</button>
              <button className={hand === "left" ? "on" : ""} onClick={() => setHand("left")}>LH bat</button>
            </div>
          </div>

          {camOpen ? (
            <>
              {liveCamera}
              {src && <div className="mcx-clip mc-cam-result">{clipPlayer}{analysisState}</div>}
            </>
          ) : !src ? (
            <div className="mcx-capture">
              {recordLabel(<><span className="mcx-cam-icon" aria-hidden="true">●</span>Record a ball</>, "mcx-record")}
              <div className="mcx-secondary">
                <label className="mcx-ghost">
                  <input type="file" accept="video/*" onChange={onFile} hidden />
                  Choose a video
                </label>
                {(
                  <button className="mcx-ghost" onClick={startCamera} disabled={cameraState === "starting"}>
                    {cameraState === "starting" ? "Opening…" : `Live camera (${recordSecs}s)`}
                  </button>
                )}
              </div>
              <p className="mcx-tip">{venueTip} Analysis starts as soon as you tap <b>Use video</b>.</p>
              <div className="mcx-shoot-guide" aria-label="How to record for best analysis">
                <b>For best cricket analysis</b>
                <ul>
                  <li>Keep the full pitch and both sets of stumps visible.</li>
                  <li>Record from release to bounce/contact (and landing for batting).</li>
                  <li>Use a steady phone (tripod/chair) and avoid zooming.</li>
                  <li>Behind bowler = best for line/length/speed. Behind batter = best for shot direction.</li>
                </ul>
              </div>
              {camError && <p className="mc-warn">{camError}</p>}
              {status === "invalid" && <p className="mc-warn">{validation}</p>}
              {!deliveries.length && (
                <button className="mcx-link" onClick={() => setTab((t) => (t === "lab" ? "field" : "lab"))}>
                  {tab === "lab" ? "Hide manual entry" : "No video? Enter a ball by hand"}
                </button>
              )}
              {calcToggle}
            </div>
          ) : (
            <div className="mcx-clip">
              {clipPlayer}
              {analysisState}
              {!busy && stumpBlock("clip")}
              {!busy && (
                <div className="mcx-next">
                  {recordLabel(status === "done" ? "Record next ball" : "Record again", "mcx-record small")}
                  <button className="mcx-ghost" onClick={replay}>▶ Replay</button>
                  <button className="mcx-ghost" onClick={() => { setSrc(null); setReady(false); setStatus("idle"); }}>Close</button>
                </div>
              )}
            </div>
          )}

          <details className="mcx-settings">
            <summary>Camera &amp; ground settings</summary>
            <div className="mc-bar">
              <label>Video FPS <select value={fps} onChange={(e) => setFps(+e.target.value)}>
                {[24, 30, 60, 120, 240].map((f) => <option key={f}>{f}</option>)}
              </select></label>
              <label>Pitch <select value={pitchLen} onChange={(e) => setPitchLen(+e.target.value)}>
                {[20.12, 22, 24].map((n) => <option key={n} value={n}>{n} m</option>)}
              </select></label>
              <label>Boundary <select value={rope} onChange={(e) => setRope(+e.target.value)}>
                {[55, 60, 65, 70, 75].map((n) => <option key={n} value={n}>{n} m</option>)}
              </select></label>
              {liveOk && <label>Live clip <select value={recordSecs} onChange={(e) => setRecordSecs(+e.target.value)}>
                {[3, 4, 6, 8, 10, 15].map((n) => <option key={n} value={n}>{n} s</option>)}
              </select></label>}
              <label>Camera <select value={cameraEnd} onChange={(e) => setCameraEnd(e.target.value)}>
                <option value="front">In front of batter (fixed)</option>
                <option value="auto">Auto-detect end</option>
                <option value="bowler">Behind bowler</option>
                <option value="batter">Behind batter</option>
              </select></label>
              <label>Engine <select value={engine} onChange={(e) => setEngine(e.target.value)}>
                <option value="auto">Python if running</option>
                <option value="browser">Browser only</option>
              </select></label>
              {runSettingsBar}
            </div>
          </details>
        </section>

        {calcBlock}

        {/* While a new clip is analysing or failed, hide the previous ball so it is not mistaken for this one. */}
        {latest && (!src || status === "done") && (
          <section ref={resultRef} className="mcx-card mcx-result" aria-live="polite">
            <div className="mcx-result-top">
              <div className="mc-big">{latest.runs === -1 ? "W" : latest.dot ? "DOT" : latest.runs}<small>{latest.runs === -1 ? (latest.wicket?.kind ? ` ${latest.wicket.kind}${latest.wicket.confirmed ? "" : "?"}` : " wicket") : latest.dot ? " ball" : " runs"}</small></div>
              <span className="mc-side-tag mcx-tag">{latest.side === "batting" ? "BATTING" : "BOWLING"} · ball {labelOf.get(latest.id) || deliveries.length}</span>
            </div>
            <p className="mc-commentary">{latest.broadcast || broadcastCall(latest)}</p>
            <BroadcastChecks key={`bc-${latest.id}`} result={checksFor(latest)} engine={latest.engine} />
            {gameFor(latest)}
            {projectionFor(latest)}
            <DeliveryInsight key={latest.id} ball={latest} hand={latest.hand || hand} />
            <details className="mcx-fix">
              <summary>Wrong call? Correct direction, runs, extras or batter</summary>
              {correction}
              {handFix(latest)}
              <p className="mc-note">{latest.runDetail?.reason || ""}{latest.ms ? ` · analysed in ${latest.ms} ms` : ""}</p>
            </details>
          </section>
        )}

        {deliveries.length > 0 && (
          <>
            <nav className="mcx-tabs" role="tablist">
              {[["field", "Field"], ["tracking", "Tracking"], ["batting", "Batting"], ["balls", `Balls (${deliveries.length})`], ["insights", "Insights"], ["lab", "Lab"]].map(([k, label]) => (
                <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{label}</button>
              ))}
            </nav>
            <section className="mcx-panel">
              {tab === "field" && mapBlock}
              {tab === "balls" && (
                <div className="mcx-overs">
                  {lastOverNote}
                  {[...overs].reverse().map((o) => (
                    <section key={o.over} className="mcx-overblock">
                      <header><b>Over {o.over}</b><span>{o.runs} run{o.runs === 1 ? "" : "s"}{o.wickets ? ` · ${o.wickets} wkt` : ""}</span></header>
                      <ul className="mcx-balls">
                        {[...o.balls].reverse().map(({ d, label, chip }) => {
                          const open = selected?.id === d.id && selId != null;
                          const detail = [
                            d.side === "batting" || d.contact ? d.shot : (d.lengthZone !== "–" ? d.lengthZone : null),
                            d.carry ? `${d.carry} m` : null,
                            d.speed ? `${d.speed} km/h` : null,
                            d.side !== "batting" && d.line ? d.line : null,
                          ].filter(Boolean).join(" · ") || "Entered by hand";
                          return (
                            <li key={d.id ?? label} className={`${d.dot ? "dot" : ""}${open ? " open" : ""}`}>
                              <button className="mcx-ballrow" onClick={() => (open ? setSelId(null) : openBall(d.id))} aria-expanded={open}>
                                <b className={chip === "W" ? "w" : /^[46]$/.test(chip) ? "big" : /[a-z]/.test(chip) ? "x" : ""}>{chip}</b>
                                <div>
                                  <span>{label} · {d.side === "batting" ? "Bat" : "Bowl"}{d.extraType ? ` · ${d.extraType}` : ""}{d.power != null ? ` · power ${d.power}` : ""}</span>
                                  <em>{detail}</em>
                                </div>
                                <i aria-hidden="true">{open ? "▴" : "▾"}</i>
                              </button>
                              {open && (
                                <div className="mcx-balldetail">
                                  <p className="mc-commentary">{d.broadcast || broadcastCall(d)}</p>
                                  <BroadcastChecks result={checksFor(d)} engine={d.engine} />
                                  {handFix(d)}
                                  <div className="mcx-next">
                                    <button className="mcx-ghost" onClick={() => setTab("tracking")}>Hawk-Eye</button>
                                    <button className="mcx-ghost" onClick={() => { setTab("field"); setView("3d"); }}>3D view</button>
                                  </div>
                                  <DeliveryInsight key={d.id} ball={current?.id === d.id ? current : d} hand={d.hand || hand} />
                                </div>
                              )}
                            </li>
                          );
                        })}
                      </ul>
                    </section>
                  ))}
                </div>
              )}
              {tab === "tracking" && trackingBlock}
              {tab === "batting" && battingBlock}
              {tab === "insights" && analysisBlock}
              {tab === "lab" && labBlock}
            </section>
          </>
        )}
        {!deliveries.length && tab === "lab" && labBlock}
      </div>
    );
  }

  return (
    <div className="mc">
      <header className="mc-head">
        <h1>Match centre <span>ball-by-ball · dot balls included · bowling + batting</span></h1>
        <div className="mc-head-actions">
          {sideSeg}
          <button className={voice ? "on" : ""} onClick={() => setVoice((v) => !v)}>{voice ? "🔊 Audio on" : "🔇 Audio off"}</button>
          {latest && <button onClick={() => speak(latest.broadcast)}>Repeat call</button>}
          <button onClick={() => { setDeliveries([]); setCurrent(null); }}>New match</button>
        </div>
      </header>

      {scoreGrid}

      <div className={`mc-remote-toggle${showRemote ? " open" : ""}`}>
        <button onClick={() => setShowRemote((v) => !v)} aria-expanded={showRemote}>
          {showRemote ? "Hide phone camera remote" : "📱 Use a phone as the camera (optional)"}
        </button>
      </div>
      {showRemote && (
        <RemoteDock code={remoteCodeValue} onClip={onPhoneClip}
          onRemoteStatus={(state) => setRemoteState(state)} onNewCode={newRemoteRoom} />
      )}

      {labBlock}

      <div className="mc-grid">
        <section className="mc-left">
          {!src || camOpen ? (
            <div className="mc-inputs">
              {!camOpen && (
                <label className="mc-drop">
                  <input type="file" accept="video/*" onChange={onFile} hidden />
                  <b>Drop a cricket video, or click to choose</b>
                  <span>Best: one ball, steady camera, full pitch visible.</span>
                </label>
              )}
              {!camOpen ? (
                <div className="mc-cam">
                  <button onClick={startCamera} disabled={cameraState === "starting"}>
                    {cameraState === "starting" ? "Opening camera…" : "Open camera"}
                  </button>
                  <label>Seconds per ball
                    <input type="number" min="1" max="15" value={recordSecs}
                      onChange={(e) => setRecordSecs(Math.max(1, Math.min(15, +e.target.value || 4)))} />
                  </label>
                  {camError && <p className="mc-warn">{camError}</p>}
                </div>
              ) : liveCamera}
              {camOpen && src && <div className="mc-cam-result">{clipPlayer}{analysisState}</div>}
              <div className="mc-bar">{runSettingsBar}</div>
              <p className="mc-note">{venueTip}</p>
              <details className="mcx-settings">
                <summary>Recording guide (for better analysis)</summary>
                <ul className="mc-note" style={{ margin: "8px 0 0", paddingLeft: 18, lineHeight: 1.5 }}>
                  <li>Behind bowler: best for ball speed, line, length, bounce and swing.</li>
                  <li>Behind batter: best for shot direction, launch and wagon wheel.</li>
                  <li>Keep both stumps visible and hold phone steady (no zoom/pan during ball).</li>
                  <li>Record from release to bounce/contact; for batting include landing/first bounce.</li>
                </ul>
              </details>
              {calcToggle}
              {calcBlock}
            </div>
          ) : (
            <>
              {clipPlayer}
              <div className="mc-bar">
                <button onClick={replay}>▶ Replay ball</button>
                <button onClick={() => videoRef.current?.pause()}>❚❚ Pause</button>
                <button onClick={() => { setSrc(null); setReady(false); }}>Change source</button>
                <label>FPS <select value={fps} onChange={(e) => setFps(+e.target.value)}>
                  {[24, 30, 60, 120, 240].map((f) => <option key={f}>{f}</option>)}
                </select></label>
                <label>Camera <select value={cameraEnd} onChange={(e) => setCameraEnd(e.target.value)}>
                  <option value="front">In front of batter (fixed)</option>
                <option value="auto">Auto-detect end</option>
                  <option value="bowler">Behind bowler</option>
                  <option value="batter">Behind batter</option>
                </select></label>
                <label>Engine <select value={engine} onChange={(e) => setEngine(e.target.value)}>
                  <option value="auto">Python if running</option>
                  <option value="browser">Browser only</option>
                </select></label>
                <label>Batting hand <select value={hand} onChange={(e) => setHand(e.target.value)}>
                  <option value="right">Right</option><option value="left">Left</option>
                </select></label>
                <label>Scope <select value={pitchLen} onChange={(e) => setPitchLen(+e.target.value)}>
                  {[20.12, 22, 24].map((n) => <option key={n} value={n}>{n} m</option>)}
                </select></label>
                <label>Boundary <select value={rope} onChange={(e) => setRope(+e.target.value)}>
                  {[55, 60, 65, 70, 75].map((n) => <option key={n} value={n}>{n} m</option>)}
                </select></label>
              </div>
              {analysisState}
              {!busy && stumpBlock("clip")}
            </>
          )}
        </section>

        <aside className="mc-right">
          <h2>Last delivery</h2>
          {latest ? (
            <>
              <div className="mc-last">
                <div className="mc-big">{latest.dot ? "DOT" : latest.runs}<small>{latest.dot ? " ball" : " runs"}</small></div>
                <div className="mc-tags">
                  <span className="mc-side-tag">{latest.side === "batting" ? "BAT" : "BOWL"}</span>
                  <span>{latest.speed ? `${latest.speed} km/h ${latest.side === "batting" ? "exit" : ""}` : "–"}</span>
                  {latest.side === "bowling" ? (
                    <>
                      <span>{latest.lengthZone} · {fmt(latest.lengthM, 1)} m</span>
                      <span>{latest.line}</span>
                      <span>{latest.movement}</span>
                    </>
                  ) : (
                    <span>{latest.carry ? `${latest.carry} m carry` : "no carry"}</span>
                  )}
                  <span>{latest.shot}</span>
                  {latest.power != null && <span className="mc-power">POWER {latest.power} · {latest.quality}</span>}
                </div>
              </div>
              <p className="mc-commentary"><span className="mc-live">LIVE</span>{latest.broadcast || broadcastCall(latest)}</p>
              <p className="mc-note">{latest.runDetail?.reason || (latest.dot ? "No bat contact" : "Manual run correction")}
                <br />Analysed in {latest.ms} ms{latest.pace?.method ? ` · pace ${latest.pace.method} over ${fmt(latest.pace.dist, 1)} m in ${fmt(latest.pace.dt, 2)} s` : ""}</p>
              <h2>Broadcast checks</h2>
              <BroadcastChecks key={`bc-${selected?.id}`} result={checksFor(selected)} engine={selected?.engine} defaultOpen />
              <h2>Correct the call</h2>
              {correction}
              {handFix(selected)}
              <h2>Full analysis · ball {labelOf.get(selected?.id) || deliveries.length}{selected?.id !== latest?.id ? " (selected)" : ""}</h2>
              {selected?.id !== latest?.id && <button className="mc-linkbtn" onClick={() => setSelId(null)}>Back to latest ball</button>}
              {gameFor(selected)}
              {projectionFor(selected)}
              <DeliveryInsight key={selected?.id} ball={selected} hand={selected?.hand || hand} />
            </>
          ) : <p className="mc-note">Record or drop a ball. Speed, line, length, shot impact and dot balls are logged automatically.</p>}

          <h2>Over summary</h2>
          {oversBlock}
          {lastOverNote}

          <h2>Deliveries</h2>
          <div className="mc-table-wrap">
            <table className="mc-table">
              <thead><tr><th>Ball</th><th>Runs</th><th>Ex</th><th>Side</th><th>Speed</th><th>Length</th><th>Line</th><th>Shot</th><th>Power</th><th>ms</th></tr></thead>
              <tbody>{[...deliveries].reverse().map((d, i) => (
                <tr key={d.id} className={`${d.dot ? "dot" : ""}${selected?.id === d.id ? " sel" : ""}`}
                  onClick={() => openBall(d.id)} title="Show this ball's analysis and 3D view">
                  <td>{labelOf.get(d.id) || deliveries.length - i}</td>
                  <td><b>{d.runs === -1 ? "W" : d.runs}</b></td>
                  <td>{d.extraType ? d.extraType : "–"}</td>
                  <td>{d.side === "batting" ? "BAT" : "BOWL"}</td>
                  <td>{d.speed ?? "–"}</td>
                  <td>{d.lengthZone}</td>
                  <td>{d.line}</td>
                  <td>{d.shot}</td>
                  <td>{d.power ?? "–"}</td>
                  <td>{d.ms}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </aside>
      </div>

      {latest && (
        <section className="mc-below">
          {mapBlock}
          <div className="mc-tracking">
            <h2>Ball tracking · Hawk-Eye, beehive &amp; shot tracker</h2>
            {trackingBlock}
          </div>
          <div className="mc-tracking">
            <h2>Batting analytics · wagon wheel, pitch map, beehive, bat speed &amp; swing</h2>
            {battingBlock}
          </div>
          {analysisBlock}
        </section>
      )}
    </div>
  );
}

/** Top-down pitch with every recorded bounce point. */
function BounceHeat({ deliveries }) {
  const CX = 150, Y0 = 470, S = 22;
  const px = (x) => CX + x * S;
  const py = (z) => Y0 - Math.max(0, Math.min(PITCH_M, z)) * S;
  const pts = deliveries.filter((d) => d.bounce);
  return (
    <svg viewBox="0 0 300 520" className="mc-heat" role="img" aria-label="All bounce points on the pitch">
      <rect x={px(-1.524)} y={py(PITCH_M)} width={3.048 * S} height={PITCH_M * S} fill="#c9a97a" stroke="#eaf2f7" />
      {[0, 1.22, PITCH_M - 1.22, PITCH_M].map((z) => (
        <line key={z} x1={px(-1.524)} x2={px(1.524)} y1={py(z)} y2={py(z)} stroke="#fff" strokeOpacity=".8" />
      ))}
      {pts.map((d, i) => (
        <circle key={d.id ?? i} cx={px(d.bounce.xr)} cy={py(d.bounce.z)} r="6"
          fill={d.dot ? "#5da9e9" : d.runs >= 4 ? "#e5383b" : "#7bd389"} stroke="#fff" strokeWidth="1.5">
          <title>{`Ball ${i + 1}: ${d.lengthZone}, ${d.line}, ${d.runs} runs`}</title>
        </circle>
      ))}
      <text x={px(1.524) + 6} y="490" className="mc-heat-label">OFF</text>
      <text x={px(-1.524) - 6} y="490" textAnchor="end" className="mc-heat-label">LEG</text>
      <text x="150" y="512" textAnchor="middle" className="mc-heat-label">BATTER · {pts.length} BOUNCES</text>
    </svg>
  );
}
