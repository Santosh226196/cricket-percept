import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { PITCH_M, focalFromFov } from "../lib/cricketMath";
import { scanVideo } from "../lib/scanVideo";
import { mergePoseSwingResult, scanBatterPose } from "../lib/poseLandmarker.js";
import { tacticalAnalysis } from "../lib/analytics";
import { broadcastCall, lastOverAnalysis, matchStats, oversWithBalls, rescore, runInput } from "../lib/match";
import { compactTrack, fixReversedShot, view3D } from "../lib/track3d";
import { heightBand } from "../lib/batterMotion";
import { broadcastChecks, clipKey, switchBallHand } from "../lib/broadcast";
import { judgeBall } from "../lib/judgeBall";
import { createOverSession } from "../lib/overSession";
import { analyseOverBall, ballByHand, logInOrder, overBallKey } from "../lib/overBall";
import OverPanel from "./OverPanel";
import ReportNav from "./ReportNav";
import RemoteDock, { usePhoneLink } from "./RemoteDock";
import { tabCode } from "../lib/phoneLink";
import { FIELD_PRESETS, START_FIELD, GROUNDS } from "../lib/field";
import { analyseClipWithFallback, canPlayVideo, convertVideoForPlayback, detectPoseOnServer, fetchStoredClip, predictShotOnServer, serverEngineInfo, storedClip, uploadVideo, videoSeconds } from "../lib/serverEngine";
import { CAMERA_REQUEST, cameraProblem, cameraQuality, makeRecorder, realDuration } from "../lib/cameraRecorder";
import { analysisCacheKey, clipCacheGet, clipCacheSet, hashBlob } from "../lib/analysisCache";
import { issue } from "../lib/trackGuard";
import { analyseClipTracks } from "../lib/clipAnalysis";
import { canonicalResult } from "../lib/canonical";
import { readSavedBalls, scoreByHand } from "../lib/clipEvents";
import { clipSegmentsFromTracks, deliverySegments } from "../lib/clipSegments";
import BroadcastChecks from "./BroadcastChecks";
import CameraGuide from "./CameraGuide";
import { ballsFromDeliveries, toDelivery } from "../lib/liveBall";
import WagonField from "./WagonField";
import ShotReport from "./ShotReport";
import BallReport from "./BallReport";
import { logKeeper } from "../lib/matchLog";
import DeliveryInsight from "./DeliveryInsight";
import { inningsSummary } from "../lib/matchGraphs";
import { uploadSample } from "../lib/training";
import { tabKeys } from "../lib/tabKeys";
import { fuseShot, shotWindow, SHOT_LABELS } from "../lib/shotFusion";
import { shotByLabel, shotFamilies } from "../lib/shotCatalog";
import { nameShot } from "../lib/battingCharts";
import VisionOverlay from "./VisionOverlay";
import { useDashboardTab } from "./VelodromeShell";

// Read when their tab is opened, so the first page is there sooner.
const MatchGraphs = lazy(() => import("./MatchGraphs"));
const BattingCharts = lazy(() => import("./BattingCharts"));
const BallTracking = lazy(() => import("./BallTracking"));
const LiveAnalyticsPanel = lazy(() => import("./LiveAnalyticsPanel"));
const TrainModel = lazy(() => import("./TrainModel"));
const Field3D = lazy(() => import("./Field3D"));
const Wagon3D = lazy(() => import("./Wagon3D"));
const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");

const LOG_KEY = "cricket-match-log";
const loadLog = () => {
  try {
    const log = JSON.parse(localStorage.getItem(LOG_KEY) || "[]");
    // Older balls may have been logged with the camera end reversed (bat
    // contact placed at the bowler's end); turn those shots the right way round.
    return Array.isArray(log) ? log.map((d) => fixReversedShot(d)) : [];
  }
  catch { return []; }
};

const COMPACT_QUERY = "(max-width: 1024px), (pointer: coarse)";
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
const ANALYSIS_WINDOW_SECONDS = 20;
/** Longer than this can hold more than one ball: the engine looks for all of them. */
const OVER_SECONDS = 9;
const MAX_OVER_SECONDS = 15 * 60;
const FIELD_KEY = "cricket-field";
const savedField = () => { try { const k = localStorage.getItem(FIELD_KEY); return FIELD_PRESETS[k] ? k : START_FIELD; } catch { return START_FIELD; } };
const GROUND_KEY = "cricket-ground";
const savedGround = () => { try { const m = +localStorage.getItem(GROUND_KEY); return GROUNDS.some((g) => g.m === m) ? m : null; } catch { return null; } };
const isVideoFile = (f) => !!f && ((f.type || "").startsWith("video/") || VIDEO_EXT.test(f.name || ""));
const fmtClipTime = (seconds) => {
  const minutes = Math.floor(seconds / 60);
  return `${String(minutes).padStart(2, "0")}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;
};
/** Clock label from milliseconds (holds/candidate rows store ms). */
const fmtClock = (ms) => fmtClipTime((Number(ms) || 0) / 1000);
/** Remove duplicate warnings by id/label/detail (stable order). */
const uniqueIssues = (items) => [...new Map((items || []).filter(Boolean)
  .map((w) => [`${w.id || ""}|${w.label || ""}|${w.detail || ""}`, w])).values()];
/** Live in-page camera only works on https / localhost; native capture works everywhere. */
/** The https copy of this page (httpsForPhones.js), when this one may not use the camera. */
const secureLink = () => {
  if (typeof window === "undefined" || window.isSecureContext || typeof __HTTPS_PORT__ === "undefined" || __HTTPS_PORT__ === "off") return null;
  return /^[\d.]+$/.test(window.location.hostname) ? `https://${window.location.hostname}:${__HTTPS_PORT__}/` : null;
};
const liveCameraAvailable = () => typeof window !== "undefined" && window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;

/** Live-match style ball-by-ball analysis, including dot balls. */
const sideLabel = (side) => (side === "both" ? "Batting + bowling" : side === "bowling" ? "Bowling" : "Batting");

export default function MatchCentre() {
  const { tab: dashTab, setTab: setDashTab, engine: engineState, checkEngine } = useDashboardTab();
  const videoRef = useRef(null);
  const reviewEndRef = useRef(null);
  const camVideoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const convertedTriedRef = useRef(false);
  const straightAwayRef = useRef(false);
  const autoAnalyseRef = useRef(false);                  // filmed here: analyse without another tap
  const [fromCamera, setFromCamera] = useState(false);   // the open clip came from the live camera
  const [camInfo, setCamInfo] = useState(null);          // what the camera really gives
  const [keepGoing, setKeepGoing] = useState(false);     // net session: camera opens again after each result
  const [nextIn, setNextIn] = useState(null);
  const originalBlobRef = useRef(null);

  const compact = useCompact();
  const [heldBall, setHeldBall] = useState(null);       // last result that did not pass the checks (shown, never logged)
  const [src, setSrc] = useState(null);
  const [ready, setReady] = useState(false);
  const [analysisAttempt, setAnalysisAttempt] = useState(0);
  const [clipDuration, setClipDuration] = useState(0);
  const [analysisStart, setAnalysisStart] = useState(0);
  const [analysisEnd, setAnalysisEnd] = useState(0);
  const [clipSegments, setClipSegments] = useState([]);
  const queueRef = useRef([]);                           // deliveries still to analyse ("Analyse all")
  const [queueLeft, setQueueLeft] = useState(0);
  const analysisStartRef = useRef(0);
  const analysisEndRef = useRef(0);
  // Phones usually record 60 fps; the value only caps the sampling rate.
  const [fps, setFps] = useState(() => (isCompactNow() ? 60 : 30));
  const [tab, setTab] = useState(() => sessionStorage.getItem("cc-tab") || "graphs");              // match page: graphs | field | batting | tracking | balls | insights | lab
  useEffect(() => { sessionStorage.setItem("cc-tab", tab); }, [tab]);   // a reload stays on it
  const resultRef = useRef(null);
  const [selId, setSelId] = useState(null);              // ball opened from the per-ball list
  const [view3dMode, setView3dMode] = useState("auto");  // auto | bowler | batter
  const [hand, setHand] = useState("right");
  const handRef = useRef(hand);
  handRef.current = hand;
  const [handMode, setHandMode] = useState("auto");      // auto: read from the batter's stance | right | left
  const handModeRef = useRef(handMode);
  handModeRef.current = handMode;
  const chooseHand = (mode) => { setHandMode(mode); if (mode !== "auto") setHand(mode); };
  const [side, setSide] = useState("both");              // batting | bowling | both
  const [cam, setCam] = useState({ f: 1068, height: 1.6, tiltDeg: 5, z0: PITCH_M + 4, facing: -1 });
  // Clips are always filmed from the front (umpire / non-striker side, behind
  // the bowler). There is no back-camera mode: the analysis never flips ends.
  const cameraEnd = "bowler";
  const [engine, setEngine] = useState("auto");          // auto (Python when running) | browser
  const [engineUsed, setEngineUsed] = useState("");
  const [engineInfo, setEngineInfo] = useState(null);
  const [shotFixState, setShotFixState] = useState({ status: 'idle' });
  const [shotModel, setShotModel] = useState({ status: "idle" });
  const shotPreviewCtlRef = useRef(null);
  const shotAutoForRef = useRef(null);
  const [vision, setVision] = useState(null);
  const [visionStatus, setVisionStatus] = useState("idle");
  const srcBlobRef = useRef(null);
  const srcNameRef = useRef("");
  const [rope, setRope] = useState(() => savedGround() ?? GROUNDS[0].m);
  const [pitchLen, setPitchLen] = useState(PITCH_M);
  const [cameraState, setCameraState] = useState("off");
  const [recordSecs, setRecordSecs] = useState(6);
  const [autoGo, setAutoGo] = useState(true);            // guide: record by itself once green
  const [recordLeft, setRecordLeft] = useState(0);
  const [camError, setCamError] = useState("");
  const [busy, setBusy] = useState(false);
  const [pct, setPct] = useState(0);
  const [status, setStatus] = useState("idle");
  const [validation, setValidation] = useState("");
  const [analysisWarnings, setAnalysisWarnings] = useState([]);
  const [analysisRequested, setAnalysisRequested] = useState(false);
  const analysisRequestedRef = useRef(false);
  const previewCtlRef = useRef(null);
  const marksCtlRef = useRef(null);
  const [visionAttempt, setVisionAttempt] = useState(0);
  const [analysisMeta, setAnalysisMeta] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const settingsRef = useRef(null);
  const [current, setCurrent] = useState(null);        // full current delivery + path
  const [deliveries, setDeliveries] = useState(loadLog);
  const keeperRef = useRef(null);
  const [view, setView] = useState("field");            // field | wagon3d | 3d | bounce
  const [fieldKey, setFieldKey] = useState(savedField);
  const [powerplay, setPowerplay] = useState(false);
  const [voice, setVoice] = useState(true);
  const [over, setOver] = useState(null);                // state of an open over (lib/overSession.js)
  const overRef = useRef(null);                          // { session, file, takes }
  const [overPick, setOverPick] = useState(null);        // ball chosen in it; null follows the newest result
  const [recMode, setRecMode] = useState("over");        // live camera: whole over | one ball
  const [recTime, setRecTime] = useState(0);
  const deliveriesRef = useRef(deliveries);
  deliveriesRef.current = deliveries;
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
    try { (keeperRef.current ||= logKeeper(localStorage, LOG_KEY)).save(deliveries); } catch { /* disabled */ }
  }, [deliveries]);

  // The app can be open in two tabs: a ball scored in one appears in the other.
  useEffect(() => {
    const onStorage = (e) => {
      if (e.key !== LOG_KEY) return;
      try { setDeliveries((keeperRef.current ||= logKeeper(localStorage, LOG_KEY)).receive(e.newValue, fixReversedShot)); } catch { /* unreadable */ }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  useEffect(() => {
    let dead = false;
    serverEngineInfo().then((info) => {
      if (!dead) setEngineInfo(info);
    }).catch(() => {});
    fetch('/health').then((r) => r.ok ? r.json() : null).then((h) => {
      if (!dead && h) setEngineInfo((prev) => ({ ...(prev || {}), health: h, shotModel: h.shotModel || null }));
    }).catch(() => {});
    return () => { dead = true; };
  }, []);

  // Optional ML shot classification from the reference cricket-shot-classification model.
  useEffect(() => {
    const blob = originalBlobRef.current || srcBlobRef.current;
    const canRun = !!blob && !!current && !current.shotPrediction && (current.side === 'batting' || current.contact || current.partialSwingOnly);
    if (!canRun) return;
    const key = `${analysisMeta?.start ?? 0}-${analysisMeta?.end ?? 0}-${current.id || current.n || 'x'}`;
    let dead = false;
    setShotModel({ status: 'loading', key });
    // The model was trained on single-shot clips: give it the swing, not the
    // whole selection (contact − 1.0 s … + 0.8 s when the contact is known).
    const win = shotWindow(current, {
      start: Number.isFinite(analysisMeta?.start) ? analysisMeta.start : 0,
      end: Number.isFinite(analysisMeta?.end) ? analysisMeta.end : null,
    });
    const start = win.start, end = win.end;
    predictShotOnServer(blob, { startSeconds: start, endSeconds: end, timeoutMs: 120000 })
      .then((res) => {
        if (dead) return;
        if (res?.ok) {
          setShotModel({ status: 'ready', key, result: res });
          setCurrent((prev) => prev ? { ...prev, shotPrediction: res } : prev);
          setDeliveries((log) => log.map((d) => d.id === current.id ? { ...d, shotPrediction: res } : d));
        } else {
          setShotModel({ status: 'unavailable', key, reason: res?.reason || 'Shot model unavailable' });
        }
      })
      .catch((e) => {
        if (!dead) setShotModel({ status: 'unavailable', key, reason: e?.message || 'Shot model unavailable' });
      });
    return () => { dead = true; };
  }, [current?.id, current?.side, current?.contact, current?.partialSwingOnly, analysisMeta?.start, analysisMeta?.end]);

  // A shot correction belongs to one ball.
  useEffect(() => { setShotFixState({ status: 'idle' }); }, [current?.id, src]);

  // A manual shot classification belongs to one clip only.
  useEffect(() => () => { shotPreviewCtlRef.current?.abort(); marksCtlRef.current?.abort(); }, [src]);

  // Draw detections as soon as a clip loads. The full delivery analysis has its
  // own window, but the detected video should never be hidden behind it.
  useEffect(() => {
    if (!src) return undefined;
    // Detection is independent of the ball-tracking engine: even a browser
    // physics scan should still put the six cricket marks on the video.
    const blob = originalBlobRef.current || srcBlobRef.current;
    if (!blob) return undefined;
    // A video that is analysed at once gets its marks from that analysis. The preview
    // was thrown away then, after holding up the shot name and the real marks.
    if (autoAnalyseRef.current && visionAttempt === 0) return undefined;
    const video = videoRef.current;
    let cancelled = false;
    let started = false;
    const ctl = new AbortController();
    marksCtlRef.current?.abort();
    previewCtlRef.current = ctl;

    const start = () => {
      if (cancelled || started) return;
      const duration = Number(video?.duration);
      if (!Number.isFinite(duration) || duration <= 0) return;
      started = true;
      // A short dense preview at the start of the clip: 4-8 samples spread
      // over 20 s could not follow anything (marks a few seconds apart).
      const endSeconds = Math.max(0.5, Math.min(duration, 3));
      setVisionStatus("loading");
      detectPoseOnServer(blob, {
        signal: ctl.signal,
        startSeconds: 0,
        endSeconds,
        // A quick preview only needs enough frames to place boxes and bones on
        // the timeline; the full analysis pass uses the denser sample.
        maxFrames: Math.min(36, Math.max(6, Math.ceil(endSeconds * 12))),
        debug: typeof localStorage !== "undefined" && localStorage.getItem("visionDebug") === "1",
      }).then((res) => {
        // An automatic preview can be superseded by the analysis window's denser
        // pass. A preview the user explicitly asked for must always be applied.
        if (cancelled || (analysisRequestedRef.current && visionAttempt === 0)) return;
        if (res?.ok && Array.isArray(res.frames)) {
          setVision(res);
          setVisionStatus("ready");
        } else {
          setVision(res?.reason ? { reason: res.reason } : null);
          setVisionStatus("unavailable");
        }
      }).catch((e) => {
        if (cancelled || e?.name === "AbortError"
          || (analysisRequestedRef.current && visionAttempt === 0)) return;
        setVision({ reason: e?.message || "vision request failed" });
        setVisionStatus("unavailable");
      });
    };

    // Start immediately when metadata is already available; otherwise wait for it.
    if (video && Number.isFinite(video.duration) && video.duration > 0 && video.readyState >= 1) {
      start();
    }
    const onMeta = () => start();
    video?.addEventListener("loadedmetadata", onMeta);
    video?.addEventListener("loadeddata", onMeta);
    video?.addEventListener("durationchange", onMeta);
    return () => {
      cancelled = true;
      ctl.abort();
      video?.removeEventListener("loadedmetadata", onMeta);
      video?.removeEventListener("loadeddata", onMeta);
      video?.removeEventListener("durationchange", onMeta);
    };
  }, [src, visionAttempt]);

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
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError("Camera needs https or localhost in a supported browser.");
      return;
    }
    setCameraState("starting");
    // iPhone asks once for the motion sensor (used to check the phone is level).
    try { if (typeof DeviceMotionEvent !== "undefined" && DeviceMotionEvent.requestPermission) DeviceMotionEvent.requestPermission().catch(() => {}); } catch { /* not offered */ }
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia(CAMERA_REQUEST);
      setCamInfo(cameraQuality(streamRef.current));
      setCameraState("live");
    } catch (e) { setCameraState("error"); setCamError(cameraProblem(e)); }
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
    overRef.current?.session.close();
  }, []);

  /* ───────── an over: many balls in one video ───────── */
  const overVideos = () => overRef.current?.session.state.clips || [];
  const logBall = (ball) => setDeliveries((log) => logInOrder(log, { ...ball, track: compactTrack(ball), path: undefined, report: undefined, shotResult: undefined, runInput: runInput(ball.shotResult), bowlReport: undefined }, overVideos()));
  // Read through a ref: the session outlives renders, the settings may change meanwhile.
  const overBallRef = useRef(null);
  overBallRef.current = async (found, { signal }) => {
    const video = found.video;
    const logged = deliveriesRef.current.find((d) => d.clipKey === overBallKey(video, found));
    if (logged) return { kind: "known", ball: logged };      // the same video again never scores twice
    const verdict = await analyseOverBall(found, {
      video, handMode: handModeRef.current, hand: handRef.current, side, cam, cameraEnd, pitchLen, ropeM: rope, fieldKey, n: deliveriesRef.current.length + 1,
    }, { signal });
    if (signal.aborted) return verdict;
    if (verdict.stance && verdict.stance.hand !== handRef.current) { handRef.current = verdict.stance.hand; setHand(verdict.stance.hand); }
    if (verdict.kind !== "scored") return verdict;
    const { ball } = verdict;
    logBall(ball);
    if (overRef.current?.live) speak(ball.broadcast);
    if (ball.contact) {
      // The video model's opinion on the shot follows on its own; the next ball does not wait for it.
      const win = shotWindow(ball, { start: found.start, end: found.end });
      void predictShotOnServer(storedClip(found.clip), { signal, startSeconds: win.start, endSeconds: win.end })
        .then((res) => { if (res?.ok) setDeliveries((log) => log.map((d) => (d.id === ball.id ? { ...d, shotPrediction: res } : d))); }).catch(() => {});
    }
    return verdict;
  };
  const openOver = (name, extra = {}) => {
    overRef.current?.session.close();
    const session = createOverSession({ name, onChange: setOver, analyse: (...a) => overBallRef.current(...a) });
    overRef.current = { session, ...extra };
    setOverPick(null); setCurrent(null); setHeldBall(null); setSelId(null); setValidation(""); setStatus("idle"); setSrc(null); setReady(false);
    setOver(session.state);
    return session;
  };
  const closeOver = () => {
    overRef.current?.session.close();
    overRef.current = null;
    setOver(null); setOverPick(null);
  };
  /** Every ball of a long file. False when the file turns out to be a single short ball. */
  const uploadOver = async (file, seconds) => {
    const session = openOver(file.name || "", { file });
    const stop = new AbortController();
    overRef.current.cancelUpload = stop;
    const mine = () => overRef.current?.session === session;
    const sent = await uploadVideo(file, { signal: stop.signal, onProgress: (share) => session.sending(Math.min(share, 0.99)) });
    if (!mine()) return true;                                // cancelled or replaced meanwhile
    if (sent.error) { session.fail(sent.error); return true; }
    if (!(seconds > OVER_SECONDS) && sent.seconds != null && sent.seconds <= OVER_SECONDS) { closeOver(); return false; }
    void session.search(sent.clip);
    return true;
  };

  /** Film without stopping: the engine finds and scores each ball while the over goes on. */
  const recordOver = async () => {
    const stream = streamRef.current;
    if (!stream || !window.MediaRecorder) { setCamError("Recording not supported here."); return; }
    if (cameraState !== "live") return;
    setCamError("");
    const rec = makeRecorder(stream);
    const session = openOver("Live over", { live: true });
    setCameraState("recording");
    let live;
    try { live = await session.record(rec.mimeType); }
    catch (e) { setCamError(e?.message || "The engine is not reachable."); closeOver(); setCameraState("live"); return; }
    recorderRef.current = rec;
    rec.ondataavailable = (e) => live.add(e.data);
    rec.onstop = () => {
      clearInterval(rec._ticker);
      rec._awake?.release?.().catch(() => {});
      stopCamera();
      void live.stop();
    };
    // A phone that dims its screen stops filming.
    navigator.wakeLock?.request("screen").then((lock) => { rec._awake = lock; }).catch(() => {});
    rec.start(1000);
    const t0 = Date.now();
    setRecTime(0);
    rec._ticker = setInterval(() => {
      const t = (Date.now() - t0) / 1000;
      setRecTime(t);
      if (t > MAX_OVER_SECONDS && rec.state !== "inactive") rec.stop();
    }, 250);
  };
  const finishOver = () => { if (recorderRef.current && recorderRef.current.state !== "inactive") recorderRef.current.stop(); };
  const startRecording = () => (recMode === "over" ? recordOver() : recordBall());

  /** The user's own result for a ball the video could not settle. */
  const scoreOverBall = (found, runs) => {
    const { session } = overRef.current;
    const ball = ballByHand(found, runs, { video: found.video, hand: handRef.current, side, n: deliveriesRef.current.length + 1 });
    setDeliveries((log) => logInOrder(log, ball, overVideos()));
    session.settle(found.key, ball);
  };

  /** One ball of the over in the full player, with player, bat and ball marks. */
  const openOverBall = async (ball) => {
    try {
      await loadVideoFile(await fetchStoredClip(ball.clip), { stored: ball });
    } catch (e) { setOver((o) => (o ? { ...o, error: e.message } : o)); }
  };

  const recordBall = () => {
    const stream = streamRef.current;
    if (!stream || !window.MediaRecorder) { setCamError("Recording not supported here."); return; }
    const rec = makeRecorder(stream);
    chunksRef.current = [];
    rec.ondataavailable = (e) => { if (e.data?.size) chunksRef.current.push(e.data); };
    rec.onstop = () => {
      clearInterval(rec._ticker);
      const blob = new Blob(chunksRef.current, { type: rec.mimeType || "video/webm" });
      stopCamera();
      setReady(false);
      setClipDuration(0);
      setClipSegments([]); queueRef.current = []; setQueueLeft(0);
      analysisRequestedRef.current = false;
      reviewEndRef.current = null;
      setAnalysisStart(0); analysisStartRef.current = 0;
      setAnalysisEnd(0); analysisEndRef.current = 0;
      setShotModel({ status: "idle" });
      setVision(null);
      setVisionStatus("idle");
      srcBlobRef.current = blob; originalBlobRef.current = null; srcNameRef.current = "";
      convertedTriedRef.current = false;
      setCurrent(null); setStatus("idle"); setValidation(""); setAnalysisRequested(false);
      setFromCamera(true); autoAnalyseRef.current = straightAwayRef.current = true;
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

  const loadVideoFile = async (f, { whole = false, stored = null } = {}) => {
    if (!f) return;
    setFromCamera(false);
    autoAnalyseRef.current = false;
    if (!isVideoFile(f)) {
      setStatus("invalid"); setValidation("That file is not a video. Record or choose a video clip.");
      return;
    }
    if (cameraState !== "off") stopCamera();
    // A long video goes to the ball finder: every ball in it gets its own result.
    if (!whole && !stored && engine !== "browser" && await serverEngineInfo()) {
      const seconds = await videoSeconds(f);
      if ((seconds == null || seconds > OVER_SECONDS) && await uploadOver(f, seconds)) return;
    }
    if (!stored) closeOver();
    setReady(false);
    setCurrent(null);
    setStatus("idle");
    setAnalysisAttempt(0);
    setAnalysisRequested(false);
    analysisRequestedRef.current = false;
    setAnalysisMeta(null);
    setAnalysisWarnings([]);
    setValidation("");
    setBusy(false);
    setEngineUsed("");
    setShotModel({ status: "idle" });
    setVision(null);
    setVisionStatus("idle");
    setClipDuration(0);
    setClipSegments([]); queueRef.current = []; setQueueLeft(0);
    reviewEndRef.current = null;
    setAnalysisStart(0); analysisStartRef.current = 0;
    setAnalysisEnd(0); analysisEndRef.current = 0;
    originalBlobRef.current = f;
    convertedTriedRef.current = false;
    srcNameRef.current = f.name || "";

    let usable = f;
    let converted = false;
    const name = (f.name || "").toLowerCase();
    const type = (f.type || "").toLowerCase();
    // MOV/HEVC/ProRes/MKV/AVI often can't play in browsers; convert proactively.
    // MP4/M4V may also be HEVC (common on Mac/iPhone) — those are handled by the
    // video onError fallback below if the browser can't decode them.
    const maybeNeedsConvert = /\.(mov|mkv|avi|3gp|3gpp|mts|m2ts|wmv)$/i.test(name)
      || type.includes("quicktime") || type === "application/octet-stream" || type === "";
    if (maybeNeedsConvert && !(await canPlayVideo(f))) {
      setValidation("Converting video for browser playback (ffmpeg)…");
      const res = await convertVideoForPlayback(f);
      if (res?.blob) {
        usable = res.blob;
        converted = true;
        convertedTriedRef.current = true;
        setValidation("Video converted for playback.");
      } else if (res?.reason) {
        // Keep original; browser may still play it (e.g. Safari). onError will retry.
        setValidation(`Could not convert video automatically (${res.reason}). Trying the original file…`);
      }
    } else {
      setValidation("");
    }

    srcBlobRef.current = usable;
    // A new video is analysed at once. A ball opened from an over already has its result.
    autoAnalyseRef.current = !whole && !stored;
    straightAwayRef.current = !whole;
    if (stored) {
      analysisStartRef.current = stored.start; analysisEndRef.current = stored.end;
      setAnalysisStart(stored.start); setAnalysisEnd(stored.end);
      const logged = deliveriesRef.current.find((d) => d.id === stored.result?.id);
      if (logged) { setCurrent({ ...stored.result, ...logged, path: stored.result.path, report: stored.result.report, shotResult: stored.result.shotResult, bowlReport: stored.result.bowlReport }); setStatus("done"); }
      else if (stored.result) { setHeldBall(stored.result); setStatus("invalid"); setValidation(`Analysis held (unreliable): ${stored.reason}.`); }
    }
    setSrc(URL.createObjectURL(usable));
    if (converted) setStatus("idle");
  };

  /** One video, or several at once: those become one list, in the order they were filmed. */
  // Clips from a paired phone wait until the ball or over on screen is finished.
  const [phoneOn, setPhoneOn] = useState(false);
  const [phoneCode, setPhoneCode] = useState(tabCode);
  const [phoneClips, setPhoneClips] = useState([]);
  const [phoneTaking, setPhoneTaking] = useState(false);
  const phone = usePhoneLink({ on: phoneOn, code: phoneCode, onClip: (file, meta) => setPhoneClips((q) => [...q, { file, meta }]) });
  const phoneFree = !busy && (over ? ["done", "failed"].includes(over.phase) : !src || ["done", "invalid"].includes(status)) && !["live", "recording"].includes(cameraState);
  useEffect(() => {
    if (!phoneFree || !phoneClips.length || phoneTaking) return;
    setPhoneTaking(true);
    const [{ file, meta }] = phoneClips;
    setPhoneClips((q) => q.slice(1));
    if (["batting", "bowling", "both"].includes(meta.side)) setSide(meta.side);
    if (["auto", "right", "left"].includes(meta.hand)) chooseHand(meta.hand);
    setFromCamera(false);
    setDashTab("analysis");
    void loadVideoFile(file).finally(() => setPhoneTaking(false));
  }, [phoneFree, phoneClips, phoneTaking]);

  const loadVideos = async (list) => {
    const files = [...(list || [])];
    if (files.length < 2) { await loadVideoFile(files[0]); return; }
    const videos = files.filter(isVideoFile).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));   // phones number their videos
    if (videos.length < 2 && videos[0]) { await loadVideoFile(videos[0]); return; }
    if (!videos.length || engine === "browser" || !(await serverEngineInfo())) {
      setStatus("invalid");
      setValidation(videos.length ? "Several videos at once need the engine. Start it with bash run-all.sh, or choose one video." : "Those files are not videos.");
      return;
    }
    if (cameraState !== "off") stopCamera();
    setFromCamera(false);
    const session = openOver(""), stop = new AbortController();
    overRef.current.cancelUpload = stop;
    await session.searchAll(videos, (file, onShare) => uploadVideo(file, { signal: stop.signal, onProgress: (share) => onShare(Math.min(share, 0.99)) }));
  };
  const onFile = (e) => {
    const files = [...(e.target.files || [])];
    e.target.value = "";                                  // allow picking / recording again
    void loadVideos(files);
  };

  const addManualBall = (ball) => {
    const row = toDelivery(ball, deliveries.length, { hand });
    setDeliveries((log) => [...log, row]);
    setCurrent(null);
  };

  const importBalls = (rows) => {
    setDeliveries((log) => readSavedBalls(rows || [], log, { hand }));
    setCurrent(null);
  };

  const clearBalls = () => {
    if (!deliveries.length) return;
    if (!window.confirm("Clear every delivery, score and wagon-wheel shot for this match?")) return;
    setDeliveries([]);
    setCurrent(null);
  };

  /* ───────── delivery analysis (runs when user clicks Analyze) ───────── */
  useEffect(() => {
    if (!src || !analysisRequested) return;
    analysisRequestedRef.current = true;
    const v = videoRef.current;
    const videoReady = !!(v && (v.readyState >= 1 || (Number.isFinite(v.duration) && v.duration > 0) || ready));
    if (!videoReady) {
      setStatus('idle');
      setValidation('Loading video metadata… press Analyse again in a moment if this does not start.');
      setBusy(false);
      setAnalysisRequested(false);
      analysisRequestedRef.current = false;
      return;
    }
    previewCtlRef.current?.abort();      // its marks would be replaced: the engine can stop now
    // Don't setReady here: changing deps would cleanup/abort the in-flight fetch.
    const ctl = new AbortController();
    let cancelled = false;
    setBusy(true); setPct(0); setStatus("scanning"); setValidation(""); setAnalysisWarnings([]); setCurrent(null); setHeldBall(null);
    const started = performance.now();

    const dur = videoRef.current?.duration;
    // Native camera clips can be longer than one ball: scan up to 20 s. Phones
    // decode slower, so play at 2x there to keep every frame of the flight.
    const rate = compact ? 2 : 4;
    // Recorded blobs often report no duration: scan the whole live clip, never a guessed 8 s.
    const startSeconds = Number.isFinite(dur) && dur > 0
      ? Math.max(0, Math.min(analysisStartRef.current, Math.max(0, dur)))
      : 0;
    const selectedEnd = Number.isFinite(dur) && dur > 0
      ? Math.max(startSeconds + 0.5, Math.min(analysisEndRef.current || (startSeconds + ANALYSIS_WINDOW_SECONDS), dur))
      : (startSeconds + Math.min(ANALYSIS_WINDOW_SECONDS, Math.max(8, recordSecs + 2)));
    const maxSeconds = Math.max(0.5, selectedEnd - startSeconds);
    const longRange = maxSeconds > 4.2;
    const fallbacks = [];
    if (longRange) setValidation(`Looking for the delivery in ${maxSeconds.toFixed(1)} s of video…`);
    setAnalysisMeta({ start: startSeconds, end: startSeconds + maxSeconds, requestedAt: new Date().toISOString() });

    // Unified vision pass: players, ball candidates and pose bones for the same
    // window the ball/shot analysis uses. This is independent of the physics
    // engine, so a browser ball scan still gets the six-class video overlay.
    const readVision = (visionStart, visionEnd) => {
      if (!srcBlobRef.current) return;
      // The marks come after the result, so they must outlive this analysis: tied to it,
      // they were cancelled as soon as the result was on screen and never appeared.
      marksCtlRef.current?.abort();
      const own = marksCtlRef.current = new AbortController();
      // Keep any preview already on the video; the overlay simply refreshes
      // when this analysis window's detection pass finishes.
      setVisionStatus("loading");
      detectPoseOnServer(originalBlobRef.current || srcBlobRef.current, {
        signal: own.signal,
        startSeconds: visionStart,
        endSeconds: visionEnd,
        // ~24 samples a second (capped at 120): the overlay follows the bat
        // swing and the ball. 8 a second left 7 unseen frames between samples
        // at 60 fps, so marks drifted off the players.
        maxFrames: Math.min(120, Math.max(24, Math.ceil((visionEnd - visionStart) * 24))),
        debug: typeof localStorage !== "undefined" && localStorage.getItem("visionDebug") === "1",
      }).then((res) => {
        if (own.signal.aborted) return;
        if (res?.ok && Array.isArray(res.frames)) {
          setVision(res);
          setVisionStatus("ready");
        } else {
          setVision(res?.reason ? { reason: res.reason } : null);
          setVisionStatus("unavailable");
        }
      }).catch((e) => {
        if (own.signal.aborted || e?.name === "AbortError") return;
        setVision({ reason: e?.message || "vision request failed" });
        setVisionStatus("unavailable");
      });
    };
    // A long selection waits until the delivery in it is known.
    if (!longRange) readVision(startSeconds, startSeconds + maxSeconds);

    // User-selected range is intentional; the UI already shows the exact analyzed range.
    const browserScan = () => scanVideo(videoRef.current, {
      fps, rate, maxSeconds, startSeconds,
      maxFrames: Math.ceil(maxSeconds * 75),
      timeoutMs: Math.round((maxSeconds / Math.max(1, rate)) * 1000 * 2.5) + 6000,
      signal: ctl.signal, onProgress: (p) => !cancelled && setPct(p),
    }).then((res) => {
      if (res?.stoppedEarly) fallbacks.push(issue("scan-stopped", "warn", "Scan stopped early", "The phone was too slow to read the whole clip; the end of the flight may be missing."));
      return res ? { ...res, engine: "browser" } : null;
    });

    // Try the Python engine first in auto mode; let the API report if it is unavailable.
    const getTrack = async () => {
      // Reuse the exact pixel track from an earlier upload of the same bytes,
      // so the same clip always gives the same report (no re-scan, no drift).
      // Only the browser's own scan waits for the fingerprint: the engine makes its own.
      const settings = { start: startSeconds, end: startSeconds + maxSeconds, cameraEnd, hand: handRef.current, side, mode: engine, cam };
      const keyed = hashBlob(srcBlobRef.current).catch(() => null).then((hash) => analysisCacheKey({ hash, ...settings }));
      const cachedTrack = engine === "browser" ? clipCacheGet(await keyed) : null;
      if (engine === "browser" && cachedTrack && !cancelled && analysisAttempt === 0) {
        setPct(1);
        for (const w of cachedTrack.warnings || []) fallbacks.push(issue(w.id, w.level || "warn", w.label, w.detail || ""));
        return { ...cachedTrack, engine: cachedTrack.engine || "cached" };
      }
      if (engine !== "browser") setPct(0.15);
      const endSeconds = startSeconds + maxSeconds;
      // The engine gets the file as filmed: the playback copy is re-compressed and
      // has lost the phone's lens details, which set the camera distance.
      const res = await analyseClipWithFallback(originalBlobRef.current || srcBlobRef.current, browserScan, {
        signal: ctl.signal,
        useServer: engine !== "browser",
        startSeconds,
        endSeconds,
        // Explicit ranges longer than ~20 s take proportionally longer on the
        // Python engine; do not abort a correct analysis at the 90 s default.
        timeoutMs: Math.max(240000, Math.round(maxSeconds * 5000) + 30000),
        cameraEnd,
        hand: handRef.current,
        side,
        shouldSupplement: (server) => {
          if (server.wicketOnly) return false;
          const video = videoRef.current;
          const candidate = analyseClipTracks({
            ...server,
            width: server.width || video?.videoWidth,
            height: server.height || video?.videoHeight,
          }, { cam, cameraEnd, lockEnd: true, side, hand: handRef.current, pitchLen, ropeM: rope, fieldKey });
          return !candidate.ok;
        },
      });
      if (res?.serverError) {
        fallbacks.push(issue("engine", "warn", "Python engine failed, browser scan used", `${String(res.serverError).replace(/\.+$/, "")}. Browser tracking samples fewer frames.`));
      }
      for (const w of res?.warnings || []) {
        fallbacks.push(issue(w.id, w.level || "warn", w.label || "Analysis warning", w.detail || ""));
      }
      if (res && !res.error) {
        void keyed.then((key) => clipCacheSet(key, res));
      }
      return res;
    };

    getTrack().then(async (res) => {
      if (cancelled) return;
      let ms = Math.round(performance.now() - started);
      const warningItems = [...fallbacks, ...(res?.warnings || []).map((w) => issue(w.id, w.level || "warn", w.label || "Analysis warning", w.detail || ""))];
      const uniqueWarnings = [...new Map(warningItems.map((w) => [`${w.id || ""}|${w.label}|${w.detail}`, w])).values()]
        .filter((w, _, arr) => !(w?.id === 'server-truncated' && arr.some((x) => x?.id === 'server-window')));
      setAnalysisWarnings(uniqueWarnings);
      // One delivery found in a long selection: it was analysed on its own.
      const only = longRange && res?.delivery ? deliverySegments({ deliveries: [res.delivery] })[0] : null;
      const rangeTooLong = longRange && !only;
      const from = only?.start ?? startSeconds, to = only?.end ?? startSeconds + maxSeconds;
      if (only) {
        analysisStartRef.current = from; analysisEndRef.current = to;
        setAnalysisStart(from); setAnalysisEnd(to); setValidation("");
        readVision(from, to);
      }
      const foundDeliveries = only ? [] : deliverySegments(res);
      const trackSegments = foundDeliveries.length ? foundDeliveries : res ? clipSegmentsFromTracks(res, { startSeconds, endSeconds: startSeconds + maxSeconds }) : [];
      // A long range on a distant ball often yields no dense web track, but the
      // engine still reports the delivery windows it saw. Use them so the
      // operator can pick one instead of getting an empty panel.
      const serverSegments = (res?.candidates || [])
        .map((c, i) => ({ id: `server-candidate-${i + 1}`, start: Number(c.start), end: Number(c.end), trackCount: 1, pointCount: Number(c.points?.length) || 0, source: c.source || "server" }))
        .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
        .filter((s) => !(Number.isFinite(startSeconds) && (s.start < startSeconds - 0.25 || s.end > startSeconds + maxSeconds + 0.25)));
      // The list of deliveries stays while each of them is analysed.
      setClipSegments((prev) => (!longRange && prev.some((q) => q.exact) ? prev : trackSegments.length ? trackSegments : serverSegments));
      if (rangeTooLong) {
        const many = foundDeliveries.length;
        const holdLabel = many ? `${many} deliveries found` : "Range too long: select one delivery";
        const warnings = uniqueIssues([...[...(res?.warnings || []), ...uniqueWarnings].filter((w) => !(many && w.id === "range-too-long")), ...(many ? [] : [issue("range-too-long", "warn", "Range too long: select one delivery", `Selected range is ${maxSeconds.toFixed(1)}s. Select a delivery window (about 2-4s) from the candidate list, then analyse that window.`)])]);
        setAnalysisWarnings(warnings);
        const selMs = Math.round(startSeconds * 1000);
        setAnalysisMeta({ start: startSeconds, end: startSeconds + maxSeconds, requestedAt: new Date().toISOString(), diagnostics: { ok: false, held: true, rangeTooLong: true, warnings, analysisWindow: res?.analysisWindow || { startSeconds, endSeconds: startSeconds + maxSeconds }, reason: holdLabel } });
        setCurrent({ id: crypto.randomUUID(), n: deliveries.length + 1, t: fmtClock(selMs), ms, untrusted: true, trustReason: holdLabel, rangeTooLong: true, shot: 'Select one delivery', contact: false, speed: null, carry: null, angleDeg: null, runs: 0, dot: false, broadcast: many ? `${many} deliveries found - choose one or analyse all` : `Range too long (${maxSeconds.toFixed(1)}s) - select one delivery`, lengthZone: '–', lengthM: null, line: '–', shotDir: '–' });
        setStatus('done');
        setValidation(many ? `${many} deliveries found in this video. Each one is analysed on its own.` : `Range too long (${maxSeconds.toFixed(1)}s): select one delivery (about 2-4s). Candidate windows are listed below; no single delivery was logged.`);
        setBusy(false); setAnalysisRequested(false);
        // Each of them is analysed on its own, one after the other, without another tap.
        if (many) { queueRef.current = foundDeliveries; setQueueLeft(many); }
        return;
      }
      if (!res) { setStatus("none"); setBusy(false); setAnalysisRequested(false); return; }
      // The Python engine measured the ball and explained why it is not one
      // delivery. That is a result, not an engine crash: keep the diagnosis and
      // do not pretend a coarser browser scan produced a better answer.
      if (res.engineDiagnostic) {
        setEngineUsed(res.engine || res.detector || "python");
        const diagnostics = {
          id: `diag-${Date.now()}`,
          ok: false,
          reason: res.reason,
          engine: res.engine || res.detector || "python",
          detector: res.detector || null,
          fps: res.fps ?? null,
          sampleFps: res.sampleFps ?? null,
          frames: res.frames ?? null,
          width: res.width ?? null,
          height: res.height ?? null,
          tracksFound: res.tracksFound ?? null,
          points: res.pts || [],
          players: res.players || null,
          analysisWindow: res.analysisWindow || { startSeconds, endSeconds: startSeconds + maxSeconds },
          warnings: uniqueWarnings,
          ms,
        };
        setAnalysisMeta({ start: startSeconds, end: startSeconds + maxSeconds, requestedAt: new Date().toISOString(), diagnostics });
        setCurrent(null);
        setSelId(null);
        setStatus("invalid");
        setValidation(`No delivery found — ${res.reason}`);
        setBusy(false); setAnalysisRequested(false);
        return;
      }
      if (res.error) {
        setEngineUsed(res.engine || res.detector || "browser");
        const diagnostics = {
          id: `diag-${Date.now()}`,
          ok: false,
          reason: res.error,
          engine: res.engine || res.detector || "unknown",
          detector: res.detector || null,
          fps: res.fps ?? null,
          sampleFps: res.sampleFps ?? null,
          frames: res.frames ?? null,
          width: res.width ?? null,
          height: res.height ?? null,
          tracksFound: res.tracksFound ?? null,
          scene: res.scene || null,
          scenes: res.scenes || null,
          cameraMotion: res.cameraMotion || null,
          wicket: res.wicket || null,
          players: res.players || null,
          analysisWindow: res.analysisWindow || { startSeconds, endSeconds: startSeconds + maxSeconds },
          warnings: uniqueWarnings,
          serverError: res.serverError || null,
          ms,
        };
        setAnalysisMeta({ start: startSeconds, end: startSeconds + maxSeconds, requestedAt: new Date().toISOString(), diagnostics });
        // Keep diagnostics visible; do not show as a valid delivery result.
        setCurrent(null);
        setSelId(null);
        setStatus("invalid");
        const timeoutLike = /longer than|timed out|timeout|not reachable/i.test(String(res.error || ''));
        setValidation(timeoutLike
          ? `Analysis cancelled/timed out — ${res.error}. Try a shorter 2-4s window (one delivery) and press Analyse again.`
          : `No delivery found — ${res.error}`);
        setBusy(false); setAnalysisRequested(false);
        return;
      }
      setEngineUsed(res.engine);
      const v = videoRef.current;
      if (res.players?.batter && !res.players.swing?.some((point) => point.src === "pose")) {
        try {
          const pose = await scanBatterPose(v, {
            batter: res.players.batter,
            startSeconds,
            endSeconds: startSeconds + maxSeconds,
            fps,
            signal: ctl.signal,
            onProgress: (progress) => !cancelled && setPct(0.82 + progress * 0.17),
          });
          res = mergePoseSwingResult(res, pose);
        } catch (error) {
          if (error?.name === "AbortError") return;
          const warning = issue("pose-unavailable", "warn", "Pose landmarks unavailable",
            `${error?.message || "MediaPipe could not initialize"}. Ball analysis continues without pose data.`);
          fallbacks.push(warning);
          uniqueWarnings.push(warning);
          setAnalysisWarnings(uniqueWarnings);
        }
      }
      if (cancelled) return;
      ms = Math.round(performance.now() - started);
      // Batter-motion-only: a delivery was not reliably tracked.
      if (res.partialSwingOnly) {
        const swingT = Number.isFinite(res.swingT) ? res.swingT : (res.players?.swingT ?? null);
        const swingLabel = res.players?.pose ? "Pose-derived bat path" : "Possible batter movement";
        setAnalysisMeta((m) => ({ ...(m || { start: startSeconds, end: startSeconds + maxSeconds, requestedAt: new Date().toISOString() }), start: startSeconds, end: startSeconds + maxSeconds, diagnostics: { ok: false, held: true, partialSwingOnly: true, engine: res.engine, detector: res.detector, fps: res.fps, sampleFps: res.sampleFps, frames: res.frames, width: res.width ?? null, height: res.height ?? null, tracksFound: res.tracksFound ?? null, analysisWindow: res.analysisWindow || { startSeconds, endSeconds: startSeconds + maxSeconds }, scene: res.scene || null, cameraMotion: res.cameraMotion || null, wicket: res.wicket || null, players: res.players || null, warnings: uniqueWarnings, ms, reason: res.reason || 'Ball not tracked', trustReason: res.reason || 'Ball not tracked', candidate: { swingT, pathPoints: (res.points || []).length || 0 } } }));
        setCurrent({
          id: Date.now(), n: deliveries.length + 1, side, hand, ms, engine: res.engine,
          partialSwingOnly: true, untrusted: true, trustReason: res.reason || 'Ball not tracked',
          runDetail: { reason: res.reason || 'Ball not tracked' },
          players: res.players || null, analysisWindow: res.analysisWindow || null,
          shot: swingLabel, contact: false, speed: null, carry: null, angleDeg: null, runs: 0, dot: false, broadcast: `${swingLabel} - not logged`,
          lengthZone: '–', lengthM: null, line: '–', shotDir: '–',
        });
        setSelId(null);
        // Show result card (swing/footwork) but do NOT log delivery.
        setStatus('done');
        setValidation(`${res.reason || 'Ball not tracked'} ${swingLabel} is only an estimate; ball speed and direction are unavailable. Delivery not logged.`);
        setBusy(false); setAnalysisRequested(false);
        return;
      }
      // The same checks as for a ball out of a long video (lib/judgeBall.js).
      const verdict = judgeBall(res, {
        handMode: handModeRef.current, hand: handRef.current, side, cam, cameraEnd, pitchLen, ropeM: rope, fieldKey,
        n: deliveries.length + 1, ms, clipKey: clipKey(srcBlobRef.current, dur, from, to),
        width: v?.videoWidth, height: v?.videoHeight, fallbacks, warnings: uniqueWarnings,
        isDuplicate: (key) => deliveries.some((d) => d.clipKey === key), window: [startSeconds, startSeconds + maxSeconds],
      });
      if (verdict.stance.hand !== handRef.current) { handRef.current = verdict.stance.hand; setHand(verdict.stance.hand); }
      if (!verdict.ok) {
        setStatus("invalid"); setValidation(verdict.reason); setBusy(false); setAnalysisRequested(false);
        return;
      }
      const { ball, checks, confirmedContact, held: untrusted } = verdict;
      const suggested = (trackSegments.length ? trackSegments : serverSegments)[0];
      const suggestedHint = suggested ? ` Try "Use this window" (${fmtClipTime(suggested.start)}–${fmtClipTime(suggested.end)}) or set Start/End to that range.` : '';
      setAnalysisMeta((m) => ({ ...(m || { start: from, end: to, requestedAt: new Date().toISOString() }), start: from, end: to, diagnostics: { ok: !untrusted, held: untrusted, engine: ball.engine, detector: res.detector, fps: res.fps, sampleFps: res.sampleFps, frames: res.frames, width: res.width ?? null, height: res.height ?? null, tracksFound: res.tracksFound ?? null, analysisWindow: only ? { startSeconds: from, endSeconds: to } : res.analysisWindow || { startSeconds, endSeconds: startSeconds + maxSeconds }, scene: res.scene || null, cameraMotion: res.cameraMotion || null, wicket: res.wicket || null, players: res.players || null, warnings: uniqueWarnings, ms, trustReason: ball.trustReason || null, candidate: { shot: confirmedContact ? ball.shot : null, speed: ball.speed, carry: ball.carry, angleDeg: confirmedContact ? ball.angleDeg : null, pathPoints: ball.path?.length || 0 } } }));
      if (untrusted) {
        setHeldBall({ ...ball, untrusted: true });
        setCurrent(null);
        setSelId(null);
        setStatus("invalid");
        setValidation(`Analysis held (unreliable): ${ball.trustReason}.${suggestedHint} Camera must be fixed and ball clearly visible. Selected section was analysed, but result is not trustworthy.`);
        setBusy(false); setAnalysisRequested(false);
        analysisRequestedRef.current = false;
        return;
      }
      setCurrent(ball);
      setSelId(null);
      setView3dMode("auto");
      // Keep a small copy of the flight so the 3D ground can replay this ball later.
      logBall(ball);
      setStatus("done"); setBusy(false); setAnalysisRequested(false);
      analysisRequestedRef.current = false;
      const player = videoRef.current;
      if (player) {
        player.currentTime = from;
        player.play().catch(() => {});
      }
      // Numbers on hold are not read out on air; the runs still are.
      speak(checks.status === "hold" ? (ball.runs === -1 ? "Wicket" : `${ball.runs > 0 ? ball.runs : "No"} run${ball.runs === 1 ? "" : "s"}`) : ball.broadcast);
    }).catch((e) => {
      if (cancelled || e.name === "AbortError") return;
      setStatus("none"); setBusy(false); setAnalysisRequested(false);
      analysisRequestedRef.current = false;
    });
    return () => { cancelled = true; ctl.abort(); };
    // Run only when user clicks Analyze / Analyse again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, ready, analysisAttempt, analysisRequested]);

  // With an over open, every panel shows the chosen ball, or the newest one with a result.
  const overBalls = (over?.balls || []).map((b) => (b.result ? { ...b, result: deliveries.find((d) => d.id === b.result.id) || b.result } : b));
  const overBall = over && !src ? overBalls.find((b) => b.key === overPick) || overBalls.filter((b) => b.result).at(-1) || null : null;
  // A ball that was not scored has nothing to correct, so nothing else takes its place.
  const latestRaw = current || (overBall ? deliveries.find((d) => d.id === overBall.result?.id) || null : deliveries.length ? deliveries[deliveries.length - 1] : null);
  // Every panel reads the same canonical object (aliases normalised once).
  const latest = useMemo(() => canonicalResult(latestRaw), [latestRaw]);

  const setRuns = (runs) => {
    const source = current || latest;
    if (!source) return;
    // Correct only the ball being reviewed. After a HOLD there is no logged
    // ball: falling back to "last delivery" here used to overwrite the previous
    // delivery's score while the operator thought they were fixing the hold.
    const mark = (d) => (d.id === source.id ? scoreByHand(d, { runs }) : d);
    setCurrent(mark(source));
    setDeliveries((log) => log.map(mark));
  };

  // A new field scores every measured ball of the innings again, so the total and
  // the balls always belong to one field. Scores set by hand, wickets and extras stay.
  const scoreAll = (ropeM, key) => {
    setCurrent((c) => (c ? rescore(c, { ropeM, fieldKey: key }) : c));
    setDeliveries((log) => log.map((d) => rescore(d, { ropeM, fieldKey: key })));
  };
  const changeField = (key) => {
    setFieldKey(key);
    try { localStorage.setItem(FIELD_KEY, key); } catch { /* disabled */ }
    scoreAll(rope, key);
  };
  const changeGround = (m) => {
    setRope(m);
    try { localStorage.setItem(GROUND_KEY, String(m)); } catch { /* disabled */ }
    scoreAll(m, fieldKey);
  };
  // Balls saved before the ground size could be chosen were all scored on 65 m: once, score them again.
  // The same for a match scored before the field started with a whole bowling side.
  useEffect(() => {
    let chosen = null;
    try { chosen = localStorage.getItem(FIELD_KEY); } catch { /* disabled */ }
    if (savedGround() == null) changeGround(rope);
    if (!FIELD_PRESETS[chosen]) changeField(fieldKey);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const setExtra = (type) => {
    const source = current || latest;
    if (!source) return;
    const mark = (d) => (d.id === source.id ? scoreByHand(d, { type }) : d);
    setCurrent(mark(source));
    setDeliveries((log) => log.map(mark));
  };

  // A suggestion from the umpire card, for the ball the report shows.
  const applyCall = (source, type) => {
    if (!source) return;
    const mark = (d) => (d?.id === source.id ? scoreByHand(d, type === "W" ? { runs: -1, reason: "Given out by you" } : { type }) : d);
    setCurrent((c) => mark(c));
    setDeliveries((log) => log.map(mark));
  };

  const setReview = (id, status) => {
    const mark = (d) => (d && d.id === id ? { ...d, reviewStatus: status, reviewedAt: new Date().toISOString() } : d);
    setCurrent((c) => mark(c));
    setDeliveries((log) => log.map((d) => mark(d) || d));
  };

  const resetAnalysis = () => {
    closeOver();
    queueRef.current = []; setQueueLeft(0);
    shotPreviewCtlRef.current?.abort();
    shotPreviewCtlRef.current = null;
    shotAutoForRef.current = "";
    setBusy(false);
    setPct(0);
    setStatus("idle");
    setValidation("");
    setAnalysisWarnings([]);
    setAnalysisRequested(false);
    analysisRequestedRef.current = false;
    setAnalysisMeta(null);
    setCurrent(null);
    setSelId(null);
    setVision(null);
    setVisionStatus("idle");
    setShotModel({ status: "idle" });
    setVisionAttempt((n) => n + 1);
    setClipSegments([]); queueRef.current = []; setQueueLeft(0);
    setEngineUsed("");
    setAnalysisStart(0);
    setAnalysisEnd(0);
    analysisStartRef.current = 0;
    analysisEndRef.current = 0;
    reviewEndRef.current = null;
    if (src) {
      URL.revokeObjectURL(src);
      setSrc(null);
    }
    srcBlobRef.current = null; originalBlobRef.current = null;
    setReady(false);
    setClipDuration(0);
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
  const selectedRaw = (selId && (current?.id === selId ? current : deliveries.find((d) => d.id === selId))) || latestRaw;
  const selected = useMemo(() => canonicalResult(selectedRaw), [selectedRaw]);
  const scene3d = useMemo(() => view3D(selected, { hand: selected?.hand || hand, want: view3dMode }), [selected, hand, view3dMode]);
  const anyBounce = deliveries.some((d) => d.bounce);
  const openBall = (id, nextTab) => { setSelId(id); setView3dMode("auto"); if (nextTab) setTab(nextTab); };

  /** Correct one ball's batter hand: re-run its analysis so every label follows. */
  const setBallHand = (id, nextHand) => {
    const src0 = current?.id === id ? current : deliveries.find((d) => d.id === id);
    if (!src0 || (src0.hand || "right") === nextHand) return;
    const res = switchBallHand(src0, nextHand, { pitchLen, ropeM: rope, fieldKey });
    if (!res) return;
    const next = res.ball;
    // The latest ball is the batter on strike now: the main RH/LH setting (and
    // the charts filtered by it) follows, so the corrected ball is not hidden.
    const isLatest = current?.id === id || deliveries[deliveries.length - 1]?.id === id;
    if (isLatest) setHand(nextHand);
    if (current?.id === id) setCurrent(next);
    setDeliveries((log) => log.map((d) => (d.id === id
      ? { ...next, track: res.how === "mirrored" ? d.track : compactTrack(next), path: undefined, report: undefined, shotResult: undefined, runInput: runInput(next.shotResult) || next.runInput, bowlReport: undefined }
      : d)));
  };
  // Charts are drawn for one batter hand at a time, so off/leg never mixes.
  // Charts get the same canonical object as the result card: one angle/carry
  // authority for the report, wagon wheel and batting charts alike.
  const handBalls = useMemo(() => deliveries
    .filter((d) => (d.hand || hand) === hand)
    .map((d) => canonicalResult(d)), [deliveries, hand]);
  const otherHand = deliveries.length - handBalls.length;
  const checksFor = (d) => broadcastChecks(d, { pitchLen, ropeM: rope,
    duplicate: Boolean(d?.clipKey) && deliveries.some((o) => o.id !== d.id && o.clipKey === d.clipKey) });
  const handNote = otherHand > 0 && (
    <p className="mc-note mc-handnote">Showing {handBalls.length} {hand === "left" ? "left" : "right"}-hand ball{handBalls.length === 1 ? "" : "s"}. {otherHand} {hand === "left" ? "right" : "left"}-hand ball{otherHand === 1 ? " is" : "s are"} hidden. Switch the batter to see them.</p>
  );
  const handFix = (d) => (
    <div className="mc-handfix">
      <span>Batter for this ball{d.handSource === "stance" ? " (read from stance)" : ""}</span>
      <div className="mc-seg mc-seg-sm" role="group" aria-label="Batter hand for this ball">
        {["right", "left"].map((h) => (
          <button key={h} type="button" className={(d.hand || "right") === h ? "on" : ""} aria-pressed={(d.hand || "right") === h}
            title={d.worlds?.length ? "Re-analyse this ball for this batter" : "Mirror off/leg labels for this batter"}
            onClick={() => setBallHand(d.id, h)}>{h === "right" ? "RH" : "LH"}</button>
        ))}
      </div>
    </div>
  );

  // On a phone the result is below the video: bring it into view once analysed.
  useEffect(() => {
    if (compact && (status === "done" || status === "invalid")) {
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [compact, status]);

  const visionReady = visionStatus === 'ready' && !!vision;
  const poseFrames = visionReady
    ? (vision.frames || []).filter((f) => (f.people || []).some((p) => (p.keypoints || []).length >= 17)).length
    : 0;
  const ballFrames = visionReady
    ? (vision.frames || []).filter((f) => (f.balls || []).length > 0).length
    : 0;
  const ballDetections = visionReady
    ? (vision.frames || []).reduce((n, f) => n + (f.balls || []).length, 0)
    : 0;
  const noDetections = visionReady && !vision.peopleSeen && !ballDetections && !poseFrames;
  const visionText = visionStatus === 'loading' ? 'Detecting…'
    : visionStatus === 'unavailable' ? 'Not available'
    : noDetections ? 'No detections in window'
    : visionReady ? `${vision.peopleSeen || 0} player${vision.peopleSeen === 1 ? '' : 's'} · ${poseFrames} bone frame${poseFrames === 1 ? '' : 's'}${ballDetections ? ` · ${ballDetections} ball point${ballDetections === 1 ? '' : 's'}` : ''}`
    : 'Run analysis';

  const runShotPreview = ({ startOverride, endOverride, key = 'preview' } = {}) => {
    const blob = srcBlobRef.current;
    if (!blob || shotModel.status === 'loading') return;
    shotPreviewCtlRef.current?.abort();
    const ctl = new AbortController();
    shotPreviewCtlRef.current = ctl;
    const rawDuration = Number.isFinite(videoRef.current?.duration) ? videoRef.current.duration : 20;
    const start = Number.isFinite(startOverride) ? Math.max(0, startOverride) : (Number(analysisStartRef.current) || 0);
    const end = Number.isFinite(endOverride)
      ? Math.max(start + 0.5, endOverride)
      : Math.max(start + 0.5, Math.min(rawDuration || 20, start + 20));
    const runKey = `${key}-${start}-${end}`;
    setShotModel({ status: 'loading', key: runKey });
    predictShotOnServer(blob, { signal: ctl.signal, startSeconds: start, endSeconds: end, timeoutMs: 120000 })
      .then((res) => {
        if (ctl.signal.aborted) return;
        if (res?.ok) setShotModel({ status: 'ready', key: runKey, result: res });
        else setShotModel({ status: 'unavailable', key: runKey, reason: res?.reason || 'shot model unavailable' });
      })
      .catch((e) => {
        if (e?.name === 'AbortError') return;
        setShotModel({ status: 'unavailable', key: runKey, reason: 'shot model not reachable' });
      });
  };

  // Match the reference shot classifier: once a clip can play, classify it
  // without making the user find a separate button first.
  useEffect(() => {
    if (!src || shotAutoForRef.current === src) return;
    const video = videoRef.current;
    const run = () => {
      if (!src || shotAutoForRef.current === src) return;
      // Analysed at once: the shot model then runs on the swing itself.
      if (straightAwayRef.current) { shotAutoForRef.current = src; return; }
      const duration = Number(video?.duration);
      const start = Number(analysisStartRef.current) || 0;
      const end = Number.isFinite(duration) && duration > 0
        ? Math.max(start + 0.5, Math.min(duration, start + 20))
        : 5;
      shotAutoForRef.current = src;
      runShotPreview({ key: "auto", startOverride: start, endOverride: end });
    };
    if (video && Number.isFinite(video.duration) && video.duration > 0 && video.readyState >= 1) {
      run();
      return undefined;
    }
    const onMeta = () => run();
    video?.addEventListener("loadedmetadata", onMeta);
    video?.addEventListener("loadeddata", onMeta);
    video?.addEventListener("durationchange", onMeta);
    return () => {
      video?.removeEventListener("loadedmetadata", onMeta);
      video?.removeEventListener("loadeddata", onMeta);
      video?.removeEventListener("durationchange", onMeta);
    };
  }, [src]);

  const runUnverified = Boolean(latest?.runUnverified || latest?.runDetail?.unverified);

  // One percentage for the shot: the match of the named shot, or the model's
  // own score when no direction was measured.
  const shotShare = (fused) => (fused.confirmed ? 'set by you' : `${(fused.detailed?.confidence ?? fused.confidence).toFixed(0)}%`);

  /* Chance of each score for the last shot, from its measurement error. */
  const runChances = (d) => {
    const probs = d?.contact && !d.untrusted && !d.runsCorrected && !d.runUnverified && !d.runDetail?.unverified ? d.runDetail?.probs : null;
    if (!probs?.length || d.runs === -1) return null;
    return (
      <div className="mc-shot-ml-top" aria-label="Chance of each score">
        {probs.filter((r) => r.p >= 0.05).map((r) => (
          <span key={r.runs} className="mc-shot-ml-chip">{r.runs === 0 ? 'Dot' : r.runs === 4 ? 'Four' : r.runs === 6 ? 'Six' : `${r.runs} run${r.runs === 1 ? '' : 's'}`} {Math.round(r.p * 100)}%</span>
        ))}
        {d.runDetail.catchChance >= 0.2 && <span className="mc-shot-ml-chip">Catching chance {Math.round(d.runDetail.catchChance * 100)}%</span>}
        <span className="mc-note">{d.runDetail.reason}</span>
      </div>
    );
  };

  const shotPredictionPanel = (ball) => {
    const pred = ball?.shotPrediction || (shotModel.status === 'ready' ? shotModel.result : null);
    const shotBall = ball || current || null;
    const modelTrusted = (pred?.model?.head || engineInfo?.health?.shotModel?.head) === 'custom';
    const fused = fuseShot(shotBall || {}, pred, { modelTrusted });
    const loading = shotModel.status === 'loading';
    const unavailable = shotModel.status === 'unavailable';
    const agreement = { agree: "The video model and the measured ball agree.", disagree: "The video model and the measured ball disagree, so the measured ball decides.",
      "model-only": "From the video model only. The ball was not measured.", "measured-only": "From the measured ball only." }[fused?.agreement];
    const m = fused?.measured;
    const facts = m ? [
      ["Direction", `${Math.abs(m.angle)}° ${m.angle >= 0 ? 'off' : 'leg'} side`],
      ["Launch", Number.isFinite(m.launch) ? `${Math.round(m.launch)}°` : null], ["Carry", Number.isFinite(m.carry) ? `${Math.round(m.carry)} m` : null],
      ["Contact height", Number.isFinite(m.contactH) ? `${m.contactH.toFixed(2)} m` : null], ["Footwork", m.foot ? `${m.foot[0].toUpperCase()}${m.foot.slice(1)} foot` : null],
    ].filter(([, v]) => v) : [];
    const bars = (rows) => (
      <ul className="av-bars">{rows.map(([label, p], i) => <li key={label} className={i ? "" : "is-top"}><span>{label}</span><i><em style={{ width: `${Math.max(1, Math.min(100, p))}%` }} /></i><b>{Math.round(p)}%</b></li>)}</ul>
    );
    const classes = Object.entries(pred?.probabilities || {}).map(([k, v]) => [k, Number(v) || 0]).sort((x, y) => y[1] - x[1]);
    return (
      <section id="ai-vision" className="av" aria-live="polite" aria-label="Shot recognition">
        {loading && !pred && <div className="va-busy"><i className="ov-spin" aria-hidden="true" /><p><b>Recognising the shot</b><span>The video model is watching the batter.</span></p></div>}
        <div className="av-grid">
          <div className="av-main">
            {fused ? (<>
              <p className="av-over">{fused.confirmed ? "Set by you" : "Best match"}</p>
              <h2>{fused.name}{!fused.confirmed && fused.detailed?.close && fused.detailed.alternatives[0] ? ` or ${fused.detailed.alternatives[0].label.toLowerCase()}` : ''}</h2>
              {agreement && !fused.confirmed && <p>{agreement}</p>}
              {!fused.confirmed && bars((fused.detailed
                ? [{ label: fused.detailed.label, p: fused.detailed.confidence }, ...fused.detailed.alternatives]
                : fused.ranked).slice(0, 4).map((r) => [r.label, r.p]))}
              {facts.length > 0 && <dl className="av-facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
              {fused.detailed && !fused.confirmed && <p className="mc-note">The share says how well the ball fits each shot. It is not a tested accuracy.{fused.detailed.missing.length ? ` Not measured here: ${fused.detailed.missing.join(', ')}.` : ''}</p>}
              {shotFix(shotBall, fused)}
            </>) : (<>
              <h2>No shot named yet</h2>
              <p>{unavailable ? `The shot model is not available: ${shotModel.reason || "start the engine with bash run-all.sh"}.` : ball ? "This ball has no measured shot: the batter missed it, or it was entered by hand." : "Analyse a ball and its shot is named here."}</p>
            </>)}
          </div>
          {pred && (
            <div className="av-side">
              <h3>What the video model saw</h3>
              <p>{modelTrusted ? "Your trained model." : "It watches the batter, not the ball, and knows 10 broad shots. Not yet tested on clips filmed from behind the bowler."}</p>
              {bars(classes.length ? classes.slice(0, 4) : (pred.top || []).map((t) => [t.label, Number(t.confidence) || 0]))}
              {classes.length > 4 && <details><summary>All {classes.length} shots it knows</summary>{bars(classes)}</details>}
            </div>
          )}
        </div>
        {visionStatus === 'unavailable' && <p className="mc-note">Players could not be marked. The ball figures are not affected.</p>}
        {noDetections && <p className="mc-note">No player or ball was found in this part of the video.</p>}
        {src && (
          <div className="mc-vision-actions">
            <button type="button" className="mc-vision-action" onClick={() => setVisionAttempt((n) => n + 1)} disabled={visionStatus === 'loading'}>{visionStatus === 'loading' ? 'Marking players…' : 'Mark players again'}</button>
            <button type="button" className="mc-vision-action" onClick={() => runShotPreview()} disabled={loading}>{loading ? 'Recognising…' : 'Recognise the shot again'}</button>
          </div>
        )}
      </section>
    );
  };

  /* Correct the shot. Shots the video model has a class for are also kept for
     training (Train model tab); the rest only rename the ball. */
  const saveShot = async (ball, label) => {
    const cls = shotByLabel(label)?.model || (SHOT_LABELS.includes(label) ? label : null);
    setShotFixState({ status: 'saving', label });
    if (ball?.id != null) {
      const rename = (d) => (d && d.id === ball.id ? nameShot({ ...d, shotConfirmed: label }) : d);
      setCurrent(rename);
      setHeldBall(rename);
      setDeliveries((log) => log.map(rename));
    }
    // Only the open clip can be added to training, never under an older ball's name.
    const blob = srcBlobRef.current;
    const open = Boolean(blob) && (ball?.id == null || ball.id === current?.id || ball.id === heldBall?.id);
    if (!cls || !open) { setShotFixState({ status: 'named', label, noClip: Boolean(cls) }); return; }
    const win = shotWindow(ball || {}, { start: analysisStartRef.current || 0, end: analysisEndRef.current || null });
    try {
      await uploadSample(blob, { label: cls, start: win.start, end: win.end || undefined, name: srcNameRef.current || 'Analysed clip', source: 'correction' });
      setShotFixState({ status: 'saved', label: cls });
    } catch (e) { setShotFixState({ status: 'error', label, reason: e.message }); }
  };
  const shotFixNote = {
    saving: "Saving…",
    named: `Ball named ${shotFixState.label}. ${shotFixState.noClip ? "Its clip is no longer open, so it" : "The video model has no class for this shot, so the clip"} was not added to training.`,
    saved: `Ball named. Clip saved for training as ${shotFixState.label}.`,
    error: `Ball named, but the clip was not saved for training: ${shotFixState.reason}`,
  }[shotFixState.status] || null;
  const shotFix = (ball, fused) => {
    if (!srcBlobRef.current) return null;
    const save = (label) => saveShot(ball, label);
    return (
      <div className="mc-shot-fix">
        <span>Right shot?</span>
        <button type="button" onClick={() => save(fused.name)} disabled={shotFixState.status === 'saving'}>Yes, save for training</button>
        <select value="" onChange={(e) => e.target.value && save(e.target.value)} aria-label="Correct the shot type and save for training">
          <option value="">No, it was…</option>
          {shotFamilies().map((g) => (
            <optgroup key={g.family} label={g.family}>
              {g.shots.map((s) => <option key={s.id} value={s.label}>{s.label}</option>)}
            </optgroup>
          ))}
        </select>
        {shotFixNote && <span className="mc-note">{shotFixNote}</span>}
      </div>
    );
  };

  /* ───────── shared building blocks ───────── */
  const cancelRecording = () => {
    clearInterval(recorderRef.current?._ticker);
    if (recorderRef.current?.state !== "inactive") { recorderRef.current.onstop = null; recorderRef.current.stop(); }
    setCameraState("live");
  };
  const replay = () => { const v = videoRef.current; if (v) { v.currentTime = 0; v.play().catch(() => {}); } };
  const reviewClipSegment = (segment) => {
    const player = videoRef.current;
    if (!player) return;
    reviewEndRef.current = segment.end;
    player.currentTime = segment.start;
    player.play().catch(() => { reviewEndRef.current = null; });
  };
  const camOpen = cameraState === "live" || cameraState === "recording";
  const filmingOver = cameraState === "recording" && !!over?.live;

  const keepGoingBox = (
    <label className="mc-keep"><input type="checkbox" checked={keepGoing} onChange={(e) => setKeepGoing(e.target.checked)} />
      Keep going: open the camera again after each result</label>
  );
  const nextBallBar = fromCamera && src && !busy && ["done", "invalid"].includes(status) && (
    <div className="mc-nextball">
      <button type="button" className="mc-go" onClick={() => { setSrc(null); setReady(false); setStatus("idle"); void startCamera(); }}>
        {nextIn ? `Next ball in ${nextIn} s` : "Film the next ball"}</button>
      {nextIn != null && <button type="button" onClick={() => setKeepGoing(false)}>Stay here</button>}
    </div>
  );

  const liveCamera = (
    <div className="mc-live">
      <CameraGuide videoRef={camVideoRef} active={cameraState === "live"}
        end="bowler"
        onGo={startRecording} autoStart={autoGo} onAutoStart={setAutoGo}>
        <video ref={camVideoRef} muted playsInline autoPlay />
        {cameraState === "recording" && <div className="cg-rec-dot" aria-hidden="true" />}
      </CameraGuide>
      <div className="mc-cam-bar">
        {filmingOver ? (
          <><span className="mc-rec">● REC {Math.floor(recTime / 60)}:{String(Math.floor(recTime % 60)).padStart(2, "0")}</span>
            <span className="mc-rec-count">{over.balls.length} of 6 balls found</span>
            <button className="go" onClick={finishOver}>Finish the over</button></>
        ) : cameraState === "recording" ? (
          <><span className="mc-rec">● REC {recordLeft.toFixed(1)}s</span>
            <button onClick={cancelRecording}>Cancel</button></>
        ) : (
          <><div className="mc-seg" role="group" aria-label="What to film">
              {[["over", "Whole over"], ["ball", "One ball"]].map(([m, label]) => <button key={m} type="button" className={recMode === m ? "on" : ""} aria-pressed={recMode === m} onClick={() => setRecMode(m)}>{label}</button>)}
            </div>
            <button className="go" onClick={startRecording}>● {recMode === "over" ? "Start the over" : `Record one ball (${recordSecs}s)`}</button>
            <button onClick={stopCamera}>Close camera</button></>
        )}
      </div>
      {camError && <p className="mc-warn" role="alert">{camError}</p>}
      {camInfo && <p className={camInfo.weak ? "mc-warn" : "mc-note"}>Camera: {camInfo.text}.{camInfo.weak ? ` ${camInfo.weak[0].toUpperCase()}${camInfo.weak.slice(1)}` : ""}</p>}
      {recMode === "over" ? !filmingOver && <p className="mc-note">Film all six balls without stopping. Each ball is found, cut out and scored while you keep filming.</p> : keepGoingBox}
    </div>
  );

  const overPanel = over && !src && (
    <OverPanel state={{ ...over, balls: overBalls }} picked={overBall?.key ?? null}
      onPick={(b) => setOverPick(b.key)} onRetry={(key) => overRef.current?.session.retry(key)} onScore={scoreOverBall}
      onClose={() => { overRef.current?.cancelUpload?.abort(); closeOver(); }} onOpenPlayer={openOverBall}
      onOpenWhole={overRef.current?.file ? () => { const { file } = overRef.current; closeOver(); void loadVideoFile(file, { whole: true }); } : null}>
      {camOpen && liveCamera}
    </OverPanel>
  );
  const backToOver = over && src && !busy && (
    <button type="button" className="mc-back" onClick={() => { setSrc(null); setReady(false); setCurrent(null); setStatus("idle"); setValidation(""); }}>← All balls</button>
  );

  const workingNow = busy && (
    <div className="va-busy" role="status">
      <i className="ov-spin" aria-hidden="true" />
      <p><b>{over ? "Analysing" : "Analysing this ball"}</b><span>{engineUsed === "browser" || engineState !== "on" ? "Reading the video in the browser" : "Usually 10 to 20 seconds. You can look at other pages meanwhile."}</span></p>
      {pct > 0 && pct < 1 && <div className="ov-bar"><i style={{ width: `${pct * 100}%` }} /></div>}
    </div>
  );
  const clipPlayer = src && (
    <VisionOverlay videoRef={videoRef} vision={vision} visionStatus={visionStatus} ballPath={current?.path || latest?.path || []} players={(current?.path ? current : latest?.path ? latest : null)?.players || heldBall?.players || null} crease={current?.crease || heldBall?.crease || null}>
    <video ref={videoRef} src={src} muted playsInline controls controlsList="nofullscreen nodownload noremoteplayback" disablePictureInPicture preload="auto" className="mc-video"
      onTimeUpdate={(event) => {
        const end = reviewEndRef.current;
        if (Number.isFinite(end) && event.currentTarget.currentTime >= end) {
          reviewEndRef.current = null;
          event.currentTarget.pause();
        }
      }}
      onPause={() => { reviewEndRef.current = null; }}
      onEnded={() => { reviewEndRef.current = null; }}
      onError={async () => {
        // Many MP4/MOV files use HEVC/ProRes which browsers can't decode.
        // If we haven't converted yet, transcode locally via ffmpeg and retry once.
        const original = originalBlobRef.current || srcBlobRef.current;
        if (!convertedTriedRef.current && original) {
          convertedTriedRef.current = true;
          setBusy(false);
          setStatus("idle");
          setValidation("Browser can't play this codec — converting to MP4 (H.264) for playback…");
          const res = await convertVideoForPlayback(original);
          if (res?.blob) {
            srcBlobRef.current = res.blob;
            setValidation("Video converted for playback.");
            setSrc((prev) => {
              if (prev) URL.revokeObjectURL(prev);
              return URL.createObjectURL(res.blob);
            });
            return;
          }
          setStatus("invalid");
          setValidation(res?.reason
            ? `This video can't be played in the browser and auto-conversion failed: ${res.reason}`
            : "This browser can't play that video. Record again, or convert to MP4 (H.264).");
          return;
        }
        setBusy(false);
        setStatus("invalid");
        setValidation("This browser can't play that video. Export it as MP4 (H.264/AAC) or record again with the camera.");
      }}
      onLoadedMetadata={async (e) => {
        const video = e.target;
        setCam((c) => ({ ...c, f: focalFromFov(video.videoWidth, video.videoHeight) }));
        const duration = (await realDuration(video)) || 0;
        if (videoRef.current !== video) return;            // closed meanwhile
        setReady(true);
        const start = Math.min(analysisStartRef.current || 0, Math.max(0, duration));
        const end = Math.min(duration || ANALYSIS_WINDOW_SECONDS, Math.max(start + 0.5, analysisEndRef.current || (start + Math.min(duration || ANALYSIS_WINDOW_SECONDS, ANALYSIS_WINDOW_SECONDS))));
        setClipDuration(duration);
        analysisStartRef.current = start;
        analysisEndRef.current = end;
        setAnalysisStart(start);
        setAnalysisEnd(end);
        if (autoAnalyseRef.current) {
          autoAnalyseRef.current = false;
          setAnalysisRequested(true);
          setAnalysisAttempt((n) => n + 1);
        }
      }}
      onLoadedData={() => {
        const v = videoRef.current;
        if (!v) return;
        if (Number.isFinite(v.duration) && v.duration > 0) setClipDuration(v.duration);
        if (Number.isFinite(v.duration)) setReady(true);
      }}
      onCanPlay={(e) => { if (Number.isFinite(e.target.duration)) setReady(true); }} />
    </VisionOverlay>
  );

  const analyzedWindow = analysisMeta?.diagnostics?.analysisWindow || analysisMeta?.analysisWindow || null;
  const selectionChangedSinceAnalysis = !!(analyzedWindow && (Math.abs((analyzedWindow.startSeconds ?? 0) - analysisStart) > 0.15 || Math.abs((analyzedWindow.endSeconds ?? 0) - (analysisEnd || 0)) > 0.15));
  const clipWindowControl = clipDuration > 0 && (
    <section className="mc-window" aria-label="Choose the delivery section">
      <div className="mc-window-grid">
        <label htmlFor="mc-analysis-start">
          <span>Start <b>{analysisStart.toFixed(1)} s</b></span>
          <input id="mc-analysis-start" type="range" min="0" max={Math.max(0, clipDuration)}
            step="0.1" value={analysisStart} disabled={busy}
            onChange={(event) => {
              const start = Math.min(Number(event.target.value), Math.max(0, (analysisEndRef.current || clipDuration) - 0.5));
              analysisStartRef.current = start;
              setAnalysisStart(start);
            }} />
        </label>
        <label htmlFor="mc-analysis-end">
          <span>End <b>{(analysisEnd || Math.min(clipDuration, analysisStart + ANALYSIS_WINDOW_SECONDS)).toFixed(1)} s</b></span>
          <input id="mc-analysis-end" type="range" min="0" max={Math.max(0, clipDuration)}
            step="0.1" value={analysisEnd || Math.min(clipDuration, analysisStart + ANALYSIS_WINDOW_SECONDS)} disabled={busy}
            onChange={(event) => {
              const end = Math.max(Number(event.target.value), Math.min(clipDuration || Number.MAX_SAFE_INTEGER, (analysisStartRef.current || 0) + 0.5));
              analysisEndRef.current = end;
              setAnalysisEnd(end);
            }} />
        </label>
      </div>
      <div className="mc-window-times">
        <label>Start (s)<input type="number" min="0" max={Math.max(0, clipDuration)} step="0.1" value={analysisStart.toFixed(1)}
          onChange={(e)=>{ const raw = Number(e.target.value); const maxStart = Math.max(0, (analysisEndRef.current || clipDuration || raw) - 0.5); const start=Math.max(0, Math.min(Number.isFinite(raw)?raw:0, maxStart)); analysisStartRef.current=start; setAnalysisStart(start); }} /></label>
        <label>End (s)<input type="number" min="0" max={Math.max(0, clipDuration)} step="0.1" value={(analysisEnd || 0).toFixed(1)}
          onChange={(e)=>{ const raw = Number(e.target.value); const minEnd=(analysisStartRef.current||0)+0.5; const maxEnd=clipDuration||Math.max(minEnd, raw||minEnd); const end=Math.max(minEnd, Math.min(Number.isFinite(raw)?raw:minEnd, maxEnd)); analysisEndRef.current=end; setAnalysisEnd(end); }} /></label>
        <button type="button" disabled={busy} onClick={() => {
          const start = analysisStartRef.current || 0;
          const end = Math.min(clipDuration || (start + ANALYSIS_WINDOW_SECONDS), start + ANALYSIS_WINDOW_SECONDS);
          analysisEndRef.current = end; setAnalysisEnd(end);
        }}>First 20 s</button>
        <button type="button" disabled={busy} onClick={() => {
          const d = clipDuration || videoRef.current?.duration || 0;
          analysisStartRef.current = 0; setAnalysisStart(0);
          analysisEndRef.current = d; setAnalysisEnd(d);
        }}>Whole clip</button>
      </div>

      <p>Move start and end around one delivery, from the release until the shot has gone. Selected: <b>{analysisStart.toFixed(1)}–{(analysisEnd || Math.min(clipDuration, analysisStart + ANALYSIS_WINDOW_SECONDS)).toFixed(1)} s</b>.</p>
      {selectionChangedSinceAnalysis && <p className="mc-note mc-note-warn">Selection changed after last analysis. Click <b>Analyse this section</b> to run <b>{analysisStart.toFixed(1)}–{(analysisEnd || 0).toFixed(1)} s</b> (last analysed: {Number(analyzedWindow.startSeconds).toFixed(1)}–{Number(analyzedWindow.endSeconds).toFixed(1)} s).</p>}
      {engineState === "off" && engine !== "browser" && !busy && (
        <div className="mc-engine-off" role="alert">
          <p><b>The engine is off, so expect a poor result.</b> Without it the browser reads far fewer frames and often loses the ball. Start it in a terminal with <code>bash run-service.sh</code>. This page notices by itself.</p>
          <button type="button" onClick={checkEngine}>Check again</button>
        </div>
      )}
      <button type="button" className="mc-go" disabled={busy || !src} onClick={() => {
        setCurrent(null);
        setValidation("");
        setAnalysisWarnings([]);
        setClipSegments([]); queueRef.current = []; setQueueLeft(0);
        setVision(null);
        setVisionStatus("idle");
        setStatus("idle");
        setAnalysisRequested(true);
        setAnalysisAttempt((attempt) => attempt + 1);
      }}>{busy ? "Analysing…" : !ready ? "Loading video…" : engineState === "off" && engine !== "browser" ? "Analyse without the engine" : "Analyse this section"}</button>
      {!analysisRequested && !busy && !latest && <p className="mc-note">Upload a video, set start/end around the <b>one shot/delivery</b>, then click <b>Analyse this section</b>.</p>}
    </section>
  );

  /** Analyse exactly this part of the video. */
  const analyseWindow = (start, end) => {
    analysisStartRef.current = start; analysisEndRef.current = end;
    setAnalysisStart(start); setAnalysisEnd(end);
    reviewClipSegment({ start, end });
    setCurrent(null);
    setValidation("");
    setAnalysisWarnings([]);
    setStatus("idle");
    setAnalysisRequested(true);
    setAnalysisAttempt((attempt) => attempt + 1);
  };
  const windowOf = (segment) => (segment.exact ? [segment.start, segment.end]
    : [Math.max(0, segment.start - 0.25), Math.min(clipDuration || segment.end + 0.25, segment.end + 0.25)]);
  const analyseAll = () => {
    const [first, ...rest] = clipSegments;
    queueRef.current = rest; setQueueLeft(rest.length);
    analyseWindow(...windowOf(first));
  };
  const nextInQueueRef = useRef(null);
  nextInQueueRef.current = () => {
    const [next, ...rest] = queueRef.current;
    queueRef.current = rest; setQueueLeft(rest.length);
    if (next) analyseWindow(...windowOf(next));
  };
  // "Analyse all": the next delivery starts once this one has its result.
  useEffect(() => {
    if (busy || analysisRequested || !queueRef.current.length || !["done", "invalid", "none"].includes(status)) return undefined;
    const id = setTimeout(() => nextInQueueRef.current?.(), 400);
    return () => clearTimeout(id);
  }, [busy, analysisRequested, status, queueLeft]);

  // Net session: once a filmed ball has its result, open the camera for the next one.
  useEffect(() => {
    if (!keepGoing || !fromCamera || !src || busy || analysisRequested || queueLeft || !["done", "invalid"].includes(status)) {
      setNextIn(null);
      return undefined;
    }
    let left = 8;
    setNextIn(left);
    const id = setInterval(() => {
      left -= 1;
      setNextIn(left);
      if (left > 0) return;
      clearInterval(id);
      setSrc(null); setReady(false); setStatus("idle");
      void startCamera();
    }, 1000);
    return () => clearInterval(id);
  }, [keepGoing, fromCamera, src, busy, analysisRequested, queueLeft, status]); // eslint-disable-line react-hooks/exhaustive-deps

  const exactSegments = clipSegments.some((segment) => segment.exact);
  // Rough guesses help only when nothing better was found, and one per moment is enough.
  const guesses = clipSegments.reduce((kept, g) => (kept.some((k) => Math.min(k.end, g.end) - Math.max(k.start, g.start) > 0.5 * (g.end - g.start)) ? kept : [...kept, g]), []);
  const shownSegments = exactSegments ? clipSegments : !busy && ["invalid", "none"].includes(status) ? guesses : [];
  const clipSegmentsPanel = shownSegments.length > 0 && (
    <section className="mc-segments" aria-label="Balls in this video">
      <h3>{exactSegments ? `${clipSegments.length} deliveries found` : shownSegments.length === 1 ? "Something moved like a ball here" : "Something moved like a ball at these times"}</h3>
      <p>{exactSegments ? "Each delivery is analysed and logged on its own." : "Play one to check. If it is the delivery, analyse just that part."}</p>
      {exactSegments && clipSegments.length > 1 && <button type="button" className="mc-segments-all" disabled={busy || queueLeft > 0} onClick={analyseAll}>Analyse all {clipSegments.length} deliveries</button>}
      <ol>
        {shownSegments.map((segment, index) => (
          <li key={segment.id}>
            <span><b>{segment.exact ? "Delivery" : "Moment"} {index + 1}</b><small>{segment.exact ? (segment.contactT != null ? `bat contact at ${fmtClipTime(segment.contactT)}` : "no bat contact seen") : "not confirmed"}</small></span>
            <time>{fmtClipTime(segment.start)}–{fmtClipTime(segment.end)}</time>
            <button type="button" onClick={() => reviewClipSegment(segment)} aria-label={`Play ${index + 1} from ${fmtClipTime(segment.start)}`}>
              Play
            </button>
            <button type="button" onClick={() => analyseWindow(...windowOf(segment))}>Analyse this part</button>
          </li>
        ))}
      </ol>
    </section>
  );

  const rangeTooLongState = !!(current?.rangeTooLong || (analysisWarnings || []).some((w) => w?.id === 'range-too-long'));
  const trackingFailed = (status === "none" || (status === "invalid" && /no delivery found|ball could not be followed/i.test(validation))) && !rangeTooLongState;
  const showCameraSettings = () => {
    setSettingsOpen(true);
    window.requestAnimationFrame(() => settingsRef.current?.scrollIntoView({ behavior: "smooth", block: "center" }));
  };
  const analysisSummary = (() => {
    // Only this clip's own ball: before or after a failed analysis the last logged ball is not it,
    // showing it under the new section read as "Cut shot · contact Yes".
    const d = busy ? null : current;
    const meta = analysisMeta;
    if (!busy && !d && !meta && !analysisRequested) return null;
    const windowText = meta ? `${meta.start.toFixed(1)}–${meta.end.toFixed(1)} s` : (Number.isFinite(analysisStart) ? `${analysisStart.toFixed(1)}–${(analysisEnd || analysisStart).toFixed(1)} s` : "—");
    const diag = meta?.diagnostics || null;
    const facts = [
      ["Part of the video", windowText], ["Read by", /^python/.test(engineUsed || d?.engine || "") ? "Python engine" : (engineUsed || d?.engine) ? "Browser" : null],
      ["Time taken", d?.ms ? `${(d.ms / 1000).toFixed(1)} s` : null], ["Ball positions", d?.path?.length || null],
      ["Batter found", Number.isFinite(d?.players?.batterConfidence) ? `${Math.round(d.players.batterConfidence * 100)}% sure${d.players.batterUnreliable ? ", low" : ""}` : null],
      ["Camera", d?.cameraMotion?.moving || diag?.cameraMotion?.moving ? "Moved during the ball" : null],
      ["Frames read", diag?.frames ? `${diag.frames}${diag.fps ? ` at ${Math.round(diag.fps)} a second` : ""}` : null],
      ["Picture", diag?.width ? `${diag.width} × ${diag.height}` : null],
    ].filter(([, v]) => v != null);
    if (busy) return null;
    return (
      <section className="va-how" aria-label="How this ball was read">
        {d && checksFor(d).status === "hold" && <p className="mc-warn">These figures are not reliable: the camera moved or the ball was hard to follow.</p>}
        {!d && diag && (
          <div className="va-why">
            <b>The ball could not be measured in this part of the video.</b>
            {(diag.trustReason || diag.reason) && <p>{diag.trustReason || diag.reason}</p>}
            {diag.cameraMotion?.moving && <p>The camera moved. Rest the phone on something so the picture stays still.</p>}
            <p>Move Start and End closely around the one delivery, then analyse again.</p>
          </div>
        )}
        {facts.length > 0 && (
          <details>
            <summary>How this was read</summary>
            <dl>{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
            {diag && <pre>{JSON.stringify(diag, null, 2)}</pre>}
          </details>
        )}
      </section>
    );
  })();

  const analysisState = (
    <>
      {trackingFailed && !busy && (
        <section className="mc-feedback" role="alert">
          <h3>We couldn’t follow the full delivery</h3>
          <p>{status === "invalid" ? validation : "No continuous ball track was detected in this clip."}</p>
          <p>Try one steady, uninterrupted video that shows the bowler’s release, the ball flight and the batter’s shot. If the camera was behind the batter, choose <b>Behind batter</b> under Camera &amp; ground settings.</p>
          <div className="mc-feedback-actions">
            {compact && <button onClick={showCameraSettings}>Camera &amp; ground settings</button>}
            <button onClick={() => { setAnalysisRequested(true); setAnalysisAttempt((attempt) => attempt + 1); }}>Analyse again</button>
          </div>
        </section>
      )}
      {status === "invalid" && !busy && !trackingFailed && <p className="mc-warn">{validation}</p>}
      {analysisWarnings.length > 0 && (
        <ul className="mc-response-warnings" aria-label="Analysis warnings">
          {analysisWarnings.map((warning, index) => {
            const isError = warning.level === "error";
            return (
              <li key={`${warning.id || "warning"}-${index}`} className={isError ? "error" : "warn"} role={isError ? "alert" : "status"}>
                <strong>{warning.label || "Analysis warning"}</strong>
                {warning.detail && <span>{warning.detail}</span>}
              </li>
            );
          })}
        </ul>
      )}
      {analysisSummary}
    </>
  );

  const recordingGuide = (
    <section className="va-guide" aria-label="Recording checklist">
      <h2>For a clear ball track</h2>
      <ul>
        <li><strong>Film from behind the bowler</strong>Umpire’s end, with both sets of stumps in view.</li>
        <li><strong>One ball or a whole over</strong>Keep filming: every ball in the video is found by itself.</li>
        <li><strong>Hold the camera still</strong>Upright or sideways, good light, 60 fps if your phone has it.</li>
      </ul>
    </section>
  );

  const sideSeg = (
    <div className="mc-seg" role="group" aria-label="What to analyse">
      <button type="button" className={side === "bowling" ? "on" : ""} aria-pressed={side === "bowling"} onClick={() => setSide("bowling")}>Bowling</button>
      <button type="button" className={side === "batting" ? "on" : ""} aria-pressed={side === "batting"} onClick={() => setSide("batting")}>Batting</button>
      <button type="button" className={side === "both" ? "on" : ""} aria-pressed={side === "both"} onClick={() => setSide("both")} title="Delivery (pace, length, line) and the shot (direction, runs) from the same ball">Both</button>
    </div>
  );

  const setupFlow = (
    <div className="va-setup">
      <div>
        <span>Analyse</span>
        {sideSeg}
      </div>
      <div>
        <span>Batter</span>
        <div className="mc-seg" role="group" aria-label="Batter handedness">
          {[["auto", "Auto"], ["right", "Right hand"], ["left", "Left hand"]].map(([m, label]) => (
            <button key={m} type="button" className={handMode === m ? "on" : ""} aria-pressed={handMode === m} onClick={() => chooseHand(m)}>{label}</button>
          ))}
        </div>
      </div>
      {handMode === "auto" && <p>Hand is read from the batter's stance. You can change it for any ball afterwards.</p>}
    </div>
  );

  const correction = latest && (
    <>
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

  const reviewBlock = (d) => d && (
    <div className="mc-review" aria-label="Training review">
      <p className="mc-note"><b>Model training review:</b> check this analysis. Approve only when data is correct.</p>
      <div className="mc-runs mc-review-actions">
        <button type="button" className={`approve${d.reviewStatus === "approved" ? " on" : ""}`} onClick={() => setReview(d.id, "approved")}>Approve</button>
        <button type="button" className={`reject${d.reviewStatus === "rejected" ? " on" : ""}`} onClick={() => setReview(d.id, "rejected")}>Reject</button>
        {d.reviewStatus && <button type="button" onClick={() => setReview(d.id, null)}>Clear review</button>}
        <button type="button" onClick={resetAnalysis}>Reset</button>
      </div>
      <p className="mc-note">
        {d.reviewStatus === "approved" ? "Approved for model training." : d.reviewStatus === "rejected" ? "Rejected. It is not used for training." : "Not reviewed yet."}
      </p>
    </div>
  );

  const lastOverNote = overDone && (
    <p className="mc-note">
      Last over: {lastOver.runs} run{lastOver.runs === 1 ? "" : "s"}, {lastOver.dots} dot{lastOver.dots === 1 ? "" : "s"}
      {lastOver.avgSwingCm != null ? `, avg swing ${lastOver.avgSwingCm} cm` : ""}
      {lastOver.avgSpeed ? `, avg speed ${lastOver.avgSpeed} km/h` : ""}.
    </p>
  );

  const mapBlock = latest && (
    <>
      <div className="mc-map-head">
        <div className="mc-seg">
          <button className={view === "field" ? "on" : ""} onClick={() => setView("field")}>Wagon</button>
          <button className={view === "wagon3d" ? "on" : ""} onClick={() => setView("wagon3d")}>3D wagon</button>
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
                report={scene3d.report} points={scene3d.points} ropeM={rope} fieldKey={fieldKey} hand={selected?.hand || hand}
                pathSource={scene3d.synthetic ? "Reconstructed estimate" : "Tracked from video · 3D estimate"}
                power={selected?.powerInfo} score={stats} runs={selected?.runs > 0 ? selected.runs : 0}
                deliveries={deliveries.filter((d) => (d.hand || hand) === (selected?.hand || hand))}
                batterMove={selected?.batterMove || null} ball={selected || null}
                hitHeight={selected?.angles?.bat?.contactHeightM ?? null}
                hitBand={selected?.angles?.bat?.contactBand || heightBand(selected?.angles?.bat?.contactHeightM)} />
            </Suspense>
          ) : <p className="mc-note">This ball has no tracked flight (entered by hand). Pick an analysed ball from the ball list to see it in 3D.</p>}
        </div>
      ) : view === "wagon3d" ? (
        <Suspense fallback={<p className="mc-note">Loading 3D wagon wheel…</p>}>
          <Wagon3D deliveries={handBalls} hand={hand} ropeM={rope} labelOf={labelOf} fieldKey={fieldKey} />
        </Suspense>
      ) : view === "bounce" && anyBounce ? (
        <BounceHeat deliveries={handBalls} />
      ) : (
        <WagonField shots={handBalls} deliveries={handBalls} hand={hand} ropeM={rope}
          fieldKey={fieldKey} powerplay={powerplay} />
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

  const analysisBlock = analysis.ballsNeeded > 0 ? (
    <section className="mt-empty">
      <h2>Tactics need one full over</h2>
      <p>Plans made from a few balls would only be guesses. {analysis.ballsNeeded} more legal {analysis.ballsNeeded === 1 ? "ball" : "balls"} to go.</p>
      <div><button type="button" className="ph-cta" onClick={() => setDashTab("analysis")}>Add a ball</button></div>
    </section>
  ) : (
    <div className="tc">
      <p className="tc-head">{analysis.headline}</p>
      <dl className="tc-figs">
        {analysis.projections.map((p) => <div key={p.key}><dt>{p.label}</dt><dd>{p.value}<small> {p.unit}</small></dd></div>)}
      </dl>
      <div className="tc-plans">
        {[["What stands out", analysis.insights], ["Bowling to this batter", analysis.bowlingPlan], ["Who bowls when", analysis.bowlingCombos], ["For the batter", analysis.battingPlan], ["Field", [analysis.fieldPlan]]]
          .map(([title, lines]) => <section key={title}><h3>{title}</h3><ul>{lines.map((line) => <li key={line}>{line}</li>)}</ul></section>)}
      </div>
      <p className="mc-note">Rules of thumb from this match's run rate, dot balls and scoring areas. They are not a trained prediction, and they get better with every over.</p>
    </div>
  );

  const labBlock = (
    <Suspense fallback={<div className="pl" role="status" aria-label="Loading"><i /></div>}>
    <LiveAnalyticsPanel
      balls={liveBalls}
      hand={hand}
      fieldKey={fieldKey}
      onFieldKey={changeField}
      powerplay={powerplay}
      onPowerplay={setPowerplay}
      ropeM={rope}
      onAddBall={addManualBall}
      onImportBalls={importBalls}
      onClearBalls={clearBalls}
    />
    </Suspense>
  );

  // The report follows the open clip; without one it shows the chosen ball. A
  // clip with no usable result still gets its wheel, saying why it is empty.
  const failed = status === "invalid" || status === "none";
  const reportBall = overBall
    ? overBall.result || { id: "none", contact: false, hand, trustReason: overBall.reason || null }
    : over && !src ? null
    : src && !(status === "done" && current)
    ? (failed && !busy ? heldBall || { id: "none", contact: false, hand, trustReason: validation || null } : null)
    : selected || latest || null;
  const shotReport = (
    <>{reportBall && reportBall.id !== "none" && !reportBall.wire && <ReportNav />}
      <ShotReport ball={reportBall} balls={handBalls} hand={hand} ropeM={rope} fieldKey={fieldKey} onFieldKey={changeField} onRope={changeGround} powerplay={powerplay}
      onPick={reportBall && reportBall.id !== "none" ? (label) => saveShot(reportBall, label) : null}
      busy={shotFixState.status === "saving"} pickNote={shotFixNote} />
      {reportBall?.wire ? <p className="mc-note rp-manual">This ball was entered by hand. The umpire's view, creases, movement and measured figures need a video of the ball.</p> : <BallReport ball={reportBall} hand={hand} ropeM={rope} fieldKey={fieldKey}
        onApply={reportBall && deliveries.some((d) => d.id === reportBall.id) ? (type) => applyCall(reportBall, type) : null} />}
    </>
  );

  const summary = inningsSummary(deliveries);
  const thisOver = overs[overs.length - 1];
  const chipClass = (chip) => (chip === "W" ? "w" : /^6/.test(chip) ? "six" : /^4/.test(chip) ? "four" : /[a-z]/.test(chip) ? "x" : chip === "•" ? "d" : "r");
  const scoreboard = (
    <section className="sb" aria-label="Score">
      <div className="sb-main">
        <div className="sb-score"><strong>{stats.runs}<i>/</i>{stats.wickets}</strong><span>{stats.overs} overs</span></div>
        <dl>
          <div><dt>Run rate</dt><dd>{fmt(stats.runRate, 2)}</dd></div>
          <div><dt>Fours, sixes</dt><dd>{stats.fours}, {stats.sixes}</dd></div>
          <div><dt>Dot balls</dt><dd>{stats.dots}</dd></div>
          <div><dt>Extras</dt><dd>{stats.extras}</dd></div>
        </dl>
      </div>
      {thisOver && (
        <div className="sb-over">
          <span>Over {thisOver.over}</span>
          <ol>{thisOver.balls.map((b) => (
            <li key={b.d.id ?? b.index}><button type="button" className={`is-${chipClass(b.chip)}`} onClick={() => openBall(b.d.id, "balls")} aria-label={`Ball ${b.label}: ${b.chip === "•" ? "dot" : b.chip}`}>{b.chip}</button></li>
          ))}</ol>
          <b>{thisOver.runs} run{thisOver.runs === 1 ? "" : "s"}</b>
        </div>
      )}
      {latest && <p className="sb-last"><b>{latest.runs === -1 ? "Wicket" : latest.extraType ? latest.extraType : latest.runs ? `${latest.runs} run${latest.runs === 1 ? "" : "s"}` : "Dot ball"}</b>{latest.broadcast || broadcastCall(latest)}</p>}
    </section>
  );
  const scoreLine = summary && <p className="sb-line"><b>{stats.runs}/{stats.wickets}</b><span>{stats.overs} overs</span><span>Run rate {fmt(stats.runRate, 2)}</span></p>;
  const matchHead = (
    <header className="mh">
      <h1>{{ overview: <>Match <b>centre</b></>, analysis: <>Video <b>analysis</b></>, vision: <>AI <b>vision</b></>, train: <>Train the <b>shot model</b></> }[dashTab]}</h1>
      {dashTab !== "overview" && scoreLine}
      <div>
        {latest && dashTab === "overview" && <button type="button" onClick={() => speak(latest.broadcast)}>Repeat call</button>}
        <button type="button" aria-pressed={voice} onClick={() => setVoice((v) => !v)}>{voice ? "Commentary on" : "Commentary off"}</button>
        <button type="button" onClick={() => { if (!deliveries.length || window.confirm("Start a new match? The current ball log is cleared.")) { closeOver(); setDeliveries([]); setCurrent(null); setSrc(null); } }}>New match</button>
      </div>
    </header>
  );
  // On a phone the tabs are wider than the screen: the open one is brought into sight.
  const tabsRef = (strip) => {
    const on = strip?.querySelector(".on");
    if (on && strip.dataset.at !== tab) { strip.dataset.at = tab; strip.scrollLeft = on.offsetLeft - (strip.clientWidth - on.offsetWidth) / 2; }
  };
  const matchTabs = (
    <>
            <div className="mcx-tabs" ref={tabsRef} role="tablist" aria-label="Match pages" onKeyDown={tabKeys}>
              {[["graphs", "Match graphs"], ["field", "Wagon wheel"], ["batting", "Batting"], ["tracking", "Ball tracking"], ["balls", `Balls (${deliveries.length})`], ["insights", "Tactics"], ["lab", "Manual entry"]].map(([k, label]) => (
                <button key={k} type="button" role="tab" id={`mt-${k}`} aria-controls="mt-panel" tabIndex={tab === k ? 0 : -1} aria-selected={tab === k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{label}</button>
              ))}
            </div>
            <section className="mcx-panel" id="mt-panel" role="tabpanel" aria-labelledby={`mt-${tab}`}>
              <Suspense fallback={<div className="pl" role="status" aria-label="Loading"><i /></div>}>
              {tab === "graphs" && <MatchGraphs deliveries={deliveries} hand={hand} ropeM={rope} labelOf={labelOf} />}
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
                            d.side === "batting" || d.contact || d.wire ? d.shot : (d.lengthZone !== "–" ? d.lengthZone : null),
                            d.carry ? `${d.carry} m` : null,
                            d.speed ? `${d.speed} km/h` : null,
                            d.side !== "batting" && d.line ? d.line : null,
                          ].filter(Boolean).join(" · ") || (d.dot ? "Dot ball" : "No details");
                          return (
                            <li key={d.id ?? label} className={`${d.dot ? "dot" : ""}${open ? " open" : ""}`}>
                              <button className="mcx-ballrow" onClick={() => (open ? setSelId(null) : openBall(d.id))} aria-expanded={open}>
                                <b className={chip === "W" ? "w" : chip === "6" ? "six" : chip === "4" ? "big" : /[a-z]/.test(chip) ? "x" : ""}>{chip}</b>
                                <div>
                                  <span>{label} · {d.wire ? "Entered by hand" : d.side === "batting" ? "Bat" : d.side === "both" ? "Bat + bowl" : "Bowl"}{d.extraType ? ` · ${d.extraType}` : ""}{d.power != null ? ` · power ${d.power}` : ""}</span>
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
                                  {shotPredictionPanel(current?.id === d.id ? current : d)}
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
              </Suspense>
            </section>
    </>
  );
  const overviewSection = deliveries.length > 0 ? (
    <>{scoreboard}{matchTabs}</>
  ) : (
    <>
      <section className="mt-empty">
        <h2>No balls yet</h2>
        <p>Film one delivery from behind the bowler. The score, wagon wheel and match graphs fill in as each ball is analysed.</p>
        <div>
          <button type="button" className="ph-cta" onClick={() => setDashTab("analysis")}>Analyse your first ball</button>
          <button type="button" className="mt-link" onClick={() => setTab((t) => (t === "lab" ? "graphs" : "lab"))}>{tab === "lab" ? "Hide manual entry" : "Enter a ball by hand"}</button>
        </div>
      </section>
      {tab === "lab" && labBlock}
    </>
  );

  const analysisSection = (
    <>
      {src && (
        <details className="mc-config-panel">
          <summary className="mc-config-summary">What to analyse, and batter hand</summary>
          <div className="mc-config-body">{setupFlow}</div>
        </details>
      )}

      <details className="mc-config-panel mc-phone" open={phoneOn} onToggle={(e) => setPhoneOn(e.currentTarget.open)}>
        <summary className="mc-config-summary">Use a phone as the camera
          {phoneOn && phone.status === "paired" && <span>{phoneClips.length ? `${phoneClips.length} waiting` : "Connected"}</span>}
        </summary>
        {phoneOn && <div className="mc-config-body">
          <RemoteDock code={phoneCode} status={phone.status} last={phone.last} onNewCode={() => setPhoneCode(tabCode({ fresh: true }))} />
        </div>}
      </details>

      <div className="mc-grid">
        <section className="mc-left">
          {overPanel || (!src ? (
            <div className="mc-inputs">
              {camOpen ? liveCamera : (
                <section className="mc-start">
                  <div className="mc-start-head">
                    <h2>Add a delivery</h2>
                    <p>Every ball in your videos is found, cut out and scored by itself.</p>
                  </div>
                  {setupFlow}

                  <label className={`mc-drop${dragOver ? " dragging" : ""}`}
                    onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                    onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setDragOver(false); }}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragOver(false);
                      void loadVideos(e.dataTransfer.files);
                    }}>
                    <input type="file" accept="video/*" multiple aria-label="Choose videos" onChange={onFile} />
                    <span className="mc-upload-icon" aria-hidden="true">↑</span>
                    <strong>Choose videos</strong>
                    <small>One ball, a whole over, or several clips at once. You can also drop them here.</small>
                  </label>

                  <div className="mc-cam">
                    <button className="mc-camera-button" onClick={startCamera} disabled={cameraState === "starting"}>
                      {cameraState === "starting" ? "Opening camera…" : "Record with camera"}
                    </button>
                    <label>Clip length
                      <input type="number" min="1" max="15" value={recordSecs}
                        onChange={(e) => setRecordSecs(Math.max(1, Math.min(15, +e.target.value || 4)))} />
                      <span>seconds</span>
                    </label>
                    {camError && <p className="mc-warn">{camError}</p>}
                  </div>
                  {status === "invalid" && <p className="mc-warn" role="alert">{validation}</p>}
                </section>
              )}
              {recordingGuide}
            </div>
          ) : (
            <>
              {backToOver}
              {workingNow}
              {clipPlayer}
              {nextBallBar}
              {clipWindowControl}
              {clipSegmentsPanel}
              <div className="mc-bar">
                <button onClick={replay}>▶ Replay ball</button>
                <button onClick={() => videoRef.current?.pause()}>❚❚ Pause</button>
                <button onClick={resetAnalysis}>Reset</button>
                <button onClick={resetAnalysis}>Change source</button>
                <label>FPS <select value={fps} onChange={(e) => setFps(+e.target.value)}>
                  {[24, 30, 60, 120, 240].map((f) => <option key={f}>{f}</option>)}
                </select></label>
                <label>Engine <select value={engine} onChange={(e) => setEngine(e.target.value)}>
                  <option value="auto">Python if running</option>
                  <option value="browser">Browser only</option>
                </select></label>
                <label>Batting hand <select aria-label="Batter handedness" value={handMode} onChange={(e) => chooseHand(e.target.value)}>
                  <option value="auto">Auto (from stance)</option>
                  <option value="right">Right-handed</option><option value="left">Left-handed</option>
                </select></label>
                <label>Scope <select value={pitchLen} onChange={(e) => setPitchLen(+e.target.value)}>
                  {[20.12, 22, 24].map((n) => <option key={n} value={n}>{n} m</option>)}
                </select></label>
                <label>Boundary <select value={rope} onChange={(e) => changeGround(+e.target.value)}>
                  {GROUNDS.map((g) => <option key={g.m} value={g.m}>{g.label} {g.m} m</option>)}
                </select></label>
              </div>
              {analysisState}
            </>
          ))}
        </section>

        <aside className="mc-right">
          <h2>Last delivery</h2>
          {latest?.rangeTooLong ? (
            <>
              <div className="mc-last"><div className="mc-big">No result yet</div></div>
              <p className="mc-commentary">{latest.broadcast}</p>
              <p className="mc-note">Nothing is scored until one delivery has been analysed. The list is under the video.</p>
            </>
          ) : latest ? (
            <>
              <div className="mc-last">
                <div className="mc-big">{latest.runs === -1 ? "Wicket" : latest.dot ? "Dot ball" : <>{latest.runs}<small>{latest.runs === 1 ? " run" : " runs"}</small></>}</div>
                <div className="mc-tags">
                  <span className="mc-side-tag">{sideLabel(latest.side)}</span>
                  {latest.speed ? <span>{latest.speed} km/h{latest.side === "batting" ? " exit" : ""}</span> : null}
                  {latest.side === "both" && latest.exitSpeed ? <span>{latest.exitSpeed} km/h exit</span> : null}
                  {latest.side !== "batting" ? (
                    <>
                      {Number.isFinite(latest.lengthM) && <span>{latest.lengthZone} · {fmt(latest.lengthM, 1)} m</span>}
                      {latest.line && latest.line !== "–" && <span>{latest.line}</span>}
                      {latest.movement && latest.movement !== "–" && <span>{latest.movement}</span>}
                    </>
                  ) : (
                    <span>{latest.carry ? `${latest.carry} m carry` : "no carry"}</span>
                  )}
                  <span>{latest.shot}</span>
                  {Number.isFinite(latest.power) && <span className="mc-power">Power {latest.power}{latest.quality ? ` · ${latest.quality}` : ""}</span>}
                </div>
              </div>
              <p className="mc-note">{latest.runDetail?.reason || (latest.dot ? "No bat contact" : "Manual run correction")}</p>
              <h2>Can you rely on it?</h2>
              <BroadcastChecks key={`bc-${selected?.id}`} result={checksFor(selected)} engine={selected?.engine} defaultOpen={["check", "hold"].includes(checksFor(selected).status)} />
              <h2>Correct the call</h2>
              {correction}
              {handFix(selected)}
              <details className="mc-review-fold">
                <summary>Training review<span>{selected?.reviewStatus === "approved" ? "Approved" : selected?.reviewStatus === "rejected" ? "Rejected" : "Not reviewed"}</span></summary>
                {reviewBlock(selected)}
              </details>
            </>
          ) : <p className="mc-note">The result, checks and corrections appear here after your first ball.</p>}
        </aside>
      </div>

      {!busy && shotReport}

      <details className="mc-advanced-tools">
        <summary>Manual entry, import and export</summary>
        <p>Use these tools if you want to enter a ball by hand or manage an existing scorecard.</p>
        {labBlock}
      </details>
    </>
  );

  const seen = vision && [["Players", vision.peopleSeen], ["Pictures with the ball", vision.ballCount], ["Pictures with the bat", vision.batCount], ["Pictures with body joints", vision.boneFrames],
    ["Stumps", Array.isArray(vision.wickets) ? vision.wickets.length : vision.wicket ? 1 : 0], ["Pictures checked", vision.frameCount]];
  const visionSection = (
    <>
      <div className="mc-grid">
        <section className="mc-left">
          {workingNow}
          {src ? clipPlayer : (
            <section className="mt-empty">
              <h2>No video open</h2>
              <p>Open a video and the players, body joints, bat, ball and stumps are marked on it.</p>
              <div><button type="button" className="ph-cta" onClick={() => setDashTab("analysis")}>Open a video</button></div>
            </section>
          )}
          {(selected || src) && shotPredictionPanel(selected || null)}
        </section>
        <aside className="mc-right">
          {seen && (<>
            <h2>Seen in the video</h2>
            <dl className="av-facts">{seen.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v || 0}</dd></div>)}</dl>
          </>)}
          <h2>{selected ? `Ball ${labelOf.get(selected.id) || deliveries.length}` : "Ball details"}</h2>
          {selected?.id && selected?.id !== latest?.id && <button className="mc-linkbtn" onClick={() => setSelId(null)}>Back to the latest ball</button>}
          {selected ? <DeliveryInsight key={selected?.id} ball={selected} hand={selected?.hand || hand} /> : <p className="mc-note">The details of a ball appear here once one is analysed.</p>}
        </aside>
      </div>
      {deliveries.length > 0 && <div className="mc-below one">
        <div className="mc-panel">
          <h2 style={{ marginTop: 0 }}>All balls</h2>
          <div className="mc-table-wrap">
            <table className="mc-table">
              <thead><tr><th>Ball</th><th>Runs</th><th>Extra</th><th>Speed</th><th>Length</th><th>Line</th><th>Shot</th><th>Power</th></tr></thead>
              <tbody>{[...deliveries].reverse().map((d, i) => (
                <tr key={d.id} className={`${d.dot ? "dot" : ""}${selected?.id === d.id ? " sel" : ""}`}
                  onClick={() => openBall(d.id)} title="Show this ball's analysis and 3D view">
                  <td>{labelOf.get(d.id) || deliveries.length - i}</td>
                  <td><b>{d.runs === -1 ? "W" : d.runs}</b></td>
                  <td>{d.extraType ? d.extraType : "–"}</td>
                  <td>{d.speed ?? "–"}</td>
                  <td>{d.lengthZone}</td>
                  <td>{d.line}</td>
                  <td>{d.shot}{d.reviewStatus === "approved" ? " ✓" : d.reviewStatus === "rejected" ? " ✕" : ""}</td>
                  <td>{d.power ?? "–"}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </div>
      </div>}
    </>
  );

  const trainSection = (
        <Suspense fallback={<div className="pl" role="status" aria-label="Loading"><i /></div>}>
        <TrainModel
          getOpenClip={() => (srcBlobRef.current ? {
            blob: srcBlobRef.current,
            name: srcNameRef.current || "Recorded clip",
            start: analysisStartRef.current || 0,
            end: analysisEndRef.current || null,
          } : null)}
          suggestLabel={(current || selected)?.shotPrediction?.label}
          approvedCount={deliveries.filter((d) => d.reviewStatus === "approved").length}
        />
        </Suspense>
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
        {matchHead}
        {dashTab === "vision" && visionSection}
        {dashTab === "train" && trainSection}
        {dashTab === "overview" && overviewSection}

        {dashTab === "analysis" && (<>
        <section className="mcx-card">
          {setupFlow}

          {overPanel || (camOpen ? liveCamera : !src ? (
            <div className="mcx-capture">
              {recordLabel(<><span className="mcx-cam-icon" aria-hidden="true">●</span>Record a ball</>, "mcx-record")}
              <div className="mcx-secondary">
                <label className="mcx-ghost">
                  <input type="file" accept="video/*" multiple onChange={onFile} hidden />
                  Choose videos
                </label>
                {liveOk && (
                  <button className="mcx-ghost" onClick={startCamera} disabled={cameraState === "starting"}>
                    {cameraState === "starting" ? "Opening…" : "Live camera: film an over"}
                  </button>
                )}
                {!liveOk && secureLink() && <a className="mcx-ghost" href={secureLink()}>Live camera (secure page)</a>}
              </div>
              {!liveOk && secureLink() && <p className="mc-note">Browsers only allow the live camera on a secure page. The link opens the same app from your computer; the browser warns once because the certificate was made there. Choose <b>Advanced</b>, then <b>Continue</b>.</p>}
              {camError && <p className="mc-warn">{camError}</p>}
              {recordingGuide}
              {status === "invalid" && <p className="mc-warn">{validation}</p>}
              {!deliveries.length && (
                <button className="mcx-link" onClick={() => setTab((t) => (t === "lab" ? "graphs" : "lab"))}>
                  {tab === "lab" ? "Hide manual entry" : "No video? Enter a ball by hand"}
                </button>
              )}
            </div>
          ) : (
            <div className="mcx-clip">
              {backToOver}
              {workingNow}
              {clipPlayer}
              {nextBallBar}
              {clipWindowControl}
              {clipSegmentsPanel}
              {analysisState}
              {!busy && (
                <div className="mcx-next">
                  {recordLabel(status === "done" ? "Record next ball" : "Record again", "mcx-record small")}
                  <button className="mcx-ghost" onClick={replay}>▶ Replay</button>
                  <button className="mcx-ghost" onClick={() => { setSrc(null); setReady(false); setStatus("idle"); }}>Close</button>
                </div>
              )}
            </div>
          ))}

          <details ref={settingsRef} className="mcx-settings" open={settingsOpen}
            onToggle={(e) => setSettingsOpen(e.currentTarget.open)}>
            <summary>Camera &amp; ground settings</summary>
            <div className="mc-bar">
              <label>Video FPS <select value={fps} onChange={(e) => setFps(+e.target.value)}>
                {[24, 30, 60, 120, 240].map((f) => <option key={f}>{f}</option>)}
              </select></label>
              <label>Pitch <select value={pitchLen} onChange={(e) => setPitchLen(+e.target.value)}>
                {[20.12, 22, 24].map((n) => <option key={n} value={n}>{n} m</option>)}
              </select></label>
              <label>Boundary <select value={rope} onChange={(e) => changeGround(+e.target.value)}>
                {GROUNDS.map((g) => <option key={g.m} value={g.m}>{g.label} {g.m} m</option>)}
              </select></label>
              {liveOk && <label>Live clip <select value={recordSecs} onChange={(e) => setRecordSecs(+e.target.value)}>
                {[3, 4, 6, 8, 10, 15].map((n) => <option key={n} value={n}>{n} s</option>)}
              </select></label>}
              <label>Engine <select value={engine} onChange={(e) => setEngine(e.target.value)}>
                <option value="auto">Python if running</option>
                <option value="browser">Browser only</option>
              </select></label>
              <div className="mc-engine-mini">
                <span>Ball: <b>{engineInfo?.detector || 'browser'}</b></span>
                <span>Bones: <b>{engineInfo?.health?.visionModel?.available ? 'YOLO pose' : 'MediaPipe'}</b></span>
                <span>Shot AI: <b>{engineInfo?.health?.shotModel?.available ? 'available' : 'not installed'}</b></span>
              </div>
            </div>
          </details>
        </section>

        {/* While a new clip is analysing or failed, hide the previous ball so it is not mistaken for this one. */}
        {(src ? failed || status === "done" : true) && !busy && <div ref={resultRef}>{shotReport}</div>}
        {latest && (!src || status === "done") && (
          <section className="mcx-card mcx-result" aria-live="polite">
            <div className="mcx-result-top">
              <div className="mc-big">{(latest.runUnverified || latest.runDetail?.unverified) || latest.partialSwingOnly ? "HOLD" : latest.runs === -1 ? "W" : latest.dot ? "DOT" : latest.runs ?? "–"}<small>{(latest.runUnverified || latest.runDetail?.unverified) ? " run not verified" : latest.partialSwingOnly ? " not logged" : latest.runs === -1 ? (latest.wicket?.kind ? ` ${latest.wicket.kind}${latest.wicket.confirmed ? "" : "?"}` : " wicket") : latest.dot ? " ball" : latest.runs == null ? "" : " runs"}</small></div>
              <span className="mc-side-tag mcx-tag">{sideLabel(latest.side).toUpperCase()} · ball {labelOf.get(latest.id) || deliveries.length}</span>
            </div>
            <p className="mc-commentary">{latest.broadcast || broadcastCall(latest)}</p>
            {runChances(latest)}
            <BroadcastChecks key={`bc-${latest.id}`} result={checksFor(latest)} engine={latest.engine} />
            <DeliveryInsight key={latest.id} ball={latest} hand={latest.hand || hand} />
            <details className="mcx-fix">
              <summary>Wrong call? Correct runs, extras or batter</summary>
              {correction}
              {handFix(latest)}
              <p className="mc-note">{latest.runDetail?.reason || ""}{latest.ms ? ` · analysed in ${latest.ms} ms` : ""}</p>
            </details>
          </section>
        )}

        </>)}

        {dashTab === "analysis" && !deliveries.length && tab === "lab" && labBlock}
      </div>
    );
  }

  return (
    <div className="mc">
      {matchHead}

      {dashTab === "overview" && overviewSection}
      {dashTab === "analysis" && analysisSection}
      {dashTab === "vision" && visionSection}
      {dashTab === "train" && trainSection}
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
