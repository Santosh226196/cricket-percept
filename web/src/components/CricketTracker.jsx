import { predictFromShot } from "../lib/runPredict";
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { PITCH_M, bowlSpeed, focalFromFov, focalFromStumps } from "../lib/cricketMath";
import { batterPower, bowlReport, findContact, shotReport, trackToWorld, validateBowl, validateShot } from "../lib/pitch";
import { scanVideo } from "../lib/scanVideo";
import { PitchMap, ShotMap } from "./PitchMap";
const Field3D = lazy(() => import("./Field3D"));
import "./CricketTracker.css";

const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");

export default function CricketTracker() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const drag = useRef(null);
  const camVideoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const scanCtlRef = useRef(null);

  const [cameraState, setCameraState] = useState("off");   // off | starting | live | recording | error
  const [recordSecs, setRecordSecs] = useState(6);
  const [recordLeft, setRecordLeft] = useState(0);
  const [camError, setCamError] = useState("");
  const [videoError, setVideoError] = useState("");
  const [src, setSrc] = useState(null);
  const [size, setSize] = useState({ w: 720, h: 1280 });
  const [fps, setFps] = useState(30);
  const [mode, setMode] = useState("bowler");          // "bowler" | "batter"
  const [hand, setHand] = useState("right");           // batting hand, for off/leg labels
  const [tool, setTool] = useState("ball");            // "ball" | "stump"
  const [marks, setMarks] = useState([]);              // { t, u, v, d }
  const [tick, setTick] = useState(0);                 // redraw on seek
  const [cam, setCam] = useState({
    f: 1068, height: 1.6, tiltDeg: 5, z0: PITCH_M + 4, facing: -1,
  });
  const [stumpDist, setStumpDist] = useState(PITCH_M + 4);
  const [rope, setRope] = useState(65);
  const [pitchLen, setPitchLen] = useState(PITCH_M);
  const [ready, setReady] = useState(false);
  const [scan, setScan] = useState({ status: "idle", pct: 0 });   // idle | scanning | found | none
  const [track, setTrack] = useState(null);                       // auto-detected ball points
  const [range, setRange] = useState([0, 0]);                     // indices into track
  const [over, setOver] = useState(false);
  const [use3d, setUse3d] = useState(true);

  const camCenter = useMemo(() => ({ ...cam, cx: size.w / 2, cy: size.h / 2 }), [cam, size]);
  const cfgRef = useRef({ cam, hand, pitchLen, rope, mode });
  cfgRef.current = { cam, hand, pitchLen, rope, mode };
  const trackPts = useMemo(() => (track ? track.slice(range[0], range[1] + 1) : []), [track, range]);
  const sorted = useMemo(() => (
    mode === "bowler" && track ? trackPts : [...marks].sort((a, b) => a.t - b.t)
  ), [marks, mode, track, trackPts]);

  /* ───────── results ───────── */
  const world = useMemo(() => trackToWorld(sorted, camCenter), [sorted, camCenter]);
  const pitch = useMemo(() => {
    if (mode !== "bowler") return null;
    const report = bowlReport(world, { hand, pitchLen });
    if (!report) return null;
    return validateBowl(report, world, { pitchLen }).ok ? report : null;
  }, [mode, world, hand, pitchLen]);
  const bowl = useMemo(
    () => (mode === "bowler" && pitch ? bowlSpeed(world, { pitchLen }) : null),
    [mode, pitch, world, pitchLen]
  );
  const shot = useMemo(() => {
    if (mode !== "batter") return null;
    // Fit the launch from the bat strike, not from the bowler's release: the
    // ball is still travelling toward the batter before contact.
    const bounceT = bowlReport(world, { hand, pitchLen })?.bounce?.t;
    const contact = findContact(world, { bounceT });
    if (contact == null) return null;
    const report = shotReport(world.slice(contact), { hand, ropeM: rope });
    return validateShot(report).ok ? report : null;
  }, [mode, world, hand, rope, pitchLen]);
  const power = useMemo(() => (mode === "batter" ? batterPower(shot) : null), [mode, shot]);
  const projection = useMemo(() => (shot?.launch ? predictFromShot(shot, { hand, ropeM: rope }) : null), [shot, hand, rope]);

  /* ───────── batting power session log ───────── */
  const [session, setSession] = useState(() => {
    try { return JSON.parse(localStorage.getItem("cricket-power-session") || "[]"); }
    catch { return []; }
  });
  const loggedSig = useRef(null);
  useEffect(() => {
    try { localStorage.setItem("cricket-power-session", JSON.stringify(session)); } catch { /* storage disabled */ }
  }, [session]);
  useEffect(() => {
    if (mode !== "batter" || !shot || !power) return;
    const sig = [shot.distance, shot.exitKmh, shot.launchAngle, shot.direction.angleDeg, shot.rms]
      .map((n) => Math.round(n)).join("|");
    if (sig === loggedSig.current) return;
    loggedSig.current = sig;
    setSession((log) => [...log, {
      id: `${Date.now()}-${Math.random()}`,
      power: power.score, label: power.label, quality: power.quality.label,
      carry: Math.round(shot.distance), exit: Math.round(shot.exitKmh),
      launch: Math.round(shot.launchAngle), direction: shot.direction.region,
      side: shot.direction.side, result: shot.label,
    }].slice(-100));
  }, [mode, shot, power]);

  /* ───────── browser camera ───────── */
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
      setCameraState("error");
      setCamError("Camera needs a secure page (https or localhost) and a supported browser.");
      return false;
    }
    setCameraState("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraState("live");
      return true;
    } catch (e) {
      setCameraState("error");
      setCamError(e?.message || "Camera permission denied or no camera found.");
      return false;
    }
  };

  const useCamera = async () => {
    const ok = await startCamera();
    if (ok) { setSrc(null); setMarks([]); setTrack(null); setReady(false); }
  };

  useEffect(() => {
    if (cameraState === "live" || cameraState === "recording") {
      const el = camVideoRef.current;
      if (el && streamRef.current) {
        el.srcObject = streamRef.current;
        el.play().catch(() => {});
      }
    }
  }, [cameraState, src]);

  useEffect(() => () => {
    clearInterval(recorderRef.current?._ticker);
    streamRef.current?.getTracks().forEach((t) => t.stop());
  }, []);

  /** Record exactly one delivery, then let the src change trigger the full analysis. */
  const recordOneBall = () => {
    const stream = streamRef.current;
    if (!stream) return;
    if (!window.MediaRecorder) {
      setCamError("This browser cannot record video (MediaRecorder unavailable).");
      return;
    }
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
      stopCamera();
      setSrc(URL.createObjectURL(blob));
      setVideoError("");
      setMarks([]); setTrack(null); setRange([0, 0]); setReady(false);
      setScan({ status: "scanning", pct: 0 });       // all calculations auto-start on metadata
    };
    recorderRef.current = rec;
    rec.start(200);
    setCameraState("recording");
    setRecordLeft(recordSecs);
    const started = Date.now();
    rec._ticker = setInterval(() => {
      const left = Math.max(0, recordSecs - (Date.now() - started) / 1000);
      setRecordLeft(left);
      if (left <= 0 && rec.state !== "inactive") rec.stop();
    }, 100);
  };

  const cancelRecording = () => {
    const rec = recorderRef.current;
    clearInterval(rec?._ticker);
    if (rec && rec.state !== "inactive") { rec.onstop = null; rec.stop(); }
    chunksRef.current = [];
    setCameraState("live");
    setRecordLeft(0);
  };

  /* ───────── video plumbing ───────── */
  const loadFile = (f) => {
    if (!f || !f.type.startsWith("video/")) return;
    if (cameraState !== "off") stopCamera();
    setSrc(URL.createObjectURL(f));
    setVideoError("");
    setMarks([]); setTrack(null); setReady(false);
    setScan({ status: "idle", pct: 0 });
  };
  const onFile = (e) => loadFile(e.target.files?.[0]);
  const onDrop = (e) => { e.preventDefault(); setOver(false); loadFile(e.dataTransfer.files?.[0]); };
  const dropProps = {
    onDragOver: (e) => { e.preventDefault(); setOver(true); },
    onDragLeave: () => setOver(false),
    onDrop,
  };
  const onMeta = () => {
    setReady(true);
    const v = videoRef.current;
    setSize({ w: v.videoWidth, h: v.videoHeight });
    setCam((c) => ({ ...c, f: focalFromFov(v.videoWidth, v.videoHeight) }));
  };
  const step = (n) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    const frame = Math.round(v.currentTime * fps) + n;
    v.currentTime = Math.max(0, (frame + 0.5) / fps);
  };

  /* ───────── automatic ball detection (both modes) ───────── */
  useEffect(() => {
    if (!src || !ready) return;
    const ctl = new AbortController();
    scanCtlRef.current = ctl;
    setScan({ status: "scanning", pct: 0 });
    setTrack(null);
    scanVideo(videoRef.current, {
      fps, signal: ctl.signal, onProgress: (pct) => setScan({ status: "scanning", pct }),
    }).then((res) => {
      if (!res) { setScan({ status: "none", pct: 1 }); return; }
      const v = videoRef.current;
      const cfg = cfgRef.current;
      const camC = { ...cfg.cam, cx: v.videoWidth / 2, cy: v.videoHeight / 2 };
      const candidates = [res.pts, ...(res.alternatives || []).map((a) => a.pts)];
      const accepts = (pts) => {
        const world = trackToWorld(pts, camC);
        const bowl = bowlReport(world, { hand: cfg.hand, pitchLen: cfg.pitchLen });
        if (cfg.mode === "bowler") {
          return Boolean(bowl && validateBowl(bowl, world, { pitchLen: cfg.pitchLen }).ok);
        }
        const contact = findContact(world, { bounceT: bowl?.bounce?.t });
        if (contact == null) return false;
        const shot = shotReport(world.slice(contact), { hand: cfg.hand, ropeM: cfg.rope });
        return validateShot(shot).ok;
      };
      // Prefer a track that validates for the selected mode; split delivery and
      // shot tracks are common, so the top-scoring track is not always the one.
      const chosen = candidates.find(accepts) || res.pts;
      setTrack(chosen);
      setRange([0, chosen.length - 1]);
      setScan({ status: "found", pct: 1, n: chosen.length, coverage: res.coverage });
      if (v && Number.isFinite(v.duration)) {
        try { v.currentTime = Math.min(chosen[0].t + 0.001, Math.max(0, v.duration - 0.05)); } catch { /* keep position */ }
      }
    }).catch((e) => { if (e.name !== "AbortError") setScan({ status: "none", pct: 1 }); });
    return () => { ctl.abort(); if (scanCtlRef.current === ctl) scanCtlRef.current = null; };
  }, [src, ready, fps, mode]);

  /* ───────── canvas overlay ───────── */
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    c.width = size.w; c.height = size.h;
    const g = c.getContext("2d");
    g.clearRect(0, 0, c.width, c.height);
    g.lineWidth = Math.max(2, size.w / 300);
    if (mode === "bowler" && track) {
      track.forEach((m, i) => {
        const inside = i >= range[0] && i <= range[1];
        g.fillStyle = inside ? "rgba(229,56,59,.9)" : "rgba(255,255,255,.25)";
        g.beginPath(); g.arc(m.u, m.v, Math.max(3, size.w / 140), 0, Math.PI * 2); g.fill();
      });
    }
    sorted.forEach((m, i) => {
      if (i > 0 && !(mode === "bowler" && track)) {
        g.strokeStyle = "rgba(255,255,255,.6)";
        g.beginPath(); g.moveTo(sorted[i - 1].u, sorted[i - 1].v); g.lineTo(m.u, m.v); g.stroke();
      }
    });
    sorted.forEach((m, i) => {
      g.strokeStyle = i === 0 ? "#7BD389" : "#E5383B";
      g.beginPath(); g.arc(m.u, m.v, Math.max(6, m.d / 2), 0, Math.PI * 2); g.stroke();
    });
  }, [sorted, size, tick, track, range, mode]);

  /* ───────── pointer: drag from ball centre to its edge ───────── */
  const toVideoXY = (e) => {
    const r = canvasRef.current.getBoundingClientRect();
    return { u: ((e.clientX - r.left) * size.w) / r.width, v: ((e.clientY - r.top) * size.h) / r.height };
  };
  const down = (e) => { e.currentTarget.setPointerCapture(e.pointerId); drag.current = toVideoXY(e); };
  const up = (e) => {
    if (!drag.current) return;
    const a = drag.current, b = toVideoXY(e);
    drag.current = null;
    const len = Math.hypot(b.u - a.u, b.v - a.v);
    const t = videoRef.current.currentTime;
    if (tool === "stump") {
      if (len < 4) return;                       // drag across the stump width
      setCam((c) => ({ ...c, f: focalFromStumps(Math.abs(b.u - a.u), stumpDist) }));
      setTool("ball");
      return;
    }
    if (track) { setTrack(null); setScan({ status: "idle", pct: 0 }); setMarks([]); }
    const d = len < 3 ? 10 : len * 2;            // drag = radius; a plain tap uses 10 px
    setMarks((m) => [...m.filter((x) => Math.abs(x.t - t) > 0.5 / fps), { t, u: a.u, v: a.v, d }]);
  };

  const undo = () => setMarks((m) => m.slice(0, -1));
  const clear = () => {
    setMarks([]); setTrack(null);
    loggedSig.current = null;
    setScan({ status: "idle", pct: 0 });
  };

  const helper = videoError
    ? videoError
    : scan.status === "scanning"
    ? "Finding the ball… playing the clip at 4×. Cancel scan if it takes too long."
    : scan.status === "found"
    ? `Ball tracked over ${scan.n} frames. Trim the flight below if it looks wrong.`
    : scan.status === "none"
    ? (mode === "bowler"
      ? "No ball found. Tap the ball at release, at the bounce, then near the bat."
      : "No ball found. Step frame by frame and tap the ball after contact.")
    : mode === "bowler"
    ? "Mark the ball at release, at the bounce, and near the bat (at least 2 taps)."
    : "Step frame by frame after contact. Drag from ball centre to its edge. Need at least 3 frames.";

  const showMaps = mode === "bowler" ? Boolean(pitch) : Boolean(shot);
  const rejected = track && !showMaps
    ? (mode === "bowler"
      ? "Track rejected: the ball did not travel from release toward the batter, so no delivery was counted."
      : "No shot detected — the batter may have missed. A miss is a dot ball in the Match centre, not a failed clip.")
    : "";

  return (
    <div className="ct">
      <header className="ct-head">
        <h1>Ball tracker</h1>
        <div className="ct-seg" role="tablist">
          {["bowler", "batter"].map((m) => (
            <button key={m} role="tab" aria-selected={mode === m}
              className={mode === m ? "on" : ""} onClick={() => { setMode(m); clear(); }}>
              {m === "bowler" ? "Bowling · line & length" : "Batting · shot direction"}
            </button>
          ))}
        </div>
      </header>

      <div className="ct-grid">
        <section className="ct-stage">
          {!src ? (
            <div className="ct-sources">
              <label className={"ct-drop" + (over ? " over" : "")} {...dropProps}>
                <input type="file" accept="video/*" onChange={onFile} hidden />
                Drop a video here, or click to choose
              </label>

              {(cameraState === "off" || cameraState === "starting" || cameraState === "error") ? (
                <div className="ct-camera">
                  <button onClick={useCamera} disabled={cameraState === "starting"}>
                    {cameraState === "starting" ? "Opening camera…" : "Open camera"}
                  </button>
                  <label className="ct-secs">Seconds per ball
                    <input type="number" min="1" max="15" step="0.5" value={recordSecs}
                      onChange={(e) => setRecordSecs(Math.max(1, Math.min(15, +e.target.value || 4)))} />
                  </label>
                  {camError && <p className="ct-warn">{camError}</p>}
                  <p className="ct-note">Record one delivery — every calculation starts automatically.</p>
                </div>
              ) : (
                <div className={"ct-cam-live" + (over ? " over" : "")} {...dropProps}>
                  <video ref={camVideoRef} muted playsInline autoPlay />
                  <div className="ct-cam-bar">
                    {cameraState === "recording" ? (
                      <>
                        <span className="ct-rec">● REC {recordLeft.toFixed(1)}s</span>
                        <button className="stop" onClick={cancelRecording}>Cancel</button>
                      </>
                    ) : (
                      <>
                        <button className="go" onClick={recordOneBall}>● Record one ball ({recordSecs}s)</button>
                        <button onClick={stopCamera}>Close camera</button>
                      </>
                    )}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <>
              <div className={"ct-frame" + (over ? " over" : "")} style={{ aspectRatio: `${size.w} / ${size.h}` }} {...dropProps}>
                <video ref={videoRef} src={src} playsInline muted controls={false}
                  onLoadedMetadata={onMeta} onSeeked={() => setTick((t) => t + 1)}
                  onError={() => { setReady(false); setVideoError("This video can't be played here. Try MP4 (H.264) or WebM."); }} />
                <canvas ref={canvasRef} onPointerDown={down} onPointerUp={up} />
              </div>
              <div className="ct-bar">
                <button onClick={() => step(-1)} aria-label="Previous frame">◀ Frame</button>
                <button onClick={() => { const v = videoRef.current; v.paused ? v.play() : v.pause(); }}>Play / pause</button>
                <button onClick={() => step(1)} aria-label="Next frame">Frame ▶</button>
                <button onClick={undo}>Undo</button>
                <button onClick={clear}>Clear</button>
                <button onClick={useCamera}>Use camera</button>
              </div>
              <p className="ct-help">{helper}{rejected ? ` ${rejected}` : ""}</p>
            </>
          )}
        </section>

        <aside className="ct-side">
          <div className="ct-result" data-kind={mode === "batter" ? shot?.label : "SPEED"}>
            {mode === "bowler" ? (
              <>
                <div className="big">{bowl ? fmt(bowl.kmh, 0) : "–"}<small> km/h</small></div>
                {scan.status === "scanning" && (
                  <>
                    <div className="ct-prog" role="progressbar" aria-valuenow={Math.round(scan.pct * 100)}>
                      <i style={{ width: `${scan.pct * 100}%` }} />
                    </div>
                    <button onClick={() => scanCtlRef.current?.abort()}>Cancel scan</button>
                  </>
                )}
                <div className="sub">{bowl ? `${fmt(bowl.mph, 0)} mph · ${fmt(bowl.dt * 1000, 0)} ms over ${fmt(pitchLen, 2)} m` : "Waiting for the ball"}</div>
                {pitch && (
                  <dl className="ct-stats">
                    <div><dt>Length</dt><dd>{fmt(pitch.lengthM, 1)} m · {fmt(pitch.lengthFt, 0)} ft</dd></div>
                    <div><dt>Length zone</dt><dd>{pitch.length.label}</dd></div>
                    <div><dt>Line</dt><dd>{pitch.line.label}</dd></div>
                    <div><dt>From middle</dt><dd>{fmt(Math.abs(pitch.lineM) * 100, 0)} cm {pitch.line.side === "middle" ? "" : pitch.line.side}</dd></div>
                    <div><dt>Direction</dt><dd>{pitch.direction.label}</dd></div>
                    <div><dt>Movement</dt><dd>{pitch.direction.lateral}</dd></div>
                  </dl>
                )}
              </>
            ) : (
              <>
                {power && (
                  <div className="ct-power">
                    <div className="ct-power-score" style={{ "--c": power.color }}>
                      {power.score}<small>/100</small>
                    </div>
                    <div className="ct-power-meta">
                      <strong>{power.label}</strong>
                      <span>{power.quality.label} · {shot.label}</span>
                    </div>
                  </div>
                )}
                <div className="big">{shot ? fmt(shot.distance, 0) : "–"}<small> m</small></div>
                <div className="tag">{shot?.label ?? "Waiting for 3 marks"}</div>
                {shot && (
                  <>
                    <div className="ct-dir">{shot.direction.region} · {fmt(Math.abs(shot.direction.angleDeg), 0)}° {shot.direction.side}</div>
                    <dl className="ct-stats">
                      <div><dt>Off the bat</dt><dd>{fmt(shot.exitKmh, 0)} km/h</dd></div>
                      <div><dt>Launch angle</dt><dd>{fmt(shot.launchAngle, 0)}°</dd></div>
                      <div><dt>Peak height</dt><dd>{fmt(shot.maxHeight, 1)} m</dd></div>
                      <div><dt>Hang time</dt><dd>{fmt(shot.flightTime, 1)} s</dd></div>
                      <div><dt>With roll</dt><dd>{fmt(shot.carryAndRoll, 0)} m</dd></div>
                      <div><dt>Fit error</dt><dd>{fmt(shot.rms, 2)} m</dd></div>
                    </dl>
                  </>
                )}
              </>
            )}
          </div>

          {track && (
            <fieldset className="ct-set">
              <legend>Trim the detected flight</legend>
              <div className="ct-trim">
                <span>{mode === "bowler" ? "Release" : "Contact"}</span>
                <button onClick={() => setRange(([a, b]) => [Math.max(0, a - 1), b])}>Earlier</button>
                <button onClick={() => setRange(([a, b]) => [Math.min(b - 1, a + 1), b])}>Later</button>
              </div>
              <div className="ct-trim">
                <span>{mode === "bowler" ? "Batting end" : "Last tracked point"}</span>
                <button onClick={() => setRange(([a, b]) => [a, Math.max(a + 1, b - 1)])}>Earlier</button>
                <button onClick={() => setRange(([a, b]) => [a, Math.min(track.length - 1, b + 1)])}>Later</button>
              </div>
            </fieldset>
          )}

          <fieldset className="ct-set">
            <legend>Video, camera &amp; pitch</legend>
            <label>Batting hand
              <select value={hand} onChange={(e) => setHand(e.target.value)}>
                <option value="right">Right hand</option>
                <option value="left">Left hand</option>
              </select>
            </label>
            <label>Frame rate (fps)
              <select value={fps} onChange={(e) => setFps(+e.target.value)}>
                {[24, 30, 60, 120, 240].map((f) => <option key={f}>{f}</option>)}
              </select>
            </label>
            {mode === "bowler" ? (
              <label>Pitch length (m)
                <input type="number" step="0.01" value={pitchLen} onChange={(e) => setPitchLen(+e.target.value)} />
              </label>
            ) : (
              <label>Boundary rope (m)
                <input type="number" value={rope} onChange={(e) => setRope(+e.target.value)} />
              </label>
            )}
            <label>Camera height (m)
              <input type="number" step="0.1" value={cam.height} onChange={(e) => setCam({ ...cam, height: +e.target.value })} />
            </label>
            <label>Camera tilt down (°)
              <input type="number" value={cam.tiltDeg} onChange={(e) => setCam({ ...cam, tiltDeg: +e.target.value })} />
            </label>
            <label>Camera distance from batter stumps (m)
              <input type="number" value={cam.z0} onChange={(e) => setCam({ ...cam, z0: +e.target.value })} />
            </label>
            <label>Camera position
              <select value={cam.facing} onChange={(e) => {
                const facing = +e.target.value;
                setCam((c) => ({ ...c, facing, z0: facing === -1 ? PITCH_M + 4 : -4 }));
              }}>
                <option value={-1}>Behind bowler</option>
                <option value={1}>Behind batter</option>
              </select>
            </label>
            <label>Stumps are this far away (m)
              <input type="number" value={stumpDist} onChange={(e) => setStumpDist(+e.target.value)} />
            </label>
            <button className={tool === "stump" ? "on" : ""} onClick={() => setTool(tool === "stump" ? "ball" : "stump")}>
              {tool === "stump" ? "Drag across the stumps…" : "Calibrate lens from stumps"}
            </button>
            <p className="ct-note">Focal length: {fmt(cam.f, 0)} px</p>
          </fieldset>

          <p className="ct-note">
            Timing error is one frame. At 30 fps that is about ±4% on an 88 km/h ball. Shoot 60 fps or higher.
            Line, length and direction are estimated from ball size, so calibrate the lens and aim for ±10–15%.
          </p>
        </aside>
      </div>

      {(showMaps || (mode === "batter" && session.length > 0)) && (
        <section className="ct-maps">
          {showMaps && (
            <div className="ct-map-card">
              <h2>Pitch &amp; boundary
                <button className="ct-view-toggle" onClick={() => setUse3d((v) => !v)}>{use3d ? "2D" : "3D"}</button>
              </h2>
              {use3d ? (
                <Suspense fallback={<p className="ct-note">Loading 3D view…</p>}>
                  <Field3D mode={mode} report={mode === "bowler" ? pitch : shot} points={world}
                    ropeM={rope} hand={hand} power={power} runs={shot?.runs ?? 0} deliveries={[]} projection={projection} />
                </Suspense>
              ) : (
                <PitchMap mode={mode} report={pitch} points={world} hand={hand} speedKmh={bowl?.kmh} />
              )}
            </div>
          )}

          {mode === "bowler" && pitch ? (
            <div className="ct-map-card">
              <h2>Line &amp; length</h2>
              <div className="pm-summary">
                <div className="pm-zone" style={{ background: pitch.length.color }}>{pitch.length.label}</div>
                <p><strong>Length</strong> {fmt(pitch.lengthM, 1)} m ({fmt(pitch.lengthFt, 0)} ft) from the batter's stumps — {pitch.length.range}.</p>
                <p><strong>Line</strong> {pitch.line.label} — {fmt(Math.abs(pitch.lineM) * 100, 0)} cm {pitch.line.side === "middle" ? "either side of middle" : pitch.line.side} of middle stump.</p>
                <p><strong>Direction</strong> {pitch.direction.label}; {pitch.direction.lateral}.</p>
                {pitch.fullToss && <p className="ct-warn">Full toss — no bounce before the bat.</p>}
                {pitch.bounce.method === "projected" && <p className="ct-note">Bounce was outside the clip; projected from the flight.</p>}
              </div>
            </div>
          ) : null}

          {mode === "batter" && shot ? (
            <div className="ct-map-card">
              <h2>Where it went</h2>
              <ShotMap direction={shot.direction} carry={shot.distance} points={world} ropeM={rope} hand={hand} />
              <p className="ct-note">
                {fmt(shot.distance, 0)} m carry · {fmt(shot.exitKmh, 0)} km/h off the bat ·
                {" "}{fmt(shot.direction.angleDeg, 0)}° from straight ({shot.direction.side} side).
              </p>
            </div>
          ) : null}

          {mode === "batter" && power ? (
            <div className="ct-map-card">
              <h2>Power breakdown</h2>
              <div className="pw-bars">
                {power.components.map((c) => (
                  <div className="pw-row" key={c.key}>
                    <div className="pw-row-head">
                      <span>{c.label} <em>{c.weight}%</em></span>
                      <span>{c.value} · {c.detail}</span>
                    </div>
                    <div className="pw-track"><i style={{ width: `${c.value}%` }} /></div>
                  </div>
                ))}
              </div>
              <p className="ct-note">
                Power = 45% exit speed + 30% carry + 15% launch window + 10% contact/timing.
                Shot quality {power.quality.score}/100 — {power.quality.label}.
              </p>
            </div>
          ) : null}

          {mode === "batter" && (
            <div className="ct-map-card">
              <h2>Power session <span className="pw-count">{session.length} shots</span></h2>
              {session.length ? (
                <>
                  <div className="pw-summary">
                    <div><dt>Best power</dt><dd>{Math.max(...session.map((s) => s.power))}</dd></div>
                    <div><dt>Average</dt><dd>{Math.round(session.reduce((a, s) => a + s.power, 0) / session.length)}</dd></div>
                    <div><dt>Fours / sixes</dt><dd>{session.filter((s) => s.result === "FOUR" || s.result === "SIX").length}</dd></div>
                  </div>
                  <div className="pw-table-wrap">
                    <table className="pw-table">
                      <thead><tr><th>#</th><th>Power</th><th>Result</th><th>Carry</th><th>Exit</th><th>Launch</th><th>Direction</th><th>Quality</th></tr></thead>
                      <tbody>{[...session].reverse().map((s, i) => (
                        <tr key={s.id}>
                          <td>{session.length - i}</td><td><strong>{s.power}</strong></td><td>{s.result}</td>
                          <td>{s.carry} m</td><td>{s.exit}</td><td>{s.launch}°</td><td>{s.direction}</td><td>{s.quality}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                  <div className="ct-bar">
                    <button onClick={() => setSession((log) => log.slice(0, -1))}>Remove last</button>
                    <button onClick={() => { setSession([]); loggedSig.current = null; }}>Clear session</button>
                  </div>
                </>
              ) : (
                <p className="ct-note">Analyse a batting shot and its power will be logged here automatically.</p>
              )}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
