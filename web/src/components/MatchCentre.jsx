import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { PITCH_M, bowlSpeed, focalFromFov } from "../lib/cricketMath";
import { batterPower, bowlReport, findContact, shotReport, trackToWorld, validateBowl, validateShot } from "../lib/pitch";
import { scanVideo } from "../lib/scanVideo";
import { WAGON_ZONES, broadcastCall, estimateRuns, isDot, lastOverAnalysis, matchStats, runsFromShot, wagonWheel } from "../lib/match";
import WagonField from "./WagonField";
import "./MatchCentre.css";

const Field3D = lazy(() => import("./Field3D"));
const fmt = (n, d = 1) => (Number.isFinite(n) ? n.toFixed(d) : "–");

const loadLog = () => {
  try { return JSON.parse(localStorage.getItem("cricket-match-log") || "[]"); }
  catch { return []; }
};

/** Live-match style ball-by-ball analysis, including dot balls. */
export default function MatchCentre() {
  const videoRef = useRef(null);
  const camVideoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);

  const [src, setSrc] = useState(null);
  const [ready, setReady] = useState(false);
  const [fps, setFps] = useState(30);
  const [hand, setHand] = useState("right");
  const [side, setSide] = useState("bowling");           // bowling | batting
  const [cam, setCam] = useState({ f: 1068, height: 1.6, tiltDeg: 5, z0: PITCH_M + 4, facing: -1 });
  const [rope, setRope] = useState(65);
  const [pitchLen, setPitchLen] = useState(PITCH_M);
  const [cameraState, setCameraState] = useState("off");
  const [recordSecs, setRecordSecs] = useState(6);
  const [recordLeft, setRecordLeft] = useState(0);
  const [camError, setCamError] = useState("");
  const [busy, setBusy] = useState(false);
  const [pct, setPct] = useState(0);
  const [status, setStatus] = useState("idle");
  const [validation, setValidation] = useState("");
  const [current, setCurrent] = useState(null);        // full current delivery + path
  const [deliveries, setDeliveries] = useState(loadLog);
  const [view, setView] = useState("3d");              // 3d | heat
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
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false,
      });
      setCameraState("live");
    } catch (e) { setCameraState("error"); setCamError(e?.message || "Camera unavailable."); }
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
      stopCamera();
      setReady(false);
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
    if (!f || !f.type.startsWith("video/")) return;
    if (cameraState !== "off") stopCamera();
    setReady(false);
    setSrc(URL.createObjectURL(f));
  };

  /* ───────── automatic delivery analysis ───────── */
  useEffect(() => {
    if (!src || !ready) return;
    const ctl = new AbortController();
    let cancelled = false;
    setBusy(true); setPct(0); setStatus("scanning"); setValidation(""); setCurrent(null);
    const started = performance.now();

    scanVideo(videoRef.current, {
      fps, signal: ctl.signal, onProgress: (p) => !cancelled && setPct(p),
    }).then((res) => {
      if (cancelled) return;
      const ms = Math.round(performance.now() - started);
      if (!res) { setStatus("none"); setBusy(false); return; }
      const v = videoRef.current;
      const camC = { ...cam, cx: v.videoWidth / 2, cy: v.videoHeight / 2 };
      const world = trackToWorld(res.pts, camC);
      let ball;

      if (side === "batting") {
        /* Batting side: start the launch fit at bat contact (the low point
           where the ball starts rising), not at the bowler's release. */
        const contact = findContact(world);
        if (contact == null) {
          setStatus("invalid");
          setValidation("No bat contact found — this clip is not a completed shot.");
          setBusy(false);
          return;
        }
        const post = world.slice(contact);
        const shot = shotReport(post.length >= 3 ? post : world, { hand, ropeM: rope });
        const check = validateShot(shot);
        if (!check.ok) {
          setStatus("invalid");
          setValidation(`${check.reason}. Bowling stats are only logged for a real delivery.`);
          setBusy(false);
          return;
        }
        const power = shot ? batterPower(shot) : null;
        const runs = runsFromShot(shot);
        const landing = shot?.path?.[shot.path.length - 1] ?? null;
        ball = {
          id: `${Date.now()}-${Math.random()}`,
          n: deliveries.length + 1, side: "batting",
          speed: shot ? Math.round(shot.exitKmh) : null,
          lengthM: null, lengthZone: "–", line: "–", movement: "–",
          shot: shot ? shot.direction.region : "NO CONTACT",
          angleDeg: shot?.direction.angleDeg ?? null,
          power: power?.score ?? null, powerInfo: power,
          quality: power?.quality.label ?? null,
          carry: shot ? Math.round(shot.distance) : null,
          runs, dot: isDot(runs), ms,
          runDetail: estimateRuns(shot),
          landing: landing ? { x: landing.x, z: landing.z } : null,
          path: shot ? post : world,
          report: shot ? { ...shot, path: [...post, ...shot.path] } : null,
          shotResult: shot,
        };
      } else {
        /* Bowling side: bounce, length, line and swing. */
        const bowl = bowlReport(world, { hand, pitchLen });
        if (!bowl) { setStatus("invalid"); setValidation("No bounce found — record the ball from release to the batter."); setBusy(false); return; }
        const check = validateBowl(bowl, world, { pitchLen });
        if (!check.ok) { setStatus("invalid"); setValidation(`${check.reason} — no delivery was logged.`); setBusy(false); return; }
        const post = world.filter((p) => p.t > bowl.bounce.t && p.y > bowl.bounce.y + 0.18);
        const shot = post.length >= 3 ? shotReport(post, { hand, ropeM: rope }) : null;
        const power = shot ? batterPower(shot) : null;
        const runs = runsFromShot(shot);
        // Project the tracked z(t) to the batting crease; a short clip is not
        // the whole pitch, and the old "first point at z <= pitchLen" read a
        // few centimetres of flight as a 300 km/h delivery.
        const measured = bowlSpeed(world, { pitchLen });
        const speedKmh = measured ? Math.round(measured.kmh) : null;
        ball = {
          id: `${Date.now()}-${Math.random()}`,
          n: deliveries.length + 1, side: "bowling",
          speed: speedKmh,
          lengthM: bowl.lengthM, lengthZone: bowl.length.label,
          line: bowl.line.label, lineSide: bowl.line.side,
          movement: bowl.direction.label, moveCm: bowl.direction.cm, swingKind: bowl.direction.kind,
          shot: power ? shot.direction.region : "DOT BALL",
          angleDeg: shot?.direction.angleDeg ?? null,
          power: power?.score ?? null, powerInfo: power,
          quality: power?.quality.label ?? null,
          carry: power ? Math.round(shot.distance) : null,
          runs, dot: isDot(runs), ms,
          pace: measured, runDetail: estimateRuns(shot),
          bounce: { x: bowl.bounce.x, z: bowl.bounce.z, xr: bowl.bounce.xr },
          path: world, report: bowl, shotResult: shot,
        };
      }
      ball.broadcast = broadcastCall(ball);
      setCurrent(ball);
      setDeliveries((log) => [...log, { ...ball, path: undefined, report: undefined, shotResult: undefined }]);
      setStatus("done"); setBusy(false);
      speak(ball.broadcast);
    }).catch((e) => {
      if (cancelled || e.name === "AbortError") return;
      setStatus("none"); setBusy(false);
    });
    return () => { cancelled = true; ctl.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, ready, fps, cam, hand, rope, pitchLen, side]);

  const setRuns = (runs) => {
    if (!current) return;
    const next = { ...current, runs, extras: 0, batterRuns: runs > 0 ? runs : 0, legalBall: true,
      dot: isDot(runs), shot: isDot(runs) ? "DOT BALL" : current.shot,
      runDetail: { ...(current.runDetail || {}), reason: "Corrected manually" } };
    next.broadcast = broadcastCall(next);
    setCurrent(next);
    setDeliveries((log) => log.map((d, i) => (i === log.length - 1 ? { ...d, runs, extras: 0, batterRuns: runs > 0 ? runs : 0, legalBall: true, dot: runs === 0 } : d)));
  };

  const setExtra = (type) => {
    if (!current) return;
    const illegal = type === "Wide" || type === "No-ball";
    const next = { ...current, runs: 1, extras: 1, batterRuns: 0, extraType: type, legalBall: !illegal, dot: false,
      runDetail: { ...(current.runDetail || {}), reason: `${type} · 1 extra` } };
    next.broadcast = broadcastCall(next);
    setCurrent(next);
    setDeliveries((log) => log.map((d, i) => i === log.length - 1 ? { ...d, runs: 1, extras: 1, batterRuns: 0, extraType: type, legalBall: !illegal, dot: false } : d));
  };

  /* ───────── scorecard maths (pure, tested) ───────── */
  const stats = useMemo(() => matchStats(deliveries), [deliveries]);
  const lastOver = useMemo(() => lastOverAnalysis(deliveries), [deliveries]);
  const wagon = useMemo(() => wagonWheel(deliveries), [deliveries]);
  const overDone = stats.balls > 0 && stats.balls % 6 === 0;

  return (
    <div className="mc">
      <header className="mc-head">
        <h1>Match centre <span>ball-by-ball · dot balls included · bowling + batting</span></h1>
        <div className="mc-head-actions">
          <div className="mc-seg">
            <button className={side === "bowling" ? "on" : ""} onClick={() => setSide("bowling")}>Bowling</button>
            <button className={side === "batting" ? "on" : ""} onClick={() => setSide("batting")}>Batting</button>
          </div>
          <button className={voice ? "on" : ""} onClick={() => setVoice((v) => !v)}>{voice ? "🔊 Audio on" : "🔇 Audio off"}</button>
          {current && <button onClick={() => speak(current.broadcast)}>Repeat call</button>}
          <button onClick={() => { setDeliveries([]); setCurrent(null); }}>New match</button>
        </div>
      </header>

      <div className="mc-score">
        <div><b>{stats.runs}/{stats.wickets}</b><span>RUNS / WKTS</span></div>
        <div><b>{stats.overs}</b><span>OVERS · {stats.events} EVENTS</span></div>
        <div><b>{fmt(stats.runRate, 2)}</b><span>RUN RATE</span></div>
        <div><b>{stats.dots}</b><span>DOT BALLS</span></div>
        <div><b>{stats.fours} / {stats.sixes}</b><span>4s / 6s</span></div>
        <div><b>{stats.extras}</b><span>EXTRAS</span></div>
        <div><b>{stats.avgMs || "–"}<small> ms</small></b><span>AVG ANALYSIS</span></div>
      </div>

      <div className="mc-grid">
        <section className="mc-left">
          {!src ? (
            <div className="mc-inputs">
              {(cameraState === "off" || cameraState === "error" || cameraState === "starting") && (
                <label className="mc-drop">
                  <input type="file" accept="video/*" onChange={onFile} hidden />
                  Drop a video, or click to choose
                </label>
              )}
              {cameraState === "off" || cameraState === "error" || cameraState === "starting" ? (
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
              ) : (
                <div className="mc-live">
                  <video ref={camVideoRef} muted playsInline autoPlay />
                  <div className="mc-cam-bar">
                    {cameraState === "recording" ? (
                      <><span className="mc-rec">● REC {recordLeft.toFixed(1)}s</span>
                        <button onClick={() => { clearInterval(recorderRef.current?._ticker); if (recorderRef.current?.state !== "inactive") { recorderRef.current.onstop = null; recorderRef.current.stop(); } setCameraState("live"); }}>Cancel</button></>
                    ) : (
                      <><button className="go" onClick={recordBall}>● Record one ball</button>
                        <button onClick={stopCamera}>Close camera</button></>
                    )}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <>
              <video ref={videoRef} src={src} muted playsInline className="mc-video"
                onLoadedMetadata={(e) => {
                  setReady(true);
                  setCam((c) => ({ ...c, f: focalFromFov(e.target.videoWidth, e.target.videoHeight) }));
                }} />
              <div className="mc-bar">
                <button onClick={() => { setSrc(null); setReady(false); }}>Change source</button>
                <label>FPS <select value={fps} onChange={(e) => setFps(+e.target.value)}>
                  {[24, 30, 60, 120, 240].map((f) => <option key={f}>{f}</option>)}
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
              {busy && <div className="mc-progress"><i style={{ width: `${pct * 100}%` }} /> Analysing delivery…</div>}
              {status === "none" && !busy && <p className="mc-warn">No ball found. Try a steadier clip or lower the fps setting.</p>}
              {status === "invalid" && !busy && <p className="mc-warn">{validation}</p>}
            </>
          )}
        </section>

        <aside className="mc-right">
          <h2>Last delivery</h2>
          {current ? (
            <>
              <div className="mc-last">
                <div className="mc-big">{current.dot ? "DOT" : current.runs}<small>{current.dot ? " ball" : " runs"}</small></div>
                <div className="mc-tags">
                  <span className="mc-side-tag">{current.side === "batting" ? "BAT" : "BOWL"}</span>
                  <span>{current.speed ? `${current.speed} km/h ${current.side === "batting" ? "exit" : ""}` : "–"}</span>
                  {current.side === "bowling" ? (
                    <>
                      <span>{current.lengthZone} · {fmt(current.lengthM, 1)} m</span>
                      <span>{current.line}</span>
                      <span>{current.movement}</span>
                    </>
                  ) : (
                    <span>{current.carry ? `${current.carry} m carry` : "no carry"}</span>
                  )}
                  <span>{current.shot}</span>
                  {current.power != null && <span className="mc-power">POWER {current.power} · {current.quality}</span>}
                </div>
              </div>
              <p className="mc-commentary"><span className="mc-live">LIVE</span>{current.broadcast || broadcastCall(current)}</p>
              <p className="mc-note">{current.runDetail?.reason || (current.dot ? "No bat contact" : "Manual run correction")}
                <br />Analysed in {current.ms} ms{current.pace?.method ? ` · pace ${current.pace.method} over ${fmt(current.pace.dist, 1)} m in ${fmt(current.pace.dt, 2)} s` : ""}</p>
              <div className="mc-runs">
                {[0, 1, 2, 3, 4, 6].map((r) => (
                  <button key={r} className={current.runs === r ? "on" : ""} onClick={() => setRuns(r)}>{r === 0 ? "DOT" : r}</button>
                ))}
                <button className="mc-wicket" onClick={() => setRuns(-1)}>W</button>
              </div>
              <div className="mc-runs mc-extras" aria-label="Correct this delivery as an extra">
                {[
                  ["Wide", "WD"], ["No-ball", "NB"], ["Bye", "B"], ["Leg-bye", "LB"],
                ].map(([type, label]) => (
                  <button key={type} className={current.extraType === type ? "on" : ""} onClick={() => setExtra(type)} title={type}>{label}</button>
                ))}
              </div>
            </>
          ) : <p className="mc-note">Record or drop a ball. Speed, line, length, shot impact and dot balls are logged automatically.</p>}

          <h2>Over summary</h2>
          <div className="mc-overs">
            {stats.perOver.length ? stats.perOver.map((o) => (
              <div key={o.over}><b>{o.over}</b><span>{o.runs} runs</span><span>{o.dots} dots</span>{o.wickets ? <span>{o.wickets} wkt</span> : null}</div>
            )) : <p className="mc-note">No completed over yet.</p>}
          </div>

          {overDone && (
            <>
              <h2>Wagon wheel · after 6 balls</h2>
              <WagonWheel data={lastOver.wheel} ropeM={rope} title={`Over ${Math.floor(deliveries.length / 6)} summary`} />
              <p className="mc-note">
                Last over: {lastOver.runs} runs, {lastOver.dots} dots
                {lastOver.avgSwingCm != null ? `, avg swing ${lastOver.avgSwingCm} cm` : ""}
                {lastOver.avgSpeed ? `, avg speed ${lastOver.avgSpeed} km/h` : ""}.
              </p>
            </>
          )}

          <h2>Deliveries</h2>
          <div className="mc-table-wrap">
            <table className="mc-table">
              <thead><tr><th>#</th><th>Runs</th><th>Ex</th><th>Side</th><th>Speed</th><th>Length</th><th>Line</th><th>Shot</th><th>Power</th><th>ms</th></tr></thead>
              <tbody>{[...deliveries].reverse().map((d, i) => (
                <tr key={d.id} className={d.dot ? "dot" : ""}>
                  <td>{deliveries.length - i}</td>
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

      {current && (
        <section className="mc-below">
          <div className="mc-map-head">
            <h2>Ground map · {current.side === "batting" ? "wagon wheel + fielding" : "pitch below · bounce map"}</h2>
            <div className="mc-seg">
              <button className={view === "3d" ? "on" : ""} onClick={() => setView("3d")}>3D ground</button>
              <button className={view === "field" ? "on" : ""} onClick={() => setView("field")}>Wagon + field</button>
              <button className={view === "heat" ? "on" : ""} onClick={() => setView("heat")}>
                {current.side === "batting" ? "All shots" : "All bounces"}
              </button>
              <button className={view === "wagon" ? "on" : ""} onClick={() => setView("wagon")}>Wagon wheel</button>
            </div>
          </div>
          {view === "3d" ? (
            <Suspense fallback={<p className="mc-note">Loading 3D ground…</p>}>
              <Field3D mode={current.side === "batting" ? "batter" : "bowler"}
                report={current.report} points={current.path} ropeM={rope} hand={hand}
                power={current.powerInfo} score={stats} runs={current.runs > 0 ? current.runs : 0}
                deliveries={deliveries} />
            </Suspense>
          ) : view === "field" ? (
            <WagonField shots={deliveries} deliveries={deliveries} hand={hand} ropeM={rope} />
          ) : view === "wagon" ? (
            <WagonWheel data={wagon} ropeM={rope} title="All shots wagon wheel" />
          ) : current.side === "batting" ? (
            <ShotHeat deliveries={deliveries} ropeM={rope} />
          ) : (
            <BounceHeat deliveries={deliveries} />
          )}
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

const RUN_COLOR = (r) => (r === 6 ? "#e5383b" : r === 4 ? "#ffd166" : r === 3 ? "#f4a261"
  : r === 2 ? "#5da9e9" : r === 1 ? "#7bd389" : "#8fa3b5");

/** Wagon wheel: real shot angles/runs, eight production fielding sectors. */
function WagonWheel({ data = [], title = "Wagon wheel", ropeM = 65 }) {
  const cx = 150, cy = 150, R = 118;
  const maxRuns = Math.max(1, ...data.map((d) => d.runs));
  const at = (deg, r) => {
    const a = (deg * Math.PI) / 180;
    return [cx + Math.sin(a) * r, cy - Math.cos(a) * r];
  };
  const wedge = (lo, hi, r) => {
    const [x0, y0] = at(lo, r), [x1, y1] = at(hi, r);
    return `M ${cx} ${cy} L ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 ${hi - lo > 180 ? 1 : 0} 1 ${x1.toFixed(1)} ${y1.toFixed(1)} Z`;
  };
  const totalRuns = data.reduce((a, d) => a + d.runs, 0);
  const totalBalls = data.reduce((a, d) => a + d.balls, 0);
  return (
    <svg viewBox="0 0 300 300" className="mc-heat" role="img" aria-label={title}>
      <circle cx={cx} cy={cy} r={R + 4} fill="#132b1c" stroke="#f7fbff" strokeWidth="2" />
      {WAGON_ZONES.map((z) => {
        const d = data.find((x) => x.region === z.key) || { runs: 0, balls: 0 };
        const fill = d.balls ? `rgba(229,56,59,${(.14 + d.runs / maxRuns * .6).toFixed(2)})` : "rgba(255,255,255,.025)";
        const [tx, ty] = at((z.lo + z.hi) / 2, R * .63);
        return (
          <g key={z.key}>
            <path d={wedge(z.lo, z.hi, R)} fill={fill} stroke="rgba(255,255,255,.32)" strokeWidth="1">
              <title>{`${z.key}: ${d.runs} runs off ${d.balls} balls`}</title>
            </path>
            <text x={tx} y={ty - 3} textAnchor="middle" className="mc-heat-label" fontSize="7.5">{z.key}</text>
            {d.balls ? <text x={tx} y={ty + 8} textAnchor="middle" fill="#ffd166" fontSize="9" fontWeight="700">{d.runs}/{d.balls}</text> : null}
          </g>
        );
      })}
      {data.flatMap((z) => z.shots || []).filter((s) => Number.isFinite(s.angleDeg))
        .map((s, i, arr) => {
          const r = Math.max(14, Math.min(R - 5, ((s.carry || 18) / ropeM) * R * .9));
          const [x, y] = at(s.angleDeg, r);
          const c = RUN_COLOR(s.runs);
          return (
            <g key={s.id ?? i}>
              <line x1={cx} y1={cy} x2={x.toFixed(1)} y2={y.toFixed(1)} stroke={c} strokeWidth={s.runs >= 4 ? 2.4 : 1.6} opacity=".85" />
              <circle cx={x.toFixed(1)} cy={y.toFixed(1)} r={s.runs >= 4 ? 5 : 4} fill={c} stroke="#fff" strokeWidth="1">
                <title>{`${s.region}: ${s.runs} run${s.runs === 1 ? "" : "s"} · ${Math.round(s.carry || 0)} m carry${s.power != null ? ` · power ${s.power}` : ""}`}</title>
              </circle>
              {arr.length <= 12 && <text x={x + 5} y={y - 4} fill="#fff" fontSize="8" fontWeight="700">{s.runs}</text>}
            </g>
          );
        })}
      <circle cx={cx} cy={cy} r="11" fill="#c3a074" stroke="#fff" />
      <text x={cx} y={295} textAnchor="middle" className="mc-heat-label">{title} · {totalRuns} runs / {totalBalls} shots</text>
    </svg>
  );
}

/** Batting impact map: zoomable from the batter, with shot rays and run labels. */
function ShotHeat({ deliveries, ropeM }) {
  const [zoom, setZoom] = useState(1);
  const R = 120, cx = 150, cy = 175;
  const sx = (x) => cx + (x / ropeM) * R;
  const sy = (z) => cy - (z / ropeM) * R;
  const pts = deliveries.filter((d) => d.landing);
  const half = 150 / zoom;
  const vb = `${cx - half} ${cy - half} ${half * 2} ${half * 2 * (310 / 300)}`;
  return (
    <div className="mc-shotmap">
      <div className="mc-seg">
        <button onClick={() => setZoom((z) => Math.max(1, +(z - .5).toFixed(1)))} aria-label="Zoom out">−</button>
        <button onClick={() => setZoom((z) => Math.min(3, +(z + .5).toFixed(1)))} aria-label="Zoom in">+</button>
      </div>
      <svg viewBox={vb} className="mc-heat" role="img" aria-label="All batting landing points">
        <circle cx={cx} cy={cy} r={R} fill="#1a3a27" stroke="#f7fbff" strokeWidth="2" />
        <circle cx={cx} cy={cy} r={(27.43 / ropeM) * R} fill="none" stroke="#f7fbff" strokeOpacity=".28" strokeDasharray="4 4" />
        <rect x={sx(-1.524)} y={sy(PITCH_M)} width={(3.048 / ropeM) * R} height={(PITCH_M / ropeM) * R}
          fill="#c3a074" stroke="#fff" strokeOpacity=".7" />
        {WAGON_ZONES.map((z) => {
          const a0 = (z.lo * Math.PI) / 180, a1 = (z.hi * Math.PI) / 180;
          const p = (r, a) => [cx + Math.sin(a) * r, cy - Math.cos(a) * r];
          const [x0, y0] = p(6, a0), [x1, y1] = p(R, a0), [x2, y2] = p(R, a1), [x3, y3] = p(6, a1);
          return <path key={z.key}
            d={`M ${x0} ${y0} L ${x1} ${y1} A ${R} ${R} 0 0 1 ${x2} ${y2} L ${x3} ${y3} Z`}
            fill="rgba(255,255,255,.025)" stroke="rgba(255,255,255,.16)" strokeWidth=".7"><title>{z.key}</title></path>;
        })}
        {pts.map((d, i) => {
          const x = sx(d.landing.x), y = sy(d.landing.z);
          const c = RUN_COLOR(d.runs === -1 ? 0 : d.runs);
          const size = 4 + Math.min(4, (d.carry || 0) / 22) + (d.power || 0) / 40;
          return (
            <g key={d.id ?? i}>
              <line x1={cx} y1={cy - 4} x2={x} y2={y} stroke={c} strokeWidth={d.runs >= 4 ? 2.3 : 1.5} opacity=".7" />
              <circle cx={x} cy={y} r={size} fill={c} stroke="#fff" strokeWidth="1.3">
                <title>{`Shot ${i + 1}: ${d.shot}, ${d.runs} run${d.runs === 1 ? "" : "s"}, ${d.carry} m carry, power ${d.power ?? "–"}`}</title>
              </circle>
              <text x={x + 6} y={y - 6} fill="#fff" fontSize="9" fontWeight="700">{d.runs === -1 ? "W" : d.runs}</text>
            </g>
          );
        })}
        <circle cx={cx} cy={cy - 4} r="5" fill="#eaf2f7" />
        <text x={cx} y={cy + 14} textAnchor="middle" className="mc-heat-label" fontSize="8">BATTER</text>
      </svg>
      <div className="mc-legend">
        {[[0, "dot"], [1, "1 run"], [2, "2 runs"], [3, "3 runs"], [4, "four"], [6, "six"]].map(([r, label]) => (
          <span key={r}><i style={{ background: RUN_COLOR(r) }} />{label}</span>
        ))}
        <span>{pts.length} shots · rope {ropeM} m · zoom {zoom}×</span>
      </div>
    </div>
  );
}
