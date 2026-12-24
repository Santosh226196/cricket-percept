import { useEffect, useRef, useState } from "react";
import { CAMERA_REQUEST, cameraProblem, cameraQuality, makeRecorder } from "../lib/cameraRecorder";
import { uploadVideo } from "../lib/serverEngine";

function useRemoteSocket(code) {
  const [state, setState] = useState("idle");
  const [online, setOnline] = useState({ laptop: 0, mobile: 0 });
  const [message, setMessage] = useState("");
  const wsRef = useRef(null);
  const retryRef = useRef(null);
  const aliveRef = useRef(true);

  useEffect(() => {
    if (!code) return undefined;
    aliveRef.current = true;
    let retry = 0;
    const connect = () => {
      if (!aliveRef.current) return;
      setState((s) => (s === "paired" ? s : "connecting"));
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      let ws;
      try { ws = new WebSocket(`${proto}//${location.host}/remote-ws`); }
      catch { setState("error"); return; }
      wsRef.current = ws;
      ws.onopen = () => {
        retry = 0;
        ws.send(JSON.stringify({ type: "join", role: "mobile", code }));
      };
      ws.onmessage = (event) => {
        let msg;
        try { msg = JSON.parse(event.data); } catch { return; }
        if (msg.type === "joined" || msg.type === "peers") {
          const next = { laptop: msg.peers?.laptop ?? msg.laptop ?? 0, mobile: msg.peers?.mobile ?? msg.mobile ?? 0 };
          setOnline(next);
          setState(next.laptop > 0 ? "paired" : "waiting");
        }
        if (msg.type === "status" && msg.text) setMessage(msg.text);
      };
      ws.onerror = () => setState((s) => (s === "paired" ? s : "error"));
      ws.onclose = () => {
        if (!aliveRef.current) return;
        setState("connecting");
        retry = Math.min(retry + 1, 8);
        retryRef.current = window.setTimeout(connect, 600 + retry * 500);
      };
    };
    connect();
    return () => {
      aliveRef.current = false;
      clearTimeout(retryRef.current);
      if (wsRef.current) {
        wsRef.current.onclose = null;
        wsRef.current.close();
      }
    };
  }, [code]);

  return { state, online, message, setMessage, wsRef };
}

export default function MobileRemote() {
  const initial = new URLSearchParams(location.search).get("code") || localStorage.getItem("cricket-remote-code") || "";
  const [code, setCode] = useState(initial.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8));
  const [joined, setJoined] = useState(Boolean(initial));
  const [secs, setSecs] = useState(6);
  const [hand, setHand] = useState("auto");
  const [side, setSide] = useState("both");
  const [quality, setQuality] = useState(null);
  const [camera, setCamera] = useState("off");
  const [camError, setCamError] = useState("");
  const [recording, setRecording] = useState(false);
  const [left, setLeft] = useState(0);
  const [sending, setSending] = useState(false);
  const [last, setLast] = useState("");
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const fileRef = useRef(null);
  const { state, online, message, setMessage, wsRef } = useRemoteSocket(joined ? code : "");

  useEffect(() => {
    if (joined && code) {
      try { localStorage.setItem("cricket-remote-code", code); } catch { /* storage disabled */ }
    }
  }, [joined, code]);

  useEffect(() => {
    if (camera === "live" && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [camera]);

  useEffect(() => () => {
    clearInterval(recorderRef.current?._ticker);
    streamRef.current?.getTracks().forEach((t) => t.stop());
  }, []);

  const startCamera = async () => {
    setCamError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError("This browser does not expose a camera. Choose a clip from the phone instead.");
      return;
    }
    setCamera("starting");
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia(CAMERA_REQUEST);
      setQuality(cameraQuality(streamRef.current));
      setCamera("live");
    } catch (e) {
      setCamera("error");
      setCamError(cameraProblem(e));
    }
  };

  const stopCamera = () => {
    clearInterval(recorderRef.current?._ticker);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCamera("off");
    setRecording(false);
  };

  const sendBlob = async (blob, name) => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      setLast("Not connected to the laptop yet.");
      return;
    }
    setSending(true);
    setMessage("");
    setLast("Sending the clip…");
    const sent = await uploadVideo(blob, { onProgress: (share) => setLast(`Sending the clip: ${Math.min(99, Math.round(share * 100))}%`) });
    setSending(false);
    if (sent.error) { setLast(sent.error); return; }
    // The connection may have been renewed while a long clip was sent.
    if (wsRef.current?.readyState !== WebSocket.OPEN) { setLast("The laptop was lost while sending. Choose the clip again."); return; }
    wsRef.current.send(JSON.stringify({ type: "video", clip: sent.clip, name, secs: sent.seconds, meta: { hand, side } }));
    setLast("Clip sent.");
  };

  const record = () => {
    const stream = streamRef.current;
    if (!stream || !window.MediaRecorder) {
      setCamError("This phone browser cannot record video. Choose a clip from the gallery instead.");
      return;
    }
    const rec = makeRecorder(stream);
    chunksRef.current = [];
    rec.ondataavailable = (e) => { if (e.data?.size) chunksRef.current.push(e.data); };
    rec.onstop = () => {
      clearInterval(rec._ticker);
      setRecording(false);
      const blob = new Blob(chunksRef.current, { type: rec.mimeType || "video/webm" });
      const ext = rec.mimeType?.includes("mp4") ? "mp4" : "webm";
      sendBlob(blob, `phone-ball-${Date.now()}.${ext}`);
    };
    recorderRef.current = rec;
    rec.start(250);
    setRecording(true);
    setLeft(secs);
    const started = Date.now();
    rec._ticker = setInterval(() => {
      const remaining = Math.max(0, secs - (Date.now() - started) / 1000);
      setLeft(remaining);
      if (remaining <= 0 && rec.state !== "inactive") rec.stop();
    }, 100);
  };

  const finish = () => {
    const rec = recorderRef.current;
    if (rec && rec.state !== "inactive") rec.stop();
  };

  const cancel = () => {
    const rec = recorderRef.current;
    clearInterval(rec?._ticker);
    if (rec && rec.state !== "inactive") { rec.onstop = null; rec.stop(); }
    chunksRef.current = [];
    setRecording(false);
    setLeft(0);
  };

  const join = (e) => {
    e.preventDefault();
    const clean = code.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8);
    if (!clean) return;
    localStorage.setItem("cricket-remote-code", clean);
    setCode(clean);
    setJoined(true);
  };

  const chooseFile = (file) => {
    if (!file) return;
    if (file.type && !file.type.startsWith("video/")) { setLast("That file is not a video."); return; }
    sendBlob(file, file.name || "phone-clip.mp4");
  };

  const laptopLink = online.laptop > 0;
  return (
    <div className="mr">
      <header className="mr-head">
        <h1>Phone <b>camera</b></h1>
        <span className={`mr-state ${state}`}><i />{laptopLink ? "Laptop linked" : state === "waiting" ? "Waiting for laptop" : state === "error" ? "Laptop not found" : joined && code ? "Connecting" : "Not paired"}</span>
      </header>

      {!joined ? (
        <form className="mr-join" onSubmit={join}>
          <h2>Pair with the laptop</h2>
          <p>Enter the 6-character code shown on the laptop, under Video analysis.</p>
          <input value={code} onChange={(e) => setCode(e.target.value.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8))}
            placeholder="AB12CD" autoCapitalize="characters" autoComplete="off" aria-label="Pairing code" />
          <button type="submit" disabled={!code}>Connect phone</button>
        </form>
      ) : (
        <>
          <div className="mr-pair">
            <span>Code <b>{code}</b></span>
            <span>{online.mobile} phone · {online.laptop} laptop</span>
            <button type="button" onClick={() => { setJoined(false); stopCamera(); }}>Change code</button>
          </div>

          <div className="mr-preview">
            {camera === "live" ? (
              <video ref={videoRef} muted playsInline autoPlay />
            ) : (
              <div className="mr-empty">
                <b>{camera === "starting" ? "Opening camera…" : "Camera preview"}</b>
                <span>Film one ball from release to shot. The laptop analyses it.</span>
              </div>
            )}
            {recording && <div className="mr-rec">● REC {left.toFixed(1)}s</div>}
            <div className="mr-scan" />
          </div>

          <div className="mr-settings">
            <label>Seconds<select value={secs} onChange={(e) => setSecs(+e.target.value)} disabled={recording}>
              {[4, 5, 6, 8, 10, 12, 15].map((n) => <option key={n} value={n}>{n}s</option>)}
            </select></label>
            <label>Batter<select value={hand} onChange={(e) => setHand(e.target.value)} disabled={recording}>
              <option value="auto">Auto</option><option value="right">Right-hand</option><option value="left">Left-hand</option>
            </select></label>
            <label>Analyse<select value={side} onChange={(e) => setSide(e.target.value)} disabled={recording}>
              <option value="both">Both</option><option value="bowling">Bowling</option><option value="batting">Batting</option>
            </select></label>
          </div>

          <div className="mr-actions">
            {camera === "off" || camera === "error" ? (
              <button className="mr-primary" type="button" onClick={startCamera} disabled={sending}>Open camera</button>
            ) : recording ? (
              <>
                <button className="mr-stop" type="button" onClick={finish}>Stop and send</button>
                <button type="button" onClick={cancel}>Cancel recording</button>
              </>
            ) : (
              <button className="mr-primary" type="button" onClick={record} disabled={sending || !laptopLink}>Record one ball</button>
            )}
            <button type="button" onClick={() => fileRef.current?.click()} disabled={sending || recording || !laptopLink}>Choose clip</button>
            {camera === "live" && !recording && <button type="button" onClick={stopCamera}>Close camera</button>}
            <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => { chooseFile(e.target.files?.[0]); e.target.value = ""; }} />
          </div>

          {!laptopLink && <p className="mr-warn">On the laptop, open Video analysis and then "Use a phone as the camera". The code there must be {code}.</p>}
          {camError && <p className="mr-warn">{camError}</p>}
          {camera === "live" && quality?.weak && <p className="mr-warn">This camera gives {quality.text}. {quality.weak}</p>}
          {(message || last) && <p className="mr-status" role="status">{message || last}</p>}

          <div className="mr-tips">
            <h2>How to film</h2>
            <ol>
              <li><b>Frame the pitch</b> from the front, behind the bowler (umpire side). Keep both sets of stumps and the bowler in shot.</li>
              <li><b>Start the phone camera</b>, then press record as the bowler releases.</li>
              <li><b>Watch the laptop</b>: it reads the clip and adds the ball to the score, the pitch map and the wagon wheel.</li>
              <li><b>Review</b> the clip and correct runs or extras on the laptop if needed.</li>
            </ol>
            <p>For the best result, film with the phone's own camera app at 60 fps or more and send the video with <b>Choose clip</b>. A whole over in one video works too.</p>
          </div>
        </>
      )}
    </div>
  );
}
