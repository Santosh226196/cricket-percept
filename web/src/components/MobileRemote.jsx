import { useEffect, useRef, useState } from "react";

const readBase64 = (blob) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
  reader.onerror = () => reject(reader.error || new Error("Could not read the clip."));
  reader.readAsDataURL(blob);
});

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
  const [hand, setHand] = useState("right");
  const [side, setSide] = useState("bowling");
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
      streamRef.current = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      setCamera("live");
    } catch (e) {
      setCamera("error");
      setCamError(e?.message || "Camera permission was blocked. Use Choose clip instead.");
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
    setLast(`Sending ${name}…`);
    try {
      const data = await readBase64(blob);
      wsRef.current.send(JSON.stringify({
        type: "video",
        name,
        mime: blob.type || "video/webm",
        secs,
        data,
        meta: { hand, side, device: navigator.userAgent.slice(0, 120) },
      }));
      setLast("Clip sent. The laptop is analysing it now.");
      setMessage("");
    } catch (e) {
      setLast(e?.message || "Could not send the clip.");
    } finally {
      setSending(false);
    }
  };

  const record = () => {
    const stream = streamRef.current;
    if (!stream || !window.MediaRecorder) {
      setCamError("This phone browser cannot record video. Choose a clip from the gallery instead.");
      return;
    }
    const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    const mime = types.find((t) => MediaRecorder.isTypeSupported(t));
    let rec;
    try {
      rec = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 1400000 } : { videoBitsPerSecond: 1400000 });
    } catch { rec = new MediaRecorder(stream); }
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
    if (!file || !file.type.startsWith("video/")) return;
    sendBlob(file, file.name || "phone-clip.mp4");
  };

  const laptopLink = online.laptop > 0;
  return (
    <div className="mr">
      <header className="mr-head">
        <div className="mr-brand"><b>Cricket Percept</b><span>phone camera remote</span></div>
        <span className={`mr-state ${state}`}><i />{laptopLink ? "Laptop linked" : state === "waiting" ? "Waiting for laptop" : state === "error" ? "Relay offline" : "Connecting"}</span>
      </header>

      {!joined ? (
        <form className="mr-join" onSubmit={join}>
          <h1>Pair with the laptop</h1>
          <p>Enter the 6-character code shown on the laptop's Match Centre.</p>
          <input value={code} onChange={(e) => setCode(e.target.value.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8))}
            placeholder="AB12CD" autoCapitalize="characters" autoComplete="off" aria-label="Pairing code" />
          <button type="submit" disabled={!code}>Connect phone</button>
        </form>
      ) : (
        <>
          <div className="mr-pair">
            <span>Room <b>{code}</b></span>
            <span>{online.mobile} phone · {online.laptop} laptop</span>
            <button type="button" onClick={() => { setJoined(false); stopCamera(); }}>Change code</button>
          </div>

          <div className="mr-preview">
            {camera === "live" ? (
              <video ref={videoRef} muted playsInline autoPlay />
            ) : (
              <div className="mr-empty">
                <b>{camera === "starting" ? "Opening camera…" : "Camera preview"}</b>
                <span>Record release → bounce → shot. The laptop analyses it automatically.</span>
              </div>
            )}
            {recording && <div className="mr-rec">● REC {left.toFixed(1)}s</div>}
            <div className="mr-scan" />
          </div>

          <div className="mr-settings">
            <label>Seconds<select value={secs} onChange={(e) => setSecs(+e.target.value)} disabled={recording}>
              {[4, 5, 6, 8, 10, 12, 15].map((n) => <option key={n} value={n}>{n}s</option>)}
            </select></label>
            <label>Batting<select value={hand} onChange={(e) => setHand(e.target.value)} disabled={recording}>
              <option value="right">Right-hand</option><option value="left">Left-hand</option>
            </select></label>
            <label>Mode<select value={side} onChange={(e) => setSide(e.target.value)} disabled={recording}>
              <option value="bowling">Bowling</option><option value="batting">Batting</option><option value="both">Both</option>
            </select></label>
          </div>

          <div className="mr-actions">
            {camera === "off" || camera === "error" ? (
              <button className="mr-primary" type="button" onClick={startCamera} disabled={sending}>Open camera</button>
            ) : recording ? (
              <button className="mr-stop" type="button" onClick={cancel}>Cancel recording</button>
            ) : (
              <button className="mr-primary" type="button" onClick={record} disabled={sending || !laptopLink}>● Record one ball</button>
            )}
            <button type="button" onClick={() => fileRef.current?.click()} disabled={sending || recording}>Choose clip</button>
            {camera === "live" && !recording && <button type="button" onClick={stopCamera}>Close camera</button>}
            <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => { chooseFile(e.target.files?.[0]); e.target.value = ""; }} />
          </div>

          {!laptopLink && <p className="mr-warn">Open the laptop Match Centre first so the relay is running. Recording unlocks when the laptop is linked.</p>}
          {camError && <p className="mr-warn">{camError}</p>}
          {(last || message) && <p className="mr-status">{last || message}</p>}

          <div className="mr-tips">
            <h2>Production flow</h2>
            <ol>
              <li><b>Frame the pitch</b> from the front, behind the bowler (umpire side). Keep both sets of stumps and the bowler in shot.</li>
              <li><b>Start the phone camera</b>, then press record as the bowler releases.</li>
              <li><b>Watch the laptop</b> — it scans the clip, logs the delivery, updates the pitch map, wagon wheel and score strip.</li>
              <li><b>Review</b> the clip and correct runs or extras on the laptop if needed. The phone stays a camera remote.</li>
            </ol>
            <p>Camera access needs HTTPS on most phones. On plain Wi-Fi HTTP, use <b>Choose clip</b> from the phone gallery — the same relay and analysis flow works.</p>
          </div>
        </>
      )}
    </div>
  );
}
