import { useEffect, useMemo, useRef, useState } from "react";
import QrCode from "./QrCode";
import "./RemoteDock.css";

const isLoopback = () => ["localhost", "127.0.0.1", "::1"].includes(location.hostname);

function base64Blob(data, mime = "video/webm") {
  const bin = atob(data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime || "video/webm" });
}

/** Laptop side of the local phone-camera relay. */
export default function RemoteDock({ code, onClip, onRemoteStatus, onNewCode }) {
  const [link, setLink] = useState("");
  const [status, setStatus] = useState("connecting");
  const [peers, setPeers] = useState({ laptop: 0, mobile: 0 });
  const [last, setLast] = useState("");
  const [copied, setCopied] = useState(false);
  const wsRef = useRef(null);
  const retryRef = useRef(null);
  const aliveRef = useRef(true);
  const clipRef = useRef(onClip);
  const statusRef = useRef(onRemoteStatus);
  clipRef.current = onClip;
  statusRef.current = onRemoteStatus;

  useEffect(() => {
    aliveRef.current = true;
    let retry = 0;
    const connect = () => {
      if (!aliveRef.current) return;
      setStatus((s) => (s === "paired" ? s : "connecting"));
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      let ws;
      try { ws = new WebSocket(`${proto}//${location.host}/remote-ws`); }
      catch { setStatus("error"); return; }
      wsRef.current = ws;
      ws.onopen = () => {
        retry = 0;
        ws.send(JSON.stringify({ type: "join", role: "laptop", code }));
        setStatus("waiting");
      };
      ws.onmessage = (event) => {
        let msg;
        try { msg = JSON.parse(event.data); } catch { return; }
        if (msg.type === "joined" || msg.type === "peers") {
          const next = { laptop: msg.peers?.laptop ?? msg.laptop ?? 0, mobile: msg.peers?.mobile ?? msg.mobile ?? 0 };
          setPeers(next);
          setStatus(next.mobile > 0 ? "paired" : "waiting");
        }
        if (msg.type === "video" && msg.data) {
          try {
            const blob = base64Blob(msg.data, msg.mime);
            const meta = { ...(msg.meta || {}), name: msg.name, secs: msg.secs, from: "phone" };
            setLast(`${msg.name || "phone clip"} · ${Number(msg.secs || 0).toFixed(1)} s · ${(blob.size / 1048576).toFixed(1)} MB`);
            clipRef.current?.(blob, meta);
            statusRef.current?.("received", "Phone clip received — analysing.");
            ws.send(JSON.stringify({ type: "status", state: "received", text: "Laptop received the clip. Analysing now." }));
          } catch (e) {
            setLast(`Could not read phone clip: ${e?.message || "bad data"}`);
          }
        }
        if (msg.type === "status" && msg.text) setLast(msg.text);
      };
      ws.onerror = () => setStatus((s) => (s === "paired" ? s : "error"));
      ws.onclose = () => {
        if (!aliveRef.current) return;
        setStatus("connecting");
        retry = Math.min(retry + 1, 8);
        retryRef.current = window.setTimeout(connect, 500 + retry * 450);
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

  useEffect(() => {
    let cancelled = false;
    setLink("");
    fetch("/local-ip")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data?.ip) return;
        if (isLoopback()) {
          if (/^(127\.|localhost)/i.test(String(data.ip))) return;
          const port = location.port ? `:${location.port}` : "";
          setLink(`${location.protocol}//${data.ip}${port}/remote?code=${encodeURIComponent(code)}`);
        }
      })
      .catch(() => {});
    if (!isLoopback()) setLink(`${location.origin}/remote?code=${encodeURIComponent(code)}`);
    return () => { cancelled = true; };
  }, [code]);

  const phoneLink = link || `${location.origin}/remote?code=${encodeURIComponent(code)}`;
  const loopback = isLoopback();
  const qrReady = !loopback || Boolean(link);
  const stateText = useMemo(() => {
    if (status === "paired") return "Phone connected";
    if (status === "waiting") return "Waiting for phone";
    if (status === "error") return "Relay offline";
    return "Connecting relay";
  }, [status]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(phoneLink);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setLast("Copy failed — select the link and copy it manually.");
    }
  };

  return (
    <div className={`remote-dock ${status}`}>
      <div className="remote-head">
        <div>
          <b>Phone camera remote</b>
          <span className={`remote-state ${status}`}><i />{stateText}</span>
        </div>
        <div className="remote-room">
          <span>Room</span>
          <div className="remote-code" title="Pairing code">{code}</div>
          {onNewCode && (
            <button type="button" className="remote-new" onClick={onNewCode} title="Start a fresh room for this Match Centre">
              New room
            </button>
          )}
        </div>
      </div>
      <div className="remote-body">
        <div className="remote-main">
          <div className="remote-steps">
            <span>1. Same Wi-Fi</span>
            <span>2. Scan the QR</span>
            <span>3. Record one delivery</span>
          </div>
          <div className="remote-link-row">
            <input value={phoneLink} readOnly aria-label="Phone remote link" onFocus={(e) => e.target.select()} />
            <button type="button" onClick={copy}>{copied ? "Copied" : "Copy link"}</button>
            <a href={phoneLink} target="_blank" rel="noreferrer">Open</a>
          </div>
          <div className="remote-meta">
            <span>Room {code} · {peers.mobile} phone{peers.mobile === 1 ? "" : "s"} · {peers.laptop} laptop{peers.laptop === 1 ? "" : "s"}</span>
            <span>{last || "The clip appears here automatically when the phone sends it."}</span>
          </div>
          <p className="remote-hint">
            Each Match Centre has its own room code. A phone only sees the laptop showing that same code,
            so two laptops stay independent. If the camera is blocked on plain HTTP, pick a clip from the
            phone gallery instead.
          </p>
        </div>
        <div className="remote-qr">
          {qrReady ? (
            <>
              <QrCode value={phoneLink} size={168} label={`Scan to pair phone with room ${code}`} />
              <span>Scan with phone camera</span>
              <b>{code}</b>
            </>
          ) : (
            <>
              <div className="qr-placeholder" style={{ width: 168, height: 168 }}>Finding laptop address…</div>
              <span>Connect this laptop to Wi-Fi</span>
              <b>{code}</b>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
