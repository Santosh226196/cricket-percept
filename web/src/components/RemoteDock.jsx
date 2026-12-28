import { useEffect, useRef, useState } from "react";
import QrCode from "./QrCode";
import { fetchStoredClip } from "../lib/serverEngine";
import { phoneAddress } from "../lib/phoneLink";

const HTTPS_PORT = typeof __HTTPS_PORT__ === "undefined" ? "off" : __HTTPS_PORT__;
const STATE = { paired: "Phone connected", waiting: "Waiting for the phone", error: "Engine not reachable", connecting: "Connecting" };

/** The laptop's end of the pair. It stays connected on every tab, so a phone can film while the score is on screen. */
export function usePhoneLink({ on, code, onClip }) {
  const [status, setStatus] = useState("connecting");
  const [last, setLast] = useState("");
  const clipRef = useRef(onClip);
  clipRef.current = onClip;

  useEffect(() => {
    if (!on) return undefined;
    let alive = true, retry = 0, timer = 0, ws = null;
    const tell = (text) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "status", text })); };
    const take = async (msg) => {
      setLast("Getting the clip from the phone…");
      try {
        const file = await fetchStoredClip(msg.clip);
        if (!alive) return;
        setLast("Clip received.");
        tell("The laptop has the clip and is analysing it.");
        clipRef.current?.(file, msg.meta || {});
      } catch (e) {
        if (alive) setLast(e.message);
        tell("The laptop could not open the clip. Send it again.");
      }
    };
    const connect = () => {
      if (!alive) return;
      ws = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/remote-ws`);
      ws.onopen = () => { retry = 0; ws.send(JSON.stringify({ type: "join", role: "laptop", code })); };
      ws.onmessage = (event) => {
        let msg;
        try { msg = JSON.parse(event.data); } catch { return; }
        if (msg.type === "joined" || msg.type === "peers") setStatus((msg.peers?.mobile ?? msg.mobile) > 0 ? "paired" : "waiting");
        if (msg.type === "video" && msg.clip) void take(msg);
      };
      ws.onclose = () => {
        if (!alive) return;
        retry = Math.min(retry + 1, 8);
        setStatus(retry > 2 ? "error" : "connecting");
        timer = window.setTimeout(connect, 500 + retry * 450);
      };
    };
    connect();
    return () => { alive = false; clearTimeout(timer); if (ws) { ws.onclose = null; ws.close(); } };
  }, [on, code]);
  return { status, last };
}

export default function RemoteDock({ code, status, last, onNewCode }) {
  const [link, setLink] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let alive = true;
    fetch("/local-ip").then((r) => (r.ok ? r.json() : null)).catch(() => null)
      .then((data) => { if (alive) setLink(phoneAddress(location, { ip: data?.ip, httpsPort: HTTPS_PORT, code }) || ""); });
    return () => { alive = false; };
  }, [code]);

  const copy = async () => {
    try { await navigator.clipboard.writeText(link); setCopied(true); window.setTimeout(() => setCopied(false), 1600); }
    catch { /* the link stays selectable */ }
  };

  return (
    <div className="rd">
      <div className="rd-main">
        <p className={`rd-state is-${status}`} role="status"><i aria-hidden="true" />{STATE[status]}</p>
        <ol>
          <li>Put the phone on the same Wi-Fi as this computer.</li>
          <li>Scan the code with the phone camera. If the phone warns about the page once, choose to continue: the page comes from this computer.</li>
          <li>Record on the phone, or choose a clip. It is analysed here.</li>
        </ol>
        {link ? (
          <div className="rd-link">
            <input value={link} readOnly aria-label="Address for the phone" onFocus={(e) => e.target.select()} />
            <button type="button" onClick={copy}>{copied ? "Copied" : "Copy link"}</button>
          </div>
        ) : <p className="rd-note">This computer has no Wi-Fi address yet. Connect it to Wi-Fi, then close and open this panel.</p>}
        {last && <p className="rd-note" role="status">{last}</p>}
      </div>
      <div className="rd-qr">
        {link && <QrCode value={link} size={168} label={`Scan to connect a phone with code ${code}`} />}
        <span>Pairing code</span>
        <b>{code}</b>
        <button type="button" onClick={onNewCode}>New code</button>
      </div>
    </div>
  );
}
