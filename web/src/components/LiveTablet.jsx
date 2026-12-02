import { useEffect, useRef, useState } from "react";
import "./LiveTablet.css";

export default function LiveTablet() {
  const defaultWs = `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws`;
  const [url, setUrl] = useState(defaultWs);
  const [conn, setConn] = useState("connecting");
  const [state, setState] = useState("idle");
  const [auto, setAuto] = useState(false);
  const [voice, setVoice] = useState(true);
  const [balls, setBalls] = useState([]);
  const ws = useRef(null);
  const voiceRef = useRef(true);
  voiceRef.current = voice;

  const speak = (text) => {
    if (!voiceRef.current || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  };

  useEffect(() => {
    let closed = false, timer;
    const open = () => {
      setConn("connecting");
      const s = new WebSocket(url);
      ws.current = s;
      s.onopen = () => setConn("connected");
      s.onclose = () => { setConn("offline"); if (!closed) timer = setTimeout(open, 2000); };
      s.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.type === "status") { setState(m.state); if (m.auto !== undefined) setAuto(m.auto); }
        if (m.type === "ball") { setBalls((b) => [m, ...b].slice(0, 20)); speak(m.call); }
        if (m.type === "discard") setBalls((b) => b.filter((x) => x.id !== m.id));
      };
    };
    open();
    return () => { closed = true; clearTimeout(timer); ws.current?.close(); };
  }, [url]);

  const send = (cmd, extra = {}) => ws.current?.readyState === 1 && ws.current.send(JSON.stringify({ cmd, ...extra }));
  const last = balls[0];

  return (
    <div className="lt">
      <div className="lt-top">
        <span className={"lt-dot " + conn} /> {conn}
        <input value={url} onChange={(e) => setUrl(e.target.value)} aria-label="Service address" />
      </div>

      <div className="lt-card">
        <div className="lt-big">{last?.pace_kmh ? Math.round(last.pace_kmh) : "–"}<small> km/h</small></div>
        <div className="lt-runs">{last && last.shot ? (last.runs === 0 ? "DOT" : `${last.runs} RUN${last.runs === 1 ? "" : "S"}`) : "–"}</div>
        <div className="lt-call">{last ? last.call : "Press BOWL NOW"}</div>
        {last?.quality && !last.quality.trusted && <div className="lt-warn">Low confidence: check the clip or trim.</div>}
      </div>

      <div className="lt-actions">
        <button className="go" disabled={conn !== "connected" || state === "armed"} onClick={() => send("bowl")}>
          {state === "armed" ? "Tracking…" : "BOWL NOW"}
        </button>
        <button onClick={() => send(auto ? "stop" : "auto")}>{auto ? "Stop auto-run" : "Auto-run"}</button>
        <button className="stop" onClick={() => send("stop")}>STOP</button>
        <button onClick={() => last && send("discard", { id: last.id })}>Discard</button>
        <button onClick={() => last && speak(last.call)}>Repeat call</button>
        <label><input type="checkbox" checked={voice} onChange={(e) => setVoice(e.target.checked)} /> Voice</label>
      </div>

      <table className="lt-hist">
        <thead><tr><th>#</th><th>Speed</th><th>Runs</th><th>Call</th></tr></thead>
        <tbody>{balls.map((b) => (
          <tr key={b.id}><td>{b.id}</td><td>{b.pace_kmh ? Math.round(b.pace_kmh) + " km/h" : "–"}</td>
            <td>{b.shot ? (b.runs === 0 ? "DOT" : b.runs) : "–"}</td><td>{b.call}</td></tr>
        ))}</tbody>
      </table>
    </div>
  );
}
