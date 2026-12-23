import { useCallback, useEffect, useRef, useState } from "react";
import { api, uploadSample } from "../lib/training";

/* Train the shot model on your own clips. Everything runs on this computer:
   each labelled clip becomes a small feature file in service/training_data,
   and only the model's shot-decision head is retrained. The original model
   file is never changed; you switch between it and yours. */

const VIDEO_EXT = /\.(mp4|mov|m4v|webm|mkv|3gp)$/i;
const fmtS = (v) => (Number.isFinite(v) ? `${v.toFixed(1)} s` : "–");

export default function TrainModel({ getOpenClip, suggestLabel, approvedCount = 0 }) {
  const [status, setStatus] = useState(null);
  const [samples, setSamples] = useState([]);
  const [offline, setOffline] = useState(false);
  const [busy, setBusy] = useState("");
  const [msg, setMsg] = useState(null);
  const [label, setLabel] = useState("");
  const [files, setFiles] = useState([]);
  const [fileStart, setFileStart] = useState("");
  const [fileEnd, setFileEnd] = useState("");
  const [epochs, setEpochs] = useState(25);
  const pollRef = useRef(null);

  const refresh = useCallback(async () => {
    try {
      const [st, sm] = await Promise.all([api("/training/status"), api("/training/samples")]);
      setStatus(st); setSamples(sm.samples || []); setOffline(false);
      return st;
    } catch (e) {
      setOffline(true); setMsg({ tone: "bad", text: `Training service not reachable: ${e.message}. Start the Python service (bash run-all.sh).` });
      return null;
    }
  }, []);

  useEffect(() => { refresh(); return () => clearInterval(pollRef.current); }, [refresh]);
  useEffect(() => {
    if (!label && status?.classes?.length) {
      const hit = status.classes.find((c) => c.label === suggestLabel);
      setLabel(hit ? hit.key : status.classes[0].key);
    }
  }, [status, suggestLabel, label]);

  // Follow a running job until it ends.
  const running = status?.job?.state === "running";
  useEffect(() => {
    clearInterval(pollRef.current);
    if (!running) return undefined;
    pollRef.current = setInterval(async () => {
      try {
        const { job } = await api("/training/job");
        setStatus((s) => (s ? { ...s, job } : s));
        if (job.state !== "running") { clearInterval(pollRef.current); refresh(); }
      } catch { /* keep polling */ }
    }, 1000);
    return () => clearInterval(pollRef.current);
  }, [running, refresh]);

  const open = getOpenClip?.() || null;
  const labelName = status?.classes?.find((c) => c.key === label)?.label || label;

  const addOpenClip = async () => {
    if (!open?.blob) return;
    setBusy("open"); setMsg(null);
    try {
      await uploadSample(open.blob, { label, start: open.start, end: open.end || undefined, name: open.name, source: "app" });
      setMsg({ tone: "ok", text: `Added the open clip (${fmtS(open.start)} – ${open.end ? fmtS(open.end) : "end"}) as ${labelName}.` });
      await refresh();
    } catch (e) { setMsg({ tone: "bad", text: e.message }); }
    setBusy("");
  };

  const addFiles = async () => {
    const list = files.filter((f) => (f.type || "").startsWith("video/") || VIDEO_EXT.test(f.name));
    if (!list.length) return;
    const s = parseFloat(fileStart), e = parseFloat(fileEnd);
    setBusy("files"); setMsg(null);
    let ok = 0; const errors = [];
    for (const f of list) {
      try {
        await uploadSample(f, { label, start: Number.isFinite(s) ? s : 0, end: Number.isFinite(e) ? e : undefined, name: f.name, source: "upload" });
        ok += 1;
      } catch (err) { errors.push(`${f.name}: ${err.message}`); }
    }
    setMsg({ tone: errors.length ? "warn" : "ok", text: `Added ${ok} of ${list.length} clip${list.length === 1 ? "" : "s"} as ${labelName}.${errors.length ? ` ${errors.join(" · ")}` : ""}` });
    setFiles([]);
    await refresh();
    setBusy("");
  };

  const remove = async (id) => {
    try { await api(`/training/samples/${encodeURIComponent(id)}`, { method: "DELETE" }); await refresh(); }
    catch (e) { setMsg({ tone: "bad", text: e.message }); }
  };

  const train = async () => {
    setMsg(null);
    try {
      const r = await api(`/training/train?epochs=${Math.max(3, Math.min(200, epochs | 0))}`, { method: "POST" });
      setStatus((s) => (s ? { ...s, job: r.job } : s));
    } catch (e) { setMsg({ tone: "bad", text: e.message }); }
  };

  const useHead = async (head) => {
    try {
      await api(`/training/use?head=${head}`, { method: "POST" });
      setMsg({ tone: "ok", text: head === "custom" ? "Shot predictions now use your trained model." : "Shot predictions now use the original model." });
      await refresh();
    } catch (e) { setMsg({ tone: "bad", text: e.message }); }
  };

  const job = status?.job || {};
  const run = job.state === "done" ? job.result : status?.lastRun;
  const head = status?.model?.head || "base";
  const maxN = Math.max(1, ...(status?.counts || []).map((c) => c.n));

  return (
    <section className="tm" aria-label="Train the shot model">
      <header className="tm-head">
        <div>
          <p>Show the video model your own shots and it learns to name them better. Everything stays on this computer: no video is kept, and the original model is never changed.</p>
        </div>
        <div className="tm-model">
          <span>Shot predictions use</span>
          <b>{head === "custom" ? "Your trained model" : "Original model"}</b>
          <div className="mc-seg mc-seg-sm">
            <button type="button" className={head === "base" ? "on" : ""} onClick={() => useHead("base")} disabled={offline}>Original</button>
            <button type="button" className={head === "custom" ? "on" : ""} onClick={() => useHead("custom")} disabled={offline || !status?.model?.customAvailable}>Mine</button>
          </div>
        </div>
      </header>

      {msg && <p className={`tm-msg tm-${msg.tone}`} role="status">{msg.text}</p>}

      <div className="tm-grid">
        <div className="tm-card">
          <h3>1. Add clips and name the shot</h3>
          <label className="tm-field">Shot type
            <select value={label} onChange={(e) => setLabel(e.target.value)} disabled={!status}>
              {(status?.classes || []).map((c) => <option key={c.key} value={c.key}>{c.label}</option>)}
            </select>
          </label>
          <div className="tm-sub">
            <b>The clip open in Video analysis</b>
            {open?.blob ? (
              <>
                <span className="mc-note">{open.name || "Current clip"} · section {fmtS(open.start)} – {open.end ? fmtS(open.end) : "end"}</span>
                <button type="button" className="tm-btn" onClick={addOpenClip} disabled={!!busy || offline}>{busy === "open" ? "Adding…" : `Add as ${labelName}`}</button>
              </>
            ) : <span className="mc-note">No clip open. Load one in Video analysis and select the section around the shot.</span>}
          </div>
          <div className="tm-sub">
            <b>Or upload clips of one shot type</b>
            <label className="tm-files">
              <input type="file" accept="video/*,.mov,.mp4,.m4v,.webm,.mkv" multiple onChange={(e) => setFiles([...(e.target.files || [])])} disabled={!!busy || offline} />
              <span>Choose videos</span>
              <small>{files.length ? files.length === 1 ? files[0].name : `${files.length} videos chosen` : "None chosen yet"}</small>
            </label>
            <div className="tm-row">
              <label>From (s) <input type="number" min="0" step="0.1" value={fileStart} placeholder="0" onChange={(e) => setFileStart(e.target.value)} /></label>
              <label>To (s) <input type="number" min="0" step="0.1" value={fileEnd} placeholder="end" onChange={(e) => setFileEnd(e.target.value)} /></label>
            </div>
            <button type="button" className="tm-btn" onClick={addFiles} disabled={!files.length || !!busy || offline}>
              {busy === "files" ? "Adding…" : `Add ${files.length || ""} clip${files.length === 1 ? "" : "s"} as ${labelName}`}
            </button>
            <span className="mc-note">Best: 2–4 s around one shot, filmed from the front like your analysis clips.</span>
          </div>
          {approvedCount > 0 && <p className="mc-note">{approvedCount} ball{approvedCount === 1 ? " is" : "s are"} approved in the review. Open each clip and add it here with its shot type.</p>}
        </div>

        <div className="tm-card">
          <h3>2. Your clips</h3>
          <p className="mc-note">{status ? `${status.samples} clip${status.samples === 1 ? "" : "s"}` : "…"}{status && !status.ready ? ` · ${status.notReadyReason}` : status ? " · ready to train" : ""}</p>
          <ul className="tm-bars">
            {(status?.counts || []).map((c) => (
              <li key={c.key}><span>{c.label}</span><i><em style={{ width: `${(c.n / maxN) * 100}%` }} /></i><b>{c.n}</b></li>
            ))}
          </ul>
          {samples.length > 0 && (
            <details className="tm-list">
              <summary>All clips ({samples.length})</summary>
              <ul>
                {[...samples].reverse().map((s) => (
                  <li key={s.id}>
                    <span>{s.display}</span><span className="mc-note">{s.name} · {fmtS(s.start)}–{s.end != null ? fmtS(s.end) : "end"}</span>
                    <button type="button" onClick={() => remove(s.id)} aria-label={`Remove ${s.name}`}>Remove</button>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>

        <div className="tm-card">
          <h3>3. Train</h3>
          <div className="tm-row">
            <label>Training rounds <input type="number" min="3" max="200" value={epochs} onChange={(e) => setEpochs(+e.target.value)} /></label>
            <button type="button" className="tm-btn tm-primary" onClick={train} disabled={!status?.ready || running || offline}>
              {running ? "Training…" : "Train my model"}
            </button>
          </div>
          {!run && !running && <p className="mc-note">{status?.ready ? "Ready. Training takes a few minutes, and you can compare the result with the original model before you use it." : "Training opens once you have added enough clips. Ten or more of each shot work much better than a few."}</p>}
          {running && (
            <div className="tm-progress" aria-live="polite">
              <i><em style={{ width: `${((job.epoch || 0) / Math.max(1, job.epochs || 1)) * 100}%` }} /></i>
              <span>{job.phase === "training" ? `Round ${job.epoch} of ${job.epochs}, ${job.valAcc ?? "–"}% right on clips it has not seen` : "Preparing…"}</span>
            </div>
          )}
          {job.state === "error" && <p className="tm-msg tm-bad">Training failed: {job.error}</p>}
          {run && (
            <div className="tm-result">
              <p className="mc-note">Last run {run.trainedAt?.replace("T", " ")} · {run.trainClips} clips to learn from, {run.valClips} kept back for the test</p>
              <table>
                <thead><tr><th /><th>Original</th><th>Yours</th></tr></thead>
                <tbody>
                  <tr><td>Right on clips kept back</td><td>{run.baseValAcc ?? "–"}{run.baseValAcc != null ? "%" : ""}</td><td>{run.customValAcc ?? "–"}{run.customValAcc != null ? "%" : ""}</td></tr>
                  <tr><td>Right on clips it learned from</td><td>{run.baseTrainAcc ?? "–"}%</td><td>{run.customTrainAcc ?? "–"}%</td></tr>
                </tbody>
              </table>
              <p className="mc-note">{run.note || "The first row is the fair comparison: the model never saw those clips."} Switch to “Mine” only if it does better there.</p>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
