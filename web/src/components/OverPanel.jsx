import { useEffect, useRef, useState } from "react";
import { overSummary } from "../lib/overSession";
import { convertVideoForPlayback, storedClip } from "../lib/serverEngine";

const fin = Number.isFinite;
const clock = (s) => (fin(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "–");
const runWord = (b) => (b.runs === -1 ? "Wicket" : b.runs == null ? "–" : b.runs === 0 ? "Dot" : `${b.runs} run${b.runs === 1 ? "" : "s"}`);
const chipKind = (b) => (b.runs === -1 ? "w" : b.runs === 6 ? "six" : b.runs === 4 ? "four" : b.runs === 0 ? "d" : "r");
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** What is happening now, in one line. */
function headline(state, sum) {
  const { phase, scanned, duration, live } = state;
  const nth = state.files > 1 && ["sending", "finding"].includes(phase) ? `Video ${state.file} of ${state.files}` : null;
  if (nth) return `${nth}${sum.found ? `, ${plural(sum.found, "ball")} found so far` : phase === "sending" ? ": sending" : ": looking for the ball"}`;
  if (phase === "sending") return state.sent > 0 && state.sent < 1 ? `Sending the video: ${Math.round(state.sent * 100)}%` : state.sent >= 1 ? "Reading the video" : "Sending the video";
  if (phase === "recording" || live) return sum.found ? `${plural(sum.found, "ball")} found so far` : "Filming. Balls appear here as they are bowled.";
  if (phase === "finding") return `Looking for balls: ${clock(scanned)}${fin(duration) ? ` of ${clock(duration)}` : ""}${sum.found ? `, ${sum.found} found` : ""}`;
  if (phase === "analysing") return `${plural(sum.found, "ball")} found, ${sum.left} still to analyse`;
  if (phase === "failed") return "The video could not be searched";
  return sum.found ? `${plural(sum.found, "ball")} found` : state.files > 1 ? "No ball found in these videos" : "No ball found in this video";
}

/** The chosen ball's own clip. Browsers that cannot show the phone's format get a converted copy. */
function BallClip({ ball }) {
  const ref = useRef(null);
  const [copy, setCopy] = useState(null);
  const [note, setNote] = useState("");
  useEffect(() => { setCopy(null); setNote(""); }, [ball.clip]);
  useEffect(() => () => { if (copy) URL.revokeObjectURL(copy); }, [copy]);
  const convert = async () => {
    if (copy || note) { if (copy) setNote("This browser cannot play the clip. The figures below are still valid."); return; }
    setNote("Preparing the clip for this browser…");
    const res = await convertVideoForPlayback(storedClip(ball.clip));
    if (res.blob) { setCopy(URL.createObjectURL(res.blob)); setNote(""); } else setNote(`The clip cannot be shown: ${res.reason}. The figures below are still valid.`);
  };
  return (
    <div className="ov-clip">
      <video key={copy || ball.clip} ref={ref} src={copy || `/clip/${ball.clip}`} muted playsInline controls autoPlay preload="auto"
        onLoadedMetadata={(e) => { e.currentTarget.currentTime = ball.start; }} onError={convert} />
      {note && <p className="mc-note" role="status">{note}</p>}
    </div>
  );
}

function BallRow({ ball, n, open, onPick, onRetry, onScore }) {
  const r = ball.result, scored = ball.status === "scored" || ball.status === "known";
  const facts = scored ? [
    r.contact ? `${r.shot}${r.directionQuality?.ok === false && !r.runsCorrected && fin(r.angleDeg) ? " (approximate)" : ""}` : r.runs === -1 || r.runsCorrected ? null : "No contact",
    fin(r.speed) && r.side !== "batting" ? `${r.speed} km/h` : null,
    fin(r.lengthM) ? r.lengthZone : null,
    r.contact && fin(r.carry) ? `${r.carry} m carry` : null,
    r.contact && !r.runsCorrected && r.runDetail?.catchChance >= 0.35 ? `${Math.round(r.runDetail.catchChance * 100)}% chance of a catch` : null,
    r.runsCorrected ? "scored by you" : null,
  ].filter(Boolean).join(" · ") : { waiting: "Waiting", analysing: "Analysing…", held: `Held: ${ball.reason || "not reliable enough to score"}`, none: ball.reason || "No measurable delivery" }[ball.status];
  return (
    <li className={`ov-ball is-${ball.status}${open ? " is-open" : ""}`}>
      <button type="button" onClick={() => onPick(ball)} aria-expanded={open}>
        <b className={`ov-chip ${scored ? `is-${chipKind(r)}` : ""}`}>{scored ? (r.runs === -1 ? "W" : r.runs === 0 ? "•" : r.runs ?? "–") : ball.status === "analysing" ? <i className="ov-spin" aria-hidden="true" /> : ball.status === "waiting" ? "" : "!"}</b>
        <span><strong>Ball {n}{scored ? `: ${runWord(r)}` : ""}</strong><small>{facts}{ball.status === "known" && !r.runsCorrected ? " · already in the score" : ""}</small></span>
        {ball.from ? <span className="ov-from">{ball.from}</span> : <time>{clock(ball.at)}</time>}
      </button>
      {["held", "none"].includes(ball.status) && open && <button type="button" className="ov-retry" onClick={() => onRetry(ball.key)}>Analyse again</button>}
      {["held", "none"].includes(ball.status) && open && (
        <div className="ov-score" role="group" aria-label={`Result of ball ${n}`}>
          <span>Or enter what happened:</span>
          {[0, 1, 2, 3, 4, 6, -1].map((v) => <button key={v} type="button" onClick={() => onScore(ball, v)}>{v === -1 ? "Out" : v === 0 ? "Dot" : v}</button>)}
        </div>
      )}
    </li>
  );
}

/**
 * An over (or any long video): progress, every ball with its result, and the
 * chosen ball's clip. `children` is the camera while an over is being filmed.
 */
export default function OverPanel({ state, picked, onPick, onRetry, onScore, onClose, onOpenPlayer, onOpenWhole, children }) {
  const sum = overSummary(state.balls);
  const busy = !["done", "failed"].includes(state.phase);
  const step = state.phase === "sending" ? state.sent / 2 : 0.5 + (fin(state.duration) ? Math.min(1, state.scanned / state.duration) / 2 : 0);
  const share = state.files > 1 && ["sending", "finding"].includes(state.phase) ? (state.file - 1 + step) / state.files : state.phase === "sending" ? state.sent : state.phase === "finding" && fin(state.duration) ? Math.min(1, state.scanned / state.duration)
    : state.phase === "analysing" ? 1 - sum.left / Math.max(1, sum.found) : null;
  const open = state.balls.find((b) => b.key === picked) || null;
  return (
    <section className="ov" aria-label="Balls found">
      {children}
      <header className="ov-head">
        <div>
          <h2 role="status">{headline(state, sum)}</h2>
          <p>{[state.files > 1 && state.phase !== "sending" ? null : state.name, sum.scored ? `${plural(sum.runs, "run")}${sum.wickets ? `, ${plural(sum.wickets, "wicket")}` : ""} from ${plural(sum.scored, "scored ball")}` : null, sum.held ? `${sum.held} not scored` : null].filter(Boolean).join(" · ")}</p>
        </div>
        {!state.live && <button type="button" onClick={onClose}>{busy ? "Cancel" : "Add another video"}</button>}
      </header>
      {share != null && <div className="ov-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(share * 100)} aria-label="Progress"><i style={{ width: `${share * 100}%` }} /></div>}
      {state.behind > 3 && <p className="mc-warn">The connection is slow: {state.behind} s of video still to send. Keep this page open.</p>}
      {state.error && <p className="mc-warn" role="alert">{state.error}</p>}
      {!!state.balls.length && (
        <ol className="ov-balls">
          {state.balls.map((b, i) => <BallRow key={b.key} ball={b} n={i + 1} open={b.key === picked} onPick={onPick} onRetry={onRetry} onScore={onScore} />)}
        </ol>
      )}
      {!!state.empty.length && state.phase !== "failed" && (
        <ul className="ov-missed" aria-label="Videos without a ball">
          {state.empty.map((v, i) => <li key={`${v.name}-${i}`}><b>{v.name}</b> {v.reason}</li>)}
        </ul>
      )}
      {!busy && !state.balls.length && (
        <div className="ov-empty">
          <p>The ball was never seen running from the bowler to the batter. Film from behind the bowler with the phone still, and keep the whole pitch in the picture.</p>
          {onOpenWhole && <button type="button" onClick={onOpenWhole}>Open the video and choose the part myself</button>}
        </div>
      )}
      {open && !state.live && (<>
        <BallClip ball={open} />
        <div className="ov-actions">
          <button type="button" onClick={() => onOpenPlayer(open)}>Show with player and ball marks</button>
        </div>
      </>)}
    </section>
  );
}
