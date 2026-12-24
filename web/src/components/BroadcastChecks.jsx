import { useState } from "react";

const STATUS = {
  ready: { label: "Reliable", hint: "All checks passed" },
  check: { label: "Check these figures", hint: "Some need a look" },
  manual: { label: "Entered by hand", hint: "Not read from a video" },
  hold: { label: "Do not rely on this", hint: "A figure is not possible" },
};

/** How far one ball's figures can be trusted: a line that opens the full checklist. */
export default function BroadcastChecks({ result, engine, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  if (!result?.checks?.length) return null;
  const s = STATUS[result.status] || STATUS.check;
  const issues = result.checks.filter((c) => c.level !== "ok");
  return (
    <div className={`bc bc-${result.status}`}>
      <button className="bc-pill" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <i aria-hidden="true" />
        <b>{s.label}</b>
        <span>{issues.length ? `${issues.length} to check` : s.hint}</span>
        <em aria-hidden="true">{open ? "▴" : "▾"}</em>
      </button>
      {open && (
        <ul className="bc-list">
          {[...issues, ...result.checks.filter((c) => c.level === "ok")].map((c, i) => (
            <li key={`${c.id}-${i}`} className={`bc-${c.level}`}>
              <i aria-hidden="true">{c.level === "ok" ? "✓" : c.level === "warn" ? "!" : "✕"}</i>
              <div><b>{c.label}</b>{c.detail && <span>{c.detail}</span>}</div>
            </li>
          ))}
          {engine && <li className="bc-ok"><i aria-hidden="true">✓</i><div><b>{engine.startsWith("python") ? "Read by the Python engine" : "Read in the browser"}</b></div></li>}
        </ul>
      )}
    </div>
  );
}
