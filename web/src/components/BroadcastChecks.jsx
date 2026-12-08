import { useState } from "react";
import "./BroadcastChecks.css";

const STATUS = {
  ready: { label: "Ready for air", hint: "All checks passed" },
  check: { label: "Check before air", hint: "Some numbers need a look" },
  hold: { label: "Hold — do not show", hint: "A number is not possible" },
};

/** Air-readiness of one ball: a status pill that opens the full checklist. */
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
          {engine && <li className="bc-ok"><i aria-hidden="true">✓</i><div><b>Engine: {engine.startsWith("python") ? (engine.includes("-") ? `Python (${engine.replace("python-", "")})` : "Python") : "Browser"}</b></div></li>}
        </ul>
      )}
    </div>
  );
}
