import { FIELD_LEVELS, FIELD_PRESETS, NAMED_FIELDS } from "../lib/field";

/** Field difficulty: Low, Medium, High. The named cricket fields stay one step away. */
export default function FieldPicker({ value, onChange, note = true }) {
  const chosen = FIELD_PRESETS[value];
  return (
    <div className="fp">
      <span id="fp-label">Field difficulty</span>
      <div className="fp-row">
        <div className="sr-seg" role="group" aria-labelledby="fp-label">
          {FIELD_LEVELS.map((f) => <button key={f.key} type="button" aria-pressed={value === f.key} onClick={() => onChange(f.key)}>{f.label}</button>)}
        </div>
        <select value={chosen?.level ? "" : value} onChange={(e) => e.target.value && onChange(e.target.value)} aria-label="Or choose a named field">
          <option value="">Named field…</option>
          {NAMED_FIELDS.map((f) => <option key={f.key} value={f.key}>{f.label}</option>)}
        </select>
      </div>
      {note && <p>{chosen?.help || "A named field with normal fielders."}</p>}
    </div>
  );
}
