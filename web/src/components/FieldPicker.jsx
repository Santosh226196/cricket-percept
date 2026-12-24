import { FIELD_LEVELS, FIELD_PRESETS, GROUNDS, NAMED_FIELDS, groundOf } from "../lib/field";

/** Ground size and who is fielding. The named cricket fields stay one step away. */
export default function FieldPicker({ value, onChange, note = true, ropeM, onRope }) {
  const chosen = FIELD_PRESETS[value], ground = groundOf(ropeM);
  const levels = [...FIELD_LEVELS, FIELD_PRESETS.open];
  return (
    <div className="fp">
      {onRope && <>
        <label htmlFor="fp-ground">Ground size</label>
        <select id="fp-ground" className="fp-ground" value={ground.m} onChange={(e) => onRope(+e.target.value)}>
          {GROUNDS.map((g) => <option key={g.m} value={g.m}>{g.label} · {g.m} m boundary</option>)}
        </select>
      </>}
      <span id="fp-label">Field</span>
      <div className="fp-row">
        <div className="sr-seg" role="group" aria-labelledby="fp-label">
          {levels.map((f) => <button key={f.key} type="button" aria-pressed={value === f.key} onClick={() => onChange(f.key)}>{f.label}</button>)}
        </div>
        <select value={chosen?.level || chosen?.open ? "" : value} onChange={(e) => e.target.value && onChange(e.target.value)} aria-label="Or choose a named field">
          <option value="">Named field…</option>
          {NAMED_FIELDS.map((f) => <option key={f.key} value={f.key}>{f.label}</option>)}
        </select>
      </div>
      {note && <p>{chosen?.help || "A named field with normal fielders."}{chosen?.open ? "" : " All 11 players are on the field."}</p>}
    </div>
  );
}
