// field.js — one source of truth for real field placements.
// Positions are metres from the batter's stumps.
// angle: 0 = straight toward the bowler, + = off side (hand-relative).
// Each preset has exactly 11 players: keeper, bowler + 9 fielders.
// Use fielderMetres() to convert to physical metres for the 3D ground.

export const FIELD_PRESETS = {
  attacking: {
    key: "attacking",
    label: "Seam · attacking",
    short: "Attacking",
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "1st slip", angle: 152, distance: 9, role: "close" },
      { name: "Gully", angle: 120, distance: 22, role: "close" },
      { name: "Point", angle: 88, distance: 27, role: "ring" },
      { name: "Cover", angle: 48, distance: 37, role: "ring" },
      { name: "Mid-off", angle: 14, distance: 34, role: "ring" },
      { name: "Mid-on", angle: -14, distance: 34, role: "ring" },
      { name: "Mid-wicket", angle: -46, distance: 39, role: "ring" },
      { name: "Square leg", angle: -88, distance: 27, role: "ring" },
      { name: "Fine leg", angle: -146, distance: 48, role: "outfield" },
    ],
  },
  balanced: {
    key: "balanced",
    label: "Seam · balanced",
    short: "Balanced",
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "1st slip", angle: 152, distance: 9, role: "close" },
      { name: "Third man", angle: 135, distance: 50, role: "outfield" },
      { name: "Point", angle: 88, distance: 28, role: "ring" },
      { name: "Cover", angle: 48, distance: 37, role: "ring" },
      { name: "Mid-off", angle: 14, distance: 34, role: "ring" },
      { name: "Mid-on", angle: -14, distance: 34, role: "ring" },
      { name: "Mid-wicket", angle: -46, distance: 39, role: "ring" },
      { name: "Square leg", angle: -88, distance: 27, role: "ring" },
      { name: "Fine leg", angle: -146, distance: 48, role: "outfield" },
    ],
  },
  defensive: {
    key: "defensive",
    label: "Seam · defensive",
    short: "Defensive",
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "Third man", angle: 135, distance: 50, role: "outfield" },
      { name: "Point", angle: 88, distance: 30, role: "ring" },
      { name: "Extra cover", angle: 30, distance: 40, role: "ring" },
      { name: "Deep cover", angle: 46, distance: 55, role: "outfield" },
      { name: "Long off", angle: 8, distance: 58, role: "outfield" },
      { name: "Long on", angle: -8, distance: 58, role: "outfield" },
      { name: "Deep mid-wicket", angle: -42, distance: 55, role: "outfield" },
      { name: "Square leg", angle: -88, distance: 28, role: "ring" },
      { name: "Fine leg", angle: -146, distance: 52, role: "outfield" },
    ],
  },
  spin: {
    key: "spin",
    label: "Spin · attacking",
    short: "Spin",
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "Slip", angle: 155, distance: 8, role: "close" },
      { name: "Silly point", angle: 82, distance: 7, role: "close" },
      { name: "Short cover", angle: 50, distance: 18, role: "close" },
      { name: "Mid-off", angle: 14, distance: 33, role: "ring" },
      { name: "Mid-on", angle: -14, distance: 33, role: "ring" },
      { name: "Short mid-wicket", angle: -44, distance: 18, role: "close" },
      { name: "Square leg", angle: -88, distance: 27, role: "ring" },
      { name: "Deep mid-wicket", angle: -40, distance: 55, role: "outfield" },
      { name: "Long on", angle: -6, distance: 58, role: "outfield" },
    ],
  },
};

export const DEFAULT_FIELD = "attacking";

export function getField(key) {
  return FIELD_PRESETS[key] || FIELD_PRESETS[DEFAULT_FIELD];
}

/** The chosen field on this ground: nobody stands on or outside the rope. */
export function placedField(key, ropeM = 65) {
  const f = getField(key);
  return { ...f, fielders: f.fielders.map((p) => ({ ...p, distance: Math.min(p.distance, Math.max(10, ropeM - 3)) })) };
}

/** Convert a hand-relative field position to physical ground metres.
 *  +x = a right-hander's off side. A left-hander's field is mirrored. */
export function fielderMetres(fielder, hand = "right") {
  const sign = hand === "left" ? -1 : 1;
  const a = ((fielder?.angle ?? 0) * Math.PI) / 180;
  const d = Number.isFinite(fielder?.distance) ? fielder.distance : 0;
  return { x: sign * Math.sin(a) * d, z: Math.cos(a) * d };
}

/** Bowling lengths, ordered from the batter's stumps back to the bowler. */
export const LENGTH_BANDS = [
  { key: "yorker", label: "Yorker", lo: 0, hi: 1.5, color: "#e5383b" },
  { key: "full", label: "Full", lo: 1.5, hi: 4, color: "#f4a261" },
  { key: "good", label: "Good", lo: 4, hi: 8, color: "#7bd389" },
  { key: "short", label: "Short", lo: 8, hi: 13, color: "#5da9e9" },
  { key: "bouncer", label: "Bouncer", lo: 13, hi: 20.12, color: "#b98cff" },
];

export function lengthBand(lengthM) {
  const l = Number.isFinite(lengthM) ? lengthM : 0;
  return LENGTH_BANDS.find((b) => l >= b.lo && l < b.hi) || LENGTH_BANDS[LENGTH_BANDS.length - 1];
}
