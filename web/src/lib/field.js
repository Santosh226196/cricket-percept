// field.js — one source of truth for real field placements.
// Positions are metres from the batter's stumps.
// angle: 0 = straight toward the bowler, + = off side (hand-relative).
// Each preset has exactly 11 players: keeper, bowler + 9 fielders.
// Use fielderMetres() to convert to physical metres for the 3D ground.

// The three difficulty levels come first. A level sets where the fielders stand
// and how good they are (`skill`: share of the normal running speed, seconds
// added before they move, share of the normal catches held). The named fields
// below them use normal fielders.

export const FIELD_PRESETS = {
  open: {
    key: "open",
    label: "No fielders",
    short: "Open",
    open: true,
    help: "Net practice: nobody stops the ball. Reaching the boundary is 4, over it is 6; anything shorter is fetched by the bowler or keeper.",
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
    ],
  },
  low: {
    key: "low",
    label: "Low",
    short: "Low",
    level: true,
    help: "Easy to score: five catchers close to the bat, wide gaps behind them, slower fielders.",
    skill: { run: 0.85, react: 0.2, hands: 0.8 },
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "1st slip", angle: 152, distance: 9, role: "close" },
      { name: "2nd slip", angle: 146, distance: 10, role: "close" },
      { name: "Gully", angle: 122, distance: 14, role: "close" },
      { name: "Silly point", angle: 80, distance: 6, role: "close" },
      { name: "Short leg", angle: -70, distance: 6, role: "close" },
      { name: "Cover", angle: 50, distance: 38, role: "ring" },
      { name: "Mid-off", angle: 14, distance: 38, role: "ring" },
      { name: "Mid-on", angle: -18, distance: 38, role: "ring" },
      { name: "Square leg", angle: -85, distance: 34, role: "ring" },
    ],
  },
  medium: {
    key: "medium",
    label: "Medium",
    short: "Medium",
    level: true,
    help: "A normal field: one slip, a ring that saves the single, two on the boundary, club-speed fielders.",
    skill: { run: 1, react: 0, hands: 1 },
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "1st slip", angle: 152, distance: 9, role: "close" },
      { name: "Third man", angle: 135, distance: 50, role: "outfield" },
      { name: "Point", angle: 88, distance: 28, role: "ring" },
      { name: "Cover", angle: 50, distance: 34, role: "ring" },
      { name: "Mid-off", angle: 16, distance: 36, role: "ring" },
      { name: "Mid-on", angle: -16, distance: 36, role: "ring" },
      { name: "Mid-wicket", angle: -46, distance: 36, role: "ring" },
      { name: "Square leg", angle: -88, distance: 28, role: "ring" },
      { name: "Fine leg", angle: -140, distance: 48, role: "outfield" },
    ],
  },
  high: {
    key: "high",
    label: "High",
    short: "High",
    level: true,
    help: "Hard to score: five on the boundary, four saving the single, quick fielders with safe hands.",
    skill: { run: 1.15, react: -0.15, hands: 1.05 },
    fielders: [
      { name: "Keeper", angle: 180, distance: 3.5, role: "keeper" },
      { name: "Bowler", angle: 0, distance: 20.12, role: "bowler" },
      { name: "Third man", angle: 138, distance: 50, role: "outfield" },
      { name: "Deep point", angle: 88, distance: 56, role: "outfield" },
      { name: "Point", angle: 88, distance: 24, role: "ring" },
      { name: "Extra cover", angle: 34, distance: 30, role: "ring" },
      { name: "Deep extra cover", angle: 38, distance: 57, role: "outfield" },
      { name: "Long on", angle: -12, distance: 58, role: "outfield" },
      { name: "Mid-wicket", angle: -42, distance: 28, role: "ring" },
      { name: "Deep square leg", angle: -85, distance: 56, role: "outfield" },
      { name: "Backward square leg", angle: -108, distance: 30, role: "ring" },
    ],
  },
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
/** What a new user sees: a whole bowling side, not an empty ground. */
export const START_FIELD = "medium";
export const FIELD_LEVELS = Object.values(FIELD_PRESETS).filter((f) => f.level);
export const NAMED_FIELDS = Object.values(FIELD_PRESETS).filter((f) => !f.level && !f.open);

export function getField(key) {
  return FIELD_PRESETS[key] || FIELD_PRESETS[DEFAULT_FIELD];
}

/** Grounds to choose from: metres from the bat to the boundary. */
export const GROUNDS = [
  { m: 30, label: "Box cricket", help: "A netted turf: the net is the boundary." },
  { m: 45, label: "Small ground", help: "Street, school or park ground." },
  { m: 55, label: "Club ground", help: "A shortened club boundary." },
  { m: 65, label: "Full ground", help: "A full adult boundary." },
  { m: 75, label: "Large ground", help: "A big stadium." },
];
export const groundOf = (ropeM) => GROUNDS.reduce((a, g) => (Math.abs(g.m - ropeM) < Math.abs(a.m - ropeM) ? g : a));

/** The chosen field on this ground: nobody stands on or outside the rope. */
export function placedField(key, ropeM = 65) {
  const f = getField(key), small = ropeM < 55;
  // On a small ground the ring and the deep come in with the rope, though not as much:
  // they still have to stop the same single. The catchers and the bowler do not move.
  const men = f.fielders.map((p) => ({ ...p, distance: small && p.role !== "bowler" && p.distance > 15
    ? Math.max(12, Math.min(ropeM - 2, p.distance * (ropeM / 65) ** 0.7)) : Math.min(p.distance, Math.max(10, ropeM - 3)) }));
  return { ...f, fielders: men };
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
