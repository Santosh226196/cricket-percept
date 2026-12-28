// shotCatalog.js — the full shot list, and a scorer that names one from what
// was measured. Pure: no DOM, no React.
//
// Each shot is a physical profile: where the ball goes, how steeply it leaves,
// how high the bat met it, how hard it was hit, which foot, what length. Every
// shot is scored against the measurements and the best fit wins, so a ball near
// the edge of two shots shows both instead of flipping on one threshold.
//
// Nothing here is learned from footage. The percentages say how clearly the
// measurements separate one shot from the others, not how often it is right.

const fin = (v) => typeof v === "number" && Number.isFinite(v);

/* Profile fields
   angle  [centre, spread]  degrees, 0 = straight past the bowler, + = off side
   launch [lo, hi]          degrees above the ground
   height [lo, hi]          bat-ball contact height, m
   length [lo, hi]          where the ball pitched, m from the batter's stumps
   foot   "front" | "back"
   power  "soft" | "firm"   how hard the ball left the bat
   bat    "upright" | "cross" slope of the bat when it met the ball
   swing  "straight" | "off" | "leg"  the way the bat travelled
   needs  measurements without which this shot cannot be told from its
          neighbour; the shot is then not offered at all
   model  the matching class of the 10-class video model (used for training)
   prior  below 1 for shots played far less often than their neighbours
   manual true when ball flight cannot identify it: only a person can pick it */
const S = (id, label, family, model, p) => ({ id, label, family, model, ...p });

export const SHOT_CATALOG = [
  // Drives
  S("straight_drive", "Straight drive", "Drive", "Straight drive", { bat: "upright", angle: [0, 9], launch: [-15, 18], foot: "front", power: "firm", swing: "straight" }),
  S("off_drive", "Off drive", "Drive", "Cover drive", { bat: "upright", angle: [22, 9], launch: [-15, 18], foot: "front", length: [0, 6], power: "firm", swing: "straight" }),
  S("cover_drive", "Cover drive", "Drive", "Cover drive", { bat: "upright", angle: [44, 11], launch: [-15, 18], foot: "front", length: [0, 7], power: "firm" }),
  S("square_drive", "Square drive", "Drive", "Square cut", { bat: "upright", angle: [72, 10], launch: [-15, 18], foot: "front", length: [0, 7], height: [0, 0.8], power: "firm", needs: ["footOrLength"] }),
  S("on_drive", "On drive", "Drive", "Straight drive", { bat: "upright", angle: [-20, 9], launch: [-15, 18], foot: "front", length: [0, 6], power: "firm", swing: "straight" }),
  // A ball that has climbed to the thigh, driven without waiting for it to drop.
  S("drive_on_the_up", "Drive on the up", "Drive", "Cover drive", { bat: "upright", angle: [22, 24], launch: [-15, 18], foot: "front", length: [6, 9], height: [0.7, 1.15], power: "firm", needs: ["length", "height", "foot"] }),
  // Back foot
  S("back_foot_drive", "Back-foot drive", "Back foot", "Cover drive", { bat: "upright", angle: [12, 13], launch: [-15, 18], foot: "back", length: [6, 14], power: "firm", swing: "straight", needs: ["foot", "length"] }),
  S("back_foot_punch", "Back-foot punch", "Back foot", "Cover drive", { bat: "upright", angle: [45, 16], launch: [-15, 18], foot: "back", length: [6, 14], height: [0.6, 1.4], power: "firm", needs: ["foot", "length"] }),
  S("back_foot_loft", "Back-foot punch over cover", "Back foot", "Lofted shot", { bat: "upright", angle: [45, 16], launch: [20, 55], foot: "back", length: [6, 14], height: [0.75, 1.5], power: "firm", needs: ["foot", "length", "height", "launch"] }),
  // Cuts
  S("square_cut", "Square cut", "Cut", "Square cut", { bat: "cross", angle: [87, 12], launch: [-20, 18], foot: "back", length: [6, 16], height: [0.5, 1.6], power: "firm", swing: "off" }),
  S("backward_point_cut", "Backward cut", "Cut", "Square cut", { bat: "cross", angle: [109, 9], launch: [-20, 18], foot: "back", length: [6, 16], power: "firm", swing: "off" }),
  S("late_cut", "Late cut", "Cut", "Late cut", { bat: "cross", angle: [130, 12], launch: [-25, 12], foot: "back" }),
  S("steer", "Steer to third man", "Cut", "Late cut", { bat: "upright", angle: [138, 16], launch: [-25, 12], height: [0.4, 1.3], power: "soft", needs: ["bat", "power"] }),
  S("upper_cut", "Upper cut", "Cut", null, { bat: "cross", angle: [122, 20], launch: [18, 65], height: [0.9, 2.4], length: [8, 20], foot: "back", needs: ["launch"] }),
  // Pull and hook
  S("pull_shot", "Pull shot", "Pull / hook", "Pull shot", { bat: "cross", angle: [-68, 21], launch: [-20, 20], foot: "back", length: [7, 20], height: [0.75, 1.6], power: "firm", swing: "leg" }),
  S("lofted_pull", "Lofted pull", "Pull / hook", "Pull shot", { bat: "cross", angle: [-70, 20], launch: [22, 60], foot: "back", length: [7, 20], height: [0.75, 1.7], power: "firm", swing: "leg", needs: ["launch", "shortBall"] }),
  S("hook_shot", "Hook", "Pull / hook", "Hook", { bat: "cross", angle: [-114, 15], launch: [0, 60], foot: "back", length: [9, 20], height: [1.15, 2.2], power: "firm", swing: "leg", needs: ["shortBall"] }),
  // Same level bat as a pull with a short swing: the ball goes in front of square.
  S("short_arm_jab", "Short-arm jab", "Pull / hook", "Pull shot", { bat: "cross", angle: [-34, 11], launch: [-20, 18], height: [0.75, 1.4], power: "firm", swing: "leg", needs: ["bat", "height"] }),
  // Leg side
  S("flick_shot", "Flick", "Leg side", "Flick", { bat: "upright", angle: [-46, 13], launch: [-20, 22], length: [0, 8], height: [0, 0.95], swing: "leg" }),
  S("clip_shot", "Clip off the pads", "Leg side", "Flick", { bat: "upright", angle: [-80, 12], launch: [-20, 18], length: [0, 8], height: [0.2, 0.85], power: "soft", needs: ["power", "footOrLength"] }),
  S("hip_tuck", "Tuck off the hip", "Leg side", "Flick", { bat: "upright", angle: [-92, 18], launch: [-20, 18], length: [6, 14], height: [0.85, 1.3], foot: "back", power: "soft", needs: ["power", "height", "length"] }),
  S("leg_glance", "Leg glance", "Leg side", "Flick", { bat: "upright", angle: [-128, 17], launch: [-20, 14] }),
  S("pick_up_shot", "Pick-up shot", "Leg side", "Lofted shot", { angle: [-68, 14], launch: [24, 60], foot: "front", length: [0, 7], height: [0.4, 0.95], power: "firm", needs: ["launch", "height"] }),
  S("lofted_flick", "Lofted flick", "Leg side", "Lofted shot", { bat: "upright", angle: [-46, 12], launch: [22, 60], length: [0, 7], height: [0.1, 0.85], power: "firm", swing: "leg", needs: ["bat", "launch", "height"] }),
  // Sweeps
  S("sweep", "Sweep", "Sweep", "Sweep", { bat: "cross", angle: [-98, 18], launch: [-20, 20], length: [0, 7], height: [0, 0.5], foot: "front", swing: "leg", needs: ["height"] }),
  S("paddle_sweep", "Paddle sweep", "Sweep", "Sweep", { bat: "cross", angle: [-136, 16], launch: [-20, 24], length: [0, 7], height: [0, 0.5], foot: "front", power: "soft", needs: ["height"] }),
  S("slog_sweep", "Slog sweep", "Sweep", "Sweep", { bat: "cross", angle: [-62, 17], launch: [22, 60], length: [0, 7], height: [0, 0.5], foot: "front", power: "firm", swing: "leg", needs: ["height", "launch"] }),
  S("reverse_sweep", "Reverse sweep", "Sweep", null, { bat: "cross", angle: [102, 18], launch: [-20, 22], length: [0, 7], height: [0, 0.5], foot: "front", swing: "off", needs: ["height", "footOrLength"] }),
  S("reverse_slog_sweep", "Reverse slog sweep", "Sweep", null, { bat: "cross", angle: [78, 17], launch: [22, 60], length: [0, 7], height: [0, 0.5], foot: "front", power: "firm", swing: "off", needs: ["height", "launch", "footOrLength"], prior: 0.7 }),
  // Lofted and power
  S("lofted_straight_drive", "Lofted straight drive", "Lofted", "Lofted shot", { bat: "upright", angle: [0, 10], launch: [20, 65], power: "firm", needs: ["launch"] }),
  S("lofted_off_drive", "Lofted off drive", "Lofted", "Lofted shot", { bat: "upright", angle: [22, 9], launch: [20, 65], power: "firm", needs: ["launch"] }),
  S("lofted_cover_drive", "Lofted cover drive", "Lofted", "Lofted shot", { bat: "upright", angle: [48, 13], launch: [20, 65], power: "firm", needs: ["launch"] }),
  S("lofted_cut", "Lofted cut", "Lofted", "Square cut", { bat: "cross", angle: [86, 14], launch: [20, 68], foot: "back", height: [0.6, 1.8], power: "firm", swing: "off", needs: ["launch"] }),
  S("slice_over_point", "Slice over point", "Lofted", "Lofted shot", { bat: "upright", angle: [78, 14], launch: [20, 60], height: [0.1, 0.9], power: "firm", needs: ["bat", "launch", "power"], prior: 0.6 }),
  S("lofted_on_drive", "Lofted on drive", "Lofted", "Lofted shot", { bat: "upright", angle: [-21, 9], launch: [20, 65], power: "firm", needs: ["launch"] }),
  S("slog", "Slog over mid-wicket", "Lofted", "Lofted shot", { bat: "cross", angle: [-42, 18], launch: [20, 65], height: [0.3, 1.3], power: "firm", swing: "leg", needs: ["launch"] }),
  S("slog_long_on", "Slog over long-on", "Lofted", "Lofted shot", { bat: "cross", angle: [-20, 8], launch: [20, 65], height: [0.3, 1.4], power: "firm", swing: "leg", needs: ["bat", "launch"] }),
  S("chip_shot", "Chip", "Lofted", "Lofted shot", { bat: "upright", angle: [0, 38], launch: [18, 55], power: "soft", needs: ["launch", "power"], prior: 0.6 }),
  // Horizontal-bat hits that are neither a cut nor a pull: only named when the bat's slope was measured
  S("flat_bat_hit", "Flat-bat hit down the ground", "Lofted", null, { bat: "cross", angle: [0, 16], launch: [-15, 40], height: [0.7, 1.8], power: "firm", needs: ["bat", "power"] }),
  S("off_side_slap", "Slap through the off side", "Lofted", null, { bat: "cross", angle: [48, 15], launch: [-15, 35], height: [0.7, 1.8], needs: ["bat"] }),
  S("skied", "Skied mishit", "Lofted", "Lofted shot", { bat: "cross", angle: [0, 70], launch: [60, 90], power: "soft", needs: ["launch", "power"] }),
  // Modern
  S("scoop_shot", "Scoop", "Innovative", null, { angle: [-165, 18], launch: [28, 80], length: [0, 7], height: [0, 0.8], needs: ["launch", "height"] }),
  S("paddle_scoop", "Paddle scoop", "Innovative", null, { angle: [-138, 12], launch: [28, 75], length: [0, 7], height: [0, 0.7], needs: ["launch", "height", "footOrLength"], prior: 0.7 }),
  S("reverse_scoop", "Reverse scoop", "Innovative", null, { angle: [146, 13], launch: [28, 75], length: [0, 7], height: [0, 0.6], needs: ["launch", "height", "footOrLength"], prior: 0.5 }),
  S("ramp_shot", "Ramp", "Innovative", null, { angle: [170, 18], launch: [24, 80], length: [7, 20], height: [0.9, 2.4], foot: "back", needs: ["launch", "height"] }),
  // Defence
  // A blocked ball can pop up off the bat, so launch says little here.
  S("forward_defence", "Forward defence", "Defence", "Defensive shot", { bat: "upright", angle: [0, 45], launch: [-30, 35], foot: "front", power: "dead", needs: ["power"] }),
  S("back_foot_defence", "Back-foot defence", "Defence", "Defensive shot", { bat: "upright", angle: [0, 45], launch: [-30, 35], foot: "back", power: "dead", needs: ["power", "foot"] }),
  S("push", "Push", "Defence", "Defensive shot", { bat: "upright", angle: [0, 50], launch: [-20, 18], power: "soft", swing: "straight", needs: ["power"], prior: 0.6 }),
  S("yorker_dig", "Dug-out yorker", "Defence", "Defensive shot", { bat: "upright", angle: [0, 45], launch: [-30, 15], length: [0, 1.4], height: [0, 0.18], power: "soft", needs: ["length", "height", "power"] }),
  // Off the edge
  S("outside_edge", "Outside edge", "Edge", null, { bat: "upright", angle: [140, 28], launch: [-10, 35], needs: ["fast"], prior: 0.7 }),
  // Off the outer part of an upright bat: square on the off side and in the air, which no stroke with that bat is.
  S("thick_outside_edge", "Thick outside edge", "Edge", null, { bat: "upright", angle: [84, 16], launch: [22, 60], power: "soft", needs: ["bat", "launch", "power", "fast"] }),
  // The bat face closed early: an upright bat that sends the ball almost straight up.
  S("leading_edge", "Leading edge", "Edge", null, { bat: "upright", angle: [18, 32], launch: [62, 90], power: "soft", needs: ["bat", "launch", "power"], prior: 0.6 }),
  S("top_edge", "Top edge", "Edge", null, { bat: "cross", angle: [-168, 26], launch: [38, 88], height: [0.8, 2.3], needs: ["bat", "launch", "height"], prior: 0.7 }),
  S("inside_edge", "Inside edge", "Edge", null, { angle: [-160, 13], launch: [-30, 20], needs: ["fast"], prior: 0.7 }),
  // Ball flight cannot separate these from the shots above: a person picks them.
  S("switch_hit", "Switch hit", "Innovative", null, { manual: true }),
  S("helicopter_shot", "Helicopter shot", "Innovative", null, { manual: true }),
  S("inside_out_shot", "Inside-out drive", "Innovative", null, { manual: true }),
  S("check_drive", "Check drive", "Drive", null, { manual: true }),
  S("pad_play", "Off the pad", "Defence", null, { manual: true }),
  S("leave", "Leave", "Defence", null, { manual: true }),
];

const BY_ID = Object.fromEntries(SHOT_CATALOG.map((s) => [s.id, s]));
const BY_LABEL = Object.fromEntries(SHOT_CATALOG.map((s) => [s.label.toLowerCase(), s]));
export const shotById = (id) => BY_ID[id] || null;
export const shotByLabel = (label) => BY_LABEL[String(label || "").toLowerCase()] || null;
export const DETECTABLE_SHOTS = SHOT_CATALOG.filter((s) => !s.manual);

/** Shots grouped by family, in list order (for menus). */
export function shotFamilies() {
  const out = [];
  SHOT_CATALOG.forEach((s) => {
    let g = out.find((x) => x.family === s.family);
    if (!g) out.push(g = { family: s.family, shots: [] });
    g.shots.push(s);
  });
  return out;
}

/** Slope that separates the two (10 net clips from one phone, judged by eye). */
const BAT_LEVEL_DEG = 34;
const BAT_FLAT_DEG = 62;

const wrap = (a) => ((((a + 180) % 360) + 360) % 360) - 180;

/** 1 inside the band, falling off smoothly outside it. */
function band(v, [lo, hi], soft) {
  const d = v < lo ? lo - v : v > hi ? v - hi : 0;
  return Math.exp(-0.5 * (d / soft) ** 2);
}

/** How hard the ball was hit: dead (blocked), soft (placed) or firm (0–1 each). */
function powerFit(kind, ev) {
  const bits = [];
  if (ev.exit != null) {
    bits.push(kind === "dead" ? band(ev.exit, [0, 34], 8) : kind === "soft" ? band(ev.exit, [30, 56], 9) : band(ev.exit, [58, 250], 12));
  }
  if (ev.carry != null) {
    bits.push(kind === "dead" ? band(ev.carry, [0, 7], 4) : kind === "soft" ? band(ev.carry, [0, 14], 6)
      // A ball driven along the ground carries only a few metres however hard
      // it is hit, so a short carry is no evidence against a firm shot when the
      // speed is known.
      : ev.exit != null ? 1 : band(ev.carry, [12, 250], 6));
  }
  return bits.length ? Math.min(...bits) : null;
}

/**
 * Score every detectable shot against the evidence.
 * @param ev { angle, angleApprox, angleSd, launch, launchSd, carry, exit, contactH, foot, lengthM, swing }
 * @returns {{ ranked: Array<{shot, p, fit}>, used: string[], missing: string[] } | null}
 */
export function rankShots(ev) {
  if (!ev || !fin(ev.angle)) return null;
  const has = {
    launch: fin(ev.launch), height: fin(ev.contactH), foot: Boolean(ev.foot), length: fin(ev.lengthM),
    power: fin(ev.exit) || fin(ev.carry), bat: fin(ev.batSlope) || fin(ev.batDeg),
  };
  has.footOrLength = has.foot || has.length;
  // A hook or a pull is defined by a ball that got up: seen from its length or
  // from where the bat met it.
  has.shortBall = (has.length && ev.lengthM >= 7) || (has.height && ev.contactH >= 0.8);
  // An edge keeps most of the ball's pace; a slow ball there was guided.
  // It adds none either: a ball that left much faster than it came was hit.
  const struck = fin(ev.exit) && fin(ev.pace) && ev.exit > 1.3 * ev.pace + 10;
  has.fast = !struck && fin(ev.exit) && (ev.exit >= 65 || (fin(ev.pace) && has.bat && ev.exit >= 0.75 * ev.pace));
  const blur = ev.angleApprox ? 1.6 : 1;
  // Each ball's own measurement error widens every shot's window by the same
  // amount, so a shaky track shares its vote out instead of naming one shot.
  const angleSd = fin(ev.angleSd) ? Math.min(30, Math.max(0, ev.angleSd)) : 0;
  const launchSoft = Math.hypot(4, fin(ev.launchSd) ? Math.min(15, Math.max(0, ev.launchSd)) : 0);
  // Degrees below level from the batter's shoulders to the ball at contact: a
  // ball met far out and high needs a horizontal bat, one met low an upright one.
  // The bat itself, where it was seen at contact, says the same: 0 upright, 90 flat.
  const flat = [fin(ev.batSlope) ? 1 / (1 + Math.exp((ev.batSlope - BAT_LEVEL_DEG) / 2.5)) : null, fin(ev.batDeg) ? 1 / (1 + Math.exp((BAT_FLAT_DEG - ev.batDeg) / 5)) : null].filter((v) => v != null);
  const cross = flat.length ? flat.reduce((a, b) => a + b, 0) / flat.length : null;
  // In a net a slow ball pitched full still gets up to waist height: how high it
  // was met is what makes it a pull or a cut, and length only stands in for that.
  const metHigh = has.height && ev.contactH >= 0.85;
  const FLOOR = 0.03;                       // measurements have error too
  const f = (g) => FLOOR + (1 - FLOOR) * g;

  const rows = DETECTABLE_SHOTS.filter((s) => (s.needs || []).every((k) => has[k])).map((s) => {
    const [c, spread] = s.angle;
    const width = Math.hypot(spread * blur, angleSd);
    const g = (spread * blur / width) * Math.exp(-0.5 * (wrap(ev.angle - c) / width) ** 2);
    let fit = g < 1e-3 ? 1e-3 : g;
    if (has.launch && s.launch) fit *= f(band(Math.max(-15, ev.launch), s.launch, launchSoft));
    if (has.height && s.height) fit *= f(band(ev.contactH, s.height, 0.13));
    if (cross != null && s.bat) fit *= 0.1 + 0.9 * (s.bat === "cross" ? cross : 1 - cross);
    if (has.length && s.length && !(metHigh && (s.family === "Pull / hook" || s.family === "Cut"))) fit *= f(band(ev.lengthM, s.length, 1.3));
    // Feet are read from ball depth, the weakest cue: a hint, never a veto.
    if (has.foot && s.foot) fit *= ev.foot === s.foot ? 1 : 0.4;
    if (s.power) {
      const k = powerFit(s.power, ev);
      // No attacking stroke leaves the bat dead: here power is a veto.
      if (k != null) fit *= s.power === "firm" && powerFit("dead", ev) > 0.8 ? 0.002 : f(k);
    }
    if (s.swing && ev.swing) fit *= ev.swing === s.swing ? 1 : 0.55;
    return { shot: s, fit, score: fit * (s.prior ?? 1) };
  });
  const total = rows.reduce((a, r) => a + r.score, 0);
  if (!(total > 0)) return null;
  const ranked = rows.map((r) => ({ shot: r.shot, fit: r.fit, p: r.score / total })).sort((a, b) => b.p - a.p);
  const names = { bat: "bat slope", launch: "launch angle", height: "contact height", foot: "footwork", length: "ball length", power: "power" };
  const keys = Object.keys(names);
  const needNames = { ...names, footOrLength: "footwork or ball length", shortBall: "a short or high ball", fast: "a fast deflection" };
  const blocked = DETECTABLE_SHOTS.map((s) => ({ shot: s, needs: (s.needs || []).filter((k) => !has[k]).map((k) => needNames[k] || k) }))
    .filter((r) => r.needs.length);
  // How sure the kind of stroke is, even when two neighbours in it are close.
  const families = {};
  ranked.forEach((r) => { families[r.shot.family] = (families[r.shot.family] || 0) + r.p; });
  return { ranked, families, blocked, used: ["direction", ...keys.filter((k) => has[k]).map((k) => names[k])], missing: keys.filter((k) => !has[k]).map((k) => names[k]) };
}
