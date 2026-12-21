// canonical.js — one analysis result object for every Match Centre panel.
//
// The server and the browser pipeline both emit many overlapping fields
// (`angleDeg` vs `shotResult.direction.angleDeg`, `speed` vs `exitSpeed`,
// `players.contact` vs `contact`, …). Panels that read different aliases drift
// apart. This adapter normalises the aliases once, at the Match Centre
// boundary, and adds an explicit confidence for each piece of evidence.
//
// It never invents a measurement: a gated value stays null, and a label is only
// kept when the evidence behind it exists.

// Number(null) is 0: a gated/unknown value must stay null, never become a fake
// zero. Only an explicit numeric (including a real 0) is kept.
const finite = (v) => (v == null || v === "" || typeof v === "boolean" ? null : (Number.isFinite(Number(v)) ? Number(v) : null));

/** Confidence label for one piece of evidence, from explicit flags first. */
function label(value, fallback = null) {
  const s = typeof value === "string" ? value.trim() : "";
  if (!s) return fallback;
  const l = s.toLowerCase();
  if (l.startsWith("high")) return "High";
  if (l.startsWith("med")) return "Medium";
  if (l.startsWith("low")) return "Low";
  return fallback;
}

/**
 * Normalise an analysed (or manually entered) ball into the canonical shape
 * read by the report, 3D ground, wagon wheel and delivery list.
 * Unknown stays unknown; nothing is fabricated.
 */
export function canonicalResult(input) {
  if (!input || typeof input !== "object") return input;
  const b = input;
  const shot = b.shotResult || {};
  const dq = b.directionQuality || {};
  const batMove = b.batterMove || {};
  const players = b.players || {};
  const angles = b.angles || {};
  const held = Boolean(b.untrusted || b.held);

  // Direction: the angle is whatever the pipeline already settled on. Stored
  // deliveries keep it only in the compact flight, so include those aliases to
  // keep panels consistent with the 3D ground (which already reads shotDeg).
  const angleDeg = finite(b.angleDeg) ?? finite(shot.direction?.angleDeg) ?? finite(shot.angleDeg)
    ?? finite(b.track?.shot?.angleDeg) ?? finite(b.angles?.bat?.shotDeg);

  // Measured quantities: trust only the gated top-level value. Do not fall back
  // to exitSpeed/shotResult.distance, which can survive a plausibility gate.
  const speed = finite(b.speed);
  const carry = finite(b.carry);
  const power = finite(b.power);
  const launchDeg = finite(b.launchDeg) ?? finite(angles.bat?.launchDeg);
  const distanceM = finite(b.distance);

  // Footwork is a claim about the batter's movement: only when the batter box
  // was verified. A later unreliable flag retracts it rather than guessing.
  let footwork = b.footwork ?? batMove.footwork ?? null;
  let footworkReason = b.footworkReason ?? batMove.footworkReason ?? null;
  if (footwork && batMove.footworkReliable === false) {
    footwork = null;
    footworkReason = footworkReason || "movement too small to classify";
  }

  // Contact: explicit states, never a bare guess.
  let contactState = b.contactState || null;
  if (!contactState) {
    const t = typeof b.contact === "object" && b.contact ? b.contact.t : null;
    if (Number.isFinite(t)) contactState = "confirmed";
    else if (b.ballReachedBatter === true) contactState = "confirmed";
    else if (b.ballReachedBatter === false) contactState = "not_detected";
    else if (b.contact === true) contactState = "probable";
    else contactState = "not_detected";
  }

  const confidences = {
    batter: label(b.batterConfidence, players.batter ? "Medium" : null),
    ball: label(b.ballConfidence, players.ballReachedBatter == null ? null : (players.ballReachedBatter ? "Medium" : "Low")),
    track: label(b.trackConfidence, (b.path?.length || b.points?.length || 0) >= 12 ? "Medium" : "Low"),
    bat: label(b.batConfidence, batMove.confidence),
    swing: label(b.swingConfidence, players.swingT != null ? "Low" : null),
    contact: label(b.contactConfidence, contactState === "confirmed" ? "Medium" : "Low"),
    shot: label(b.shotConfidence, shot.confidence),
    directionSpeed: label(b.directionSpeedConfidence, dq.confidence || b.confidence),
  };

  const confidence = label(b.confidence, dq.confidence) || (held ? "Low" : null);

  return {
    ...b,
    angleDeg,
    speed,
    carry,
    power,
    launchDeg,
    distance: distanceM,
    footwork,
    footworkReason,
    contactState,
    confidence,
    confidences,
  };
}

export default canonicalResult;
