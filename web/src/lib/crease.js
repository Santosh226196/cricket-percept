// crease.js — the popping crease, the stumps and where the camera stood.
// The engine (service/crease.py) measures them; here they become the pitch
// coordinates every other number is read in. Pure: no DOM, no React.

export const CREASE_STATUS = {
  detected: { label: "Detected", tone: "good", say: "The painted line was seen." },
  reconstructed: { label: "Reconstructed", tone: "ok", say: "Part of the line was seen; the rest is drawn along it." },
  estimated: { label: "Estimated", tone: "warn", say: "No line seen. Placed from the stumps, the pitch measurements and the camera." },
  unavailable: { label: "Unavailable", tone: "off", say: "Not enough in view to place it." },
};
const fin = Number.isFinite;
const PERSON_H = 1.6, STRIKER_Z = 1.0;

/** One end's crease, always with a status, a confidence and the evidence for it. */
export function creaseAt(crease, end = "striker") {
  const c = crease?.[end];
  const status = CREASE_STATUS[c?.status] ? c.status : "unavailable";
  const usable = status !== "unavailable";
  return {
    end, status, ...CREASE_STATUS[status],
    ...(status === "estimated" && end === "striker" && crease.camera?.byBatter ? { say: "No line or stumps seen. Placed from the batter's size and the pitch measurements, so it is rough." } : {}),
    confidence: usable && fin(c.confidence) ? c.confidence : 0,
    line: usable && Array.isArray(c.line) ? c.line : null,
    coverage: usable && fin(c.coverage) ? c.coverage : 0,
    evidence: Array.isArray(c?.evidence) ? c.evidence : ["this clip was not checked for creases"],
  };
}

/**
 * Camera from the stumps. Their size gives the distance and their place in the
 * picture gives the line of the pitch: "outside off" is then measured from the
 * stumps, not from the middle of the picture. Null when it does not fit.
 */
export function calibrateFromStumps(crease, players, camC, height) {
  const c = crease?.camera;
  if (camC?.facing !== -1 || !(c?.f > 200) || !(c.farM > 5) || !fin(c.height) || !fin(c.tiltDeg)) return null;
  const b = players?.batter, tall = b ? b[3] - b[1] : null;
  if (tall && !(tall > height * 0.03 && tall < height * 0.7)) return null;
  // The batter stands about a metre in front: his height must roughly agree.
  const byHeight = tall ? (c.f * PERSON_H) / tall : null;
  if (byHeight && !((c.farM - STRIKER_Z) / byHeight > 0.7 && (c.farM - STRIKER_Z) / byHeight < 1.4)) return null;
  return {
    ...camC, f: c.f, height: c.height, tiltDeg: c.tiltDeg, z0: c.farM, batterDist: c.farM - STRIKER_Z,
    across: fin(c.across) ? c.across : 0, slant: fin(c.slant) ? c.slant : 0,
    calibrated: "lens", from: c.byBatter ? "batter" : "stumps",
  };
}

/** How the pitch was measured, in words, for the crease card. */
export function pitchCalibration(crease) {
  const c = crease?.camera;
  if (!c || !fin(c.farM)) return null;
  return {
    source: c.byBatter ? "batter" : "stumps",
    label: c.byBatter ? "Placed from the batter: the stumps were hidden" : fin(c.nearM) ? "Measured from both sets of stumps" : "Measured from the batter's stumps",
    farM: c.farM, nearM: fin(c.nearM) ? c.nearM : null, pitchM: fin(c.pitchM) ? c.pitchM : null, heightM: c.height, tiltDeg: c.tiltDeg,
    errorM: fin(c.farSdM) ? c.farSdM : null, lensAssumed: c.lensAssumed === true,
  };
}
