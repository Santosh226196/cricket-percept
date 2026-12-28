// plausibility.js — central hold/gate for cricket analysis results.
// Used by web panels and MatchCentre before logging/showing trusted metrics.

const n = (v) => (Number.isFinite(v) ? v : null);

function hasWarning(warnings = [], re) {
  return (warnings || []).some((w) => re.test(String(w?.label || '') + ' ' + String(w?.detail || '') + ' ' + String(w?.id || '')));
}

export function evaluatePlausibility(ball, { pitchLen = 20.12, warnings = [] } = {}) {
  const reasons = [];
  const issues = [];
  const b = ball || {};
  const players = b.players || {};
  const contact = players.contact || null;
  const batter = players.batter || null;
  const path = Array.isArray(b.path) ? b.path : [];
  const swingT = n(players.swingT);
  const bat = b.angles?.bat || null;
  const launch = n(bat?.launchDeg ?? b.launchDeg ?? b.angles?.launchDeg);
  const maxH = n(bat?.maxHeightM ?? b.maxHeightM);
  const carry = n(b.carry);
  const exit = n(b.exitSpeed ?? (b.side === 'batting' ? b.speed : null) ?? (b.side === 'both' ? null : b.speed));
  const hasFullSwing = Boolean((players.swing?.count || 0) >= 4 || (players.batterTrack?.length || 0) >= 4 || swingT != null);
  const trackShort = path.length > 0 && path.length < 8;
  const shortTrackWarn = trackShort || hasWarning(warnings, /short track|only \d+ ball positions|too short/i);
  const unusualLaunchWarn = hasWarning(warnings, /unusual launch|launch .*unusual/i) || (launch != null && (launch < -25 || launch > 75));
  // Compute preContactCount explicitly from track when missing. Unknown means "not proven", not "absent".
  let preContactCount = n(players?.preContactCount ?? b.preContactCount ?? null);
  const contactT = n(contact?.t ?? b.contactT ?? swingT);
  if (preContactCount == null && contactT != null && path.length > 0) {
    preContactCount = path.filter((p) => Number.isFinite(p?.t) && p.t < contactT - 0.02).length;
  }
  // A measured zero is never a real cricket measurement (a ball does not leave
  // the bat at 0 km/h or carry 0 m): treat it as unavailable, not as a result.
  const nonPositiveMetric = (exit != null && exit <= 0) || (carry != null && carry <= 0);
  const hasPreContact = (preContactCount != null ? preContactCount > 0 : null);
  // Unknown pre-contact count is NOT treated as absent evidence. Only explicit zero/false means absent.
  const noPreContactEvidence = hasPreContact === false;
  const speedCarryUnavailable = trackShort || noPreContactEvidence || nonPositiveMetric;
  const quality = String(b.quality || '').toLowerCase();
  const timing = String(b.timing || '').toLowerCase();
  const footwork = String(b.footwork || b.batterMove?.footwork || '').toLowerCase();
  const contactText = String(b.contactText || b.contactLabel || '').toLowerCase();
  const madeContact = b.contact === true || String(b.shot || '').toLowerCase().includes('contact') || quality.includes('contact');
  const cleanTiming = quality.includes('clean') || timing.includes('clean') || timing.includes('well timed');
  const mistimed = quality.includes('mistimed') || timing.includes('mistimed') || timing.includes('late') || timing.includes('early');
  const stayedCrease = footwork.includes('stayed in crease') || footwork.includes('no stride');
  const steppedOut = footwork.includes('stepped out') || footwork.includes('down the track') || footwork.includes('charged') || (n(b.batterMove?.forwardM) != null && b.batterMove.forwardM >= 0.8);

  // contact > ~2m from batter's stumps (real implausibility rule).
  // Only apply when contact location is actually evidenced (not a post-contact-only track where
  // the first tracked point is just ball-in-flight). Unknown preContactCount means not proven.
  const contactLocEvidenced = preContactCount == null ? false : preContactCount > 0;
  if (contactLocEvidenced && contact && batter && batter.length >= 4) {
    const bx = (batter[0] + batter[2]) / 2;
    const by = (batter[1] + batter[3]) / 2;
    // image-space fallback when no world stumps distance exists: use batter box size heuristic
    const bh = Math.max(1, batter[3] - batter[1]);
    const approxMPerPx = 1.7 / bh; // rough adult batter height
    const distM = Math.hypot((n(contact.u) ?? bx) - bx, (n(contact.v) ?? by) - by) * approxMPerPx;
    if (distM > 2.0) {
      reasons.push(`Contact point is ${distM.toFixed(1)}m from batter (too far from stumps/batter)`);
      issues.push('contact_far_from_batter');
    }
  }
  // explicit world distance field: only trust as implausibility when contact location is evidenced.
  // On post-contact-only / no-pre-contact tracks, world depth is unreliable.
  const reachedBatter = b.players?.ballReachedBatter;
  const contactConfirmed = reachedBatter === true || (b.players?.contact && typeof b.players.contact.t === 'number');
  const contactFromStumps = n(b.contactFromStumpsM ?? b.angles?.bat?.contactFromStumpsM);
  if (contactFromStumps != null && contactFromStumps > 2.0) {
    if (reachedBatter === false && !contactConfirmed) {
      // Track fragment never reached the batter; don't report a fake contact point.
      b.contactFromStumpsM = null;
      if (b.angles?.bat) b.angles.bat.contactFromStumpsM = null;
      issues.push('no_confirmed_contact');
    } else if (contactLocEvidenced) {
      if (!issues.includes('contact_far_from_batter')) reasons.push(`Contact ${contactFromStumps.toFixed(1)}m from stumps (implausible)`);
      issues.push('contact_far_from_batter_stumps');
    }
  }

  // launch/max height/carry disagree
  if (launch != null && maxH != null && carry != null) {
    const highLaunch = launch >= 30;
    const lowHeight = maxH < 1.5;
    const shortCarry = carry < 20;
    const lowLaunch = launch <= 12;
    const highCarry = carry > 45;
    const highHeight = maxH > 8;
    if (highLaunch && lowHeight && shortCarry) {
      reasons.push('Launch angle, max height and carry disagree');
      issues.push('launch_height_carry_disagree');
    }
    if (lowLaunch && (highCarry || highHeight)) {
      reasons.push('Launch/height/carry disagree for a low launch');
      issues.push('launch_height_carry_disagree');
    }
  }
  // Size/depth artifact: very high launch with tiny carry/exit speed.
  // Makes speed/carry/power unavailable (not credible) but does NOT hold the whole result.
  // Not with a lens-measured distance: a ball skied off the edge is really that slow.
  const sizeDepthArtifact = !['lens', 'stumps'].includes(b.distanceFrom) && (launch != null && launch > 60 && ((carry != null && carry < 5) || (exit != null && exit < 40)));
  if (sizeDepthArtifact) {
    issues.push('launch_speed_carry_artifact');
  }

  // exit speed < ~15 km/h with a full swing
  if (exit != null && exit < 15 && hasFullSwing && madeContact) {
    reasons.push(`Exit speed ${exit} km/h is too low for a full swing/contact`);
    issues.push('exit_speed_too_low_for_swing');
  }

  // track too short
  if (trackShort) {
    reasons.push(`Ball track too short (${path.length} points)`);
    issues.push('track_too_short');
  }

  // contradictions
  if (cleanTiming && mistimed) { reasons.push('Timing labels contradict (clean and mistimed)'); issues.push('timing_contradiction'); }
  if (stayedCrease && steppedOut) { reasons.push('Footwork labels contradict (stayed in crease and stepped out)'); issues.push('footwork_contradiction'); }
  if (b.contact === false && madeContact && !String(b.shot || '').toLowerCase().includes('no contact')) {
    // allow explicit no-contact outcomes
  }
  const contactYes = b.contact === true || /contact confirmed|clean contact|bat contact/.test(contactText);
  const contactNo = b.contact === false || /no contact|missed/.test(contactText);
  if (contactYes && contactNo) { reasons.push('Contact labels contradict'); issues.push('contact_contradiction'); }

  const held = reasons.length > 0;
  // Confidence must never be "High" when warning says short track or unusual launch.
  let confidenceCap = null;
  if (shortTrackWarn || unusualLaunchWarn) confidenceCap = 'medium';
  if (trackShort) confidenceCap = 'low';
  if (speedCarryUnavailable) confidenceCap = 'low';

  // Size-depth artifact / missing pre-contact evidence affects speed/carry/power credibility only.
  // It must NOT hold the whole result; direction/launch stay shown (Low confidence).
  return {
    ok: !held,
    held,
    reasons,
    issues,
    confidenceCap,
    shortTrackWarn,
    unusualLaunchWarn,
    speedCarryUnavailable: speedCarryUnavailable || sizeDepthArtifact,
    noPreContactEvidence,
    sizeDepthArtifact,
  };
}

export function metricOrUnavailable(value, reason, { unit = '', suffix = '' } = {}) {
  if (Number.isFinite(value)) return `${Math.round(value * 10) / 10}${unit}${suffix}`;
  if (reason) return `Unavailable — ${reason}`;
  return '–';
}

export function applyPlausibilityGate(ball, { pitchLen = 20.12, warnings = [] } = {}) {
  const gate = evaluatePlausibility(ball, { pitchLen, warnings });
  const out = { ...ball, plausibility: gate };
  if (gate.speedCarryUnavailable) {
    // Speed/carry/power are not credible without pre-contact/adequate track evidence.
    // This does NOT hold the whole result: direction/launch may remain shown.
    out.speed = null;
    out.exitSpeed = null;
    out.carry = null;
    out.distance = null;
    // Mark the withdrawal explicitly and clear raw flight aliases: a stored
    // shotResult.distance would otherwise be re-read as a measured carry by the
    // wagon wheel and the batting charts.
    out.carryUnavailable = true;
    if (out.shotResult && typeof out.shotResult === 'object') {
      out.shotResult = {
        ...out.shotResult,
        distance: null,
        carry: null,
        carryAndRoll: null,
        exitKmh: null,
      };
    }
    out.power = null;
    // The power breakdown was derived from the same untrusted speed/carry, so a
    // per-metric bar must not keep showing the numbers the gate just withdrew.
    out.powerInfo = null;
    if (out.angles) out.angles = { ...out.angles, bat: { ...(out.angles.bat || {}), speedMps: null, exitKmh: null, carryM: null, speedUnavailable: true, carryUnavailable: true } };
    out.speedUnavailableReason = gate.noPreContactEvidence ? 'No pre-contact track evidence' : (gate.sizeDepthArtifact ? 'Size/depth artifact (high launch, low carry/speed)' : 'Track too short for speed/carry');
    out.carryUnavailableReason = out.speedUnavailableReason;
    // Timing/quality and the run call were derived from the now-untrusted
    // carry/speed. Retract those labels rather than leave a "mistimed" reason
    // contradicting a "clean timing" badge (or inventing runs from bad numbers).
    if (String(out.quality || '').trim()) out.quality = null;
    if (String(out.timing || '').trim()) out.timing = null;
    // Runs derived from the withdrawn carry/speed cannot stand. A dot ball is
    // a positive scorecard claim; with no run evidence it would be fabricated.
    // Withdraw the run fields instead of inventing zero.
    const runReason = String(out.runDetail?.reason || '');
    if (/mistimed|carry|km\/h/i.test(runReason) || Number.isFinite(out.runDetail?.runs)) {
      out.runDetail = {
        ...(out.runDetail || {}),
        reason: `Run estimate unverified — ${out.speedUnavailableReason}`,
        unverified: true,
        runs: null,
        label: 'unverified',
        probs: null,
        catchChance: null,
      };
    }
    out.runs = null;
    out.batterRuns = null;
    out.dot = null;
    out.runUnverified = true;
  }
  if (gate.confidenceCap) {
    const cap = gate.confidenceCap;
    const rank = { low: 0, medium: 1, high: 2 };
    const capLabel = cap === 'low' ? 'Low' : 'Medium';
    const capConf = (v) => {
      if (typeof v !== 'string' || !v.trim()) return capLabel; // missing confidence => set explicitly
      const k = v.toLowerCase();
      if (!(k in rank)) return capLabel;
      return rank[k] > rank[cap] ? capLabel : v;
    };
    out.confidence = capConf(out.confidence);
    if (out.directionQuality) out.directionQuality = { ...out.directionQuality, confidence: capConf(out.directionQuality.confidence) };
    else if (gate.speedCarryUnavailable || gate.shortTrackWarn) out.directionQuality = { ok: false, confidence: capLabel, reason: out.speedUnavailableReason || 'Low confidence' };
    if (out.angles?.bat) out.angles = { ...out.angles, bat: { ...out.angles.bat, confidence: capConf(out.angles.bat.confidence) } };
    if (out.angles?.bowl) out.angles = { ...out.angles, bowl: { ...out.angles.bowl, confidence: capConf(out.angles.bowl.confidence) } };
  }
  if (gate.held) {
    out.untrusted = true;
    out.trustReason = gate.reasons[0];
    out.broadcast = `Result held: ${gate.reasons[0]}`;
    // Hold affects the whole result; direction is not trusted either.
    out.directionQuality = { ...(out.directionQuality || {}), ok: false, reason: gate.reasons[0] };
    out.runDetail = { ...(out.runDetail || {}), reason: `Held: ${gate.reasons.join('; ')}` };
  }
  return out;
}
