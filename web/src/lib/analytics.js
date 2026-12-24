// analytics.js — local, deterministic match analysis. No cloud, no trained artifacts.
// The projection functions are deliberately labelled "local form model": they can
// be replaced by LightGBM / XGBoost ONNX outputs later without changing the UI.
import { WAGON_ZONES, batRunsOf } from "./match.js";

/** Fewer legal balls than this say nothing about a batter. */
export const TACTICS_MIN_BALLS = 6;
/** Fewer shots than this into an area do not make it a strong or a weak one. */
const ZONE_MIN_BALLS = 2;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const num = (v) => (Number.isFinite(v) ? v : 0);
const legal = (d) => d && d.legalBall !== false;

function summarise(rows = []) {
  const balls = rows.length;
  const runs = rows.reduce((a, d) => a + Math.max(0, num(d.runs)), 0);
  const wickets = rows.filter((d) => d.runs === -1).length;
  const dots = rows.filter((d) => d.runs === 0).length;
  return {
    balls, runs, wickets, dots,
    runRate: balls ? (runs / (balls / 6)) : 0,
    dotPct: balls ? Math.round((dots / balls) * 100) : 0,
  };
}

/** Batter card + hand-relative scoring zones. */
export function batterProfile(deliveries = [], hand = "right") {
  // A no-ball is faced and its runs off the bat count; a wide is neither.
  const rows = deliveries.filter((d) => legal(d) || d?.extraType === "No-ball");
  const runs = rows.reduce((a, d) => a + Math.max(0, batRunsOf(d)), 0);
  const fours = rows.filter((d) => batRunsOf(d) === 4).length;
  const sixes = rows.filter((d) => batRunsOf(d) === 6).length;
  const dots = rows.filter((d) => d.runs === 0).length;
  const balls = rows.length;
  const zones = WAGON_ZONES.map((z) => {
    const inZone = rows.filter((d) => Number.isFinite(d.angleDeg) && d.angleDeg >= z.lo && d.angleDeg < z.hi);
    const zRuns = inZone.reduce((a, d) => a + Math.max(0, batRunsOf(d)), 0);
    return {
      zone: z.key,
      balls: inZone.length,
      runs: zRuns,
      dots: inZone.filter((d) => d.runs === 0).length,
      strikeRate: inZone.length ? (zRuns / inZone.length) * 100 : 0,
    };
  });
  // One shot says nothing about an area.
  const played = zones.filter((z) => z.balls >= ZONE_MIN_BALLS);
  const strong = played.slice().sort((a, b) => b.strikeRate - a.strikeRate || b.runs - a.runs)[0] || null;
  // One zone played is no contrast: it cannot be both the strong and the weak one.
  const weak = played.length < 2 ? null : played.slice().sort((a, b) => a.strikeRate - b.strikeRate || b.dots - a.dots)[0] || null;
  return {
    hand, runs, balls, fours, sixes, dots,
    strikeRate: balls ? (runs / balls) * 100 : 0,
    boundaryPct: balls ? Math.round(((fours + sixes) / balls) * 100) : 0,
    controlPct: balls ? Math.round(((balls - dots) / balls) * 100) : 0,
    zones, strong, weak,
  };
}

function phaseRows(deliveries, totalOvers = 20) {
  const rows = deliveries.filter(legal);
  const powerplayEnd = Math.min(rows.length, 6 * 6);
  const deathStart = Math.max(0, (totalOvers - 4) * 6);
  return {
    powerplay: summarise(rows.slice(0, powerplayEnd)),
    middle: summarise(rows.slice(powerplayEnd, deathStart)),
    death: summarise(rows.slice(deathStart)),
  };
}

const ZONE_PLAN = {
  "Straight": "good length straight, with long-on and long-off back",
  "Cover": "back of a length outside off, protect cover and point",
  "Point": "wide outside off, cutters into the pitch, keep point in the ring",
  "Mid-off": "full and straight/outside off, with mid-off up",
  "Mid-on": "full and straight at the stumps, with mid-on up",
  "Mid-wicket": "middle-and-leg, back of a length, protect deep mid-wicket",
  "Square leg": "into the body, short of a length, square leg back",
  "Fine leg": "down leg with a fine-leg sweeper, vary the pace",
  "Third man": "wide outside off, third man and point back",
};

/** Local tactical analysis. Explainable, deterministic, and safe offline. */
export function tacticalAnalysis(deliveries = [], { hand = "right", totalOvers = 20 } = {}) {
  const profile = batterProfile(deliveries, hand);
  const phases = phaseRows(deliveries, totalOvers);
  const rows = deliveries.filter(legal);
  const recent = rows.slice(-12);
  const recentDots = recent.filter((d) => d.runs === 0).length;
  const recentWickets = recent.filter((d) => d.runs === -1).length;
  const rr = profile.balls ? profile.runs / (profile.balls / 6) : 0;
  // Shrink the small-sample run rate toward a league baseline, then apply the
  // risk discount. Six balls should not project 60 runs just because of one six.
  const sampleWeight = profile.balls / (profile.balls + 18);
  const blendedRr = sampleWeight * rr + (1 - sampleWeight) * 8;
  const risk = clamp(Math.round(
    8 +
    (profile.balls ? (profile.dots / profile.balls) * 52 : 0) +
    (recentWickets / 6) * 22 +
    (recent.length ? (recentDots / recent.length) * 18 : 0)
  ), 0, 100);
  const expectedNext5 = Math.round(blendedRr * 5 * (1 - risk / 250) * 10) / 10;
  const contribution = Math.round(profile.runs + expectedNext5 * 0.4);
  const weak = profile.weak?.zone || null;
  const strong = profile.strong?.zone || null;

  const insights = [];
  if (profile.balls < 6) {
    insights.push("Need at least one over of legal balls before tactical reads become reliable.");
  } else {
    insights.push(`${profile.runs} off ${profile.balls} (strike rate ${profile.strikeRate.toFixed(0)}), ${profile.dots} dot balls.`);
    if (strong) insights.push(`Scores most through ${strong} (strike rate ${profile.strong.strikeRate.toFixed(0)}). Keep a fielder back there.`);
    if (weak) insights.push(`Scores least through ${weak} (strike rate ${profile.weak.strikeRate.toFixed(0)}). Make the batter hit there.`);
  }
  if (phases.powerplay.balls >= 6) {
    insights.push(`Powerplay: ${phases.powerplay.runs}/${phases.powerplay.wickets} at ${phases.powerplay.runRate.toFixed(1)} rpo, ${phases.powerplay.dots} dots.`);
  }
  if (phases.death.balls >= 6) {
    insights.push(`Death overs: ${phases.death.runs}/${phases.death.wickets} at ${phases.death.runRate.toFixed(1)} rpo, ${phases.death.dotPct}% dots.`);
  }

  const bowlingPlan = weak
    ? [
      `Main plan: ${ZONE_PLAN[weak] || `attack the ${weak} channel`}.`,
      `Change-up: slower ball or yorker when the batter pre-meditates to ${strong || "the strong side"}.`,
      `Protect: the ${strong || "scoring side"} boundary, and keep the single to ${weak} hard to get.`,
    ]
    : ["A plan needs at least two shots into two different areas."];

  const bowlingCombos = weak
    ? [
      `New ball: a seamer at the stumps who makes the batter play to ${weak}, with a swing bowler at the other end.`,
      `Middle overs: spin with a slip in, and a fielder back at ${strong || "the scoring side"}.`,
      `Last overs: yorkers, with the slower bouncer as the change-up and long-on and long-off back.`,
    ]
    : ["A choice of bowlers needs at least two shots into two different areas."];

  const battingPlan = profile.balls < 6
    ? ["Face a full over before the batting plan is reliable."]
    : [
      strong ? `Score primarily through ${strong}; look to hit with the spin and use the depth of the crease.` : "Keep the scoreboard moving with low-risk rotation.",
      weak ? `Avoid forcing into ${weak} early; play straight until the bowler over-pitches there.` : "Back the strongest scoring zone.",
      risk >= 55
        ? "Under pressure: protect the stumps, avoid aerial risk and take safe singles."
        : "Little pressure: attack the powerplay and take on the weaker bowler.",
    ];

  return {
    profile,
    phases,
    projections: [
      { key: "runs", label: "Runs in the next 5 overs", value: expectedNext5, unit: "runs", method: "local form model" },
      { key: "risk", label: "Pressure on the batter", value: risk, unit: "/100", method: "local form model" },
      { key: "contribution", label: "Batter's score by then", value: contribution, unit: "runs", method: "local form model" },
    ],
    insights,
    bowlingPlan,
    bowlingCombos,
    battingPlan,
    fieldPlan: strong
      ? `Protect ${strong} first; ${weak ? `bring the ${weak} fielder in to save the single` : "leave the rest of the field as it is"}.`
      : "Two shots into one area are needed before moving the field.",
    ballsNeeded: Math.max(0, TACTICS_MIN_BALLS - profile.balls),
    headline: profile.balls
      ? `${profile.runs} ${profile.runs === 1 ? "run" : "runs"} off ${profile.balls} balls, strike rate ${profile.strikeRate.toFixed(0)}, ${profile.fours} fours, ${profile.sixes} sixes`
      : "Waiting for valid deliveries",
  };
}
