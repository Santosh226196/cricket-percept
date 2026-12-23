// ballFigures.js — every figure for one ball, grouped, each with how it was got.
// Pure: no DOM, no React.
//
// kind: "measured" = read from the tracked ball or stumps, "estimate" = worked
// out from a measurement, "none" = could not be measured on this ball.

const fin = Number.isFinite;
const n = (v, dp = 0) => (fin(v) ? v.toFixed(dp) : null);
const row = (label, value, unit = "", kind = "measured", note = "") => (value == null || value === ""
  ? { label, value: null, unit: "", kind: "none", note } : { label, value: String(value), unit, kind, note });
const side = (xr) => (Math.abs(xr) < 0.02 ? "middle stump" : `${Math.round(Math.abs(xr) * 100)} cm ${xr > 0 ? "off" : "leg"}`);

/** @returns {{ id:string, title:string, rows:object[] }[]} */
export function ballFigures(ball, bio = null, { runs = null } = {}) {
  if (!ball) return [];
  if (ball.untrusted) {
    // A held ball path backs no figure. Bat and body are read from the batter, so they stay.
    const { players, batterMove, batSpeed, missed: miss, hand } = ball;
    return ballFigures({ players, batterMove, batSpeed, missed: miss, hand }, bio);
  }
  const bowl = ball.angles?.bowl || {}, bat = ball.angles?.bat || {}, res = ball.shotResult || {};
  const toss = ball.deliveryRead && !ball.deliveryRead.bounced && ball.deliveryRead.reached;
  const b = bio?.bat || {}, y = bio?.body || {}, s = b.kmh != null ? b : ball.batSpeed || {};
  const missed = Boolean(ball.missed || ball.players?.missed);
  const hit = ball.contact && !missed;
  const at = bowl.impact || bowl.crease;
  const drop = fin(bowl.releaseHeightM) ? bowl.releaseHeightM : null;
  return [
    { id: "ball", title: "Delivery", rows: [
      row("Ball speed", n(ball.pace?.kmh ?? (ball.side !== "batting" ? ball.speed : null)), " km/h", "measured", fin(ball.pace?.dist) ? `over ${ball.pace.dist.toFixed(1)} m` : ""),
      row("Length", n(ball.lengthM, 1), " m", "measured", toss ? "no bounce seen" : ball.lengthZone && ball.lengthZone !== "–" ? ball.lengthZone : ""),
      row("Line", ball.line && ball.line !== "–" ? ball.line : null, "", "measured", fin(ball.bounce?.xr) ? `pitched ${side(ball.bounce.xr)}` : ""),
      row("Moved in the air", fin(ball.moveCm) && ball.swingKind ? n(ball.moveCm) : null, " cm", "estimate", ball.movement || ""),
      row("Turned off the pitch", fin(bowl.deviationDeg) ? n(Math.abs(bowl.deviationDeg), 1) : null, "°", "estimate", bowl.deviationLabel ? bowl.deviationLabel.replace(/^[-−\d.]+° ?/, "") : ""),
      row("Release height", n(drop, 2), " m"),
      row("Angle into the pitch", n(bowl.entryDeg), "°"),
      row("Angle off the pitch", n(bowl.bounceDeg), "°"),
      row("Reached the batter", fin(at?.xr) ? side(at.xr) : null, "", "measured", fin(at?.y) ? `${at.y.toFixed(2)} m high` : ""),
      row("At the stumps", bowl.stumps?.verdict || null, "", "estimate", "projected"),
    ] },
    { id: "shot", title: "Shot", rows: [
      row("Speed off the bat", hit ? n(ball.exitSpeed ?? res.exitKmh) : null, " km/h"),
      row("Direction", hit && fin(ball.angleDeg) ? (Math.abs(ball.angleDeg) < 5 ? "Straight" : `${Math.round(Math.abs(ball.angleDeg))}° ${ball.angleDeg > 0 ? "off" : "leg"}`) : null, "", "measured", hit ? bat.region || "" : ""),
      row("Launch angle", hit ? n(bat.launchDeg) : null, "°", "measured", hit ? bat.plane || "" : ""),
      row("Contact height", hit ? n(bat.contactHeightM, 2) : null, " m", "measured", hit ? bat.contactBand || "" : ""),
      row("Contact point", hit && fin(bat.contactFromStumpsM) ? n(bat.contactFromStumpsM, 1) : null, " m", "estimate", "in front of the stumps"),
      row("Carry", hit ? n(ball.carry ?? res.distance) : null, " m", "estimate"),
      row("Peak height", hit ? n(bat.maxHeightM ?? res.maxHeight, 1) : null, " m", "estimate"),
      row("Time in the air", hit ? n(bat.hangS ?? res.flightTime, 1) : null, " s", "estimate"),
      row("Timing", hit ? ball.quality || null : null, "", "estimate", fin(ball.powerInfo?.quality?.score) ? `${ball.powerInfo.quality.score}/100` : ""),
      row("Power", hit ? n(ball.power) : null, "/100", "estimate", hit ? ball.powerInfo?.label || "" : ""),
      row("Likely runs", hit && fin(runs?.expected) ? n(runs.expected, 1) : null, "", "estimate", fin(runs?.boundaryChance) ? `${Math.round(runs.boundaryChance * 100)}% boundary` : ""),
    ] },
    { id: "bat", title: "Bat", rows: [
      row("Bat speed", n(s.kmh), " km/h", "estimate", fin(s.lowKmh ?? s.low) ? `between ${s.lowKmh ?? s.low} and ${s.highKmh ?? s.high}` : ""),
      row("Least speed to hit it that hard", hit ? n(s.needKmh ?? s.need) : null, " km/h", "estimate", "from the ball"),
      row("Hand speed", n(b.handsKmh), " km/h", "measured", "across the picture"),
      row("Backlift", n(b.backliftDeg), "°", "measured", "bat above level"),
      row("Downswing", n(b.downswingMs), " ms", "measured", "top of backlift to ball"),
      row("Bat turned through", n(b.sweepDeg), "°", "measured", "before the ball"),
      row("Follow-through", n(b.throughDeg), "°", "measured", "after the ball"),
      row("Bat angle at the ball", n(b.contactDeg), "°", "measured", "minus = pointing down"),
    ] },
    { id: "body", title: "Body at contact", rows: [
      row("Head moved sideways", n(y.headAcrossCm), " cm", "measured", "last ¼ second"),
      row("Head dropped or rose", n(y.headDropCm), " cm", "measured", "last ¼ second"),
      row("Head from the feet", fin(y.headOffCm) ? n(Math.abs(y.headOffCm)) : null, " cm", "measured", fin(y.headOffCm) ? `to the ${y.headOffCm >= 0 ? "off" : "leg"} side` : ""),
      row("Front knee", n(y.frontKneeDeg), "°", "measured", "180° = straight"),
      row("Back knee", n(y.backKneeDeg), "°", "measured", "180° = straight"),
      row("Front elbow", n(y.frontElbowDeg), "°", "measured", y.frontElbowDeg == null ? "arm points at the camera" : "180° = straight"),
      row("Shoulder tilt", fin(y.shoulderTiltDeg) ? n(Math.abs(y.shoulderTiltDeg)) : null, "°", "measured", fin(y.shoulderTiltDeg) ? `front shoulder ${y.shoulderTiltDeg >= 0 ? "higher" : "lower"}` : ""),
      row("Hip tilt", fin(y.hipTiltDeg) ? n(Math.abs(y.hipTiltDeg)) : null, "°", "measured", fin(y.hipTiltDeg) ? `front hip ${y.hipTiltDeg >= 0 ? "higher" : "lower"}` : ""),
      row("Shoulders open", n(y.shoulderOpenDeg), "°", "estimate", "0° = side-on"),
      row("Shoulders opened by", n(y.shoulderTurnDeg), "°", "estimate", "from the stance"),
      row("Feet apart", n(y.feetApartCm), " cm", "measured", "across the pitch"),
      row("Footwork", ball.batterMove?.footwork || (hit ? bat.foot : null) || null, "", "estimate", fin(ball.batterMove?.forwardM) ? `${Math.round(Math.abs(ball.batterMove.forwardM) * 100)} cm ${ball.batterMove.forwardM >= 0 ? "forward" : "back"}` : ""),
    ] },
  ];
}

/** How many figures were obtained, for the panel's heading. */
export function figureCount(groups) {
  const all = groups.flatMap((g) => g.rows);
  return { total: all.length, known: all.filter((r) => r.kind !== "none").length };
}
