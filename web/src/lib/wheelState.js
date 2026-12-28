import { shotAngleOf } from "./battingCharts.js";

/** What the wagon wheel can honestly say about this ball. */
export function wheelState(ball) {
  if (!ball) return { kind: "empty", title: "No ball analysed yet", text: "Analyse a clip and its shot is drawn here." };
  const angle = shotAngleOf(ball);
  if (ball.missed || ball.players?.missed) return { kind: "miss", title: "No shot to draw", text: "The bat did not touch the ball." };
  if (ball.wire && angle == null) return { kind: "none", title: "No shot direction entered", text: "Choose a direction when you add a ball by hand and it is drawn here." };
  if (angle == null || ball.contact === false) {
    return { kind: "none", title: "Shot direction not measured", text: ball.trustReason || "The ball was not seen after it met the bat. Keep filming until the ball has travelled away." };
  }
  const deg = Math.abs(Math.round(angle));
  const way = deg < 5 ? "Straight" : `${deg}° ${angle > 0 ? "off" : "leg"} side`;
  if (ball.wire) return { kind: "ok", title: way, text: "Direction as entered by hand." };
  if (ball.untrusted) return { kind: "held", title: `${way} · provisional`, text: `Not added to the match: ${ball.trustReason || "the result did not pass the checks"}.` };
  if (ball.directionQuality?.ok === false) return { kind: "approx", title: `${way} · approximate`, text: ball.directionQuality.reason || "Direction is less certain on this ball." };
  return { kind: "ok", title: way, text: "Direction measured from the ball’s flight after contact." };
}
