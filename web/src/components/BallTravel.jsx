/** How far the hit ball went: a line from the bat to the rope that the ball moves along, and what the metres are made of. */
export default function BallTravel({ travel, ball, hasShot, ropeM, dotRef }) {
  if (!hasShot) return null;
  if (!travel) return <div className="bt3"><p className="bt3-none"><b>Distance not measured.</b> The ball was not followed long enough after the bat to say how far it went.</p></div>;
  const m = (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)} m`;
  const max = Math.max(ropeM, travel.total) * 1.02, at = (v) => `${(100 * v) / max}%`;
  const how = { six: "over the rope", four: `to the ${ropeM} m rope`, caught: `to ${travel.by}, in the air`, fielded: `to ${travel.by}`, stopped: "until it stopped" }[travel.end];
  const deg = Number.isFinite(ball?.angleDeg) ? Math.round(Math.abs(ball.angleDeg)) : null;
  const seen = (ball?.shotResult || ball?.runInput)?.seen;
  const watched = seen?.m > 0 ? Math.min(seen.m, travel.total) : null;
  const ticks = []; for (let v = 0; v < ropeM * 0.89; v += travel.step) ticks.push(v);
  const facts = [
    ["Off the bat", travel.exit != null ? `${Math.round(travel.exit)} km/h` : "–"],
    ["Direction", deg == null ? "–" : deg < 3 ? "Straight" : `${deg}° ${ball.angleDeg > 0 ? "off" : "leg"} side`],
    ["In the air", m(travel.airM)],
    ["Along the ground", m(travel.groundM)],
    ["Followed in the video", watched == null ? "–" : m(watched)],
    ["Time", `${travel.timeS.toFixed(1)} s`],
    ["If nobody stopped it", m(Math.max(travel.alone, travel.total))],
  ];
  return (
    <section className="bt3" aria-label="Distance the ball travelled">
      <p className="bt3-head"><span>Ball travelled</span><b>{m(travel.total)}</b><em>{how}</em></p>
      <div className="bt3-line" role="img" aria-label={`${m(travel.airM)} in the air, ${m(travel.groundM)} along the ground, boundary at ${ropeM} m`}>
        <i className="is-air" style={{ width: at(travel.airM) }} />
        <i className="is-ground" style={{ left: at(travel.airM), width: at(travel.groundM) }} />
        <i className="is-rope" style={{ left: at(ropeM) }} />
        <i className="is-ball" ref={dotRef} data-max={max} style={{ left: 0 }} />
      </div>
      <div className="bt3-ticks" aria-hidden="true">{ticks.map((v) => <span key={v} style={{ left: at(v) }}>{v === 0 ? "Bat" : v}</span>)}<span style={{ left: at(ropeM) }}>Rope</span></div>
      <dl>{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <p className="bt3-note">{ball?.directionQuality?.ok === false ? "Approximate: only part of this shot was seen. " : ""}Counted from where the bat met the ball. {watched == null ? "Worked out from the measured speed, direction and launch" : `The first ${m(watched)} were followed in the video; the rest is worked out from the speed and direction`}{seen?.ground ? ", with the bounce as the video showed it" : ""}. Nets are not taken into account.</p>
    </section>
  );
}
