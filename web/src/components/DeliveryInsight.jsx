import { tabKeys } from "../lib/tabKeys";
import { useState } from "react";

const deg = (n) => (Number.isFinite(n) ? `${n.toFixed(1)}°` : "–");
const m = (n, d = 2) => (Number.isFinite(n) ? `${n.toFixed(d)} m` : "–");
const kmh = (n) => (Number.isFinite(n) ? `${n} km/h` : "–");

function Metric({ label, value, hint, tone }) {
  return (
    <div className={`di-metric${tone ? ` ${tone}` : ""}`}>
      <dt>{label}</dt>
      <dd>{value}</dd>
      {hint && <span>{hint}</span>}
    </div>
  );
}

function Confidence({ level }) {
  if (!level) return null;
  return <span className={`di-conf ${level.toLowerCase()}`} title="How much tracked flight the numbers rest on">{level} confidence</span>;
}

/** Side-on and top-down views of the delivery, with the measured angles drawn in. */
function BowlingDiagram({ a, hand }) {
  const W = 320, L = 22;                       // metres shown, bowler's end on the left
  const sx = (z) => 14 + ((L - z) / L) * (W - 28);
  // side view
  const sy = (y) => 80 - y * 28;
  const rel = a.points?.release, bnc = a.points?.bounce;
  if (!rel || !bnc) return null;
  const stumpsY = a.stumps ? a.stumps.y : null;
  // top view (pitch strip): lateral + = off side; for a right-hander off is drawn upward
  const flip = hand === "left" ? -1 : 1;
  // lateral distances are exaggerated 1.5x so a few cm of movement is visible
  const ty = (xr) => 152 - xr * 20 * flip;
  return (
    <svg className="di-svg" viewBox={`0 0 ${W} 200`} role="img"
      aria-label={`Delivery from ${rel.y} metres, pitching ${bnc.z} metres from the stumps`}>
      <text x="10" y="12" className="di-cap">SIDE-ON</text>
      <line x1="10" x2={W - 6} y1={sy(0)} y2={sy(0)} className="di-ground" />
      <rect x={sx(0) - 1.5} y={sy(0.711)} width="3" height={0.711 * 28} className="di-stump" />
      <rect x={sx(20.12) - 1.5} y={sy(0.711)} width="3" height={0.711 * 28} className="di-stump dim" />
      <polyline className="di-flight" points={`${sx(rel.z)},${sy(rel.y)} ${sx(bnc.z)},${sy(0.04)}`} />
      {stumpsY != null && (
        <polyline className={`di-flight after${a.stumps.hitting ? " hit" : ""}`}
          points={`${sx(bnc.z)},${sy(0.04)} ${sx(0)},${sy(stumpsY)}`} />
      )}
      <circle cx={sx(rel.z)} cy={sy(rel.y)} r="4" className="di-release" />
      <circle cx={sx(bnc.z)} cy={sy(0.04)} r="4" className="di-bounce" />
      <text x={sx(rel.z) > W - 100 ? sx(rel.z) - 7 : sx(rel.z) + 7} y={sy(rel.y) - 4} className="di-lbl" textAnchor={sx(rel.z) > W - 100 ? "end" : "start"}>{a.lateStart ? "First seen" : `Release ${deg(a.releaseDeg)} ↓`}</text>
      <text x={Math.min(W - 70, Math.max(70, sx(bnc.z)))} y={sy(0) + 13} className="di-lbl" textAnchor="middle">in {deg(a.entryDeg)} · out {deg(a.bounceDeg)}</text>

      <text x="10" y="110" className="di-cap">FROM ABOVE</text>
      <rect x={sx(20.12)} y={ty(1.525 * flip)} width={sx(0) - sx(20.12)} height={1.525 * 2 * 20} className="di-pitch" />
      <line x1={sx(1.22)} x2={sx(1.22)} y1={ty(1.525)} y2={ty(-1.525)} className="di-crease" />
      <line x1={sx(0)} x2={sx(0)} y1={ty(0.114)} y2={ty(-0.114)} className="di-stumps-top" />
      <polyline className="di-flight" points={`${sx(rel.z)},${ty(rel.xr)} ${sx(bnc.z)},${ty(bnc.xr)}`} />
      {a.stumps && (
        <polyline className={`di-flight after${a.stumps.hitting ? " hit" : ""}`}
          points={`${sx(bnc.z)},${ty(bnc.xr)} ${sx(0)},${ty(a.stumps.xr)}`} />
      )}
      <circle cx={sx(rel.z)} cy={ty(rel.xr)} r="4" className="di-release" />
      <circle cx={sx(bnc.z)} cy={ty(bnc.xr)} r="4" className="di-bounce" />
      <text x="8" y={ty(1.1) + 3} className="di-side">OFF</text>
      <text x="8" y={ty(-1.1) + 3} className="di-side">LEG</text>
      <text x={sx(20.12)} y="196" className="di-lbl">Bowler's end</text>
      <text x={sx(0)} y="196" className="di-lbl" textAnchor="end">Stumps</text>
    </svg>
  );
}

/** Shot direction on a ground fan plus the launch angle side-on. */
function BattingDiagram({ b, hand }) {
  const cx = 110, cy = 24, R = 92;
  // Same orientation as the wagon wheel: striker at the top, straight is down,
  // off side on the left for a right-hander.
  const a = ((b.shotDeg ?? 0) * Math.PI) / 180;
  const s = hand === "left" ? 1 : -1;
  const ex = cx + s * Math.sin(a) * R, ey = cy + Math.cos(a) * R;
  const la = ((Math.max(-10, Math.min(80, b.launchDeg ?? 0))) * Math.PI) / 180;
  const ox = 236, oy = 108;
  return (
    <svg className="di-svg" viewBox="0 0 320 130" role="img"
      aria-label={`Shot at ${b.shotDeg} degrees, ${b.region}, launched at ${b.launchDeg} degrees`}>
      <path d={`M ${cx - R} ${cy} A ${R} ${R} 0 0 0 ${cx + R} ${cy} Z`} className="di-fan" />
      <line x1={cx} x2={cx} y1={cy} y2={cy + R} className="di-straight" />
      <text x={cx + s * R * 0.72} y={cy + 12} className="di-side" textAnchor="middle">OFF</text>
      <text x={cx - s * R * 0.72} y={cy + 12} className="di-side" textAnchor="middle">LEG</text>
      <line x1={cx} y1={cy} x2={ex} y2={ey} className="di-shot" />
      <circle cx={ex} cy={ey} r="5" className="di-bounce" />
      <circle cx={cx} cy={cy} r="4" className="di-release" />
      <text x={cx} y={cy - 8} className="di-lbl" textAnchor="middle">Batter</text>
      <text x={cx} y={cy + R + 12} className="di-lbl" textAnchor="middle">{deg(b.shotDeg)} · {b.region}</text>

      <text x="222" y="14" className="di-cap">LAUNCH</text>
      <line x1="226" x2="314" y1={oy} y2={oy} className="di-ground" />
      <line x1={ox} y1={oy} x2={ox + Math.cos(la) * 74} y2={oy - Math.sin(la) * 74} className="di-shot" />
      <path d={`M ${ox + 30} ${oy} A 30 30 0 0 0 ${ox + Math.cos(la) * 30} ${oy - Math.sin(la) * 30}`} className="di-arc" />
      <text x={ox + 36} y={oy - 6} className="di-lbl">{deg(b.launchDeg)}</text>
      <text x="270" y="124" className="di-lbl" textAnchor="middle">{b.plane || ""}</text>
    </svg>
  );
}

/**
 * Everything measured for one delivery, bowling first (the ball happens first),
 * then the shot. Missing data is explained, never invented.
 */
export default function DeliveryInsight({ ball, hand = "right" }) {
  const partialSwingOnly = Boolean(ball?.partialSwingOnly) || String(ball?.trustReason || ball?.runDetail?.reason || '').toLowerCase().startsWith('ball not tracked');
  const bowl = ball?.angles?.bowl || null;
  // Balls logged before angles were stored still have the shot direction.
  const bat = ball?.angles?.bat || (ball?.contact && Number.isFinite(ball?.angleDeg)
    ? { shotDeg: Math.round(ball.angleDeg * 10) / 10, region: ball.shotRegion || ball.shot, launchDeg: null, confidence: null }
    : null);
  const hasBowl = !partialSwingOnly && (Boolean(bowl) || Number.isFinite(ball?.lengthM));
  const [open, setOpen] = useState(ball?.side === "batting" && bat ? "bat" : "bowl");
  if (!ball) return null;
  const pane = open === "bat" && !bat ? "bowl" : open;
  const exit = partialSwingOnly ? null : (ball.exitSpeed ?? (ball.side === "batting" ? ball.speed : null));
  const pace = partialSwingOnly ? null : (ball.side === "bowling" || ball.side === "both" ? ball.speed : ball.pace?.kmh ? Math.round(ball.pace.kmh) : null);

  const showBat = bat || partialSwingOnly;
  return (
    <div className="di">
      {partialSwingOnly && (
        <div className="mc-note" style={{marginBottom:8}}>
          <b>{ball?.players?.pose ? "Pose-derived bat path" : "Possible batter movement"}{Number.isFinite(ball?.players?.swingT) ? ` near ${Number(ball.players.swingT).toFixed(2)}s` : ''}.</b> Ball flight not tracked — speed, direction and carry are unavailable. Delivery not logged.
        </div>
      )}
      <div className="di-tabs" role="tablist" aria-label="Analysis" onKeyDown={tabKeys}>
        <button role="tab" aria-selected={pane === "bowl"} className={pane === "bowl" ? "on" : ""} onClick={() => setOpen("bowl")}>
          {partialSwingOnly ? 'Ball (held)' : 'Bowling analysis'}
        </button>
        <button role="tab" aria-selected={pane === "bat"} className={pane === "bat" ? "on" : ""} onClick={() => setOpen("bat")} disabled={!showBat}>
          {partialSwingOnly ? 'Bat / swing' : `Batting analysis${!bat ? " · no shot" : ""}`}
        </button>
      </div>

      {pane === "bowl" && (
        hasBowl ? (
          <section className="di-pane">
            {bowl?.stumps && (
              <div className={`di-verdict${bowl.stumps.hitting ? " hit" : ""}`}>
                <b>{bowl.stumps.verdict}</b>
                <span>Projected at the stumps from the flight after the bounce</span>
              </div>
            )}
            {bowl && <BowlingDiagram a={bowl} hand={hand} />}
            <dl className="di-grid">
              <Metric label="Pace" value={kmh(pace)} />
              <Metric label="Length" value={ball.lengthZone || "–"} hint={Number.isFinite(ball.lengthM) ? `${ball.lengthM.toFixed(1)} m from stumps` : null} />
              <Metric label="Line" value={ball.line || "–"} />
              <Metric label="Speed off the pitch" value={kmh(ball.deliverySpeeds?.offPitchKmh)} hint={Number.isFinite(ball.deliverySpeeds?.keptPct) ? `kept ${ball.deliverySpeeds.keptPct}% of its speed` : null} />
              <Metric label="Swing" value={ball.movement || "–"} hint={Number.isFinite(ball.moveCm) ? `${ball.moveCm} cm before bounce` : null} />
              <Metric label="Release angle" value={deg(bowl?.releaseDeg)} hint={bowl?.lateStart ? "the video starts after the release" : "average descent, hand to pitch"} />
              <Metric label="Entry angle" value={deg(bowl?.entryDeg)} hint="steepness into the pitch" />
              <Metric label="Bounce angle" value={deg(bowl?.bounceDeg)} hint="rise off the pitch" />
              <Metric label="Angle across pitch" value={deg(bowl?.approachDeg)} hint={bowl?.approachLabel} />
              <Metric label="Deviation off pitch" value={bowl?.deviationLabel || "–"} hint="seam / spin after bounce" />
              <Metric label="Release height" value={m(bowl?.releaseHeightM)} />
              <Metric label="Release point" value={bowl?.releaseSide || "–"} hint="from middle stump line" />
              <Metric label="Bounce" value={bowl?.frames?.bounce === "projected" ? "Projected" : bowl ? "Seen on video" : "–"} />
            </dl>
            <p className="di-foot">
              <Confidence level={bowl?.confidence} />
              {bowl ? ` ${bowl.frames.pre} frames before the bounce, ${bowl.frames.post} after.` : " Angles need the full flight — re-record this ball from release to the batter."}
            </p>
          </section>
        ) : (
          <p className="di-empty">No delivery flight was measured for this ball, so there are no bowling angles. Film from behind the bowler, from release to the batter.</p>
        )
      )}

      {pane === "bat" && bat && (
        <section className="di-pane">
          <BattingDiagram b={bat} hand={hand} />
          <dl className="di-grid">
            <Metric label="Shot" value={ball.shot || bat.region || "–"} hint={`${bat.region || "–"}${Number.isFinite(bat.shotDeg ?? ball.angleDeg) ? ` · ${deg(bat.shotDeg ?? ball.angleDeg)} (0° straight)` : ""}${ball.shotFrom === "net rebound" ? " · read from the rebound off the side net" : ""}`} />
            <Metric label="Launch angle" value={deg(bat.launchDeg)} hint={bat.plane} />
            <Metric label="Exit speed" value={Number.isFinite(exit) ? kmh(exit) : (ball.speedUnavailableReason ? `Unavailable — ${ball.speedUnavailableReason}` : "–")} />
            <Metric label="Carry" value={Number.isFinite(ball.carry) ? `${ball.carry} m` : (ball.carryUnavailableReason ? `Unavailable — ${ball.carryUnavailableReason}` : "–")} />
            <Metric label="Max height" value={m(bat.maxHeightM, 1)} />
            <Metric label="Hang time" value={Number.isFinite(bat.hangS) ? `${bat.hangS.toFixed(2)} s` : "–"} />
            <Metric label="Ball height at hit" value={m(bat.contactHeightM)} hint={bat.contactBand || null} />
            <Metric label="Footwork" value={ball.batterMove?.footwork || "–"}
              hint={ball.batterMove?.footworkReason ? ball.batterMove.footworkReason : (Number.isFinite(ball.batterMove?.forwardM) ? `${ball.batterMove.forwardM >= 0 ? "+" : ""}${ball.batterMove.forwardM.toFixed(1)} m toward bowler${Number.isFinite(ball.batterMove.acrossM) && Math.abs(ball.batterMove.acrossM) >= 0.1 ? `, ${Math.abs(ball.batterMove.acrossM).toFixed(1)} m ${ball.batterMove.acrossM > 0 ? "to off" : "to leg"}` : ""}` : (ball.players && !ball.players.batter ? "Batter box not verified in this window" : "needs the Python engine"))} />
            <Metric label="Bat swing" value={ball.batterMove?.batKmh ? `~${ball.batterMove.batKmh} km/h` : "–"}
              hint={[ball.batterMove?.swingDir, Number.isFinite(ball.batterMove?.backliftM) && ball.batterMove.backliftM > 0.1 ? `backlift ${ball.batterMove.backliftM.toFixed(1)} m` : null].filter(Boolean).join(" · ") || null} />
            <Metric label="Contact point" value={ball.players?.contact ? (bat.foot || "–") : "–"} hint={ball.players?.contact && Number.isFinite(bat.contactFromStumpsM) ? `${bat.contactFromStumpsM.toFixed(1)} m from stumps` : (ball.players?.ballReachedBatter === false ? "No confirmed bat contact" : null)} />
            <Metric label="Power" value={ball.power != null ? `${ball.power}/100` : (ball.speedUnavailableReason ? `Unavailable — ${ball.speedUnavailableReason}` : "–")} hint={ball.powerInfo?.label} tone="hot" />
            <Metric label="Timing" value={ball.quality || "–"} />
          </dl>
          {ball.powerInfo?.components && (
            <div className="di-bars" aria-label="Power breakdown">
              {ball.powerInfo.components.map((c) => (
                <div key={c.key}>
                  <span>{c.label} <em>{c.weight}%</em></span>
                  <i><b style={{ width: `${c.value}%` }} /></i>
                  <small>{c.detail}</small>
                </div>
              ))}
            </div>
          )}
          <p className="di-foot"><Confidence level={bat.confidence} /> Measured from the ball's flight after bat contact.</p>
        </section>
      )}
    </div>
  );
}
