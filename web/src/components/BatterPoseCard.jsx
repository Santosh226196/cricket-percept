// BatterPoseCard.jsx — the batter as the pose model saw them at the shot.
import "./BatterPoseCard.css";

const pct = (x) => `${Math.round((x || 0) * 100)}%`;

export default function BatterPoseCard({ pose, hand = "right", onSwitchHand }) {
  if (!pose) return null;
  if (pose.pending) return <div className="bp-card bp-wait">Finding the batter (pose model)…</div>;
  if (pose.error) return <div className="bp-card bp-none">Batter not read: {pose.error}</div>;
  if (!pose.framesSeen) {
    return <div className="bp-card bp-none">Batter not found in {pose.framesTried} frames around the shot. Film closer, or keep the batter in the middle of the picture.</div>;
  }
  const st = pose.stance || {};
  const mismatch = st.hand && st.hand !== hand && st.confidence >= 0.7;
  return (
    <div className="bp-card">
      {pose.picture && <img src={pose.picture} alt="Batter at the shot with the detected skeleton" />}
      <div className="bp-facts">
        <b>Batter detected</b>
        <span className="bp-dim">Seen in {pose.framesSeen}/{pose.framesTried} frames ({pct(pose.seenRate)}) · MediaPipe Pose</span>
        <ul>
          <li>Stance: {st.hand ? `${st.hand === "left" ? "Left" : "Right"}-hander (${pct(st.confidence)} sure)` : "unclear"}</li>
          {pose.footwork && <li>Footwork: {pose.footwork.kind}</li>}
          {pose.head && <li>Head: {pose.head.overFrontFoot ? "over the front foot" : "falling away from the line"}</li>}
          {pose.backlift && <li>Backlift: {pose.backlift.level}</li>}
        </ul>
        {mismatch && (
          <button type="button" className="bp-switch" onClick={() => onSwitchHand?.(st.hand)}>
            Pose says {st.hand === "left" ? "LH" : "RH"} — switch this ball
          </button>
        )}
      </div>
    </div>
  );
}
