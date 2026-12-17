"""Batting technique features from pose (spec sections 26, 55).

Turns raw keypoints into the joint angles and balance measures a coach
actually talks about: front elbow, knee flexion, shoulder and hip rotation,
head position over the front foot.

Two things this module is careful about.

**Handedness.** "Front elbow" means the left elbow for a right-handed batsman
and the right elbow for a left-hander. Computing it from a fixed side would
silently produce the back elbow half the time, so handedness is inferred from
the stance and every bilateral feature is resolved through it.

**Honesty about the score.** ``technique_score`` produces a 0-100 breakdown
because the spec asks for one, but the spec also insists it be presented as a
prototype heuristic. The weights here are not validated against expert
coaching assessment, so the score returns its own ``validated: False`` flag and
a note saying so, and the dashboard renders it as an experimental metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from cricketvision.logging_utils import get_logger
from cricketvision.schema import PoseFrame

log = get_logger(__name__)

Point = tuple[float, float]


def angle_between(a: Point, b: Point, c: Point) -> float:
    """Interior angle at ``b`` in degrees, formed by a-b-c."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def segment_angle(a: Point, b: Point) -> float:
    """Angle of the a->b segment from horizontal, in degrees (-180, 180]."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _pt(pose: PoseFrame, name: str, min_conf: float = 0.3) -> Point | None:
    kp = pose.keypoint(name)
    if kp is None or kp.confidence < min_conf:
        return None
    return kp.x, kp.y


def infer_handedness(pose: PoseFrame) -> str:
    """Guess batting handedness from the stance.

    A batsman stands side-on: the leading shoulder is closer to the bowler,
    which in a behind-the-arm view means it sits higher in the frame (further
    from the camera). Combined with which wrist is higher on the bat handle,
    this is right more often than not, but it is a heuristic -- callers can and
    should override it when the handedness is known.
    """
    left_shoulder = _pt(pose, "left_shoulder")
    right_shoulder = _pt(pose, "right_shoulder")
    if left_shoulder is None or right_shoulder is None:
        return "unknown"

    left_wrist = _pt(pose, "left_wrist")
    right_wrist = _pt(pose, "right_wrist")

    votes = 0
    # The front shoulder points down the pitch and appears further away, i.e.
    # higher in the image (smaller y).
    votes += 1 if left_shoulder[1] < right_shoulder[1] else -1
    if left_wrist is not None and right_wrist is not None:
        # The top hand (front hand) grips higher on the handle.
        votes += 1 if left_wrist[1] < right_wrist[1] else -1
    return "right" if votes > 0 else "left"


@dataclass
class TechniqueFeatures:
    """Joint angles and balance measures for one frame."""

    frame: int
    track_id: int | None
    handedness: str
    angles: dict[str, float] = field(default_factory=dict)
    balance: dict[str, float] = field(default_factory=dict)
    #: Fraction of the keypoints this frame's features actually relied on.
    completeness: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "track_id": self.track_id,
            "handedness": self.handedness,
            "angles": {k: round(v, 1) for k, v in self.angles.items()},
            "balance": {k: round(v, 3) for k, v in self.balance.items()},
            "completeness": round(self.completeness, 3),
        }


def compute_features(pose: PoseFrame, handedness: str | None = None) -> TechniqueFeatures:
    """Extract joint angles and balance measures from one pose frame."""
    hand = handedness or infer_handedness(pose)
    # Front side = the side facing the bowler.
    front = "left" if hand == "right" else "right"
    back = "right" if hand == "right" else "left"

    features = TechniqueFeatures(frame=pose.frame, track_id=pose.track_id, handedness=hand)
    available = 0
    needed = 0

    def get(name: str) -> Point | None:
        nonlocal available, needed
        needed += 1
        point = _pt(pose, name)
        if point is not None:
            available += 1
        return point

    front_shoulder = get(f"{front}_shoulder")
    front_elbow = get(f"{front}_elbow")
    front_wrist = get(f"{front}_wrist")
    back_shoulder = get(f"{back}_shoulder")
    back_elbow = get(f"{back}_elbow")
    back_wrist = get(f"{back}_wrist")
    front_hip = get(f"{front}_hip")
    back_hip = get(f"{back}_hip")
    front_knee = get(f"{front}_knee")
    back_knee = get(f"{back}_knee")
    front_ankle = get(f"{front}_ankle")
    back_ankle = get(f"{back}_ankle")
    nose = get("nose")

    # --- joint angles -------------------------------------------------------
    if front_shoulder and front_elbow and front_wrist:
        # The classic coaching cue: a high front elbow through the drive.
        features.angles["front_elbow"] = angle_between(front_shoulder, front_elbow, front_wrist)
    if back_shoulder and back_elbow and back_wrist:
        features.angles["back_elbow"] = angle_between(back_shoulder, back_elbow, back_wrist)
    if front_hip and front_knee and front_ankle:
        features.angles["front_knee"] = angle_between(front_hip, front_knee, front_ankle)
    if back_hip and back_knee and back_ankle:
        features.angles["back_knee"] = angle_between(back_hip, back_knee, back_ankle)
    if front_shoulder and front_hip and front_knee:
        features.angles["front_hip"] = angle_between(front_shoulder, front_hip, front_knee)

    # --- rotation -----------------------------------------------------------
    if front_shoulder and back_shoulder:
        features.angles["shoulder_rotation"] = abs(
            segment_angle(back_shoulder, front_shoulder)
        )
    if front_hip and back_hip:
        features.angles["hip_rotation"] = abs(segment_angle(back_hip, front_hip))
    if "shoulder_rotation" in features.angles and "hip_rotation" in features.angles:
        # Shoulder-hip separation: the "X-factor" that stores rotational energy.
        features.angles["shoulder_hip_separation"] = abs(
            features.angles["shoulder_rotation"] - features.angles["hip_rotation"]
        )

    # --- balance ------------------------------------------------------------
    if front_shoulder and back_shoulder and front_hip and back_hip:
        shoulder_mid = (
            (front_shoulder[0] + back_shoulder[0]) / 2,
            (front_shoulder[1] + back_shoulder[1]) / 2,
        )
        hip_mid = ((front_hip[0] + back_hip[0]) / 2, (front_hip[1] + back_hip[1]) / 2)
        # Trunk lean from vertical: a large value means the batsman is falling
        # over rather than staying balanced through the shot.
        features.angles["trunk_lean"] = abs(90.0 - abs(segment_angle(hip_mid, shoulder_mid)))

        if nose and front_ankle and back_ankle:
            stance_width = abs(front_ankle[0] - back_ankle[0]) or 1.0
            base_centre = (front_ankle[0] + back_ankle[0]) / 2
            # Head over the base of support: normalised by stance width so it
            # is scale-invariant across camera distances.
            features.balance["head_over_base"] = (nose[0] - base_centre) / stance_width
            features.balance["head_over_front_foot"] = (
                nose[0] - front_ankle[0]
            ) / stance_width
            features.balance["stance_width_norm"] = stance_width / max(
                1.0, abs(shoulder_mid[1] - ((front_ankle[1] + back_ankle[1]) / 2))
            )

        if front_ankle and back_ankle:
            features.balance["weight_distribution"] = _weight_distribution(
                hip_mid, front_ankle, back_ankle
            )

    features.completeness = available / needed if needed else 0.0
    return features


def _weight_distribution(hip_mid: Point, front_ankle: Point, back_ankle: Point) -> float:
    """Where the hips sit between the feet: 0 = fully back, 1 = fully forward."""
    span = front_ankle[0] - back_ankle[0]
    if abs(span) < 1e-6:
        return 0.5
    return max(0.0, min(1.0, (hip_mid[0] - back_ankle[0]) / span))


def summarise_sequence(
    poses: list[PoseFrame], handedness: str | None = None
) -> dict[str, Any]:
    """Aggregate technique features across a shot's frames.

    Reports the *peak* of each angle as well as its mean, because the coaching
    signal in a shot is usually the extreme (highest front elbow, deepest knee
    bend), not the average over frames that include the stance.
    """
    if not poses:
        return {}

    hand = handedness or _majority_handedness(poses)
    per_frame = [compute_features(p, hand) for p in poses]
    usable = [f for f in per_frame if f.completeness >= 0.5]
    if not usable:
        log.debug("No pose frames with sufficient keypoint completeness")
        return {"handedness": hand, "n_frames": len(poses), "usable_frames": 0}

    angle_names: set[str] = set()
    for features in usable:
        angle_names |= set(features.angles)

    summary: dict[str, Any] = {
        "handedness": hand,
        "n_frames": len(poses),
        "usable_frames": len(usable),
        "mean_completeness": round(
            sum(f.completeness for f in usable) / len(usable), 3
        ),
        "angles": {},
        "balance": {},
    }
    for name in sorted(angle_names):
        values = [f.angles[name] for f in usable if name in f.angles]
        if not values:
            continue
        summary["angles"][name] = {
            "mean": round(sum(values) / len(values), 1),
            "min": round(min(values), 1),
            "max": round(max(values), 1),
            "range": round(max(values) - min(values), 1),
        }

    balance_names: set[str] = set()
    for features in usable:
        balance_names |= set(features.balance)
    for name in sorted(balance_names):
        values = [f.balance[name] for f in usable if name in f.balance]
        if values:
            summary["balance"][name] = {
                "mean": round(sum(values) / len(values), 3),
                "min": round(min(values), 3),
                "max": round(max(values), 3),
            }

    summary["frames"] = [f.to_dict() for f in per_frame]
    return summary


def _majority_handedness(poses: list[PoseFrame]) -> str:
    votes = {"left": 0, "right": 0, "unknown": 0}
    for pose in poses:
        votes[infer_handedness(pose)] += 1
    votes.pop("unknown")
    if not any(votes.values()):
        return "unknown"
    return max(votes.items(), key=lambda kv: kv[1])[0]


# ---------------------------------------------------------------------------
# Prototype technique score (spec section 55)
# ---------------------------------------------------------------------------

#: Target bands for each component: (ideal_low, ideal_high) in degrees, and the
#: tolerance beyond which the score reaches zero. These are drawn from general
#: coaching heuristics for a front-foot drive; they are NOT calibrated against
#: expert assessment, which is exactly why the score is flagged unvalidated.
_SCORE_BANDS: dict[str, tuple[float, float, float]] = {
    "front_elbow": (95.0, 150.0, 55.0),
    "front_knee": (105.0, 150.0, 50.0),
    "trunk_lean": (0.0, 18.0, 30.0),
    "shoulder_hip_separation": (10.0, 40.0, 35.0),
}


def _band_score(value: float, low: float, high: float, tolerance: float) -> float:
    """Score 100 inside the band, decaying linearly to 0 at the tolerance."""
    if low <= value <= high:
        return 100.0
    distance = low - value if value < low else value - high
    return max(0.0, 100.0 * (1.0 - distance / tolerance))


def technique_score(summary: dict[str, Any]) -> dict[str, Any]:
    """Prototype 0-100 technique breakdown (spec section 55).

    Presented as an experimental heuristic, never as a coaching verdict.
    """
    angles = summary.get("angles", {})
    balance = summary.get("balance", {})
    components: dict[str, float] = {}

    if "front_elbow" in angles:
        components["bat_swing"] = _band_score(angles["front_elbow"]["max"], *_SCORE_BANDS["front_elbow"])
    if "front_knee" in angles:
        components["footwork"] = _band_score(angles["front_knee"]["min"], *_SCORE_BANDS["front_knee"])
    if "trunk_lean" in angles:
        components["balance"] = _band_score(angles["trunk_lean"]["mean"], *_SCORE_BANDS["trunk_lean"])
    if "shoulder_hip_separation" in angles:
        components["rotation"] = _band_score(
            angles["shoulder_hip_separation"]["max"], *_SCORE_BANDS["shoulder_hip_separation"]
        )
    if "head_over_front_foot" in balance:
        # Head just outside the front foot is the coaching ideal; the score
        # decays with absolute deviation in either direction.
        deviation = abs(balance["head_over_front_foot"]["mean"] - 0.15)
        components["head_position"] = max(0.0, 100.0 * (1.0 - deviation / 0.9))

    if not components:
        return {
            "available": False,
            "reason": "Insufficient pose quality to compute technique features",
            "validated": False,
        }

    overall = sum(components.values()) / len(components)
    # Pose quality gates the confidence: a score computed from half-visible
    # keypoints should not be presented as firmly as one from a clean view.
    confidence = float(summary.get("mean_completeness", 0.5))

    return {
        "available": True,
        "components": {k: round(v, 1) for k, v in components.items()},
        "overall": round(overall, 1),
        "confidence": round(confidence, 3),
        "validated": False,
        "note": (
            "Prototype heuristic. Thresholds are general coaching guidelines, not "
            "validated against expert assessment, and are derived from a single "
            "uncalibrated camera. Use for relative comparison over time, not as "
            "a coaching verdict."
        ),
    }
