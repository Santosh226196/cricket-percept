"""Interpretable rule-based shot classifier used before any training exists.

Confidences are heuristic scores, not calibrated probabilities. When the score
is low the classifier reports the family level plus a ranked list instead of
forcing a wrong fine label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..data.labels import LabelInfo, LabelRegistry
from ..features.keypoints import FeatureClip
from ..utils import clamp


@dataclass
class ShotPrediction:
    """One ranked shot result."""

    label_id: str
    label: str
    family: str
    confidence: float
    reason: str = ""


@dataclass
class ClassificationResult:
    """Classifier output for one shot window."""

    label_id: str
    label: str
    family: str
    confidence: float
    foot: str
    handedness: str
    top: List[ShotPrediction] = field(default_factory=list)
    rejected: bool = False
    family_fallback: bool = False
    notes: str = ""


def _mean(values: Sequence[float], default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=np.float32)
    return float(arr.mean()) if arr.size else default


def _max(values: Sequence[float], default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=np.float32)
    return float(arr.max()) if arr.size else default


def _span(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    return float(arr.max() - arr.min()) if arr.size else 0.0


def _summarise(clip: FeatureClip) -> Dict[str, float]:
    """Reduce a feature clip to a small set of interpretable numbers."""
    energy = clip.swing_energy
    tip_x = clip.bat[:, 2] if clip.bat.shape[1] > 2 else np.zeros(len(clip.poses))
    tip_y = clip.bat[:, 3] if clip.bat.shape[1] > 3 else np.zeros(len(clip.poses))
    wrist_x = clip.bat[:, 0] if clip.bat.shape[1] > 0 else np.zeros(len(clip.poses))
    stride = clip.scalars[:, 0] if clip.scalars.shape[1] > 0 else np.zeros(len(clip.poses))
    lead = clip.scalars[:, 1] if clip.scalars.shape[1] > 1 else np.zeros(len(clip.poses))
    rotation = clip.angles[:, 6] if clip.angles.shape[1] > 6 else np.zeros(len(clip.poses))
    return {
        "energy": _max(energy),
        "mean_energy": _mean(energy),
        "tip_x_span": _span(tip_x),
        "tip_y_max": _max(tip_y),
        "tip_y_min": float(np.min(tip_y)) if len(tip_y) else 0.0,
        "tip_x_delta": float(tip_x[-1] - tip_x[0]) if len(tip_x) else 0.0,
        "wrist_x_delta": float(wrist_x[-1] - wrist_x[0]) if len(wrist_x) else 0.0,
        "stride": _mean(stride),
        "lead": _mean(lead),
        "rotation_span": _span(rotation),
        "frames": float(len(clip.poses)),
    }


def _family_scores(s: Dict[str, float]) -> List[Tuple[str, float, str]]:
    """Score each shot family from the summary numbers."""
    front = clamp(s["stride"] * 2.5 + max(0.0, s["lead"]), 0.0, 1.0)
    back = clamp(1.0 - front + 0.25 * max(0.0, -s["lead"]), 0.0, 1.0)
    low = clamp(1.0 - s["energy"] / 0.35, 0.0, 1.0)
    high = clamp(s["energy"] / 0.8, 0.0, 1.0)
    lateral = clamp(s["tip_x_span"] * 2.0, 0.0, 1.0)
    lofted = clamp((s["tip_y_max"] - 0.25) * 2.5, 0.0, 1.0)
    spin = clamp(s["rotation_span"] / 90.0, 0.0, 1.0)

    return [
        ("DEFENSIVE/OTHER", 0.75 * low + 0.25 * (1.0 - lateral), "low swing energy"),
        ("SWEEP", 0.45 * front + 0.35 * lateral + 0.20 * (1.0 - lofted), "front foot and low bat path"),
        ("PULL/HOOK", 0.40 * back + 0.35 * spin + 0.25 * lateral, "back-foot rotation"),
        ("CUT", 0.50 * back + 0.40 * lateral + 0.10 * (1.0 - lofted), "back-foot wide bat path"),
        ("LEG-SIDE", 0.45 * front + 0.40 * lateral + 0.15 * (1.0 - low), "leg-side wrist work"),
        ("LOFTED/POWER", 0.55 * lofted + 0.30 * high + 0.15 * lateral, "high bat finish and energy"),
        ("INNOVATIVE/MODERN", 0.60 * lofted + 0.25 * spin + 0.15 * high, "unusual high bat path"),
        ("FRONT-FOOT", 0.50 * front + 0.30 * high + 0.20 * lateral, "front-foot stride and drive"),
        ("BACK-FOOT", 0.50 * back + 0.30 * high + 0.20 * lateral, "back-foot weight transfer"),
    ]


def _specific_candidates(family: str, s: Dict[str, float], handedness: str) -> List[Tuple[str, float, str]]:
    """Return fine labels and their local scores within a family."""
    right = not str(handedness).lower().startswith("left")
    off_side = s["tip_x_delta"] >= 0 if right else s["tip_x_delta"] < 0
    high = s["tip_y_max"] > 0.55
    late = s["frames"] > 0 and s["rotation_span"] > 55

    table: Dict[str, List[Tuple[str, float, str]]] = {
        "FRONT-FOOT": [
            ("cover_drive", 0.9 if off_side else 0.4, "bat through off side"),
            ("straight_drive", 0.8 if abs(s["tip_x_delta"]) < 0.3 else 0.4, "straight bat path"),
            ("off_drive", 0.7 if off_side else 0.3, "off-side drive"),
            ("on_drive", 0.7 if not off_side else 0.3, "on-side drive"),
            ("square_drive", 0.6 if lateral_high(s) else 0.25, "wide square path"),
            ("front_foot_flick", 0.6 if not off_side else 0.2, "wristy on-side finish"),
            ("front_foot_leg_glance", 0.55 if not off_side else 0.2, "leg-side deflection"),
            ("front_foot_punch", 0.5 if s["energy"] < 0.65 else 0.25, "compact punch"),
            ("check_drive", 0.5 if s["energy"] < 0.45 else 0.2, "checked bat face"),
            ("lofted_cover_drive", 0.8 if high and off_side else 0.2, "lofted off-side drive"),
            ("lofted_straight_drive", 0.8 if high and not off_side else 0.2, "lofted straight drive"),
        ],
        "BACK-FOOT": [
            ("back_foot_drive", 0.85 if s["tip_y_max"] < 0.5 else 0.4, "back-foot drive"),
            ("back_foot_punch", 0.7 if s["energy"] < 0.7 else 0.3, "back-foot punch"),
            ("back_foot_flick", 0.6 if not off_side else 0.2, "back-foot wrist work"),
            ("back_foot_cut", 0.7 if lateral_high(s) and s["tip_y_max"] < 0.4 else 0.2, "back-foot cut"),
            ("back_foot_square_drive", 0.6 if lateral_high(s) else 0.2, "square back-foot path"),
            ("back_foot_leg_glance", 0.55 if not off_side else 0.2, "fine leg-side glance"),
            ("back_foot_lofted_shot", 0.8 if high else 0.2, "lofted back-foot finish"),
            ("back_foot_defence", 0.7 if s["energy"] < 0.4 else 0.2, "soft back-foot block"),
        ],
        "CUT": [
            ("square_cut", 0.9 if lateral_high(s) else 0.3, "square cut path"),
            ("late_cut", 0.8 if late else 0.3, "late wrist release"),
            ("upper_cut", 0.8 if high else 0.2, "upper cut finish"),
            ("backward_point_cut", 0.6 if not off_side else 0.2, "behind point"),
            ("fine_cut", 0.6 if off_side else 0.2, "fine of off stump"),
        ],
        "PULL/HOOK": [
            ("pull_shot", 0.9 if s["tip_y_max"] < 0.55 else 0.4, "horizontal pull"),
            ("hook_shot", 0.9 if high else 0.3, "hooked finish"),
            ("half_pull_shot", 0.6 if s["energy"] < 0.65 else 0.2, "controlled pull"),
            ("lofted_pull", 0.8 if high and s["rotation_span"] > 60 else 0.2, "lofted pulling"),
            ("fine_hook", 0.6 if high and not off_side else 0.2, "fine hook"),
        ],
        "LEG-SIDE": [
            ("flick_shot", 0.9 if s["tip_y_max"] < 0.5 else 0.4, "flick off the pads"),
            ("wristy_flick", 0.8 if s["rotation_span"] > 50 else 0.3, "wristy release"),
            ("on_side_flick", 0.75 if not off_side else 0.25, "on-side finish"),
            ("leg_glance", 0.7 if not off_side else 0.25, "glance down leg"),
            ("clip_shot", 0.65 if s["energy"] < 0.6 else 0.25, "clip off toes"),
            ("whip_shot", 0.6 if lateral_high(s) else 0.25, "whipped wrists"),
            ("pick_up_shot", 0.6 if s["tip_y_max"] > 0.4 else 0.2, "picked off length"),
            ("fine_leg_shot", 0.6 if not off_side and high else 0.2, "fine leg finish"),
        ],
        "SWEEP": [
            ("sweep", 0.9 if s["tip_y_min"] < 0.0 else 0.4, "low sweep"),
            ("paddle_sweep", 0.75 if s["tip_x_span"] < 0.6 else 0.3, "paddle deflection"),
            ("fine_sweep", 0.7 if not off_side else 0.25, "fine sweep"),
            ("reverse_sweep", 0.8 if (s["tip_x_delta"] > 0) != right else 0.2, "reverse bat path"),
            ("switch_sweep", 0.6 if s["rotation_span"] > 70 else 0.2, "switch stance cue"),
            ("slog_sweep", 0.75 if high else 0.25, "lofted slog sweep"),
        ],
        "LOFTED/POWER": [
            ("lofted_straight_drive", 0.85 if abs(s["tip_x_delta"]) < 0.35 else 0.35, "lofted straight"),
            ("lofted_cover_drive", 0.85 if off_side else 0.3, "lofted off side"),
            ("lofted_on_drive", 0.75 if not off_side else 0.25, "lofted on side"),
            ("lofted_off_drive", 0.7 if off_side else 0.25, "lofted off drive"),
            ("slog", 0.8 if high and s["rotation_span"] > 65 else 0.3, "cross-battery slog"),
            ("long_on_hit", 0.7 if not off_side and high else 0.25, "long-on finish"),
            ("long_off_hit", 0.7 if off_side and high else 0.25, "long-off finish"),
            ("midwicket_hit", 0.75 if not off_side else 0.25, "midwicket finish"),
            ("lofted_pull", 0.7 if s["rotation_span"] > 60 else 0.25, "lofted pull"),
            ("slog_sweep", 0.7 if s["tip_y_min"] < 0.0 else 0.25, "lofted sweep"),
        ],
        "INNOVATIVE/MODERN": [
            ("scoop_shot", 0.9 if s["tip_y_min"] < -0.05 else 0.3, "above-head scoop"),
            ("paddle_scoop", 0.75 if s["tip_x_span"] < 0.7 else 0.25, "paddle scoop"),
            ("ramp_shot", 0.8 if high and s["energy"] < 0.7 else 0.25, "ramp finish"),
            ("fine_scoop", 0.7 if not off_side else 0.25, "fine scoop"),
            ("dilscoop", 0.65 if high and s["tip_y_min"] < 0 else 0.2, "dilscoop cue"),
            ("helicopter_shot", 0.7 if s["rotation_span"] > 90 else 0.2, "helicopter rotation"),
            ("switch_hit", 0.7 if s["rotation_span"] > 75 else 0.2, "switch-hit rotation"),
            ("reverse_hit", 0.7 if (s["tip_x_delta"] > 0) != right else 0.2, "reverse hit path"),
            ("reverse_lap", 0.6 if not off_side else 0.2, "reverse lap cue"),
            ("360_degree_shot", 0.6 if s["rotation_span"] > 100 else 0.2, "wide rotation"),
            ("falling_sweep", 0.6 if s["tip_y_min"] < -0.3 else 0.2, "falling finish"),
            ("lap_shot", 0.6 if s["tip_y_min"] < 0 else 0.2, "lap cue"),
            ("marillier_shot", 0.55 if high and not off_side else 0.2, "Marillier-style pick"),
            ("inside_out_shot", 0.6 if off_side else 0.2, "inside-out bat face"),
            ("outside_in_shot", 0.6 if not off_side else 0.2, "outside-in bat face"),
            ("upper_body_ramp", 0.65 if high and s["stride"] < 0.25 else 0.2, "upper-body ramp"),
        ],
        "DEFENSIVE/OTHER": [
            ("forward_defence", 0.9 if s["lead"] > 0 else 0.3, "forward block"),
            ("back_foot_defence", 0.9 if s["lead"] <= 0 else 0.3, "back-foot block"),
            ("dead_bat_defence", 0.8 if s["energy"] < 0.12 else 0.25, "dead bat"),
            ("soft_hands_defence", 0.7 if s["energy"] < 0.2 else 0.25, "soft hands"),
            ("leave", 0.75 if s["energy"] < 0.08 else 0.15, "bat raised above ball"),
            ("shoulder_arms", 0.7 if s["energy"] < 0.08 else 0.15, "shoulder arms"),
            ("drop_and_run", 0.6 if s["energy"] < 0.2 else 0.2, "drop and run"),
            ("check_shot", 0.65 if s["energy"] < 0.35 else 0.2, "checked at contact"),
            ("block_shot", 0.7 if s["energy"] < 0.25 else 0.2, "blocked ball"),
            ("pad_play", 0.6 if s["tip_x_span"] < 0.15 else 0.2, "pad-first defence"),
        ],
    }
    return table.get(family, [])


def lateral_high(s: Dict[str, float]) -> bool:
    """Whether the bat travelled unusually far across the frame."""
    return s["tip_x_span"] > 0.55


def classify_features(
    clip: FeatureClip,
    registry: LabelRegistry,
    reject_threshold: float = 0.38,
    top_k: int = 3,
    family_fallback: bool = True,
) -> ClassificationResult:
    """Classify a feature clip using interpretable cricket heuristics."""
    summary = _summarise(clip)
    if summary["frames"] < 2:
        return ClassificationResult(
            label_id="", label="unknown", family="UNKNOWN", confidence=0.0,
            foot=clip.foot, handedness=clip.handedness, rejected=True,
            notes="Not enough frames for a shot decision",
        )

    family_scores = sorted(_family_scores(summary), key=lambda item: item[1], reverse=True)
    family, family_score, family_reason = family_scores[0]
    candidates = sorted(
        _specific_candidates(family, summary, clip.handedness),
        key=lambda item: item[1],
        reverse=True,
    )
    if not candidates:
        candidates = [("unknown", 0.0, "no rule matched")]

    top: List[ShotPrediction] = []
    for label_id, score, reason in candidates[:max(1, top_k)]:
        info: LabelInfo | None = registry.resolve(label_id)
        if info is None:
            continue
        combined = clamp(0.65 * score + 0.35 * family_score, 0.0, 1.0)
        top.append(ShotPrediction(info.id, info.display, family, combined, reason))
    if not top:
        top = [ShotPrediction("unknown", "unknown", family, 0.0, "label registry miss")]

    best = top[0]
    rejected = best.confidence < float(reject_threshold)
    if rejected and family_fallback and family != "UNKNOWN":
        top.insert(0, ShotPrediction(f"family:{family}", family, family,
                                     clamp(family_score, 0.0, 1.0), family_reason))
        best = top[0]

    return ClassificationResult(
        label_id=best.label_id,
        label=best.label,
        family=family,
        confidence=float(best.confidence),
        foot=clip.foot,
        handedness=clip.handedness,
        top=top[:max(1, top_k)],
        rejected=rejected,
        family_fallback=bool(rejected and family_fallback),
        notes=f"{family_reason}; {best.reason}",
    )
