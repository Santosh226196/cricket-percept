"""Geometric role assignment: turning "a person" into "the batsman".

Why this exists
---------------
The detector can be trained to output ``batsman`` / ``bowler`` / ``umpire``
directly, but doing so is fragile: those classes are visually near-identical
(all are people in whites or team kit), the training data for the rarer ones is
scarce, and a per-frame classifier will flip a player's role between frames.

Role is fundamentally a property of *where a person is and how they move over a
delivery*, not of how they look in one frame. So this module assigns roles from
track geometry:

* the **wicket-keeper** is close behind a wicket, barely moves, and is crouched
  (wide bounding box) for most of the delivery;
* the **batsman** is close to a wicket at the striker's end, moves little in
  absolute terms, and is nearest to the ball at the moment of contact;
* the **bowler** covers the largest distance *along the pitch axis* and reaches
  the highest speed during the run-up;
* the **umpire** stands near the bowler's end, essentially stationary, and is
  never close to the ball;
* everyone else is a **fielder**.

This also makes the COCO fallback path genuinely useful: a pretrained model
that only knows ``person`` still yields correctly-named cricket roles.

Every assignment carries a confidence, and a role is only applied when it is
stable across the delivery. When the geometry is ambiguous the role stays
``fielder`` rather than being guessed at.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from cricketvision.constants import CLASS_TO_ID, PERSON_CLASSES
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BallPoint, Detection, Track

log = get_logger(__name__)

#: Roles that at most one track may hold, in the order they are assigned.
#: Order matters: the keeper and bowler have the sharpest geometric signatures,
#: so claiming them first stops a weaker batsman score from stealing a track.
EXCLUSIVE_ROLES = ("wicket_keeper", "bowler", "batsman", "umpire")


@dataclass
class TrackFeatures:
    """Geometric summary of one person track over the analysed window."""

    track_id: int
    n_points: int
    mean_x: float
    mean_y: float
    #: Total path length in pixels, and net start-to-end displacement.
    path_length: float
    displacement: float
    max_speed: float
    mean_speed: float
    #: Motion resolved along and across the estimated pitch axis.
    along_axis: float
    across_axis: float
    mean_aspect: float  # width / height; crouching keepers are wider
    mean_height: float  # a depth proxy: nearer players are drawn larger
    min_wicket_distance: float
    mean_wicket_distance: float
    min_ball_distance: float
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "n_points": self.n_points,
            "mean_position": [round(self.mean_x, 1), round(self.mean_y, 1)],
            "path_length": round(self.path_length, 1),
            "displacement": round(self.displacement, 1),
            "max_speed": round(self.max_speed, 2),
            "mean_speed": round(self.mean_speed, 2),
            "along_axis": round(self.along_axis, 1),
            "across_axis": round(self.across_axis, 1),
            "mean_aspect": round(self.mean_aspect, 3),
            "mean_height": round(self.mean_height, 1),
            "min_wicket_distance": round(self.min_wicket_distance, 1),
            "min_ball_distance": round(self.min_ball_distance, 1),
            "scores": {k: round(v, 3) for k, v in self.scores.items()},
        }


def _normalise(values: dict[int, float], *, invert: bool = False) -> dict[int, float]:
    """Min-max scale a feature into [0, 1] so scores are comparable.

    Returns 0.5 for everything when the feature has no spread -- a flat feature
    carries no information and should not tip the decision either way.
    """
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-9:
        return dict.fromkeys(values, 0.5)
    out = {k: (v - lo) / (hi - lo) for k, v in values.items()}
    return {k: 1.0 - v for k, v in out.items()} if invert else out


def estimate_pitch_axis(tracks: list[Track]) -> tuple[float, float]:
    """Estimate the pitch direction as a unit vector in image space.

    The bowler's run-up is by far the largest coherent motion in a cricket
    scene, so the principal direction of all player motion is a good proxy for
    the pitch axis without needing to detect the pitch itself.
    """
    vectors: list[tuple[float, float]] = []
    for track in tracks:
        if track.length < 4:
            continue
        dx = track.points[-1].x - track.points[0].x
        dy = track.points[-1].y - track.points[0].y
        magnitude = math.hypot(dx, dy)
        if magnitude > 12:
            # Weight by magnitude: a sprinting bowler should dominate a
            # fielder shuffling two paces.
            vectors.append((dx, dy))

    if not vectors:
        # Default to vertical: the standard behind-the-arm camera puts the
        # pitch running up and down the frame.
        return 0.0, 1.0

    # Direction-agnostic mean via the doubled-angle trick, so a bowler running
    # "down" and a batsman running "up" reinforce the same axis instead of
    # cancelling out.
    sum_cos = sum_sin = 0.0
    for dx, dy in vectors:
        angle = math.atan2(dy, dx)
        magnitude = math.hypot(dx, dy)
        sum_cos += magnitude * math.cos(2 * angle)
        sum_sin += magnitude * math.sin(2 * angle)
    axis_angle = 0.5 * math.atan2(sum_sin, sum_cos)
    return math.cos(axis_angle), math.sin(axis_angle)


def compute_features(
    tracks: list[Track],
    wicket_positions: list[tuple[float, float]],
    ball_points: list[BallPoint],
    axis: tuple[float, float],
) -> dict[int, TrackFeatures]:
    """Summarise each person track's geometry."""
    ax, ay = axis
    # Perpendicular to the pitch axis.
    px, py = -ay, ax

    ball_by_frame: dict[int, tuple[float, float]] = {
        bp.frame: (bp.x, bp.y) for bp in ball_points if not bp.interpolated
    }

    features: dict[int, TrackFeatures] = {}
    for track in tracks:
        if track.length < 2:
            continue
        points = track.points
        xs = [p.x for p in points]
        ys = [p.y for p in points]

        path_length = 0.0
        speeds: list[float] = []
        along = across = 0.0
        for a, b in zip(points, points[1:], strict=False):
            dx, dy = b.x - a.x, b.y - a.y
            step = math.hypot(dx, dy)
            frames = max(1, b.frame - a.frame)
            path_length += step
            speeds.append(step / frames)
            along += abs(dx * ax + dy * ay)
            across += abs(dx * px + dy * py)

        displacement = math.hypot(points[-1].x - points[0].x, points[-1].y - points[0].y)

        min_wicket = mean_wicket = float("inf")
        if wicket_positions:
            distances = [
                min(math.hypot(p.x - wx, p.y - wy) for wx, wy in wicket_positions)
                for p in points
            ]
            min_wicket = min(distances)
            mean_wicket = sum(distances) / len(distances)

        min_ball = float("inf")
        for p in points:
            ball = ball_by_frame.get(p.frame)
            if ball:
                min_ball = min(min_ball, math.hypot(p.x - ball[0], p.y - ball[1]))

        heights = [p.height for p in points if p.height > 0]
        aspects = [p.width / p.height for p in points if p.height > 0]

        features[track.track_id] = TrackFeatures(
            track_id=track.track_id,
            n_points=track.length,
            mean_x=sum(xs) / len(xs),
            mean_y=sum(ys) / len(ys),
            path_length=path_length,
            displacement=displacement,
            max_speed=max(speeds) if speeds else 0.0,
            mean_speed=sum(speeds) / len(speeds) if speeds else 0.0,
            along_axis=along,
            across_axis=across,
            mean_aspect=sum(aspects) / len(aspects) if aspects else 0.5,
            mean_height=sum(heights) / len(heights) if heights else 0.0,
            min_wicket_distance=min_wicket,
            mean_wicket_distance=mean_wicket,
            min_ball_distance=min_ball,
        )
    return features


def score_roles(features: dict[int, TrackFeatures]) -> dict[int, dict[str, float]]:
    """Score every track for every exclusive role, in [0, 1]."""
    if not features:
        return {}

    ids = list(features)
    has_wickets = any(math.isfinite(f.min_wicket_distance) for f in features.values())
    has_ball = any(math.isfinite(f.min_ball_distance) for f in features.values())

    def feature_map(fn) -> dict[int, float]:
        return {i: fn(features[i]) for i in ids}

    # Substitute a neutral, finite value when a signal is unavailable, so a
    # missing wicket detection degrades the score rather than poisoning it.
    big = 1e6
    near_wicket = _normalise(
        feature_map(lambda f: f.min_wicket_distance if math.isfinite(f.min_wicket_distance) else big),
        invert=True,
    )
    near_ball = _normalise(
        feature_map(lambda f: f.min_ball_distance if math.isfinite(f.min_ball_distance) else big),
        invert=True,
    )
    fast = _normalise(feature_map(lambda f: f.max_speed))
    still = _normalise(feature_map(lambda f: f.path_length), invert=True)
    axis_motion = _normalise(feature_map(lambda f: f.along_axis))
    wide = _normalise(feature_map(lambda f: f.mean_aspect))
    large = _normalise(feature_map(lambda f: f.mean_height))
    long_lived = _normalise(feature_map(lambda f: float(f.n_points)))

    neutral = dict.fromkeys(ids, 0.5)
    if not has_wickets:
        near_wicket = neutral
    if not has_ball:
        near_ball = neutral

    scores: dict[int, dict[str, float]] = {}
    for i in ids:
        # Keeper: crouched, static, right behind the stumps, present throughout.
        keeper = (
            0.34 * near_wicket[i]
            + 0.26 * wide[i]
            + 0.22 * still[i]
            + 0.10 * large[i]
            + 0.08 * long_lived[i]
        )
        # Bowler: the long, fast run-up along the pitch axis.
        bowler = (
            0.40 * axis_motion[i]
            + 0.32 * fast[i]
            + 0.18 * _normalise(feature_map(lambda f: f.path_length))[i]
            + 0.10 * long_lived[i]
        )
        # Batsman: at the stumps and nearest the ball, but not the keeper's
        # extreme stillness -- the batsman moves into the shot.
        batsman = (
            0.34 * near_ball[i]
            + 0.30 * near_wicket[i]
            + 0.20 * large[i]
            + 0.16 * (1.0 - abs(still[i] - 0.55) * 2.0)
        )
        # Umpire: stationary, near the stumps, and conspicuously far from the ball.
        umpire = (
            0.38 * still[i]
            + 0.24 * near_wicket[i]
            + 0.24 * (1.0 - near_ball[i])
            + 0.14 * long_lived[i]
        )
        scores[i] = {
            "wicket_keeper": max(0.0, min(1.0, keeper)),
            "bowler": max(0.0, min(1.0, bowler)),
            "batsman": max(0.0, min(1.0, batsman)),
            "umpire": max(0.0, min(1.0, umpire)),
        }
        features[i].scores = scores[i]
    return scores


def assign_roles(
    tracks: list[Track],
    detections_by_frame: dict[int, list[Detection]] | None = None,
    ball_points: list[BallPoint] | None = None,
    *,
    min_confidence: float = 0.35,
    detector_is_authoritative: bool = False,
) -> dict[int, tuple[str, float]]:
    """Assign a cricket role to each person track.

    Returns ``{track_id: (role, confidence)}``. Tracks that win no exclusive
    role are labelled ``fielder``.

    When ``detector_is_authoritative`` is set -- i.e. a custom detector that
    was actually trained on cricket roles produced these boxes -- the
    detector's own class wins and this function only fills in the gaps.
    """
    person_tracks = [t for t in tracks if t.class_name in PERSON_CLASSES]
    if not person_tracks:
        return {}

    if detector_is_authoritative:
        out: dict[int, tuple[str, float]] = {}
        for track in person_tracks:
            # The class is already a majority vote over the track's life, so a
            # long track carries more evidence than a two-frame flicker.
            confidence = min(1.0, 0.5 + track.length / 200.0)
            out[track.track_id] = (track.class_name, confidence)
        return out

    wicket_positions: list[tuple[float, float]] = []
    for track in tracks:
        if track.class_name == "wicket":
            wicket_positions.extend((p.x, p.y) for p in track.points)
    if detections_by_frame:
        wicket_id = CLASS_TO_ID["wicket"]
        for dets in detections_by_frame.values():
            wicket_positions.extend(
                d.bbox.centre for d in dets if d.class_id == wicket_id
            )

    axis = estimate_pitch_axis(person_tracks)
    features = compute_features(person_tracks, wicket_positions, ball_points or [], axis)
    scores = score_roles(features)

    # Greedy exclusive assignment: for each role in priority order, give it to
    # the highest-scoring unclaimed track, if it clears the confidence bar.
    assignment: dict[int, tuple[str, float]] = {}
    claimed: set[int] = set()
    for role in EXCLUSIVE_ROLES:
        candidates = sorted(
            ((tid, s[role]) for tid, s in scores.items() if tid not in claimed),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if not candidates:
            continue
        best_id, best_score = candidates[0]
        runner_up = candidates[1][1] if len(candidates) > 1 else 0.0
        # Margin over the runner-up is the real signal: a role won by a hair is
        # a coin flip, and should not be presented as a confident label.
        margin = best_score - runner_up
        confidence = best_score * (0.6 + 0.4 * min(1.0, margin * 4))
        if confidence >= min_confidence:
            assignment[best_id] = (role, confidence)
            claimed.add(best_id)
        else:
            log.debug("No confident %s: best=%.3f margin=%.3f", role, best_score, margin)

    for track in person_tracks:
        assignment.setdefault(track.track_id, ("fielder", 0.5))

    summary = defaultdict(list)
    for tid, (role, conf) in assignment.items():
        summary[role].append(f"#{tid}({conf:.2f})")
    log.info(
        "Role assignment over %d person track(s): %s",
        len(person_tracks),
        "; ".join(f"{role}: {', '.join(v)}" for role, v in sorted(summary.items())),
    )
    return assignment


def assign_roles_per_shot(
    tracks: list[Track],
    cut_frames: Iterable[int] | None = None,
    detections_by_frame: dict[int, list[Detection]] | None = None,
    ball_points: list[BallPoint] | None = None,
    *,
    min_confidence: float = 0.35,
    detector_is_authoritative: bool = False,
) -> dict[int, tuple[str, float]]:
    """Assign roles independently within each shot of an edited video.

    :func:`assign_roles` gives the batsman role to exactly one track, which is
    right for a single continuous clip and wrong the moment the video is cut:
    a twelve-clip reel has twelve batsmen, and the greedy exclusive assignment
    labels eleven of them fielders. Since a track cannot span a shot boundary
    once cuts are detected, each shot is an independent scene and gets its own
    exclusive assignment.

    With no cuts this is exactly :func:`assign_roles`.
    """
    cuts = sorted({int(f) for f in (cut_frames or ())})
    if not cuts:
        return assign_roles(
            tracks, detections_by_frame, ball_points,
            min_confidence=min_confidence,
            detector_is_authoritative=detector_is_authoritative,
        )

    boundaries = [0, *cuts]

    def shot_of(frame: int) -> int:
        index = bisect_right(boundaries, frame) - 1
        return max(0, index)

    by_shot: dict[int, list[Track]] = defaultdict(list)
    for track in tracks:
        # A track is wholly within one shot by construction; its first frame
        # decides, so a one-frame straddle cannot put it in two places.
        by_shot[shot_of(track.first_frame)].append(track)

    assignment: dict[int, tuple[str, float]] = {}
    for shot_index in sorted(by_shot):
        shot_tracks = by_shot[shot_index]
        start = boundaries[shot_index]
        end = boundaries[shot_index + 1] - 1 if shot_index + 1 < len(boundaries) else None

        shot_detections = None
        if detections_by_frame is not None:
            shot_detections = {
                frame: dets
                for frame, dets in detections_by_frame.items()
                if frame >= start and (end is None or frame <= end)
            }
        shot_ball = None
        if ball_points is not None:
            shot_ball = [
                p for p in ball_points
                if p.frame >= start and (end is None or p.frame <= end)
            ]

        assignment.update(
            assign_roles(
                shot_tracks, shot_detections, shot_ball,
                min_confidence=min_confidence,
                detector_is_authoritative=detector_is_authoritative,
            )
        )

    counts: dict[str, int] = defaultdict(int)
    for role, _ in assignment.values():
        counts[role] += 1
    log.info(
        "Roles assigned per shot over %d shot(s): %s",
        len(by_shot),
        ", ".join(f"{role} {n}" for role, n in sorted(counts.items())),
    )
    return assignment


def apply_roles(tracks: list[Track], assignment: dict[int, tuple[str, float]]) -> None:
    """Write the assigned roles back onto the tracks in place."""
    for track in tracks:
        result = assignment.get(track.track_id)
        if result:
            track.role, track.role_confidence = result


def propagate_roles_to_detections(
    detections: list[Detection], assignment: dict[int, tuple[str, float]]
) -> None:
    """Label per-frame detections with their track's role, for drawing."""
    for det in detections:
        if det.track_id is not None and det.track_id in assignment:
            det.role = assignment[det.track_id][0]
