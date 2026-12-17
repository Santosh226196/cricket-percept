"""Batting analytics (spec sections 34, 35, 36).

Shot distribution, shot effectiveness and per-batsman summaries.

One boundary is drawn firmly throughout: **runs are not inferred from video.**
This system does not read scoreboards, and guessing runs from ball trajectory
would produce a plausible-looking scorecard that is fiction. So metrics that
require runs (strike rate, average runs per shot, boundary percentage) are
computed only over deliveries where a run value was actually supplied -- by a
user annotating the video, or by an imported scorecard -- and every such metric
reports the coverage it was computed from. Metrics that need no runs (shot
distribution, shot counts, timing) are always available.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from cricketvision.constants import (
    AGGRESSIVE_SHOTS,
    DEFENSIVE_SHOTS,
    SHOT_DISPLAY_NAMES,
)
from cricketvision.logging_utils import get_logger
from cricketvision.schema import Delivery, ShotPrediction

log = get_logger(__name__)


@dataclass
class ShotStats:
    """Aggregate statistics for one shot type."""

    shot_type: str
    count: int
    share_pct: float
    mean_confidence: float
    #: Run-dependent metrics; None when no runs were supplied for this shot.
    balls_with_runs: int = 0
    total_runs: int | None = None
    average_runs: float | None = None
    boundary_pct: float | None = None
    dot_ball_pct: float | None = None

    @property
    def display_name(self) -> str:
        return SHOT_DISPLAY_NAMES.get(self.shot_type, self.shot_type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_type": self.shot_type,
            "display_name": self.display_name,
            "count": self.count,
            "share_pct": round(self.share_pct, 1),
            "mean_confidence": round(self.mean_confidence, 3),
            "balls_with_runs": self.balls_with_runs,
            "total_runs": self.total_runs,
            "average_runs": round(self.average_runs, 2) if self.average_runs is not None else None,
            "boundary_pct": round(self.boundary_pct, 1) if self.boundary_pct is not None else None,
            "dot_ball_pct": round(self.dot_ball_pct, 1) if self.dot_ball_pct is not None else None,
            "runs_available": self.total_runs is not None,
        }


@dataclass
class BattingSummary:
    """Everything the dashboard shows for one batsman."""

    track_id: int | None
    label: str
    balls_faced: int
    shots_classified: int
    shot_distribution: dict[str, float] = field(default_factory=dict)
    shot_stats: list[ShotStats] = field(default_factory=list)
    attacking_shot_pct: float = 0.0
    defensive_shot_pct: float = 0.0
    mean_shot_confidence: float = 0.0
    #: Run-dependent, only populated when runs were supplied.
    runs: int | None = None
    strike_rate: float | None = None
    fours: int | None = None
    sixes: int | None = None
    runs_coverage_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "balls_faced": self.balls_faced,
            "shots_classified": self.shots_classified,
            "shot_distribution": {
                SHOT_DISPLAY_NAMES.get(k, k): round(v, 1)
                for k, v in sorted(
                    self.shot_distribution.items(), key=lambda kv: kv[1], reverse=True
                )
            },
            "shot_stats": [s.to_dict() for s in self.shot_stats],
            "attacking_shot_pct": round(self.attacking_shot_pct, 1),
            "defensive_shot_pct": round(self.defensive_shot_pct, 1),
            "mean_shot_confidence": round(self.mean_shot_confidence, 3),
            "runs": self.runs,
            "strike_rate": round(self.strike_rate, 1) if self.strike_rate is not None else None,
            "fours": self.fours,
            "sixes": self.sixes,
            "runs_coverage_pct": round(self.runs_coverage_pct, 1),
            "runs_available": self.runs is not None,
            "note": (
                None
                if self.runs is not None
                else "Run-based metrics require ball-by-ball run data; this system "
                     "does not infer runs from video."
            ),
        }


def shot_distribution(shots: list[ShotPrediction]) -> dict[str, float]:
    """Percentage share of each shot type (spec section 35)."""
    if not shots:
        return {}
    counts = Counter(s.shot_type for s in shots)
    total = sum(counts.values())
    return {shot: 100.0 * count / total for shot, count in counts.most_common()}


def shot_effectiveness(
    shots: list[ShotPrediction], deliveries: list[Delivery] | None = None
) -> list[ShotStats]:
    """Per-shot-type statistics (spec section 36).

    Run-based columns are populated only for shots whose delivery carries a
    ``runs`` value; the ``balls_with_runs`` field records how many that was, so
    a table built from three annotated balls is not read as authoritative.
    """
    if not shots:
        return []

    runs_by_shot: dict[str, list[int]] = defaultdict(list)
    if deliveries:
        for delivery in deliveries:
            if delivery.shot_type and delivery.runs is not None:
                runs_by_shot[delivery.shot_type].append(delivery.runs)

    grouped: dict[str, list[ShotPrediction]] = defaultdict(list)
    for shot in shots:
        grouped[shot.shot_type].append(shot)
    total = len(shots)

    stats: list[ShotStats] = []
    for shot_type, group in grouped.items():
        runs = runs_by_shot.get(shot_type, [])
        entry = ShotStats(
            shot_type=shot_type,
            count=len(group),
            share_pct=100.0 * len(group) / total,
            mean_confidence=sum(s.confidence for s in group) / len(group),
            balls_with_runs=len(runs),
        )
        if runs:
            entry.total_runs = sum(runs)
            entry.average_runs = sum(runs) / len(runs)
            entry.boundary_pct = 100.0 * sum(1 for r in runs if r >= 4) / len(runs)
            entry.dot_ball_pct = 100.0 * sum(1 for r in runs if r == 0) / len(runs)
        stats.append(entry)

    stats.sort(key=lambda s: s.count, reverse=True)
    return stats


def batting_summary(
    shots: list[ShotPrediction],
    deliveries: list[Delivery] | None = None,
    *,
    track_id: int | None = None,
    label: str = "Batsman",
    balls_faced: int | None = None,
) -> BattingSummary:
    """Full batting summary for one batsman (spec section 34)."""
    deliveries = deliveries or []
    relevant_shots = (
        [s for s in shots if s.track_id == track_id] if track_id is not None else shots
    )
    if track_id is not None and not relevant_shots:
        # The shot classifier may not have resolved a track ID; fall back to
        # all shots rather than reporting an empty innings.
        relevant_shots = shots

    faced = balls_faced if balls_faced is not None else len(deliveries) or len(relevant_shots)

    summary = BattingSummary(
        track_id=track_id,
        label=label,
        balls_faced=faced,
        shots_classified=len(relevant_shots),
        shot_distribution=shot_distribution(relevant_shots),
        shot_stats=shot_effectiveness(relevant_shots, deliveries),
        mean_shot_confidence=(
            sum(s.confidence for s in relevant_shots) / len(relevant_shots)
            if relevant_shots else 0.0
        ),
    )

    if relevant_shots:
        aggressive = sum(1 for s in relevant_shots if s.shot_type in AGGRESSIVE_SHOTS)
        defensive = sum(1 for s in relevant_shots if s.shot_type in DEFENSIVE_SHOTS)
        summary.attacking_shot_pct = 100.0 * aggressive / len(relevant_shots)
        summary.defensive_shot_pct = 100.0 * defensive / len(relevant_shots)

    scored = [d for d in deliveries if d.runs is not None]
    if scored:
        runs = sum(d.runs for d in scored)  # type: ignore[misc]
        summary.runs = runs
        summary.fours = sum(1 for d in scored if d.runs == 4)
        summary.sixes = sum(1 for d in scored if d.runs == 6)
        summary.strike_rate = 100.0 * runs / len(scored)
        summary.runs_coverage_pct = 100.0 * len(scored) / max(1, len(deliveries))
        log.info(
            "Batting: %d runs off %d scored ball(s), SR %.1f (runs supplied for "
            "%.0f%% of deliveries)",
            runs, len(scored), summary.strike_rate, summary.runs_coverage_pct,
        )
    else:
        log.info(
            "Batting: %d shot(s) classified over %d ball(s). No run data supplied, "
            "so strike rate and shot effectiveness are unavailable.",
            len(relevant_shots), faced,
        )

    return summary


def shot_timeline(shots: list[ShotPrediction]) -> list[dict[str, Any]]:
    """Chronological shot list for the dashboard timeline view."""
    return [
        {
            "shot_id": s.shot_id,
            "time": round(s.start_time, 2),
            "end_time": round(s.end_time, 2),
            "shot": SHOT_DISPLAY_NAMES.get(s.shot_type, s.shot_type),
            "shot_key": s.shot_type,
            "confidence": round(s.confidence, 3),
            "attacking": s.shot_type in AGGRESSIVE_SHOTS,
        }
        for s in sorted(shots, key=lambda s: s.start_frame)
    ]


def shot_transitions(shots: list[ShotPrediction]) -> dict[str, dict[str, int]]:
    """How often each shot follows each other shot.

    A batsman's shot sequence is not independent: after being beaten outside
    off, the next ball is played more defensively. This matrix is what makes
    that visible, and is the input to any sequence-aware shot recommendation.
    """
    ordered = sorted(shots, key=lambda s: s.start_frame)
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    for previous, current in zip(ordered, ordered[1:], strict=False):
        transitions[previous.shot_type][current.shot_type] += 1
    return {k: dict(v) for k, v in transitions.items()}
