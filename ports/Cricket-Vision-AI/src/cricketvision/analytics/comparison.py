"""Player comparison and technique scoring aggregation (spec sections 55, 56).

Side-by-side comparison of two players' batting profiles, and the aggregation
of per-shot technique scores into a player-level view.

The comparison is careful about what is actually comparable. Shot distribution
percentages compare cleanly between players. Pixel-space movement distances do
not — a batsman filmed from side-on and one filmed from behind the arm produce
incomparable pixel numbers — so those are only compared when both players were
analysed with the same calibration, and are otherwise flagged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cricketvision.constants import SHOT_DISPLAY_NAMES
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class ComparisonRow:
    """One metric compared across players."""

    metric: str
    values: dict[str, Any]
    unit: str = ""
    comparable: bool = True
    note: str = ""
    higher_is_better: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "metric": self.metric,
            "values": self.values,
            "unit": self.unit,
            "comparable": self.comparable,
            "higher_is_better": self.higher_is_better,
        }
        if self.note:
            payload["note"] = self.note
        if self.comparable and self.higher_is_better is not None:
            numeric = {
                k: v for k, v in self.values.items() if isinstance(v, (int, float))
            }
            if len(numeric) >= 2:
                payload["leader"] = (
                    max(numeric, key=numeric.get)
                    if self.higher_is_better
                    else min(numeric, key=numeric.get)
                )
        return payload


@dataclass
class PlayerProfile:
    """A player's analysed profile, as produced by one or more videos."""

    name: str
    balls_faced: int = 0
    shots_classified: int = 0
    shot_distribution: dict[str, float] = field(default_factory=dict)
    strike_rate: float | None = None
    runs: int | None = None
    attacking_shot_pct: float = 0.0
    mean_shot_confidence: float = 0.0
    technique_score: float | None = None
    technique_components: dict[str, float] = field(default_factory=dict)
    distance_covered: float | None = None
    distance_unit: str = "px"
    calibrated: bool = False

    @classmethod
    def from_summary(
        cls,
        name: str,
        batting: dict[str, Any],
        *,
        technique: dict[str, Any] | None = None,
        movement: dict[str, Any] | None = None,
    ) -> PlayerProfile:
        """Build a profile from the dicts the analytics modules emit."""
        distribution = batting.get("shot_distribution", {})
        # Batting summaries key the distribution by display name; comparison
        # works on the canonical keys so two profiles always align.
        canonical = {}
        reverse = {v: k for k, v in SHOT_DISPLAY_NAMES.items()}
        for key, value in distribution.items():
            canonical[reverse.get(key, key)] = value

        profile = cls(
            name=name,
            balls_faced=batting.get("balls_faced", 0),
            shots_classified=batting.get("shots_classified", 0),
            shot_distribution=canonical,
            strike_rate=batting.get("strike_rate"),
            runs=batting.get("runs"),
            attacking_shot_pct=batting.get("attacking_shot_pct", 0.0),
            mean_shot_confidence=batting.get("mean_shot_confidence", 0.0),
        )
        if technique and technique.get("available"):
            profile.technique_score = technique.get("overall")
            profile.technique_components = technique.get("components", {})
        if movement:
            distance = movement.get("distance", {})
            profile.distance_covered = distance.get("value")
            profile.distance_unit = distance.get("unit", "px")
            profile.calibrated = bool(distance.get("calibrated"))
        return profile


def compare_players(profiles: list[PlayerProfile]) -> dict[str, Any]:
    """Build the side-by-side comparison table (spec section 56)."""
    if len(profiles) < 2:
        return {
            "available": False,
            "reason": f"Need at least 2 players to compare, got {len(profiles)}",
        }

    names = [p.name for p in profiles]
    rows: list[ComparisonRow] = [
        ComparisonRow(
            metric="Balls faced",
            values={p.name: p.balls_faced for p in profiles},
            higher_is_better=None,
        ),
        ComparisonRow(
            metric="Shots classified",
            values={p.name: p.shots_classified for p in profiles},
            higher_is_better=None,
        ),
        ComparisonRow(
            metric="Attacking shot %",
            values={p.name: round(p.attacking_shot_pct, 1) for p in profiles},
            unit="%",
            higher_is_better=None,
            note="Higher is not automatically better; it describes intent, not quality.",
        ),
    ]

    if all(p.strike_rate is not None for p in profiles):
        rows.append(
            ComparisonRow(
                metric="Strike rate",
                values={p.name: round(p.strike_rate, 1) for p in profiles},  # type: ignore[arg-type]
                higher_is_better=True,
            )
        )
    else:
        rows.append(
            ComparisonRow(
                metric="Strike rate",
                values={p.name: p.strike_rate for p in profiles},
                comparable=False,
                note="Requires ball-by-ball run data, which is not inferred from video.",
            )
        )

    # --- shot distribution, per shot type -----------------------------------
    all_shots = sorted({s for p in profiles for s in p.shot_distribution})
    for shot in all_shots:
        rows.append(
            ComparisonRow(
                metric=SHOT_DISPLAY_NAMES.get(shot, shot),
                values={p.name: round(p.shot_distribution.get(shot, 0.0), 1) for p in profiles},
                unit="%",
                higher_is_better=None,
            )
        )

    # --- technique -----------------------------------------------------------
    if any(p.technique_score is not None for p in profiles):
        rows.append(
            ComparisonRow(
                metric="Technique score (prototype)",
                values={p.name: p.technique_score for p in profiles},
                higher_is_better=True,
                note=(
                    "Unvalidated heuristic score. Use for relative tracking of one "
                    "player over time, not to rank players against each other."
                ),
            )
        )

    # --- movement ------------------------------------------------------------
    if any(p.distance_covered is not None for p in profiles):
        units = {p.distance_unit for p in profiles if p.distance_covered is not None}
        all_calibrated = all(
            p.calibrated for p in profiles if p.distance_covered is not None
        )
        comparable = all_calibrated and len(units) == 1
        rows.append(
            ComparisonRow(
                metric="Distance covered",
                values={p.name: p.distance_covered for p in profiles},
                unit=next(iter(units)) if len(units) == 1 else "mixed",
                comparable=comparable,
                higher_is_better=None,
                note=(
                    ""
                    if comparable
                    else "Pixel distances from different camera setups are not "
                         "comparable between players. Calibrate both to compare."
                ),
            )
        )

    comparable_count = sum(1 for r in rows if r.comparable)
    log.info(
        "Compared %d players across %d metric(s) (%d directly comparable)",
        len(profiles), len(rows), comparable_count,
    )
    return {
        "available": True,
        "players": names,
        "rows": [r.to_dict() for r in rows],
        "n_comparable": comparable_count,
        "n_total": len(rows),
    }


def aggregate_technique(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Average per-shot technique scores into a player-level view.

    Weighted by each score's own confidence, so shots analysed from a clean
    pose contribute more than ones from a half-occluded view.
    """
    usable = [s for s in scores if s.get("available")]
    if not usable:
        return {
            "available": False,
            "reason": "No shot had sufficient pose quality for technique analysis",
        }

    component_totals: dict[str, float] = {}
    component_weights: dict[str, float] = {}
    overall_total = 0.0
    overall_weight = 0.0

    for score in usable:
        weight = max(0.1, float(score.get("confidence", 0.5)))
        overall_total += float(score.get("overall", 0.0)) * weight
        overall_weight += weight
        for name, value in (score.get("components") or {}).items():
            component_totals[name] = component_totals.get(name, 0.0) + float(value) * weight
            component_weights[name] = component_weights.get(name, 0.0) + weight

    return {
        "available": True,
        "n_shots": len(usable),
        "overall": round(overall_total / overall_weight, 1) if overall_weight else None,
        "components": {
            name: round(total / component_weights[name], 1)
            for name, total in component_totals.items()
        },
        "mean_confidence": round(overall_weight / len(usable), 3),
        "validated": False,
        "note": (
            "Prototype heuristic aggregated across shots, weighted by pose quality. "
            "Not validated against expert coaching assessment."
        ),
    }
