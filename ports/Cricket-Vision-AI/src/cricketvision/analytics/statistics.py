"""Structured analytics dataset and statistical analysis (spec sections 33, 52).

This is the module that makes the project a *data science* project rather than
a computer-vision demo. It converts the pipeline's output into the flat,
one-row-per-delivery table the spec specifies, then runs exploratory and
inferential analysis over it:

* shot frequency and effectiveness,
* ball-speed distribution,
* the association between speed and shot selection,
* the association between shot type and outcome.

The statistical tests are gated on sample size and report their assumptions.
With 30 deliveries from one video, a chi-square test on a 10x5 contingency
table is not valid, and saying so is more useful than printing a p-value that
means nothing.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cricketvision.analytics.rows import runs_of, shot_of
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BallTrajectory, Delivery, ShotPrediction

log = get_logger(__name__)

#: Columns of the structured delivery table (spec sections 33, 52).
DELIVERY_COLUMNS = [
    "video_id",
    "delivery_id",
    "start_time",
    "end_time",
    "bowler_track_id",
    "batsman_track_id",
    "shot_type",
    "shot_confidence",
    "ball_speed_px_s",
    "ball_speed_kmh",
    "bounce_x",
    "bounce_y",
    "length",
    "line",
    "contact_frame",
    "detection_rate",
    "front_elbow_angle",
    "front_knee_angle",
    "trunk_lean",
    "runs",
    "outcome",
]


#: Significance level. One definition, used by the tests and by the flag they
#: publish, so a conclusion sentence and its boolean can never disagree.
ALPHA = 0.05


@dataclass
class StatisticalTest:
    """Result of one hypothesis test, with its validity clearly stated."""

    name: str
    question: str
    statistic: float | None
    p_value: float | None
    valid: bool
    conclusion: str
    detail: dict[str, Any]

    @property
    def significant(self) -> bool | None:
        """`None` when the test could not be run — not `False`.

        "Not significant" is a result: the test ran and found no effect. A test
        that never ran has no result, and collapsing the two into a boolean is
        how a dashboard comes to report "no significant difference in ball speed
        across shot types" about a video with no measured speeds in it. Three
        states, so the display cannot invent the missing one.
        """
        if not self.valid or self.p_value is None:
            return None
        return self.p_value < ALPHA

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "question": self.question,
            "statistic": round(self.statistic, 4) if self.statistic is not None else None,
            "p_value": round(self.p_value, 5) if self.p_value is not None else None,
            "valid": self.valid,
            "significant": self.significant,
            "conclusion": self.conclusion,
            "detail": self.detail,
        }


def build_delivery_table(
    deliveries: list[Delivery],
    trajectories: list[BallTrajectory] | None = None,
    shots: list[ShotPrediction] | None = None,
    *,
    video_id: str = "",
    pitch_map: list[dict[str, Any]] | None = None,
    pose_summaries: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Flatten the pipeline output into one row per delivery."""
    trajectory_by_id = {t.trajectory_id: t for t in (trajectories or [])}
    shots_by_frame = sorted(shots or [], key=lambda s: s.start_frame)
    pitch_by_index = dict(enumerate(pitch_map or []))

    rows: list[dict[str, Any]] = []
    for index, delivery in enumerate(deliveries):
        trajectory = (
            trajectory_by_id.get(delivery.ball_trajectory_id)
            if delivery.ball_trajectory_id is not None
            else None
        )
        shot = next(
            (
                s
                for s in shots_by_frame
                if delivery.start_frame <= s.start_frame <= delivery.end_frame
            ),
            None,
        )
        pitch = pitch_by_index.get(index, {})
        pose = (pose_summaries or {}).get(delivery.delivery_id, {})
        angles = pose.get("angles", {}) if isinstance(pose, dict) else {}

        rows.append(
            {
                "video_id": video_id,
                "delivery_id": delivery.delivery_id,
                "start_time": round(delivery.start_time, 3),
                "end_time": round(delivery.end_time, 3),
                "bowler_track_id": delivery.bowler_track_id,
                "batsman_track_id": delivery.batsman_track_id,
                "shot_type": delivery.shot_type or (shot.shot_type if shot else None),
                "shot_confidence": (
                    delivery.shot_confidence
                    if delivery.shot_confidence is not None
                    else (round(shot.confidence, 4) if shot else None)
                ),
                "ball_speed_px_s": delivery.ball_speed_px_s,
                "ball_speed_kmh": delivery.ball_speed_kmh,
                "bounce_x": delivery.bounce_x,
                "bounce_y": delivery.bounce_y,
                "length": pitch.get("length"),
                "line": pitch.get("line"),
                "contact_frame": delivery.contact_frame,
                "detection_rate": (
                    round(trajectory.detection_rate, 3) if trajectory else None
                ),
                "front_elbow_angle": _angle(angles, "front_elbow"),
                "front_knee_angle": _angle(angles, "front_knee"),
                "trunk_lean": _angle(angles, "trunk_lean"),
                "runs": delivery.runs,
                "outcome": delivery.outcome or _outcome_from_runs(delivery.runs),
            }
        )
    return rows


def _angle(angles: dict[str, Any], key: str) -> float | None:
    entry = angles.get(key)
    if isinstance(entry, dict):
        return entry.get("mean")
    return entry if isinstance(entry, (int, float)) else None


def _outcome_from_runs(runs: int | None) -> str | None:
    if runs is None:
        return None
    if runs == 0:
        return "dot"
    if runs == 4:
        return "four"
    if runs == 6:
        return "six"
    return f"{runs}_run" if runs == 1 else f"{runs}_runs"


def save_delivery_table(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write the structured table as CSV — the hand-off to pandas / notebooks."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DELIVERY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote structured delivery table (%d rows) -> %s", len(rows), path)
    return path


# ---------------------------------------------------------------------------
# Exploratory analysis
# ---------------------------------------------------------------------------


def exploratory_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive statistics over the delivery table (spec section 52)."""
    if not rows:
        return {"n_deliveries": 0}

    shots = [shot_of(r) for r in rows]
    shot_counts = Counter(shot for shot in shots if shot)
    speeds = [r["ball_speed_kmh"] or r["ball_speed_px_s"] for r in rows]
    speeds = [s for s in speeds if s is not None]
    calibrated = any(r.get("ball_speed_kmh") is not None for r in rows)

    analysis: dict[str, Any] = {
        "n_deliveries": len(rows),
        "n_with_shot": sum(1 for shot in shots if shot),
        "n_with_runs": sum(1 for r in rows if runs_of(r) is not None),
        "n_with_speed": len(speeds),
        "shot_frequency": {
            shot: {"count": count, "pct": round(100.0 * count / max(1, sum(shot_counts.values())), 1)}
            for shot, count in shot_counts.most_common()
        },
    }

    if speeds:
        analysis["speed"] = {
            "unit": "km/h" if calibrated else "px/s",
            "calibrated": calibrated,
            **_describe(speeds),
        }

    lengths = Counter(r["length"] for r in rows if r.get("length"))
    if lengths:
        analysis["length_distribution"] = dict(lengths.most_common())
    lines = Counter(r["line"] for r in rows if r.get("line"))
    if lines:
        analysis["line_distribution"] = dict(lines.most_common())

    scored = [(r, runs_of(r)) for r in rows]
    scored = [(r, value) for r, value in scored if value is not None]
    if scored:
        runs = [value for _, value in scored]
        analysis["runs"] = {
            **_describe([float(r) for r in runs]),
            "total": sum(runs),
            "dot_pct": round(100.0 * sum(1 for r in runs if r == 0) / len(runs), 1),
            "boundary_pct": round(100.0 * sum(1 for r in runs if r >= 4) / len(runs), 1),
        }
        by_shot: dict[str, list[int]] = defaultdict(list)
        for row, value in scored:
            shot = shot_of(row)
            if shot:
                by_shot[shot].append(value)
        analysis["runs_by_shot"] = {
            shot: {
                "n": len(values),
                "mean": round(sum(values) / len(values), 2),
                "total": sum(values),
                "boundary_pct": round(100.0 * sum(1 for v in values if v >= 4) / len(values), 1),
            }
            for shot, values in sorted(by_shot.items())
        }

    return analysis


def _describe(values: list[float]) -> dict[str, float]:
    n = len(values)
    ordered = sorted(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 3),
        "std": round(math.sqrt(variance), 3),
        "min": round(ordered[0], 3),
        "p25": round(_quantile(ordered, 0.25), 3),
        "median": round(_quantile(ordered, 0.50), 3),
        "p75": round(_quantile(ordered, 0.75), 3),
        "max": round(ordered[-1], 3),
    }


def _quantile(ordered: list[float], q: float) -> float:
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * q
    lo, hi = int(index), min(int(index) + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


# ---------------------------------------------------------------------------
# Hypothesis tests (spec section 52)
# ---------------------------------------------------------------------------


def test_speed_affects_shot(rows: list[dict[str, Any]], *, min_per_group: int = 5) -> StatisticalTest:
    """Does ball speed affect shot selection?

    One-way ANOVA of speed across shot types, restricted to shot types with
    enough observations. Falls back to Kruskal-Wallis if SciPy is present and
    the group sizes are small, since normality is not plausible there.
    """
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        speed = row.get("ball_speed_kmh") or row.get("ball_speed_px_s")
        shot = shot_of(row)
        if speed is not None and shot:
            groups[shot].append(float(speed))

    usable = {k: v for k, v in groups.items() if len(v) >= min_per_group}
    if len(usable) < 2:
        return StatisticalTest(
            name="speed_vs_shot_type",
            question="Does ball speed affect which shot is played?",
            statistic=None,
            p_value=None,
            valid=False,
            conclusion=(
                f"Not enough data: {len(usable)} shot type(s) have at least "
                f"{min_per_group} measured deliveries. Analyse more footage before "
                f"drawing conclusions."
            ),
            detail={"group_sizes": {k: len(v) for k, v in groups.items()}},
        )

    try:
        from scipy import stats

        samples = list(usable.values())
        statistic, p_value = stats.kruskal(*samples)
        test_name = "Kruskal-Wallis H"
    except Exception:  # noqa: BLE001 - SciPy optional
        statistic, p_value = _one_way_anova(list(usable.values()))
        test_name = "One-way ANOVA F"

    significant = p_value is not None and p_value < ALPHA
    return StatisticalTest(
        name="speed_vs_shot_type",
        question="Does ball speed affect which shot is played?",
        statistic=statistic,
        p_value=p_value,
        valid=True,
        conclusion=(
            f"{test_name} = {statistic:.3f}, p = {p_value:.4f}. "
            + (
                "Ball speed differs significantly across shot types (p < 0.05)."
                if significant
                else "No significant difference in ball speed across shot types (p >= 0.05)."
            )
            + " Note this is an association within one video, not a causal claim."
        ),
        detail={
            "group_means": {k: round(sum(v) / len(v), 2) for k, v in usable.items()},
            "group_sizes": {k: len(v) for k, v in usable.items()},
            "test": test_name,
        },
    )


def test_shot_affects_outcome(rows: list[dict[str, Any]]) -> StatisticalTest:
    """Does shot type affect scoring outcome?

    Chi-square test of independence between shot type and a coarse outcome
    (dot / 1-3 / boundary). Coarse deliberately: the expected-count assumption
    fails immediately on a finer grid at realistic sample sizes.
    """
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        shot = shot_of(row)
        runs = runs_of(row)
        if not shot or runs is None:
            continue
        bucket = "dot" if runs == 0 else ("boundary" if runs >= 4 else "1-3")
        table[shot][bucket] += 1

    if len(table) < 2:
        return StatisticalTest(
            name="shot_vs_outcome",
            question="Does shot type affect scoring outcome?",
            statistic=None,
            p_value=None,
            valid=False,
            conclusion=(
                "Not enough data: run outcomes are needed for at least two shot "
                "types. This system does not infer runs from video — supply "
                "ball-by-ball run data to enable this analysis."
            ),
            detail={"n_with_runs": sum(sum(c.values()) for c in table.values())},
        )

    buckets = ["dot", "1-3", "boundary"]
    shots = sorted(table)
    observed = [[table[s][b] for b in buckets] for s in shots]
    total = sum(sum(row) for row in observed)
    row_totals = [sum(row) for row in observed]
    col_totals = [sum(observed[i][j] for i in range(len(shots))) for j in range(len(buckets))]

    expected = [
        [row_totals[i] * col_totals[j] / total for j in range(len(buckets))]
        for i in range(len(shots))
    ]
    # Cochran's rule: chi-square needs most expected counts >= 5.
    small_cells = sum(1 for r in expected for v in r if v < 5)
    assumption_ok = small_cells <= 0.2 * len(shots) * len(buckets)

    chi2 = sum(
        (observed[i][j] - expected[i][j]) ** 2 / expected[i][j]
        for i in range(len(shots))
        for j in range(len(buckets))
        if expected[i][j] > 0
    )
    dof = (len(shots) - 1) * (len(buckets) - 1)

    p_value = None
    try:
        from scipy import stats

        p_value = float(stats.chi2.sf(chi2, dof))
    except Exception:  # noqa: BLE001
        pass

    conclusion = f"chi2 = {chi2:.3f}, dof = {dof}"
    if p_value is not None:
        conclusion += f", p = {p_value:.4f}. " + (
            "Shot type and outcome are associated (p < 0.05)."
            if p_value < ALPHA
            else "No significant association detected (p >= 0.05)."
        )
    if not assumption_ok:
        conclusion += (
            f" WARNING: {small_cells} cell(s) have an expected count below 5, so the "
            f"chi-square approximation is unreliable at this sample size. Treat this "
            f"as descriptive only."
        )

    return StatisticalTest(
        name="shot_vs_outcome",
        question="Does shot type affect scoring outcome?",
        statistic=chi2,
        p_value=p_value,
        valid=assumption_ok,
        conclusion=conclusion,
        detail={
            "shots": shots,
            "buckets": buckets,
            "observed": observed,
            "n_deliveries": total,
            "cells_below_expected_5": small_cells,
        },
    )


def _one_way_anova(groups: list[list[float]]) -> tuple[float, float | None]:
    """One-way ANOVA F statistic, without SciPy (p-value needs SciPy)."""
    k = len(groups)
    n = sum(len(g) for g in groups)
    if k < 2 or n <= k:
        return 0.0, None
    grand_mean = sum(sum(g) for g in groups) / n
    ss_between = sum(len(g) * (sum(g) / len(g) - grand_mean) ** 2 for g in groups)
    ss_within = sum((v - sum(g) / len(g)) ** 2 for g in groups for v in g)
    df_between, df_within = k - 1, n - k
    if ss_within <= 0 or df_within <= 0:
        return 0.0, None
    f = (ss_between / df_between) / (ss_within / df_within)
    try:
        from scipy import stats

        return f, float(stats.f.sf(f, df_between, df_within))
    except Exception:  # noqa: BLE001
        return f, None


def run_all_tests(rows: list[dict[str, Any]]) -> list[StatisticalTest]:
    """Run every configured hypothesis test over the delivery table."""
    tests = [test_speed_affects_shot(rows), test_shot_affects_outcome(rows)]
    for test in tests:
        log.info("[%s] %s", "valid" if test.valid else "insufficient data", test.conclusion)
    return tests


def full_analysis(rows: list[dict[str, Any]], out_dir: Path | None = None) -> dict[str, Any]:
    """Descriptive + inferential analysis, optionally written to disk."""
    report = {
        "exploratory": exploratory_analysis(rows),
        "tests": [t.to_dict() for t in run_all_tests(rows)],
    }
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "statistical_analysis.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        log.info("Wrote statistical analysis -> %s", out_dir / "statistical_analysis.json")
    return report
