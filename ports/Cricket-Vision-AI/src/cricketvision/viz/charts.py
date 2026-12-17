"""Analytics charts (spec sections 35, 38, 39).

Static Matplotlib renders for reports and the README. The live dashboard draws
its own interactive versions from the JSON the API serves; these exist so that
a pipeline run produces a self-contained set of figures without needing the
frontend running.

A shared dark palette keeps every figure consistent with the annotated video
and the dashboard, so a report does not look like three different projects.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Any

from cricketvision.constants import SHOT_DISPLAY_NAMES
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

# Ordered categorical palette, chosen to stay distinguishable in greyscale.
PALETTE = [
    "#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa",
    "#fb923c", "#22d3ee", "#f87171", "#a3e635", "#94a3b8",
]
BACKGROUND = "#0f172a"
FOREGROUND = "#e2e8f0"
GRID = "#1e293b"

# Caveats are drawn in warning amber so they read as a limitation rather than
# as a footnote, at a size that still fits a wrapped sentence under the axes.
CAVEAT_COLOUR = "#f59e0b"
CAVEAT_FONTSIZE = 8


def _style(ax, title: str = "", *, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(BACKGROUND)
    ax.figure.set_facecolor(BACKGROUND)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=FOREGROUND, labelsize=9)
    ax.grid(color=GRID, alpha=0.6, linewidth=0.7)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=FOREGROUND, fontsize=12, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=FOREGROUND, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=FOREGROUND, fontsize=10)


def _new_figure(figsize=(9, 5)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt.subplots(figsize=figsize)


def _finish(fig, out_path: Path, caveat: str | None = None) -> Path:
    """Lay out, write and close a figure — with its caveat inside the frame.

    Every chart here ends the same way, and five of them carry a line saying
    what the figure does *not* show. Those lines were being written with a bare
    `fig.text` at the bottom-left corner, which `tight_layout` cannot see: it
    laid the axes out as if the text were not there, so the caveat landed on
    top of the x-axis label, and anything wider than the figure ran off the
    edge. The pitch map's warning was published cut off mid-sentence —
    "Supply a pitch homography for a t" — which on an uncalibrated chart is
    the one sentence that must survive.

    So the text is wrapped to the figure's own width and the axes are shrunk to
    make room for it.
    """
    import matplotlib.pyplot as plt

    if caveat:
        width_inches, height_inches = fig.get_size_inches()
        # ~0.6 em per character for DejaVu Sans, matplotlib's default face; the
        # 0.3 in keeps the wrapped text clear of both side margins.
        per_line = max(20, int((width_inches - 0.3) * 72 / (CAVEAT_FONTSIZE * 0.6)))
        lines = textwrap.wrap(caveat, per_line) or [caveat]
        reserved = (len(lines) * CAVEAT_FONTSIZE * 1.5 / 72 + 0.1) / height_inches
        fig.tight_layout(rect=(0, reserved, 1, 1))
        fig.text(
            0.012,
            0.012,
            "\n".join(lines),
            color=CAVEAT_COLOUR,
            fontsize=CAVEAT_FONTSIZE,
            va="bottom",
            ha="left",
        )
    else:
        fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BACKGROUND)
    plt.close(fig)
    return out_path


def shot_distribution_chart(distribution: dict[str, float], out_path: Path) -> Path | None:
    """Horizontal bar chart of shot share (spec section 35)."""

    if not distribution:
        log.info("No shot distribution to plot")
        return None

    items = sorted(distribution.items(), key=lambda kv: kv[1], reverse=True)
    labels = [SHOT_DISPLAY_NAMES.get(k, k) for k, _ in items]
    values = [v for _, v in items]

    fig, ax = _new_figure((9, max(3.5, 0.45 * len(items) + 1.5)))
    bars = ax.barh(labels[::-1], values[::-1], color=PALETTE[: len(items)][::-1], height=0.65)
    for bar, value in zip(bars, values[::-1], strict=True):
        ax.text(
            bar.get_width() + max(values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center", color=FOREGROUND, fontsize=9,
        )
    _style(ax, "Shot distribution", xlabel="Share of classified shots (%)")
    ax.set_xlim(0, max(values) * 1.16)
    ax.grid(axis="y", visible=False)
    return _finish(fig, out_path)


def shot_effectiveness_chart(stats: list[dict[str, Any]], out_path: Path) -> Path | None:
    """Average runs and boundary % per shot (spec section 36).

    Only plots shots with actual run data; a bar of zero for a shot that was
    simply never scored against would read as "this shot scores nothing".
    """
    import matplotlib.pyplot as plt
    import numpy as np

    usable = [s for s in stats if s.get("average_runs") is not None]
    if not usable:
        log.info("No run data available; skipping shot effectiveness chart")
        return None

    usable.sort(key=lambda s: s["average_runs"], reverse=True)
    labels = [s.get("display_name", s["shot_type"]) for s in usable]
    averages = [s["average_runs"] for s in usable]
    boundaries = [s.get("boundary_pct") or 0.0 for s in usable]

    fig, ax = _new_figure((10, 5))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, averages, 0.4, label="Average runs", color=PALETTE[0])
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, boundaries, 0.4, label="Boundary %", color=PALETTE[2])
    ax2.set_ylabel("Boundary %", color=FOREGROUND, fontsize=10)
    ax2.tick_params(colors=FOREGROUND, labelsize=9)
    ax2.grid(visible=False)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    _style(ax, "Shot effectiveness", ylabel="Average runs")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE[0]),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE[2]),
    ]
    legend = ax.legend(handles, ["Average runs", "Boundary %"], loc="upper right",
                       facecolor=BACKGROUND, edgecolor=GRID)
    for text in legend.get_texts():
        text.set_color(FOREGROUND)

    # Sample size is the caveat that matters most on this chart.
    total_balls = sum(s.get("balls_with_runs", 0) for s in usable)
    return _finish(fig, out_path, f"Computed from {total_balls} delivery(ies) with run data")


def ball_trajectory_chart(
    trajectories: list[dict[str, Any]], frame_shape: tuple[int, int], out_path: Path
) -> Path | None:
    """Overhead view of every reconstructed ball trajectory (spec section 22)."""

    if not trajectories:
        return None

    fig, ax = _new_figure((9, 6))
    for i, trajectory in enumerate(trajectories):
        points = trajectory.get("points", [])
        if len(points) < 2:
            continue
        colour = PALETTE[i % len(PALETTE)]
        observed_x = [p["x"] for p in points if not p.get("interpolated")]
        observed_y = [p["y"] for p in points if not p.get("interpolated")]
        ax.plot([p["x"] for p in points], [p["y"] for p in points],
                color=colour, lw=1.4, alpha=0.55)
        ax.scatter(observed_x, observed_y, s=14, color=colour, zorder=3,
                   label=f"Delivery {trajectory.get('trajectory_id', i)} "
                         f"({trajectory.get('detection_rate', 0) * 100:.0f}% observed)")
        for bounce in trajectory.get("bounces", []) or []:
            ax.scatter([bounce["x"]], [bounce["y"]], s=90, marker="X",
                       color="#f87171", zorder=4)

    height, width = frame_shape[:2]
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # image coordinates: y grows downward
    ax.set_aspect("equal", adjustable="box")
    _style(ax, "Ball trajectories (image plane)", xlabel="x (px)", ylabel="y (px)")
    legend = ax.legend(loc="upper right", fontsize=8, facecolor=BACKGROUND, edgecolor=GRID)
    for text in legend.get_texts():
        text.set_color(FOREGROUND)
    return _finish(fig, out_path)


def pitch_map_chart(pitch_map: list[dict[str, Any]], out_path: Path) -> Path | None:
    """Where deliveries pitched (spec section 38).

    Drawn on a real pitch outline when calibrated; otherwise in normalised
    image space with the length bands omitted, since they would be fiction.
    """
    import matplotlib.patches as patches

    if not pitch_map:
        return None

    calibrated = all(p.get("calibrated") for p in pitch_map)
    fig, ax = _new_figure((5.5, 8))
    caveat = None

    if calibrated:
        from cricketvision.constants import PITCH_LENGTH_M, PITCH_WIDTH_M

        ax.add_patch(
            patches.Rectangle(
                (-PITCH_WIDTH_M / 2, 0), PITCH_WIDTH_M, PITCH_LENGTH_M,
                facecolor="#1e293b", edgecolor="#475569", lw=1.2,
            )
        )
        bands = [
            (0.0, 1.0, "Yorker", "#7f1d1d"),
            (1.0, 3.0, "Full", "#78350f"),
            (3.0, 6.0, "Good", "#14532d"),
            (6.0, 8.5, "Back of length", "#164e63"),
            (8.5, 12.0, "Short", "#312e81"),
        ]
        for lo, hi, name, colour in bands:
            ax.add_patch(
                patches.Rectangle(
                    (-PITCH_WIDTH_M / 2, lo), PITCH_WIDTH_M, hi - lo,
                    facecolor=colour, alpha=0.5, edgecolor="none",
                )
            )
            ax.text(PITCH_WIDTH_M / 2 + 0.15, (lo + hi) / 2, name,
                    color="#94a3b8", fontsize=8, va="center")

        xs = [p["pitch_x_m"] for p in pitch_map]
        ys = [p["distance_from_striker_m"] for p in pitch_map]
        ax.scatter(xs, ys, s=90, color=PALETTE[2], edgecolor="#0f172a", zorder=5)
        ax.set_xlim(-PITCH_WIDTH_M / 2 - 1.2, PITCH_WIDTH_M / 2 + 1.6)
        ax.set_ylim(-0.5, 12.5)
        _style(ax, "Pitch map", xlabel="Line (m from stumps)",
               ylabel="Length (m from striker's stumps)")
    else:
        xs = [p.get("normalised_x", 0.5) for p in pitch_map]
        ys = [p.get("normalised_y", 0.5) for p in pitch_map]
        ax.scatter(xs, ys, s=90, color=PALETTE[2], edgecolor="#0f172a", zorder=5)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        _style(ax, "Bounce points (uncalibrated, image space)",
               xlabel="normalised x", ylabel="normalised y")
        caveat = (
            "Camera not calibrated — line/length bands cannot be shown. "
            "Supply a pitch homography for a true pitch map."
        )

    return _finish(fig, out_path, caveat)


def movement_chart(movements: list[dict[str, Any]], out_path: Path) -> Path | None:
    """Distance covered per tracked player (spec section 39)."""

    if not movements:
        return None

    top = sorted(movements, key=lambda m: m["distance"]["value"], reverse=True)[:12]
    labels = [m["display_name"] for m in top]
    values = [m["distance"]["value"] for m in top]
    unit = top[0]["distance"]["unit"]
    calibrated = top[0]["distance"]["calibrated"]

    fig, ax = _new_figure((9, max(3.5, 0.42 * len(top) + 1.5)))
    ax.barh(labels[::-1], values[::-1], color=PALETTE[1], height=0.62)
    _style(ax, "Distance covered", xlabel=f"Distance ({unit})")
    ax.grid(axis="y", visible=False)
    caveat = None
    if not calibrated:
        caveat = (
            "Pixel distances: not comparable between players at different depths "
            "in the frame. Calibrate the camera for metres."
        )
    return _finish(fig, out_path, caveat)


def speed_profile_chart(
    speeds: list[float], unit: str, out_path: Path, *, calibrated: bool = False
) -> Path | None:
    """Histogram of delivery speeds (spec section 37)."""

    if len(speeds) < 2:
        return None

    fig, ax = _new_figure((9, 4.5))
    bins = min(12, max(4, int(math.sqrt(len(speeds)) * 2)))
    ax.hist(speeds, bins=bins, color=PALETTE[0], edgecolor=BACKGROUND)
    mean = sum(speeds) / len(speeds)
    ax.axvline(mean, color=PALETTE[3], ls="--", lw=1.6, label=f"mean {mean:.1f} {unit}")
    _style(ax, "Delivery speed distribution", xlabel=f"Release speed ({unit})",
           ylabel="Deliveries")
    legend = ax.legend(facecolor=BACKGROUND, edgecolor=GRID)
    for text in legend.get_texts():
        text.set_color(FOREGROUND)
    caveat = None if calibrated else "Image-plane velocity (px/s), not km/h."
    return _finish(fig, out_path, caveat)


def render_all(analytics: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render every chart the analytics payload supports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    batting = analytics.get("batting") or {}
    reverse = {v: k for k, v in SHOT_DISPLAY_NAMES.items()}
    distribution = {
        reverse.get(k, k): v for k, v in (batting.get("shot_distribution") or {}).items()
    }
    for path in (
        shot_distribution_chart(distribution, out_dir / "shot_distribution.png"),
        shot_effectiveness_chart(batting.get("shot_stats") or [], out_dir / "shot_effectiveness.png"),
        ball_trajectory_chart(
            analytics.get("ball_trajectories") or [],
            tuple(analytics.get("frame_shape") or (1080, 1920)),
            out_dir / "ball_trajectories.png",
        ),
        pitch_map_chart((analytics.get("bowling") or {}).get("pitch_map") or [],
                        out_dir / "pitch_map.png"),
        movement_chart(analytics.get("movement") or [], out_dir / "player_movement.png"),
    ):
        if path:
            written.append(path)

    bowling = analytics.get("bowling") or {}
    samples = bowling.get("speed_samples") or []
    if samples:
        unit = (bowling.get("mean_speed") or {}).get("unit", "px/s")
        path = speed_profile_chart(
            samples, unit, out_dir / "speed_distribution.png",
            # The speeds' own flag, not the summary's: a calibrated video can
            # still publish px/s when the ground-plane projection was refused.
            calibrated=bool((bowling.get("mean_speed") or {}).get("calibrated")),
        )
        if path:
            written.append(path)

    log.info("Rendered %d analytics chart(s) -> %s", len(written), out_dir)
    return written
