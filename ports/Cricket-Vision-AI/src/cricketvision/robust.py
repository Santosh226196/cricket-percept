"""Robust statistics for trajectory measurements.

Every quantity this project derives from a track — distance covered, ball
speed, movement direction — is a sum or an average over per-frame steps, and
every one of them shares a failure mode: a single mis-associated detection.
A tracker that swaps identity for one frame puts the box on the other side of
the picture and back, which reads as two enormous steps rather than one, and
either of them is large enough to dominate a whole track's total.

That is why a plain quantile trim is not enough. Cutting a fixed 5% of a
thirty-sample track removes one of the pair and leaves the other, and one is
enough. The median-absolute-deviation cut here removes however many gross
outliers there happen to be, and — because the band scales with the track's
own spread — leaves a clean track untouched.

It lives in its own module because the alternative is two copies: the ball's
speed profile and the players' motion profile need exactly this and would
otherwise each grow their own.
"""

from __future__ import annotations


def robust_cutoff(
    values: list[float], quantile: float = 0.95, *, mad_scale: float = 6.0
) -> float | None:
    """The value above which a sample is treated as an association error.

    Returns ``None`` when there is not enough data to judge, which means keep
    everything: with four samples, "outlier" is not a distinction that can be
    drawn.
    """
    if len(values) < 5:
        return None

    ordered = sorted(values)
    median = ordered[len(ordered) // 2]
    deviations = sorted(abs(v - median) for v in values)
    mad = deviations[len(deviations) // 2]

    # A near-constant speed gives MAD == 0, which would make the cut infinitely
    # strict — and that is precisely the case with the cleanest signal and the
    # most obvious outliers. Floor the scale at a fraction of the median so the
    # band is always a sane multiple of the typical value.
    spread = max(mad, 0.15 * abs(median))
    if spread > 0:
        cutoff = median + mad_scale * spread
        # If the cut rejected most of the data, the track is not one coherent
        # motion and the MAD is not describing it; fall through to the
        # quantile backstop.
        if sum(1 for v in values if v <= cutoff) >= max(3, len(values) // 2):
            return cutoff

    cutoff = ordered[int(len(ordered) * quantile)]
    return cutoff if any(v <= cutoff for v in values) else None
