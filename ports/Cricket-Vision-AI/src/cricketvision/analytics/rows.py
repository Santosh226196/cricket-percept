"""Reading one row of the delivery table.

The rows in this project's structured dataset come from two places: the
pipeline builds them, and every notebook and analysis script rebuilds them —
DataFrame in, filtered, ``df.to_dict("records")`` back out. Those two sources
do not agree about what "missing" looks like. The pipeline writes ``None``;
pandas writes ``float("nan")``.

NaN is the more dangerous of the two, because it is *truthy* and it is a
number. It passes `if row["shot_type"]`, so it entered the shot-frequency
table as a shot named "nan". It is unorderable against strings, so sorting
those keys raised `TypeError: '<' not supported between instances of 'str'
and 'float'` — the loud failure, and the one that led here. And as a number
of runs it is neither absent nor a score: `int(nan)` raises, while
`sum(...)/len(...)` quietly returns NaN, which is the failure that would have
been believed rather than investigated.

So every reader of a delivery row goes through here. A missing value is
missing whichever library produced it.
"""

from __future__ import annotations

from typing import Any


def shot_of(row: dict[str, Any]) -> str | None:
    """The row's shot type, or ``None`` — never a NaN wearing its clothes."""
    shot = row.get("shot_type")
    return shot if isinstance(shot, str) and shot else None


def runs_of(row: dict[str, Any]) -> int | None:
    """The row's runs as an integer, or ``None`` if it has none.

    A missing score has to stay missing all the way through: this project's
    central promise is that a run-dependent metric is absent rather than zero
    until a human supplies runs, and a NaN that averages into a mean breaks
    that promise more quietly than a zero would.
    """
    runs = row.get("runs")
    if runs is None or isinstance(runs, bool):
        return None
    try:
        value = float(runs)
    except (TypeError, ValueError):
        return None
    if value != value:  # NaN
        return None
    return int(value)
