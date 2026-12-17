"""Version differences in the Ultralytics API that cost real time.

One entry so far, and it is worth its own module because it is invisible: the
call still works, still returns the right answer, and still runs nine times
slower than it should.
"""

from __future__ import annotations

from typing import Any

from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


def precision_kwargs(half: bool) -> dict[str, Any]:
    """Ask for FP16 in the way this Ultralytics version actually supports.

    Ultralytics 8.4 deprecated ``half=`` in favour of ``quantize=``. The
    deprecated flag is not merely noisy: it is re-resolved on *every* call,
    which measures 88 ms per frame on this machine against 11 ms of actual
    inference — the deprecation shim costs eight times what the model does.

    That first surfaced in ``benchmark_fps``, which reported **10 FPS** for a
    model Ultralytics' own timer clocked at 9 ms. But the benchmark was only
    where it was *noticed*; every ``predict`` and ``track`` call in the
    inference path was paying it too, which is where it actually mattered —
    a benchmark that runs slowly wastes a minute, and a pipeline that runs
    slowly wastes every analysis run.

    ``quantize=16`` is the same precision with none of the per-call cost.
    Older versions have no ``quantize`` key, so fall back to ``half``.
    """
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16 if half else None}
    except ImportError:  # pragma: no cover - very old ultralytics
        pass
    return {"half": half}
