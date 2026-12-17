"""Shot-boundary (scene cut) detection.

Real cricket video is edited. A broadcast cuts to a replay, to a side-on angle,
to the crowd, and back; a highlights package is nothing but cuts. Across such a
boundary the same track ID continues onto a completely different person in a
completely different place, and nothing downstream can tell:

* **movement analytics become fiction.** A player's "distance covered" is the
  sum of frame-to-frame displacements, and a cut contributes a jump of several
  hundred pixels. On a thirty-second reel of twelve clips this produced
  "Fielder #2 covered 48,100 px", which is not a measurement of anything.
* **role assignment is decided over the wrong evidence.** Roles are inferred
  geometrically over a track's whole life, so a track spanning twelve clips
  averages twelve different people's positions.
* **ball trajectories bridge the cut.** Two unrelated ball positions a frame
  apart look exactly like one very fast delivery.

So the pipeline detects cuts and treats each one as a hard boundary: tracker
state is reset, track IDs are renumbered so the two sides never share one, and
ball trajectories are split.

The detector compares consecutive frames' colour histograms rather than their
pixels. A camera pan or a player running changes many pixels while leaving the
colour distribution largely intact; a cut to a different scene changes the
distribution outright. That distinction is the whole reason to use a histogram
here, and it is what keeps a fast pan from being reported as a cut.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cricketvision.config import Config
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

#: Frames are reduced to this before histogramming. The distribution is what
#: matters, not the detail, and the smaller frame makes the check negligible
#: next to detection.
_WORK_SIZE = (160, 90)


@dataclass
class SceneCutDetector:
    """Flags frames where the video cuts to a different shot.

    Feed every decoded frame to :meth:`update`; it returns True when *this*
    frame begins a new shot.
    """

    #: Histogram correlation below this is a cut. 1.0 is identical, 0.0 is
    #: unrelated. Cricket footage is overwhelmingly green, so even different
    #: camera angles at the same ground correlate fairly highly — the default
    #: is deliberately low so that a pan across the same scene is never a cut.
    threshold: float = 0.6
    #: A cut cannot immediately follow another. Dissolves and flash frames
    #: otherwise register as several cuts in a row, each resetting the tracker.
    min_gap_frames: int = 8
    enabled: bool = True

    _previous: Any = field(default=None, repr=False)
    _last_cut_frame: int | None = field(default=None, repr=False)
    #: Every detected boundary, as the frame index that *starts* the new shot.
    cut_frames: list[int] = field(default_factory=list)
    #: Running similarity statistics. Kept as aggregates rather than one score
    #: per frame: a full match is hundreds of thousands of frames, and the only
    #: things worth reporting are how similar a continuous shot typically is and
    #: how far a cut falls below it.
    _n_scores: int = field(default=0, repr=False)
    _score_sum: float = field(default=0.0, repr=False)
    _score_min: float = field(default=1.0, repr=False)
    #: A coarse histogram over [0, 1], enough to recover an approximate median
    #: without holding every value.
    _score_bins: list[int] = field(default_factory=lambda: [0] * 100, repr=False)

    def update(self, frame: np.ndarray, frame_index: int) -> bool:
        """Feed one frame; True when it starts a new shot."""
        if not self.enabled:
            return False

        histogram = self._histogram(frame)
        previous, self._previous = self._previous, histogram
        if previous is None:
            return False

        import cv2

        similarity = float(cv2.compareHist(previous, histogram, cv2.HISTCMP_CORREL))
        self._record(similarity)
        if similarity >= self.threshold:
            return False

        if (
            self._last_cut_frame is not None
            and frame_index - self._last_cut_frame < self.min_gap_frames
        ):
            # Within the guard window: almost certainly the tail of a dissolve
            # or a flash, not a second scene.
            return False

        self._last_cut_frame = frame_index
        self.cut_frames.append(frame_index)
        log.debug("Scene cut at frame %d (histogram correlation %.3f)",
                  frame_index, similarity)
        return True

    def _record(self, similarity: float) -> None:
        self._n_scores += 1
        self._score_sum += similarity
        self._score_min = min(self._score_min, similarity)
        index = min(99, max(0, int(similarity * 100)))
        self._score_bins[index] += 1

    def _approx_median(self) -> float | None:
        if not self._n_scores:
            return None
        target = self._n_scores // 2
        seen = 0
        for index, count in enumerate(self._score_bins):
            seen += count
            if seen > target:
                return (index + 0.5) / 100.0
        return None

    @staticmethod
    def _histogram(frame: np.ndarray):
        import cv2

        small = cv2.resize(frame, _WORK_SIZE, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Hue and saturation only: value swings with exposure and cloud cover
        # within a single continuous shot.
        histogram = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram, 0, 1, cv2.NORM_MINMAX)
        return histogram

    def summary(self) -> dict[str, Any]:
        median = self._approx_median()
        return {
            "enabled": self.enabled,
            "n_cuts": len(self.cut_frames),
            "cut_frames": list(self.cut_frames),
            "threshold": self.threshold,
            "frames_compared": self._n_scores,
            "min_similarity": round(self._score_min, 4) if self._n_scores else None,
            # Approximate: recovered from a 100-bin histogram, so it is accurate
            # to a hundredth. That is far finer than any decision made from it.
            "median_similarity": round(median, 4) if median is not None else None,
        }


def build_cut_detector(cfg: Config) -> SceneCutDetector:
    """Construct a detector from the ``scene_cuts`` section of the config."""
    section = cfg.section("scene_cuts")
    return SceneCutDetector(
        enabled=bool(section.get("enabled", True)),
        threshold=float(section.get("threshold", 0.6)),
        min_gap_frames=int(section.get("min_gap_frames", 8)),
    )


class TrackIdRemapper:
    """Renumbers tracker IDs so a cut never lets two shots share one.

    The underlying tracker restarts its IDs from 1 after a reset, which would
    silently merge the first player of the new shot into the first player of the
    old one. Each shot gets its own namespace and IDs stay globally unique and
    stable for the rest of the run.
    """

    def __init__(self) -> None:
        self._shot = 0
        self._mapping: dict[tuple[int, int], int] = {}
        self._next_id = 1

    def mark_cut(self) -> None:
        self._shot += 1

    def remap(self, raw_id: int) -> int:
        key = (self._shot, int(raw_id))
        mapped = self._mapping.get(key)
        if mapped is None:
            mapped = self._next_id
            self._next_id += 1
            self._mapping[key] = mapped
        return mapped

    @property
    def n_shots(self) -> int:
        return self._shot + 1
