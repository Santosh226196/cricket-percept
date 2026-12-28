"""Lightweight multi-object tracker with optional ByteTrack support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..utils import iou


@dataclass
class Track:
    """A tracked detection with a stable id."""

    id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    age: int = 0
    hits: int = 0


class SimpleTracker:
    """Greedy IoU tracker; sufficient for isolating one batter per frame."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 15) -> None:
        """Configure matching thresholds."""
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: Sequence) -> List[Track]:
        """Match ``detections`` (objects with ``bbox``/``confidence``) to tracks."""
        used: set[int] = set()
        for detection in detections:
            box = tuple(map(float, detection.bbox))
            best_id: Optional[int] = None
            best_iou = self.iou_threshold
            for track_id, track in self._tracks.items():
                score = iou(box, track.bbox)
                if score > best_iou:
                    best_iou, best_id = score, track_id
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                self._tracks[best_id] = Track(best_id, box, float(detection.confidence), hits=1)
            else:
                used.add(best_id)
                track = self._tracks[best_id]
                track.bbox = box
                track.confidence = float(detection.confidence)
                track.age = 0
                track.hits += 1
        for track_id in list(self._tracks):
            if track_id in used:
                continue
            self._tracks[track_id].age += 1
            if self._tracks[track_id].age > self.max_age:
                self._tracks.pop(track_id, None)
        return [track for track in self._tracks.values() if track.age == 0]


class ByteTrackTracker(SimpleTracker):
    """Optional ByteTrack adapter; falls back to :class:`SimpleTracker`."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 15) -> None:
        """Try to import ByteTrack, otherwise use the greedy tracker."""
        super().__init__(iou_threshold=iou_threshold, max_age=max_age)
        self._tracker = None
        try:  # pragma: no cover - depends on optional install
            from bytetrack import BYTETracker  # type: ignore

            self._tracker = BYTETracker(track_high_thresh=iou_threshold, track_buffer=max_age)
        except ImportError:
            self._tracker = None

    @property
    def using_bytetrack(self) -> bool:
        """Whether the real ByteTrack implementation was loaded."""
        return self._tracker is not None


def create_tracker(name: str = "simple") -> SimpleTracker:
    """Create a tracker by name."""
    if name.lower() == "bytetrack":
        return ByteTrackTracker()
    return SimpleTracker()
