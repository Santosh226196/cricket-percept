"""Multi-object tracking (spec sections 18, 19).

Ultralytics ships ByteTrack and BoT-SORT, and running them through the model's
own ``track()`` keeps the association state attached to the model between
frames. This module wraps that with the bookkeeping the analytics layer needs:
accumulating each ID's full history into a ``Track``, discarding flicker tracks,
and reporting the ID-stability metrics the spec asks for (section 50).

A pure-Python IoU tracker is also provided as ``SimpleIoUTracker`` so the
tracking stage is testable without a GPU or model weights, and so the pipeline
degrades gracefully if the Ultralytics tracker is unavailable.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cricketvision.config import Config, load_config
from cricketvision.constants import OUTPUTS_DIR
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BBox, Detection, Track, TrackPoint

log = get_logger(__name__)

_MISSING = object()

TRACKER_YAMLS = {"bytetrack": "bytetrack.yaml", "botsort": "botsort.yaml"}

#: The association parameters this project sets for itself. Anything else in
#: the tracker YAML -- BoT-SORT's ReID and global-motion settings, for instance
#: -- is left at whatever the installed Ultralytics ships.
#:
#: These are declared rather than inherited because the stock values are not
#: stable across releases: Ultralytics 8.4 ships ByteTrack with
#: ``track_high_thresh: 0.25`` and ``new_track_thresh: 0.25`` where earlier
#: versions shipped 0.5 and 0.6. A tracking number measured against "the
#: default" therefore means something different after a routine library
#: upgrade, which is exactly the kind of silent drift the experiment log exists
#: to prevent.
TRACKER_PARAM_KEYS = (
    "track_high_thresh",
    "track_low_thresh",
    "new_track_thresh",
    "track_buffer",
    "match_thresh",
    "fuse_score",
)

#: Used only if the installed Ultralytics has no tracker YAML to start from --
#: a broken install, or a version that moved the file. Keeping a complete base
#: here means a missing stock file degrades to a working tracker rather than to
#: a ``KeyError`` inside Ultralytics.
_FALLBACK_BASE = {
    "bytetrack": {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.25,
        "track_buffer": 30,
        "match_thresh": 0.8,
        "fuse_score": True,
    },
    "botsort": {
        "tracker_type": "botsort",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.25,
        "track_buffer": 30,
        "match_thresh": 0.8,
        "fuse_score": True,
        "gmc_method": "sparseOptFlow",
        "proximity_thresh": 0.5,
        "appearance_thresh": 0.8,
        "with_reid": False,
        "model": "auto",
    },
}


class TrackAccumulator:
    """Collects per-frame detections into persistent ``Track`` objects."""

    def __init__(self, fps: float = 30.0, min_track_length: int = 8):
        self.fps = fps if fps > 0 else 30.0
        self.min_track_length = min_track_length
        self._tracks: dict[int, Track] = {}
        #: Per track, how often each class was predicted. Detectors flip
        #: between visually similar classes frame to frame, so a track's class
        #: is the majority vote over its life, not whatever the last frame said.
        self._class_votes: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self._id_switch_candidates = 0

    def update(self, detections: list[Detection]) -> None:
        for det in detections:
            if det.track_id is None:
                continue
            track = self._tracks.get(det.track_id)
            if track is None:
                track = Track(track_id=det.track_id, class_id=det.class_id)
                self._tracks[det.track_id] = track

            # A large frame gap on the same ID means ByteTrack re-acquired a
            # lost object; worth counting as a fragmentation event.
            if track.points and det.frame - track.points[-1].frame > 1:
                self._id_switch_candidates += 1

            self._class_votes[det.track_id][det.class_id] += 1
            track.points.append(
                TrackPoint(
                    frame=det.frame,
                    timestamp=det.frame / self.fps,
                    x=det.bbox.cx,
                    y=det.bbox.cy,
                    width=det.bbox.width,
                    height=det.bbox.height,
                    confidence=det.confidence,
                )
            )

    def finalise(self) -> list[Track]:
        """Resolve class votes, drop flicker tracks and return sorted tracks."""
        tracks: list[Track] = []
        for track_id, track in self._tracks.items():
            if track.length < self.min_track_length:
                continue
            votes = self._class_votes[track_id]
            if votes:
                track.class_id = max(votes.items(), key=lambda kv: kv[1])[0]
            track.points.sort(key=lambda p: p.frame)
            tracks.append(track)
        tracks.sort(key=lambda t: (t.first_frame, t.track_id))
        log.info(
            "Finalised %d track(s) (%d discarded as shorter than %d frames)",
            len(tracks), len(self._tracks) - len(tracks), self.min_track_length,
        )
        return tracks

    def quality_metrics(self, tracks: list[Track]) -> dict[str, Any]:
        """Tracker quality (spec section 50): continuity and fragmentation."""
        if not tracks:
            return {"n_tracks": 0}
        gaps = 0
        total_span = 0
        total_points = 0
        for track in tracks:
            span = track.last_frame - track.first_frame + 1
            total_span += span
            total_points += track.length
            gaps += span - track.length
        return {
            "n_tracks": len(tracks),
            "n_raw_tracks": len(self._tracks),
            "mean_track_length": round(total_points / len(tracks), 2),
            "longest_track": max(t.length for t in tracks),
            # 1.0 means every track was observed in every frame of its span.
            "trajectory_continuity": round(total_points / total_span, 4) if total_span else 0.0,
            "fragmentation_events": self._id_switch_candidates,
            "gap_frames": gaps,
        }


@dataclass
class _SimpleTrack:
    track_id: int
    class_id: int
    bbox: BBox
    last_frame: int
    misses: int = 0
    history: list[Detection] = field(default_factory=list)


class SimpleIoUTracker:
    """Minimal greedy IoU tracker.

    Not a replacement for ByteTrack -- it has no motion model and no
    low-confidence recovery pass -- but it is deterministic, dependency-free
    and good enough to exercise and test the tracking stage offline.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: list[_SimpleTrack] = []
        self._next_id = 1

    def update(self, detections: list[Detection], frame_index: int) -> list[Detection]:
        """Assign track IDs to this frame's detections."""
        unmatched = list(detections)
        assigned: list[Detection] = []

        # Greedy matching, highest IoU first, restricted to the same class.
        pairs = []
        for t_idx, track in enumerate(self._tracks):
            for d_idx, det in enumerate(unmatched):
                if det.class_id != track.class_id:
                    continue
                iou = track.bbox.iou(det.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(reverse=True)

        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for _iou, t_idx, d_idx in pairs:
            if t_idx in used_tracks or d_idx in used_dets:
                continue
            used_tracks.add(t_idx)
            used_dets.add(d_idx)
            track = self._tracks[t_idx]
            det = unmatched[d_idx]
            det.track_id = track.track_id
            track.bbox = det.bbox
            track.last_frame = frame_index
            track.misses = 0
            assigned.append(det)

        for d_idx, det in enumerate(unmatched):
            if d_idx in used_dets:
                continue
            det.track_id = self._next_id
            self._tracks.append(
                _SimpleTrack(self._next_id, det.class_id, det.bbox, frame_index)
            )
            self._next_id += 1
            assigned.append(det)

        for t_idx, track in enumerate(self._tracks):
            if t_idx not in used_tracks:
                track.misses += 1
        self._tracks = [t for t in self._tracks if t.misses <= self.max_age]

        assigned.sort(key=lambda d: d.track_id or 0)
        return assigned

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1


def tracker_name_for(name: str) -> str:
    """Normalise a config tracker name to a key of ``TRACKER_YAMLS``."""
    key = str(name).strip().lower()
    if key not in TRACKER_YAMLS:
        log.warning("Unknown tracker %r; falling back to bytetrack", name)
        return "bytetrack"
    return key


def tracker_yaml_for(name: str) -> str:
    """Map a config tracker name to the *stock* Ultralytics YAML file name.

    This ignores the overrides under ``tracking:`` — use
    :func:`resolve_tracker_yaml` for the file the pipeline actually runs.
    """
    return TRACKER_YAMLS[tracker_name_for(name)]


def tracker_params(cfg: Config | None = None) -> dict[str, Any]:
    """The tracker overrides declared under ``tracking:`` in the config.

    Only the keys in :data:`TRACKER_PARAM_KEYS` are honoured. Anything else
    under ``tracking:`` is this project's own setting (``min_track_length``,
    the role assigner) and must not be forwarded into a tracker YAML, where
    Ultralytics would either ignore it silently or choke on it.
    """
    cfg = cfg or load_config("inference")
    section = cfg.section("tracking")
    params: dict[str, Any] = {}
    for key in TRACKER_PARAM_KEYS:
        value = section.get(key, _MISSING)
        if value is _MISSING:
            continue
        if key == "track_buffer":
            params[key] = int(value)
        elif key == "fuse_score":
            params[key] = bool(value)
        else:
            params[key] = float(value)
    return params


def _stock_tracker_yaml(name: str) -> Path | None:
    """Locate the tracker YAML shipped with the installed Ultralytics.

    Uses ``find_spec`` rather than importing ``ultralytics``, which would drag
    in torch — this is called from config code that runs in tests with no GPU
    and no need for either.
    """
    try:
        spec = importlib.util.find_spec("ultralytics")
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return None
    if spec is None or not spec.origin:
        return None
    candidate = Path(spec.origin).parent / "cfg" / "trackers" / TRACKER_YAMLS[name]
    return candidate if candidate.exists() else None


def resolve_tracker_yaml(cfg: Config | None = None, *, out_dir: Path | None = None) -> str:
    """Return what to pass to Ultralytics' ``track(tracker=...)``.

    With no overrides declared this is the stock file name, and Ultralytics
    resolves it itself. With overrides it is the path of a generated YAML: the
    stock file with this project's association parameters merged over it.

    The generated file is named by a hash of its own contents, so two runs with
    the same settings share one file, a changed setting produces a new one, and
    concurrent runs — the API worker and a CLI run — never write over each
    other's.
    """
    cfg = cfg or load_config("inference")
    name = tracker_name_for(cfg.get("tracking.tracker", "bytetrack"))
    overrides = tracker_params(cfg)
    if not overrides:
        return TRACKER_YAMLS[name]

    stock_path = _stock_tracker_yaml(name)
    if stock_path is not None:
        base = yaml.safe_load(stock_path.read_text(encoding="utf-8")) or {}
    else:
        log.warning(
            "No stock %s YAML found in the installed Ultralytics; "
            "generating one from this project's fallback defaults", name
        )
        base = dict(_FALLBACK_BASE[name])

    resolved = {**base, **overrides}
    # Ultralytics dispatches on this, and merging a botsort override onto a
    # bytetrack base would otherwise produce a file that lies about itself.
    resolved["tracker_type"] = name

    changed = {k: (base.get(k), v) for k, v in overrides.items() if base.get(k) != v}
    if changed:
        log.info(
            "Tracker %s: %s",
            name,
            ", ".join(f"{k} {was!r}->{now!r}" for k, (was, now) in sorted(changed.items())),
        )

    body = yaml.safe_dump(resolved, sort_keys=True)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
    target_dir = out_dir or (OUTPUTS_DIR / "trackers")
    header = "\n".join(
        (
            "# Generated by cricketvision from configs/inference.yaml (tracking:).",
            f"# Base: {stock_path if stock_path else 'built-in fallback'}",
            "# Do not edit - edit the config and re-run.",
            "",
        )
    )
    try:
        target = _write_once(target_dir, f"{name}-{digest}.yaml", header + body)
    except OSError as exc:
        # An unwritable outputs/ must not stop a video being analysed. Fall
        # back to a temp file and say so: the settings still reach the tracker,
        # they are just not left behind for anyone to inspect afterwards.
        log.warning("Could not write the tracker config to %s (%s); using a temp file",
                    target_dir, exc)
        fd, tmp_path = tempfile.mkstemp(prefix=f"{name}-{digest}-", suffix=".yaml")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(header + body)
        target = Path(tmp_path)
    return str(target)


def _write_once(directory: Path, filename: str, content: str) -> Path:
    """Write ``content`` to ``directory/filename`` unless it is already there.

    Write-then-replace, so a reader never sees a half-written file if two runs
    — a CLI run and the API worker — generate the same settings at once.
    """
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if not target.exists():
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(target)
    return target


def build_tracker_config(cfg: Config | None = None) -> dict[str, Any]:
    """Resolve tracking settings from ``configs/inference.yaml``."""
    cfg = cfg or load_config("inference")
    section = cfg.section("tracking")
    return {
        "enabled": bool(section.get("enabled", True)),
        "tracker": resolve_tracker_yaml(cfg),
        "tracker_name": tracker_name_for(section.get("tracker", "bytetrack")),
        "tracker_params": tracker_params(cfg),
        "min_track_length": int(section.get("min_track_length", 8)),
        "roles_enabled": bool(section.get("roles.enabled", True)),
        "roles_warmup": int(section.get("roles.warmup_frames", 45)),
        "roles_stability": float(section.get("roles.stability", 0.6)),
    }
