"""Cricket shot video dataset (spec sections 27, 28).

The ``rokmr/cricket-shot`` dataset ships as a single webdataset tarball of
~1,750 clips across 10 shot classes. This module turns that into a clean,
indexed, split video-classification dataset and a PyTorch ``Dataset`` that
yields ``(clip_tensor, label)`` where ``clip_tensor`` is ``(C, T, H, W)``.

Design decisions worth stating:

* **Clips are decoded on the fly, not pre-extracted to frames.** 1,750 clips
  expanded to JPEGs would be tens of gigabytes; decoding 16 frames from an
  already-short clip is fast enough to keep the GPU fed with 4 workers.
* **A frame cache is kept per clip.** Random temporal crops re-read the same
  file across epochs, so a small LRU cache of decoded frames removes most of
  the decode cost after the first epoch.
* **The split is by clip, stratified by class, and deterministic.** The same
  seed always yields the same test set, which is the only way the reported
  accuracy means anything across runs.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cricketvision.config import Config, load_config, resolve_path
from cricketvision.constants import RAW_DIR, SHOT_CLASSES
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

#: The published archive was built on macOS, so it carries an AppleDouble
#: sidecar (``._clip.mp4``) beside every real clip plus ``.DS_Store`` files.
#: These have video extensions but are 4 KB of metadata, and counting them
#: silently doubles the apparent dataset size.
_JUNK_PREFIXES = ("._",)
_JUNK_NAMES = {".DS_Store"}

#: Split directory names as they appear in the published archive.
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


def is_real_clip(path: Path) -> bool:
    """True for an actual video file, not a macOS metadata sidecar."""
    if path.name in _JUNK_NAMES or path.name.startswith(_JUNK_PREFIXES):
        return False
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        return False
    # AppleDouble sidecars are tiny; a real clip never is.
    try:
        return path.stat().st_size > 8192
    except OSError:
        return False


def iter_clips(root: Path) -> list[Path]:
    """Every genuine video clip under ``root``, sorted for reproducibility."""
    return sorted(p for p in root.rglob("*") if p.is_file() and is_real_clip(p))


def detect_existing_split(path: Path) -> str | None:
    """Return the split a clip belongs to, if it sits under a split directory.

    The published dataset ships its own ``train/val/test`` division. Honouring
    it matters: re-splitting would put clips the authors held out into our
    training set, so our test accuracy would no longer be comparable to any
    number published against this dataset.
    """
    for part in path.parts:
        split = _SPLIT_ALIASES.get(part.strip().lower())
        if split:
            return split
    return None


@dataclass
class ClipRecord:
    """One labelled shot clip."""

    path: Path
    label: str
    label_id: int
    split: str
    n_frames: int = 0
    fps: float = 0.0
    duration: float = 0.0

    def to_row(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "label": self.label,
            "label_id": self.label_id,
            "split": self.split,
            "n_frames": self.n_frames,
            "fps": round(self.fps, 3),
            "duration": round(self.duration, 3),
        }


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------


def _label_from_path(path: Path, classes: list[str]) -> str | None:
    """Infer the class from a clip's path.

    The archive nests clips under per-class directories, but webdataset
    exports sometimes flatten that into the filename instead, so both layouts
    are handled. Longest match wins so ``square_cut`` is not swallowed by
    ``cut``.
    """
    haystacks = [p.lower() for p in path.parts] + [path.stem.lower()]
    matches = [
        cls
        for cls in classes
        if any(cls in h or cls.replace("_", "") in h.replace("_", "") for h in haystacks)
    ]
    if not matches:
        return None
    return max(matches, key=len)


def build_index(
    source_root: Path,
    output_root: Path,
    *,
    classes: list[str] | None = None,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    copy_files: bool = False,
    probe_metadata: bool = True,
) -> list[ClipRecord]:
    """Index every clip under ``source_root`` and assign deterministic splits."""
    classes = classes or SHOT_CLASSES
    ratios = ratios or {"train": 0.72, "val": 0.14, "test": 0.14}

    clips = iter_clips(source_root)
    if not clips:
        raise FileNotFoundError(
            f"No video clips found under {source_root}. Extract the dataset archive first:\n"
            f"  python scripts/prepare_shot_dataset.py"
        )
    log.info("Found %d clip(s) under %s", len(clips), source_root)

    by_class: dict[str, list[Path]] = defaultdict(list)
    unlabelled: list[Path] = []
    for clip in clips:
        label = _label_from_path(clip, classes)
        if label is None:
            unlabelled.append(clip)
        else:
            by_class[label].append(clip)

    if unlabelled:
        log.warning(
            "%d clip(s) could not be assigned a class from their path and were "
            "skipped (e.g. %s)", len(unlabelled), unlabelled[0].name,
        )

    # Prefer the dataset's own split when it has one. Re-splitting would leak
    # the authors' held-out clips into training and make our test accuracy
    # incomparable to anything published against this dataset.
    existing = {c: detect_existing_split(c) for c in clips}
    n_with_split = sum(1 for v in existing.values() if v)
    use_existing = n_with_split >= 0.95 * len(clips)
    if use_existing:
        log.info(
            "Using the dataset's own train/val/test split (%d/%d clips carry one)",
            n_with_split, len(clips),
        )
    else:
        log.info(
            "No usable published split (%d/%d clips); creating a deterministic "
            "stratified split with seed %d", n_with_split, len(clips), seed,
        )

    records: list[ClipRecord] = []
    rng = random.Random(seed)
    for label in classes:
        members = sorted(by_class.get(label, []))
        if not members:
            log.warning("Class %r has no clips", label)
            continue
        label_id = classes.index(label)

        if use_existing:
            for path in members:
                records.append(
                    ClipRecord(
                        path=path,
                        label=label,
                        label_id=label_id,
                        split=existing[path] or "train",
                    )
                )
            continue

        rng.shuffle(members)
        n = len(members)
        n_train = int(round(n * ratios["train"]))
        n_val = int(round(n * ratios["val"]))
        # Guarantee at least one clip in val and test when the class is tiny;
        # an empty split makes the confusion matrix silently misleading.
        if n >= 3:
            n_train = min(n_train, n - 2)
            n_val = max(1, min(n_val, n - n_train - 1))
        for i, path in enumerate(members):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            records.append(ClipRecord(path=path, label=label, label_id=label_id, split=split))

    if probe_metadata:
        _probe(records)

    if copy_files:
        records = _copy_into_split_dirs(records, output_root)

    write_index(records, output_root / "index.csv")
    _write_summary(records, output_root / "dataset_summary.json", classes)
    return records


def _probe(records: list[ClipRecord]) -> None:
    """Read frame count / fps / duration for each clip."""
    import cv2

    unreadable = 0
    for record in records:
        cap = cv2.VideoCapture(str(record.path))
        if not cap.isOpened():
            unreadable += 1
            cap.release()
            continue
        record.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        record.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        record.duration = record.n_frames / record.fps if record.fps else 0.0
        cap.release()
    if unreadable:
        log.warning("%d clip(s) could not be opened by OpenCV", unreadable)


def _copy_into_split_dirs(records: list[ClipRecord], output_root: Path) -> list[ClipRecord]:
    """Materialise ``<root>/<split>/<class>/clip.mp4`` for easy inspection."""
    updated: list[ClipRecord] = []
    for record in records:
        target_dir = output_root / record.split / record.label
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / record.path.name
        if not target.exists():
            shutil.copy2(record.path, target)
        record.path = target
        updated.append(record)
    log.info("Copied %d clip(s) into split directories under %s", len(updated), output_root)
    return updated


def write_index(records: list[ClipRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "label", "label_id", "split", "n_frames", "fps", "duration"]
        )
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())
    log.info("Wrote clip index (%d rows) -> %s", len(records), path)
    return path


def read_index(path: Path) -> list[ClipRecord]:
    records: list[ClipRecord] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            records.append(
                ClipRecord(
                    path=Path(row["path"]),
                    label=row["label"],
                    label_id=int(row["label_id"]),
                    split=row["split"],
                    n_frames=int(row.get("n_frames") or 0),
                    fps=float(row.get("fps") or 0.0),
                    duration=float(row.get("duration") or 0.0),
                )
            )
    return records


def _write_summary(records: list[ClipRecord], path: Path, classes: list[str]) -> None:
    per_split: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    for record in records:
        per_split[record.split][record.label] += 1

    durations = [r.duration for r in records if r.duration > 0]
    summary = {
        "n_clips": len(records),
        "classes": classes,
        "splits": {s: sum(c.values()) for s, c in per_split.items()},
        "class_counts": {s: dict(c) for s, c in per_split.items()},
        "duration_s": {
            "mean": round(sum(durations) / len(durations), 2) if durations else 0.0,
            "min": round(min(durations), 2) if durations else 0.0,
            "max": round(max(durations), 2) if durations else 0.0,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(
        "Shot dataset: %d clips — train %d / val %d / test %d",
        len(records), summary["splits"]["train"], summary["splits"]["val"],
        summary["splits"]["test"],
    )


# ---------------------------------------------------------------------------
# Torch dataset
# ---------------------------------------------------------------------------


class _FrameCache:
    """Tiny LRU cache of decoded clips, keyed by path."""

    def __init__(self, capacity: int = 64):
        self.capacity = capacity
        self._store: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value) -> None:
        if self.capacity <= 0:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)


def decode_clip(path: Path, max_frames: int = 64):
    """Decode a clip to a list of BGR frames, uniformly sampled if long."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > max_frames > 0:
        # Uniform sampling over the whole clip: the shot may occur anywhere.
        indices = {int(round(i * (total - 1) / (max_frames - 1))) for i in range(max_frames)}
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in indices:
                frames.append(frame)
            index += 1
    else:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    cap.release()
    return frames


def sample_indices(n_available: int, clip_len: int, stride: int, mode: str, rng: random.Random) -> list[int]:
    """Choose ``clip_len`` frame indices with the given temporal stride.

    Short clips are handled by repeating the last frame rather than by
    resampling, which keeps the motion timing intact instead of stretching it.
    """
    span = clip_len * stride
    if n_available <= 0:
        return [0] * clip_len
    if n_available < span:
        base = list(range(0, n_available, max(1, stride)))
        while len(base) < clip_len:
            base.append(n_available - 1)
        return base[:clip_len]

    # Random start for training (temporal jitter as augmentation); centre crop
    # for validation and inference, so an evaluation is reproducible.
    max_start = n_available - span
    start = rng.randint(0, max_start) if mode == "random" else max_start // 2
    return [start + i * stride for i in range(clip_len)]


class CricketShotDataset:
    """PyTorch dataset of cricket shot clips.

    Implemented without importing torch at module import time, so the rest of
    the package (and the API) can be used on a machine without torch installed.
    """

    def __init__(
        self,
        records: list[ClipRecord],
        *,
        clip_len: int = 16,
        frame_stride: int = 2,
        imgsz: int = 224,
        train: bool = False,
        augment: dict[str, Any] | None = None,
        normalise: dict[str, list[float]] | None = None,
        cache_size: int = 32,
        seed: int = 42,
    ):
        self.records = records
        self.clip_len = clip_len
        self.frame_stride = frame_stride
        self.imgsz = imgsz
        self.train = train
        self.augment = augment or {}
        norm = normalise or {}
        self.mean = norm.get("mean", [0.43216, 0.394666, 0.37645])
        self.std = norm.get("std", [0.22803, 0.22145, 0.216989])
        self._cache = _FrameCache(cache_size)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        import numpy as np
        import torch

        record = self.records[index]
        frames = self._cache.get(str(record.path))
        if frames is None:
            frames = decode_clip(record.path, max_frames=96)
            self._cache.put(str(record.path), frames)

        if not frames:
            # A clip that will not decode must not kill the epoch; return a
            # black clip and let its (rare) contribution wash out.
            log.warning("Clip failed to decode, substituting blank: %s", record.path)
            tensor = torch.zeros(3, self.clip_len, self.imgsz, self.imgsz)
            return tensor, record.label_id

        mode = "random" if self.train else "center"
        indices = sample_indices(len(frames), self.clip_len, self.frame_stride, mode, self._rng)
        clip = [frames[min(i, len(frames) - 1)] for i in indices]
        clip = self._transform(clip)

        array = np.stack(clip).astype(np.float32) / 255.0  # (T, H, W, C) in RGB
        array = (array - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        # (T, H, W, C) -> (C, T, H, W), the layout torchvision video models want.
        tensor = torch.from_numpy(array).permute(3, 0, 1, 2).contiguous()
        return tensor, record.label_id

    def _transform(self, clip: list) -> list:
        """Apply spatial augmentation *consistently across the whole clip*.

        Per-frame random transforms would destroy the temporal coherence the
        model relies on, so every parameter is drawn once per clip.
        """
        import cv2

        size = self.imgsz
        flip = self.train and self._rng.random() < float(self.augment.get("horizontal_flip", 0.0))

        crop_scale = 1.0
        if self.train and "random_resized_crop" in self.augment:
            lo, hi = self.augment["random_resized_crop"]
            crop_scale = self._rng.uniform(float(lo), float(hi))

        jitter = self.augment.get("colour_jitter") if self.train else None
        brightness = contrast = 1.0
        if jitter:
            brightness = 1.0 + self._rng.uniform(-1, 1) * float(jitter.get("brightness", 0))
            contrast = 1.0 + self._rng.uniform(-1, 1) * float(jitter.get("contrast", 0))

        out = []
        crop_offset: tuple[int, int] | None = None
        for frame in clip:
            h, w = frame.shape[:2]
            if crop_scale < 1.0:
                ch, cw = int(h * crop_scale), int(w * crop_scale)
                if crop_offset is None:
                    crop_offset = (
                        self._rng.randint(0, max(0, h - ch)),
                        self._rng.randint(0, max(0, w - cw)),
                    )
                y0, x0 = crop_offset
                frame = frame[y0 : y0 + ch, x0 : x0 + cw]

            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
            if flip:
                frame = cv2.flip(frame, 1)
            if jitter:
                frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=(brightness - 1.0) * 60)
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return out

    def class_weights(self, n_classes: int) -> list[float]:
        """Inverse-frequency weights for a class-balanced sampler or loss."""
        counts = Counter(r.label_id for r in self.records)
        total = len(self.records)
        return [
            total / (n_classes * counts[i]) if counts.get(i) else 0.0 for i in range(n_classes)
        ]


def load_datasets(cfg: Config | None = None) -> dict[str, CricketShotDataset]:
    """Build train/val/test datasets from the config."""
    cfg = cfg or load_config("shots")
    dataset_cfg = cfg.section("dataset")
    index_path = resolve_path(dataset_cfg.get("index", "datasets/shots/index.csv"))
    if index_path is None or not index_path.exists():
        raise FileNotFoundError(
            f"Shot dataset index not found at {index_path}. Build it with:\n"
            f"  python scripts/prepare_shot_dataset.py"
        )

    records = read_index(index_path)
    aug = cfg.section("augmentation.train").to_dict()
    normalise = cfg.section("augmentation.normalise").to_dict()

    common = {
        "clip_len": int(dataset_cfg.get("clip_len", 16)),
        "frame_stride": int(dataset_cfg.get("frame_stride", 2)),
        "imgsz": int(dataset_cfg.get("imgsz", 224)),
        "normalise": normalise,
        "seed": int(dataset_cfg.get("seed", 42)),
    }
    return {
        split: CricketShotDataset(
            [r for r in records if r.split == split],
            train=(split == "train"),
            augment=aug if split == "train" else None,
            **common,
        )
        for split in ("train", "val", "test")
    }


def default_source_root() -> Path:
    """Where the extracted clips are expected to live."""
    return RAW_DIR / "shots" / "extracted"
