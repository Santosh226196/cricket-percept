"""Folder-per-class datasets and grouped splits for shot training."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.labels import LabelRegistry
from ..utils import write_jsonl


@dataclass
class Sample:
    """One labelled shot feature sequence."""

    matrix: np.ndarray
    shot_id: str
    family: str
    group: str = "unknown"
    video: str = "unknown"
    start_s: float = 0.0
    end_s: float = 0.0
    meta: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce the feature matrix to a finite float32 array."""
        matrix = np.nan_to_num(np.asarray(self.matrix, dtype=np.float32))
        self.matrix = matrix


class FolderPerClassDataset:
    """Load ``features_dir/<canonical-or-alias>/*.npy`` samples."""

    def __init__(self, samples: Sequence[Sample], registry: LabelRegistry) -> None:
        """Store samples and their label registry."""
        self.samples = list(samples)
        self.registry = registry

    @classmethod
    def from_dir(cls, features_dir: str | Path, registry: LabelRegistry, max_frames: int = 120) -> "FolderPerClassDataset":
        """Load all ``.npy`` clips from class-named subdirectories."""
        root = Path(features_dir)
        if not root.exists():
            raise FileNotFoundError(f"features directory not found: {root}")
        samples: List[Sample] = []
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            info = registry.resolve(folder.name)
            if info is None:
                print(f"Skipping unlabelled folder: {folder.name}")
                continue
            for path in sorted(folder.glob("*.npy")):
                matrix = np.load(path)
                if matrix.ndim == 1:
                    matrix = matrix.reshape(1, -1)
                if len(matrix) > max_frames:
                    indices = np.linspace(0, len(matrix) - 1, max_frames).astype(int)
                    matrix = matrix[indices]
                elif len(matrix) < max_frames:
                    pad = np.zeros((max_frames - len(matrix), matrix.shape[1]), dtype=np.float32)
                    matrix = np.concatenate([matrix, pad], axis=0)
                sidecar = path.with_suffix(".json")
                meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
                samples.append(Sample(
                    matrix=matrix,
                    shot_id=info.id,
                    family=info.family,
                    group=str(meta.get("group") or meta.get("batter_id") or path.stem),
                    video=str(meta.get("video") or "unknown"),
                    start_s=float(meta.get("start_s", 0.0)),
                    end_s=float(meta.get("end_s", 0.0)),
                    meta=meta,
                ))
        return cls(samples, registry)

    def __len__(self) -> int:
        """Number of loaded samples."""
        return len(self.samples)


def grouped_split(
    samples: Sequence[Sample],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """Split by ``group`` so clips from one batter/match never cross splits."""
    rng = np.random.default_rng(int(seed))
    groups = sorted({sample.group for sample in samples})
    rng.shuffle(groups)
    total = max(1, len(groups))
    n_test = max(1, int(round(total * float(test_frac)))) if total > 1 else 0
    n_val = max(1, int(round(total * float(val_frac)))) if total > 3 else 0
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])
    train = [sample for sample in samples if sample.group not in test_groups | val_groups]
    val = [sample for sample in samples if sample.group in val_groups]
    test = [sample for sample in samples if sample.group in test_groups]
    if not train and samples:
        train = [samples[0]]
    return train, val, test


def make_smoke_samples(
    registry: LabelRegistry,
    per_class: int = 2,
    frames: int = 16,
    dim: int = 126,
    seed: int = 7,
) -> List[Sample]:
    """Create tiny random samples so train/infer can be smoke-tested end to end."""
    rng = np.random.default_rng(int(seed))
    samples: List[Sample] = []
    for class_index, label in enumerate(registry.canonical[:12]):
        for item in range(max(1, int(per_class))):
            matrix = rng.normal(loc=class_index * 0.01, scale=0.05, size=(frames, dim)).astype(np.float32)
            samples.append(Sample(
                matrix=matrix,
                shot_id=label.id,
                family=label.family,
                group=f"smoke-batter-{item}",
                video=f"smoke-{class_index}.mp4",
                start_s=0.0,
                end_s=frames / 30.0,
                meta={"synthetic": True},
            ))
    return samples


def export_weak_labels(path: str | Path, rows: Sequence[dict]) -> None:
    """Write low-confidence clips to a JSONL review queue."""
    write_jsonl(path, rows)
