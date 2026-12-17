"""Dataset statistics and plots (spec section 47, Phase 2 deliverables).

Beyond a class histogram, the numbers that actually predict how hard this
dataset will be are the *box size* distributions. The cricket ball occupies a
handful of pixels; knowing its median area relative to the image tells you
before training whether 640px input can possibly resolve it, which is exactly
the hypothesis experiment E4 tests.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cricketvision.constants import CLASS_NAMES
from cricketvision.data.validate import IMAGE_SUFFIXES, read_image_size
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class DatasetStats:
    split: str
    n_images: int = 0
    n_boxes: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    images_per_class: dict[str, int] = field(default_factory=dict)
    boxes_per_image: dict[str, float] = field(default_factory=dict)
    #: Per class: normalised box area percentiles (fraction of image area).
    box_area_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    resolutions: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "n_images": self.n_images,
            "n_boxes": self.n_boxes,
            "class_counts": self.class_counts,
            "images_per_class": self.images_per_class,
            "boxes_per_image": self.boxes_per_image,
            "box_area_stats": self.box_area_stats,
            "resolutions": self.resolutions,
        }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def compute_stats(split_root: Path, split: str, *, sample_resolutions: int = 400) -> DatasetStats:
    """Compute statistics for one split directory (``.../train``)."""
    stats = DatasetStats(split=split)
    images_dir = split_root / "images"
    labels_dir = split_root / "labels"
    if not images_dir.is_dir():
        log.warning("No images directory at %s", images_dir)
        return stats

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    stats.n_images = len(images)

    class_counter: Counter[str] = Counter()
    image_class_counter: Counter[str] = Counter()
    areas: dict[str, list[float]] = defaultdict(list)
    aspect: dict[str, list[float]] = defaultdict(list)
    resolutions: Counter[str] = Counter()

    for i, image in enumerate(images):
        if i < sample_resolutions:
            size = read_image_size(image)
            if size:
                resolutions[f"{size[0]}x{size[1]}"] += 1

        label = labels_dir / f"{image.stem}.txt"
        if not label.exists():
            continue
        present: set[str] = set()
        for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cid = int(float(parts[0]))
                _, _, w, h = (float(v) for v in parts[1:])
            except (ValueError, IndexError):
                continue
            if not 0 <= cid < len(CLASS_NAMES):
                continue
            name = CLASS_NAMES[cid]
            class_counter[name] += 1
            present.add(name)
            areas[name].append(w * h)
            if h > 0:
                aspect[name].append(w / h)
        for name in present:
            image_class_counter[name] += 1

    stats.n_boxes = sum(class_counter.values())
    stats.class_counts = {c: class_counter.get(c, 0) for c in CLASS_NAMES}
    stats.images_per_class = {c: image_class_counter.get(c, 0) for c in CLASS_NAMES}
    stats.boxes_per_image = {
        c: round(class_counter.get(c, 0) / max(1, image_class_counter.get(c, 0)), 3)
        for c in CLASS_NAMES
    }
    stats.resolutions = dict(resolutions.most_common(10))

    for name in CLASS_NAMES:
        values = areas.get(name, [])
        if not values:
            stats.box_area_stats[name] = {}
            continue
        stats.box_area_stats[name] = {
            "count": len(values),
            "min_area_frac": round(min(values), 8),
            "p25_area_frac": round(_percentile(values, 0.25), 8),
            "median_area_frac": round(_percentile(values, 0.50), 8),
            "p75_area_frac": round(_percentile(values, 0.75), 8),
            "max_area_frac": round(max(values), 8),
            # Side length of the box if it were square, at a 640px input --
            # the intuitive form of "can the model even see this object".
            "median_side_px_at_640": round((_percentile(values, 0.50) ** 0.5) * 640, 2),
            "median_aspect": round(_percentile(aspect.get(name, [1.0]), 0.5), 3),
        }

    log.info("%s: %d images, %d boxes", split, stats.n_images, stats.n_boxes)
    return stats


def compute_all_splits(dataset_root: Path) -> dict[str, DatasetStats]:
    out: dict[str, DatasetStats] = {}
    for split in ("train", "val", "test"):
        split_root = dataset_root / split
        if split_root.is_dir():
            out[split] = compute_stats(split_root, split)
    return out


def save_stats(stats: dict[str, DatasetStats], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "dataset_stats.json"
    payload = {
        "splits": {k: v.to_dict() for k, v in stats.items()},
        "totals": {
            "images": sum(s.n_images for s in stats.values()),
            "boxes": sum(s.n_boxes for s in stats.values()),
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Wrote dataset statistics -> %s", path)
    return path


def plot_stats(stats: dict[str, DatasetStats], out_dir: Path) -> list[Path]:
    """Class-distribution and box-size plots for the Phase 2 report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # --- class distribution per split ---------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5))
    splits = list(stats)
    x = np.arange(len(CLASS_NAMES))
    width = 0.8 / max(1, len(splits))
    for i, split in enumerate(splits):
        counts = [stats[split].class_counts.get(c, 0) for c in CLASS_NAMES]
        ax.bar(x + i * width - 0.4 + width / 2, counts, width, label=split)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_NAMES])
    ax.set_ylabel("Bounding boxes")
    ax.set_title("Class distribution by split")
    ax.set_yscale("symlog")  # ball dominates; log keeps rare classes visible
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "class_distribution.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    # --- median object size --------------------------------------------------
    train = stats.get("train")
    if train:
        sizes = [
            train.box_area_stats.get(c, {}).get("median_side_px_at_640", 0.0)
            for c in CLASS_NAMES
        ]
        fig, ax = plt.subplots(figsize=(11, 4.5))
        bars = ax.bar(CLASS_NAMES, sizes, color="#3b82f6")
        # 32px is the COCO small-object threshold: anything below it is where
        # detectors structurally struggle, which is the ball's whole problem.
        ax.axhline(32, ls="--", c="#ef4444", lw=1.2,
                   label="32 px — COCO 'small object' threshold")
        for bar, value in zip(bars, sizes, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.0f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Median object size (px @ 640 input)")
        ax.set_title("Median object size — why the ball is the hard class")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "object_sizes.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path)

    log.info("Wrote %d dataset plots -> %s", len(written), out_dir)
    return written
