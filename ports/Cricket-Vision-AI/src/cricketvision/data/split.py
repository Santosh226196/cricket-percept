"""Train/val/test splitting (spec section 9.6).

70/20/10, with two properties that matter more than the exact ratio:

* **The test set stays unseen.** The split is deterministic given a seed and is
  written once; nothing downstream re-splits.
* **Near-duplicate images do not straddle the boundary.** Detection datasets
  are frequently built by sampling consecutive video frames, so a naive random
  split puts near-identical images in both train and test and inflates the
  reported mAP. We group by perceptual hash *and* by source-video stem before
  splitting, and assign whole groups.

The split is also stratified: each split gets a proportional share of the
images containing each class, which matters because ``umpire`` and
``wicket_keeper`` appear in only a few hundred images.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cricketvision.constants import CLASS_NAMES
from cricketvision.data.validate import IMAGE_SUFFIXES, perceptual_hash
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

SPLIT_NAMES = ("train", "val", "test")


@dataclass
class SplitResult:
    counts: dict[str, int]
    class_counts: dict[str, dict[str, int]]
    n_groups: int
    yaml_path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts,
            "class_counts": self.class_counts,
            "n_groups": self.n_groups,
            "yaml": str(self.yaml_path),
        }


def _group_key(image: Path, phash_cache: dict[Path, str | None]) -> str:
    """Group near-identical images so they cannot span the train/test boundary.

    Primary signal is the perceptual hash prefix (catches re-encoded copies and
    adjacent video frames); the fallback is the filename stem with any trailing
    frame counter stripped.
    """
    ph = phash_cache.get(image)
    if ph is None:
        ph = perceptual_hash(image)
        phash_cache[image] = ph
    if ph:
        # A 48-bit prefix of the dHash: tight enough to avoid collapsing
        # genuinely different scenes, loose enough to catch re-encodes.
        return f"ph:{ph[:48]}"
    stem = image.stem
    trimmed = stem.rstrip("0123456789_-")
    return f"stem:{trimmed or stem}"


def _labels_for(image: Path, labels_dir: Path) -> set[str]:
    label = labels_dir / f"{image.stem}.txt"
    if not label.exists():
        return set()
    classes: set[str] = set()
    for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if parts:
            try:
                classes.add(CLASS_NAMES[int(float(parts[0]))])
            except (ValueError, IndexError):
                continue
    return classes


def split_pool(
    pool_root: Path,
    output_root: Path,
    *,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    move: bool = False,
    group_duplicates: bool = True,
) -> SplitResult:
    """Split a flat image/label pool into ``train/``, ``val/`` and ``test/``."""
    ratios = ratios or {"train": 0.70, "val": 0.20, "test": 0.10}
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    images_dir = pool_root / "images"
    labels_dir = pool_root / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"No images directory in pool: {images_dir}")

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"Pool at {pool_root} contains no images")

    # --- group ---------------------------------------------------------------
    phash_cache: dict[Path, str | None] = {}
    groups: dict[str, list[Path]] = defaultdict(list)
    if group_duplicates:
        for image in images:
            groups[_group_key(image, phash_cache)].append(image)
    else:
        for image in images:
            groups[image.stem].append(image)

    #: The rarest class in a group drives its stratification bucket, so the
    #: scarce classes get spread across splits instead of clustering.
    global_counts: Counter[str] = Counter()
    group_classes: dict[str, set[str]] = {}
    for key, members in groups.items():
        classes: set[str] = set()
        for image in members:
            classes |= _labels_for(image, labels_dir)
        group_classes[key] = classes
        global_counts.update(classes)

    def rarity_bucket(key: str) -> str:
        classes = group_classes[key]
        if not classes:
            return "__empty__"
        return min(classes, key=lambda c: (global_counts[c], c))

    buckets: dict[str, list[str]] = defaultdict(list)
    for key in groups:
        buckets[rarity_bucket(key)].append(key)

    # --- assign --------------------------------------------------------------
    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for bucket_keys in buckets.values():
        bucket_keys.sort()  # deterministic before shuffling
        rng.shuffle(bucket_keys)
        n = len(bucket_keys)
        n_train = int(round(n * ratios["train"]))
        n_val = int(round(n * ratios["val"]))
        # Give the remainder to test only if it would otherwise be empty for a
        # bucket that has enough groups to spare one.
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        for i, key in enumerate(bucket_keys):
            if i < n_train:
                assignment[key] = "train"
            elif i < n_train + n_val:
                assignment[key] = "val"
            else:
                assignment[key] = "test"

    # --- write ---------------------------------------------------------------
    if output_root.exists():
        shutil.rmtree(output_root)
    for split in SPLIT_NAMES:
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[str]] = {s: Counter() for s in SPLIT_NAMES}
    transfer = shutil.move if move else shutil.copy2

    for key, members in groups.items():
        split = assignment[key]
        for image in members:
            transfer(str(image), str(output_root / split / "images" / image.name))
            label = labels_dir / f"{image.stem}.txt"
            dest_label = output_root / split / "labels" / f"{image.stem}.txt"
            if label.exists():
                transfer(str(label), str(dest_label))
            else:
                dest_label.write_text("", encoding="utf-8")
            counts[split] += 1
            for cls in _labels_for(
                output_root / split / "images" / image.name,
                output_root / split / "labels",
            ):
                class_counts[split][cls] += 1

    yaml_path = write_dataset_yaml(output_root)

    result = SplitResult(
        counts=dict(counts),
        class_counts={s: dict(c.most_common()) for s, c in class_counts.items()},
        n_groups=len(groups),
        yaml_path=yaml_path,
    )
    (output_root / "split_manifest.json").write_text(
        json.dumps(
            {
                **result.to_dict(),
                "seed": seed,
                "ratios": ratios,
                "grouped_duplicates": group_duplicates,
                "assignment_sample": dict(list(assignment.items())[:50]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    log.info(
        "Split %d images from %d groups -> train %d / val %d / test %d",
        sum(counts.values()), len(groups),
        counts["train"], counts["val"], counts["test"],
    )
    _warn_on_empty_test_classes(class_counts["test"])
    return result


def write_dataset_yaml(root: Path, name: str = "cricket.yaml") -> Path:
    """Write the Ultralytics dataset YAML (spec section 12)."""
    payload = {
        "path": str(root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    path = root / name
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Generated by cricketvision.data.split — do not edit by hand.\n")
        yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)
    log.info("Wrote dataset config -> %s", path)
    return path


def _warn_on_empty_test_classes(test_counts: Counter[str]) -> None:
    missing = [c for c in CLASS_NAMES if test_counts.get(c, 0) == 0]
    if missing:
        log.warning(
            "These classes have no images in the test split: %s. Their test-set "
            "metrics will be undefined; report them as N/A rather than 0.",
            missing,
        )
