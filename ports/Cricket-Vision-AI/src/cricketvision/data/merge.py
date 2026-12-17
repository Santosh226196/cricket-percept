"""Merge heterogeneous source datasets into one unified YOLO dataset
(spec sections 8, 9.3, 9.4, 12).

The spec's warning is the design constraint here: *"We should not blindly merge
datasets."* So the merge is explicit about every transformation it applies.

For each source dataset we:

1. read its own ``data.yaml`` to learn its class names,
2. map those names onto the unified ontology (dropping e.g. ``scorecard``),
3. rewrite every label file with remapped class IDs,
4. copy the image under a namespaced filename (``fast_nuces__000123.jpg``) so
   two datasets containing ``0001.jpg`` cannot collide,
5. skip images whose boxes were all dropped, unless negatives are requested.

The result is a flat pool of image/label pairs in ``data/processed/pool/``,
which ``split.py`` then divides into train/val/test.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cricketvision.constants import CLASS_NAMES
from cricketvision.data.ontology import Ontology
from cricketvision.data.validate import (
    IMAGE_SUFFIXES,
    iter_images,
    label_path_for,
    parse_label_file,
)
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class SourceStats:
    key: str
    images_in: int = 0
    images_out: int = 0
    boxes_in: int = 0
    boxes_out: int = 0
    boxes_dropped_class: int = 0
    boxes_dropped_tiny: int = 0
    images_skipped_empty: int = 0
    unmapped_classes: dict[int, str] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "images_in": self.images_in,
            "images_out": self.images_out,
            "boxes_in": self.boxes_in,
            "boxes_out": self.boxes_out,
            "boxes_dropped_class": self.boxes_dropped_class,
            "boxes_dropped_tiny": self.boxes_dropped_tiny,
            "images_skipped_empty": self.images_skipped_empty,
            "unmapped_classes": self.unmapped_classes,
            "class_counts": self.class_counts,
        }


def read_source_classes(root: Path) -> list[str]:
    """Read the class-name list from a source dataset's YAML.

    Roboflow exports a ``data.yaml`` with ``names:`` as either a list or a
    dict; both forms are handled. Falls back to ``classes.txt`` and finally to
    inferring the class count from the label files themselves.
    """
    for candidate in ("data.yaml", "data.yml", "dataset.yaml"):
        path = root / candidate
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        names = data.get("names")
        if isinstance(names, list):
            return [str(n) for n in names]
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]

    classes_txt = root / "classes.txt"
    if classes_txt.exists():
        return [
            line.strip()
            for line in classes_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Last resort: derive the class count from the labels so the caller at
    # least gets a mappable (if unnamed) list rather than a crash.
    max_id = -1
    for label in root.rglob("*.txt"):
        if "labels" not in label.parts:
            continue
        for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if parts:
                try:
                    max_id = max(max_id, int(float(parts[0])))
                except ValueError:
                    continue
    if max_id >= 0:
        log.warning("No class names found in %s; inferring %d unnamed classes",
                    root, max_id + 1)
        return [f"class_{i}" for i in range(max_id + 1)]

    raise FileNotFoundError(f"Could not determine class names for dataset at {root}")


def merge_source(
    key: str,
    root: Path,
    out_images: Path,
    out_labels: Path,
    ontology: Ontology,
    *,
    keep_negatives: bool = False,
    min_box_norm_area: float = 1e-6,
) -> SourceStats:
    """Remap and copy one source dataset into the unified pool."""
    stats = SourceStats(key=key)
    source_classes = read_source_classes(root)
    mapping = ontology.map_dataset(source_classes)

    log.info("Mapping %s (%d source classes):\n%s", key, len(source_classes),
             mapping.describe())
    if mapping.unknown:
        stats.unmapped_classes = dict(mapping.unknown)
        log.warning(
            "%s has %d unmapped class(es): %s. Their boxes will be dropped. Add "
            "aliases to configs/detection.yaml if they belong in the ontology.",
            key, len(mapping.unknown), list(mapping.unknown.values()),
        )

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    counter: Counter[str] = Counter()
    images = iter_images(root)
    stats.images_in = len(images)

    for index, image in enumerate(images):
        label = label_path_for(image)
        if not label.exists():
            continue

        rows, _issues = parse_label_file(label, len(source_classes), image.name)
        stats.boxes_in += len(rows)

        mapped_rows: list[tuple[int, float, float, float, float]] = []
        for cls, cx, cy, w, h in rows:
            unified = mapping.index_map.get(cls)
            if unified is None:
                stats.boxes_dropped_class += 1
                continue
            # A box that is a few pixels across in normalised terms is almost
            # always annotation noise, not a genuinely tiny ball.
            if w * h < min_box_norm_area:
                stats.boxes_dropped_tiny += 1
                continue
            mapped_rows.append((unified, cx, cy, w, h))
            counter[CLASS_NAMES[unified]] += 1

        if not mapped_rows and not keep_negatives:
            stats.images_skipped_empty += 1
            continue

        # Namespace the filename so identically-named images from different
        # datasets cannot overwrite each other in the flat pool.
        stem = f"{key}__{index:06d}_{image.stem}"[:120]
        suffix = image.suffix.lower() if image.suffix.lower() in IMAGE_SUFFIXES else ".jpg"
        shutil.copy2(image, out_images / f"{stem}{suffix}")
        (out_labels / f"{stem}.txt").write_text(
            "\n".join(
                f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls, cx, cy, w, h in mapped_rows
            )
            + "\n",
            encoding="utf-8",
        )
        stats.images_out += 1
        stats.boxes_out += len(mapped_rows)

    stats.class_counts = dict(counter.most_common())
    log.info(
        "%s: %d/%d images kept, %d/%d boxes kept (%d dropped by class, %d too small)",
        key, stats.images_out, stats.images_in, stats.boxes_out, stats.boxes_in,
        stats.boxes_dropped_class, stats.boxes_dropped_tiny,
    )
    return stats


def merge_datasets(
    sources: dict[str, Path],
    output_root: Path,
    ontology: Ontology,
    *,
    keep_negatives: bool = False,
    overwrite: bool = True,
) -> dict[str, SourceStats]:
    """Merge every source into ``output_root`` as a flat images/labels pool."""
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    out_images = output_root / "images"
    out_labels = output_root / "labels"

    all_stats: dict[str, SourceStats] = {}
    for key, root in sources.items():
        all_stats[key] = merge_source(
            key, root, out_images, out_labels, ontology, keep_negatives=keep_negatives
        )

    totals: Counter[str] = Counter()
    for stats in all_stats.values():
        totals.update(stats.class_counts)

    manifest = {
        "unified_classes": CLASS_NAMES,
        "sources": {k: v.to_dict() for k, v in all_stats.items()},
        "totals": {
            "images": sum(s.images_out for s in all_stats.values()),
            "boxes": sum(s.boxes_out for s in all_stats.values()),
            "class_counts": dict(totals.most_common()),
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    log.info(
        "Merged pool: %d images, %d boxes across %d source dataset(s)",
        manifest["totals"]["images"], manifest["totals"]["boxes"], len(all_stats),
    )
    _warn_on_imbalance(totals)
    return all_stats


def _warn_on_imbalance(totals: Counter[str]) -> None:
    """Flag classes that are so rare the detector will effectively ignore them.

    Worth surfacing early: the secondary dataset is ~10x smaller than the
    primary one, so ``umpire`` and ``wicket_keeper`` are structurally rare and
    their per-class recall should be read with that in mind (spec section 16).
    """
    if not totals:
        return
    largest = max(totals.values())
    for name in CLASS_NAMES:
        count = totals.get(name, 0)
        if count == 0:
            log.warning("Class %r has NO instances in the merged pool", name)
        elif count < max(25, largest * 0.02):
            log.warning(
                "Class %r is rare (%d instances vs %d for the largest class); "
                "expect low recall and interpret its metrics accordingly",
                name, count, largest,
            )
