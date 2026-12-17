"""Annotation validation (spec section 9.2).

Checks every image/label pair for the failure modes that quietly ruin a
detection dataset:

* label file with no image, or image with no label file
* corrupted / unreadable images
* duplicate images (byte-identical and near-identical via a perceptual hash)
* malformed label lines (wrong field count, non-numeric values)
* out-of-range normalised coordinates
* degenerate boxes (zero or negative width/height)
* class IDs outside the dataset's declared range

Problems are *reported*, and only obviously-invalid rows are dropped. The spec
is explicit that we document data problems rather than hide them, so the
validator returns a structured report that the preparation script writes to
``outputs/dataset/validation_report.json``.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

#: Coordinates may sit a hair outside [0, 1] because of float rounding in the
#: exporting tool. Anything within this tolerance is clamped; anything beyond
#: it is treated as a genuine annotation error.
COORD_TOLERANCE = 1e-3


@dataclass
class LabelIssue:
    image: str
    line_no: int
    kind: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "line": self.line_no,
            "kind": self.kind,
            "detail": self.detail,
        }


@dataclass
class ValidationReport:
    dataset: str
    n_images: int = 0
    n_labels: int = 0
    n_boxes: int = 0
    n_boxes_dropped: int = 0
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    corrupt_images: list[str] = field(default_factory=list)
    duplicate_groups: list[list[str]] = field(default_factory=list)
    empty_labels: list[str] = field(default_factory=list)
    issues: list[LabelIssue] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)

    @property
    def n_duplicates(self) -> int:
        # Every group of k identical images contributes k-1 redundant copies.
        return sum(len(group) - 1 for group in self.duplicate_groups)

    @property
    def clean(self) -> bool:
        return not (self.corrupt_images or self.issues or self.orphan_labels)

    def summary(self) -> str:
        return (
            f"{self.dataset}: {self.n_images} images, {self.n_boxes} boxes, "
            f"{len(self.missing_labels)} missing labels, "
            f"{len(self.empty_labels)} empty labels, "
            f"{len(self.corrupt_images)} corrupt, "
            f"{self.n_duplicates} duplicates, "
            f"{len(self.issues)} annotation issues, "
            f"{self.n_boxes_dropped} boxes dropped"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "n_images": self.n_images,
            "n_labels": self.n_labels,
            "n_boxes": self.n_boxes,
            "n_boxes_dropped": self.n_boxes_dropped,
            "n_duplicates": self.n_duplicates,
            "clean": self.clean,
            "missing_labels": self.missing_labels[:200],
            "orphan_labels": self.orphan_labels[:200],
            "corrupt_images": self.corrupt_images,
            "empty_labels": self.empty_labels[:200],
            "duplicate_groups": self.duplicate_groups[:100],
            "class_counts": self.class_counts,
            "issues": [i.to_dict() for i in self.issues[:500]],
            "issues_truncated": max(0, len(self.issues) - 500),
        }


def label_path_for(image: Path) -> Path:
    """YOLO convention: ``.../images/x.jpg`` -> ``.../labels/x.txt``."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    else:
        # No `images` component: fall back to a sibling `labels` directory.
        return image.parent / "labels" / f"{image.stem}.txt"
    return Path(*parts).with_suffix(".txt")


def iter_images(root: Path) -> list[Path]:
    """All image files under ``root``, sorted for reproducibility."""
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: Path, size: int = 8) -> str | None:
    """A cheap dHash: catches re-encoded / resized copies that a byte hash misses.

    Returns None if the image cannot be read (the caller records it as corrupt).
    """
    try:
        import cv2
        import numpy as np

        data = np.fromfile(str(path), dtype=np.uint8)  # handles non-ASCII paths
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
        diff = small[:, 1:] > small[:, :-1]
        bits = diff.flatten()
        return "".join("1" if b else "0" for b in bits)
    except Exception:  # noqa: BLE001 - hashing is best-effort
        return None


def read_image_size(path: Path) -> tuple[int, int] | None:
    try:
        import cv2
        import numpy as np

        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        return w, h
    except Exception:  # noqa: BLE001
        return None


def parse_label_file(
    path: Path, n_classes: int, image_name: str
) -> tuple[list[tuple[int, float, float, float, float]], list[LabelIssue]]:
    """Parse one YOLO label file, returning valid rows and any issues found."""
    rows: list[tuple[int, float, float, float, float]] = []
    issues: list[LabelIssue] = []

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        issues.append(LabelIssue(image_name, 0, "unreadable_label", str(exc)))
        return rows, issues

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        # Segmentation exports have (cls, x1,y1, x2,y2, ...) polygons; we accept
        # only the 5-field detection form and report anything else.
        if len(parts) != 5:
            issues.append(
                LabelIssue(
                    image_name,
                    line_no,
                    "bad_field_count",
                    f"expected 5 fields, found {len(parts)}: {line[:80]!r}",
                )
            )
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            issues.append(
                LabelIssue(image_name, line_no, "non_numeric", f"{line[:80]!r}")
            )
            continue

        if cls < 0 or cls >= n_classes:
            issues.append(
                LabelIssue(
                    image_name,
                    line_no,
                    "class_out_of_range",
                    f"class {cls} not in [0, {n_classes - 1}]",
                )
            )
            continue

        if w <= 0 or h <= 0:
            issues.append(
                LabelIssue(
                    image_name, line_no, "degenerate_box", f"w={w:.5f} h={h:.5f}"
                )
            )
            continue

        out_of_range = any(
            v < -COORD_TOLERANCE or v > 1 + COORD_TOLERANCE for v in (cx, cy, w, h)
        )
        if out_of_range:
            issues.append(
                LabelIssue(
                    image_name,
                    line_no,
                    "coords_out_of_range",
                    f"cx={cx:.4f} cy={cy:.4f} w={w:.4f} h={h:.4f}",
                )
            )
            continue

        # Clamp the harmless rounding slop rather than discarding the box.
        cx, cy, w, h = (min(1.0, max(0.0, v)) for v in (cx, cy, w, h))
        rows.append((cls, cx, cy, w, h))

    return rows, issues


def validate_dataset(
    root: Path,
    class_names: list[str],
    *,
    name: str | None = None,
    check_duplicates: bool = True,
) -> ValidationReport:
    """Validate a YOLO-format dataset rooted at ``root``."""
    report = ValidationReport(dataset=name or root.name)
    images = iter_images(root)
    report.n_images = len(images)
    if not images:
        log.warning("No images found under %s", root)
        return report

    class_counter: Counter[str] = Counter()
    byte_hashes: dict[str, list[str]] = defaultdict(list)
    phashes: dict[str, list[str]] = defaultdict(list)
    seen_labels: set[Path] = set()

    for image in images:
        rel = str(image.relative_to(root))

        size = read_image_size(image)
        if size is None:
            report.corrupt_images.append(rel)
            continue

        if check_duplicates:
            byte_hashes[file_hash(image)].append(rel)
            ph = perceptual_hash(image)
            if ph:
                phashes[ph].append(rel)

        label = label_path_for(image)
        if not label.exists():
            report.missing_labels.append(rel)
            continue
        seen_labels.add(label.resolve())
        report.n_labels += 1

        rows, issues = parse_label_file(label, len(class_names), rel)
        report.issues.extend(issues)
        report.n_boxes += len(rows)
        report.n_boxes_dropped += len(issues)
        if not rows:
            # An image with no boxes is a valid negative sample, but a whole
            # dataset of them means the export went wrong, so we track them.
            report.empty_labels.append(rel)
        for cls, *_ in rows:
            class_counter[class_names[cls]] += 1

    # Labels with no corresponding image: usually leftovers from a partial copy.
    for label in sorted(root.rglob("*.txt")):
        if label.name in {"classes.txt", "README.txt", "requirements.txt"}:
            continue
        if "labels" not in label.parts:
            continue
        if label.resolve() not in seen_labels:
            report.orphan_labels.append(str(label.relative_to(root)))

    if check_duplicates:
        groups: list[list[str]] = []
        for group in byte_hashes.values():
            if len(group) > 1:
                groups.append(sorted(group))
        exact = {img for group in groups for img in group}
        for group in phashes.values():
            if len(group) > 1 and not set(group) & exact:
                groups.append(sorted(group))
        report.duplicate_groups = groups

    report.class_counts = dict(class_counter.most_common())
    log.info(report.summary())
    return report
