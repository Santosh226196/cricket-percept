"""Visual inspection of annotations (spec section 9.5).

Renders a grid of sample images with their bounding boxes drawn on, so the
merged ontology can be checked by eye before a single epoch is trained. This
catches the class-remapping bugs that no amount of numeric validation will:
if ``bowler`` boxes come out drawn around umpires, you see it here.
"""

from __future__ import annotations

import random
from pathlib import Path

from cricketvision.constants import CLASS_COLOURS, CLASS_NAMES
from cricketvision.data.validate import IMAGE_SUFFIXES
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


def _read_image(path: Path):
    import cv2
    import numpy as np

    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def draw_annotations(image_path: Path, label_path: Path, *, thickness: int = 2):
    """Return the image with its YOLO boxes drawn, or None if unreadable."""
    import cv2

    img = _read_image(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if not label_path.exists():
        return img

    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if not 0 <= cid < len(CLASS_NAMES):
            continue
        name = CLASS_NAMES[cid]
        colour = CLASS_COLOURS.get(name, (200, 200, 200))
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        # The ball is often only a few pixels across; a filled circle marker
        # keeps it visible in a thumbnail where a 3px rectangle would not be.
        if name == "ball" and (x2 - x1) < 24:
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 12, colour, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)

        label = name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty), colour, -1)
        cv2.putText(img, label, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return img


def sample_grid(
    split_root: Path,
    out_path: Path,
    *,
    n: int = 12,
    cols: int = 4,
    cell: tuple[int, int] = (480, 300),
    seed: int = 42,
    prefer_class: str | None = None,
) -> Path | None:
    """Write a grid of annotated samples.

    ``prefer_class`` biases the sample towards images containing that class,
    which is how you actually inspect a rare class like ``umpire``.
    """
    import cv2
    import numpy as np

    images_dir = split_root / "images"
    labels_dir = split_root / "labels"
    if not images_dir.is_dir():
        log.warning("No images at %s", images_dir)
        return None

    candidates = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not candidates:
        log.warning("No images to visualise in %s", images_dir)
        return None

    if prefer_class:
        try:
            wanted = CLASS_NAMES.index(prefer_class)
        except ValueError:
            wanted = None
        if wanted is not None:
            filtered = []
            for image in candidates:
                label = labels_dir / f"{image.stem}.txt"
                if not label.exists():
                    continue
                text = label.read_text(encoding="utf-8", errors="replace")
                if any(
                    line.split() and int(float(line.split()[0])) == wanted
                    for line in text.splitlines()
                    if line.strip()
                ):
                    filtered.append(image)
            if filtered:
                candidates = filtered
            else:
                log.warning("No images contain class %r; showing a random sample",
                            prefer_class)

    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(n, len(candidates)))

    tiles = []
    for image in chosen:
        drawn = draw_annotations(image, labels_dir / f"{image.stem}.txt")
        if drawn is None:
            continue
        tiles.append(cv2.resize(drawn, cell, interpolation=cv2.INTER_AREA))

    if not tiles:
        log.warning("Every sampled image failed to decode")
        return None

    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * cell[1], cols * cell[0], 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * cell[1] : (r + 1) * cell[1], c * cell[0] : (c + 1) * cell[0]] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    log.info("Wrote annotation sample grid (%d tiles) -> %s", len(tiles), out_path)
    return out_path


def class_legend(out_path: Path, *, width: int = 900, row_h: int = 46) -> Path:
    """Render a colour legend for the unified ontology."""
    import cv2
    import numpy as np

    height = row_h * (len(CLASS_NAMES) + 1)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, "CricketVision AI - unified detection ontology", (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)

    for i, name in enumerate(CLASS_NAMES):
        y = row_h * (i + 1) + 8
        colour = CLASS_COLOURS.get(name, (200, 200, 200))
        cv2.rectangle(canvas, (20, y), (60, y + 26), colour, -1)
        cv2.putText(canvas, f"{i}  {name}", (76, y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (235, 235, 235), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path
