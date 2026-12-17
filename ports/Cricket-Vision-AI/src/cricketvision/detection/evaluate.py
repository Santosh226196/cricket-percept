"""Detector evaluation and error analysis (spec sections 15, 16, 50).

Two halves:

* ``evaluate()`` — the standard metrics: precision, recall, mAP@50, mAP@50-95,
  per-class breakdown, confusion matrix, plus measured FPS and per-frame
  latency, which the spec calls out separately because a detector that is
  accurate but slow cannot process video.

* ``error_analysis()`` — the part the spec insists on: actually finding the
  false positives and false negatives and writing them out as images, grouped
  by the difficulty conditions that cause them (small objects, motion blur,
  crowding, occlusion). Documenting failures beats hiding them.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cricketvision.config import load_config, resolve_path
from cricketvision.constants import CLASS_NAMES, OUTPUTS_DIR
from cricketvision.data.validate import IMAGE_SUFFIXES, parse_label_file, read_image_size
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BBox, Detection
from cricketvision.ultralytics_compat import precision_kwargs

log = get_logger(__name__)


@dataclass
class ErrorCase:
    """One false positive or false negative worth looking at."""

    image: str
    kind: str  # "false_positive" | "false_negative" | "misclassification"
    class_name: str
    predicted_class: str | None
    confidence: float
    bbox: list[float]
    #: Which difficulty condition this case exhibits (spec section 16).
    conditions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "kind": self.kind,
            "class": self.class_name,
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 1) for v in self.bbox],
            "conditions": self.conditions,
        }


def evaluate(
    weights: str | Path | None = None,
    dataset_yaml: str | Path | None = None,
    split: str = "test",
    *,
    imgsz: int | None = None,
    device: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Ultralytics validation on a split and record the headline metrics."""
    from ultralytics import YOLO

    cfg = load_config("inference")
    weights = resolve_path(weights or cfg.get("detection.weights"))
    if weights is None or not weights.exists():
        raise FileNotFoundError(
            f"No trained weights at {weights}. Evaluation is only meaningful for a "
            f"trained model — the COCO fallback has no cricket-specific classes to score."
        )

    train_cfg = load_config("training")
    dataset_yaml = resolve_path(dataset_yaml or train_cfg.get("dataset.yaml"), must_exist=True)
    out_dir = out_dir or (OUTPUTS_DIR / "detection" / split)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Evaluating %s on the %s split of %s", weights.name, split, dataset_yaml)
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(dataset_yaml),
        split=split,
        imgsz=imgsz or int(cfg.get("detection.imgsz", 640)),
        device=device or cfg.get("device", "cuda:0"),
        plots=True,
        save_json=False,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        verbose=True,
    )

    names = dict(getattr(model, "names", {}) or {})
    box = getattr(metrics, "box", None)
    report: dict[str, Any] = {
        "weights": str(weights),
        "split": split,
        "imgsz": imgsz or int(cfg.get("detection.imgsz", 640)),
        "precision": float(getattr(box, "mp", 0.0) or 0.0),
        "recall": float(getattr(box, "mr", 0.0) or 0.0),
        "mAP50": float(getattr(box, "map50", 0.0) or 0.0),
        "mAP50_95": float(getattr(box, "map", 0.0) or 0.0),
    }

    # Per-class metrics: essential here because the class balance is extreme.
    per_class: dict[str, dict[str, float]] = {}
    try:
        maps = getattr(box, "maps", None)
        p, r, ap50, ap = (
            getattr(box, "p", None),
            getattr(box, "r", None),
            getattr(box, "ap50", None),
            getattr(box, "ap", None),
        )
        indices = getattr(box, "ap_class_index", None)
        if indices is not None:
            for i, class_idx in enumerate(indices):
                name = names.get(int(class_idx), CLASS_NAMES[int(class_idx)])
                entry: dict[str, float] = {}
                if p is not None and i < len(p):
                    entry["precision"] = round(float(p[i]), 4)
                if r is not None and i < len(r):
                    entry["recall"] = round(float(r[i]), 4)
                if ap50 is not None and i < len(ap50):
                    entry["mAP50"] = round(float(ap50[i]), 4)
                if ap is not None and i < len(ap):
                    value = ap[i]
                    entry["mAP50_95"] = round(
                        float(np.mean(value)) if hasattr(value, "__len__") else float(value), 4
                    )
                per_class[name] = entry
        elif maps is not None:
            for i, value in enumerate(maps):
                per_class[names.get(i, str(i))] = {"mAP50_95": round(float(value), 4)}
    except Exception as exc:  # noqa: BLE001 - metrics layout varies by version
        log.warning("Could not extract per-class metrics: %s", exc)
    report["per_class"] = per_class

    speed = getattr(metrics, "speed", None)
    if isinstance(speed, dict):
        total = sum(float(v) for v in speed.values() if isinstance(v, (int, float)))
        report["speed_ms"] = {k: round(float(v), 3) for k, v in speed.items()}
        report["ms_per_image"] = round(total, 3)
        report["fps"] = round(1000.0 / total, 2) if total else 0.0

    path = out_dir / "metrics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(
        "%s: mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f FPS=%s",
        split, report["mAP50"], report["mAP50_95"],
        report["precision"], report["recall"], report.get("fps", "?"),
    )
    log.info("Metrics + plots (PR curve, confusion matrix) -> %s", out_dir)
    return report


def benchmark_fps(
    weights: str | Path,
    *,
    imgsz: int | None = None,
    device: str = "cuda:0",
    half: bool = True,
    warmup: int = 10,
    iterations: int = 100,
    resolution: tuple[int, int] = (1080, 1920),
    batch: int = 1,
) -> dict[str, Any]:
    """Measure inference latency on synthetic frames (spec section 15).

    Uses random frames so the number reflects pure model throughput, unaffected
    by disk I/O or decode speed. Warm-up iterations are excluded because the
    first CUDA calls include kernel compilation.

    This is **end-to-end** latency: a 1080p frame in, boxes out, including
    letterbox preprocessing and NMS. It is deliberately not the same
    measurement as the `fps` recorded in `experiments.csv`, which comes from
    Ultralytics' validation loop over batched, already-resized dataset images
    and is therefore several times higher. Both are reported; neither is
    presented as the other.

    ``batch`` matters more than it looks. At ``batch=1`` on an RTX 3080 Ti this
    model costs about 10 ms per frame at *every* image size from 640 to 960 —
    not because the sizes are equally expensive but because a single frame is
    dominated by fixed per-call overhead, and the GPU is idle for most of it.
    Reported alone, that reads as "resolution is free", which is false: at
    ``batch=16`` the same three sizes cost 2.7, 4.4 and 5.2 ms per frame,
    scaling roughly with pixel count. Video is processed frame by frame, so
    batch-1 is the honest number for *this* pipeline's latency and batch-16 is
    the honest number for what resolution costs.
    """
    from ultralytics import YOLO

    # Same rule as `error_analysis`: default to the size the pipeline runs the
    # detector at, so a throughput figure and an accuracy figure printed by the
    # same caller describe the same configuration.
    if imgsz is None:
        imgsz = int(load_config("inference").get("detection.imgsz", 640))

    model = YOLO(str(weights))
    batch = max(1, int(batch))
    frames = [
        np.random.randint(0, 255, (*resolution, 3), dtype=np.uint8) for _ in range(batch)
    ]
    frame = frames if batch > 1 else frames[0]
    precision = precision_kwargs(half)

    for _ in range(warmup):
        model.predict(frame, imgsz=imgsz, device=device, verbose=False, **precision)

    try:
        import torch

        if torch.cuda.is_available() and device.startswith("cuda"):
            torch.cuda.synchronize()
    except ImportError:
        pass

    started = time.perf_counter()
    for _ in range(iterations):
        model.predict(frame, imgsz=imgsz, device=device, verbose=False, **precision)
    try:
        import torch

        if torch.cuda.is_available() and device.startswith("cuda"):
            torch.cuda.synchronize()
    except ImportError:
        pass
    elapsed = time.perf_counter() - started

    ms_per_frame = elapsed / (iterations * batch) * 1000
    result = {
        "weights": str(weights),
        "imgsz": imgsz,
        "device": device,
        "half": half,
        "batch": batch,
        "precision_arg": precision,
        "measurement": (
            f"end-to-end, batch of {batch} (preprocess + inference + NMS)"
            if batch > 1
            else "end-to-end single frame (preprocess + inference + NMS)"
        ),
        "input_resolution": f"{resolution[1]}x{resolution[0]}",
        "iterations": iterations,
        "ms_per_frame": round(ms_per_frame, 3),
        "fps": round(1000.0 / ms_per_frame, 2),
        "realtime_30fps": ms_per_frame < 33.3,
    }
    log.info("Benchmark: %.2f ms/frame (%.1f FPS) at imgsz=%d, batch=%d",
             ms_per_frame, result["fps"], imgsz, batch)
    return result


# ---------------------------------------------------------------------------
# Error analysis (spec section 16)
# ---------------------------------------------------------------------------


def _blur_score(image: np.ndarray) -> float:
    """Variance of the Laplacian: low values mean motion blur / soft focus."""
    import cv2

    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def _classify_conditions(
    image: np.ndarray, bbox: BBox, n_objects: int, overlaps: int
) -> list[str]:
    """Tag a case with the difficulty conditions the spec enumerates."""
    conditions: list[str] = []
    h, w = image.shape[:2]
    area_frac = bbox.area / float(w * h)

    if area_frac < 0.0005:
        conditions.append("very_small_object")
    elif area_frac < 0.002:
        conditions.append("small_object")

    crop = image[
        max(0, int(bbox.y1)) : max(1, int(bbox.y2)),
        max(0, int(bbox.x1)) : max(1, int(bbox.x2)),
    ]
    if crop.size > 0:
        if _blur_score(crop) < 60:
            conditions.append("motion_blur")
        if float(crop.mean()) < 65:
            conditions.append("low_light")

    if n_objects >= 8:
        conditions.append("crowded_scene")
    if overlaps >= 1:
        conditions.append("occlusion_overlap")
    return conditions


def _ultralytics_version() -> str:
    """Recorded in every report: a library upgrade changes measurements."""
    try:
        import ultralytics

        return str(ultralytics.__version__)
    except Exception:  # pragma: no cover - broken install
        return "unknown"


def _greedy_match(
    preds: list[Detection], truths: list[tuple[int, BBox]], iou_threshold: float
) -> list[tuple[str, Detection | None, int | None]]:
    """Greedily match predictions to ground truth, highest confidence first.

    Returns one ``(outcome, prediction, truth_index)`` per prediction and per
    unmatched truth, where outcome is ``tp``, ``misclass``, ``fp`` or ``fn``.

    Factored out because the same predictions are scored at two different
    confidence thresholds — a flat one, comparable across classes, and the
    per-class one the pipeline actually runs at. Two copies of greedy matching
    would eventually disagree, and the disagreement would look like a result.
    """
    outcomes: list[tuple[str, Detection | None, int | None]] = []
    matched_truth: set[int] = set()

    for pred in preds:
        best_iou, best_idx = 0.0, -1
        for t_idx, (_t_cls, t_box) in enumerate(truths):
            if t_idx in matched_truth:
                continue
            iou = pred.bbox.iou(t_box)
            if iou > best_iou:
                best_iou, best_idx = iou, t_idx

        if best_iou >= iou_threshold and best_idx >= 0:
            matched_truth.add(best_idx)
            kind = "tp" if truths[best_idx][0] == pred.class_id else "misclass"
            outcomes.append((kind, pred, best_idx))
        else:
            outcomes.append(("fp", pred, None))

    for t_idx in range(len(truths)):
        if t_idx not in matched_truth:
            outcomes.append(("fn", None, t_idx))
    return outcomes


def _count_outcomes(
    outcomes: list[tuple[str, Detection | None, int | None]],
    truths: list[tuple[int, BBox]],
    counts: dict[str, Counter],
) -> None:
    """Accumulate ``_greedy_match`` outcomes into tp/fp/fn/misclass counters."""
    for kind, pred, t_idx in outcomes:
        if kind == "tp":
            counts["tp"][pred.class_name] += 1
        elif kind == "misclass":
            counts["misclass"][f"{CLASS_NAMES[truths[t_idx][0]]}->{pred.class_name}"] += 1
        elif kind == "fp":
            counts["fp"][pred.class_name] += 1
        else:
            counts["fn"][CLASS_NAMES[truths[t_idx][0]]] += 1


def error_analysis(
    weights: str | Path,
    split_root: Path,
    *,
    iou_threshold: float = 0.5,
    conf: float = 0.25,
    class_conf: dict[str, float] | None = None,
    imgsz: int | None = None,
    device: str = "cuda:0",
    max_images: int | None = None,
    out_dir: Path | None = None,
    save_crops: int = 40,
) -> dict[str, Any]:
    """Find and categorise the detector's mistakes on a split.

    Greedy IoU matching per class: unmatched predictions are false positives,
    unmatched ground truth are false negatives, and a prediction that overlaps
    a ground-truth box of a *different* class is a misclassification (which is
    much more actionable than counting it as one FP plus one FN).
    """
    import cv2
    from ultralytics import YOLO

    # Default to the size the pipeline runs the detector at, not a hard-coded
    # 640. `main()` already resolves one image size for the whole invocation,
    # but every *other* caller — `notebooks/02_detection_analysis.ipynb` above
    # all — reached this default instead, and so published an error analysis at
    # 640 beside metrics measured at 960. That is the same defect the CLI was
    # fixed for, and it is what made an earlier E3-vs-E4 comparison in
    # `docs/experiments.md` wrong by a factor of two on missed balls.
    if imgsz is None:
        imgsz = int(load_config("inference").get("detection.imgsz", 640))

    out_dir = out_dir or (OUTPUTS_DIR / "detection" / "error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "cases"
    crops_dir.mkdir(exist_ok=True)

    images_dir = split_root / "images"
    labels_dir = split_root / "labels"
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if max_images:
        images = images[:max_images]
    if not images:
        raise ValueError(f"No images found in {images_dir}")

    # The pipeline does not run the detector at one flat threshold: the ball is
    # six pixels and needs 0.12 where a batsman gets 0.35 (`detection.class_conf`).
    # The headline table stays at the flat `conf` so classes remain comparable
    # with each other; a second summary re-scores the *same* predictions at the
    # thresholds the pipeline uses, which is the number that predicts what the
    # ball tracker will be handed.
    if class_conf is None:
        cfg = load_config("inference")
        raw = cfg.section("detection.class_conf").to_dict()
        class_conf = {str(k): float(v) for k, v in raw.items()}
    # Predict once, at the lowest threshold either view needs, and filter after.
    predict_conf = min([conf, *class_conf.values()]) if class_conf else conf

    model = YOLO(str(weights))
    cases: list[ErrorCase] = []
    counts = {"tp": Counter(), "fp": Counter(), "fn": Counter(), "misclass": Counter()}
    op_counts = {"tp": Counter(), "fp": Counter(), "fn": Counter(), "misclass": Counter()}
    condition_counts: Counter[str] = Counter()
    confusion: dict[str, Counter[str]] = defaultdict(Counter)

    log.info("Running error analysis over %d images...", len(images))
    for image_path in images:
        size = read_image_size(image_path)
        if size is None:
            continue
        img_w, img_h = size
        rows, _ = parse_label_file(labels_dir / f"{image_path.stem}.txt", len(CLASS_NAMES),
                                   image_path.name)
        truths = [
            (cls, BBox.from_yolo(cx, cy, w, h, img_w, img_h)) for cls, cx, cy, w, h in rows
        ]

        result = model.predict(str(image_path), imgsz=imgsz, conf=predict_conf, device=device,
                               verbose=False)[0]
        all_preds: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            all_preds = [
                Detection(0, int(classes[i]), float(confs[i]), BBox(*map(float, xyxy[i])))
                for i in range(len(classes))
            ]
        all_preds.sort(key=lambda d: d.confidence, reverse=True)

        preds = [p for p in all_preds if p.confidence >= conf]
        _count_outcomes(
            _greedy_match(
                [p for p in all_preds if p.confidence >= class_conf.get(p.class_name, conf)],
                truths,
                iou_threshold,
            ),
            truths,
            op_counts,
        )

        image = None
        for kind, pred, t_idx in _greedy_match(preds, truths, iou_threshold):
            if kind == "tp":
                confusion[CLASS_NAMES[truths[t_idx][0]]][pred.class_name] += 1
                counts["tp"][pred.class_name] += 1

            elif kind == "misclass":
                truth_cls = truths[t_idx][0]
                confusion[CLASS_NAMES[truth_cls]][pred.class_name] += 1
                counts["misclass"][f"{CLASS_NAMES[truth_cls]}->{pred.class_name}"] += 1
                if image is None:
                    image = cv2.imread(str(image_path))
                cases.append(
                    ErrorCase(
                        image=image_path.name,
                        kind="misclassification",
                        class_name=CLASS_NAMES[truth_cls],
                        predicted_class=pred.class_name,
                        confidence=pred.confidence,
                        bbox=list(pred.bbox.as_xyxy()),
                        conditions=_classify_conditions(image, pred.bbox, len(truths), 0)
                        if image is not None else [],
                    )
                )

            elif kind == "fp":
                counts["fp"][pred.class_name] += 1
                confusion["background"][pred.class_name] += 1
                if image is None:
                    image = cv2.imread(str(image_path))
                conditions = (
                    _classify_conditions(image, pred.bbox, len(truths), 0)
                    if image is not None else []
                )
                condition_counts.update(conditions)
                cases.append(
                    ErrorCase(
                        image=image_path.name,
                        kind="false_positive",
                        class_name=pred.class_name,
                        predicted_class=pred.class_name,
                        confidence=pred.confidence,
                        bbox=list(pred.bbox.as_xyxy()),
                        conditions=conditions,
                    )
                )

            else:  # false negative
                t_cls, t_box = truths[t_idx]
                counts["fn"][CLASS_NAMES[t_cls]] += 1
                confusion[CLASS_NAMES[t_cls]]["background"] += 1
                if image is None:
                    image = cv2.imread(str(image_path))
                overlaps = sum(
                    1
                    for j, (_, other) in enumerate(truths)
                    if j != t_idx and t_box.iou(other) > 0.1
                )
                conditions = (
                    _classify_conditions(image, t_box, len(truths), overlaps)
                    if image is not None else []
                )
                condition_counts.update(conditions)
                cases.append(
                    ErrorCase(
                        image=image_path.name,
                        kind="false_negative",
                        class_name=CLASS_NAMES[t_cls],
                        predicted_class=None,
                        confidence=0.0,
                        bbox=list(t_box.as_xyxy()),
                        conditions=conditions,
                    )
                )

    # Save a sample of the worst cases as annotated crops for the report.
    saved = 0
    for case in cases:
        if saved >= save_crops:
            break
        src = images_dir / case.image
        img = cv2.imread(str(src))
        if img is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in case.bbox)
        pad = 40
        crop = img[max(0, y1 - pad) : y2 + pad, max(0, x1 - pad) : x2 + pad]
        if crop.size == 0:
            continue
        colour = (0, 0, 255) if case.kind == "false_negative" else (0, 165, 255)
        cv2.rectangle(crop, (pad, pad), (pad + (x2 - x1), pad + (y2 - y1)), colour, 2)
        name = f"{case.kind}_{case.class_name}_{saved:03d}.jpg"
        cv2.imwrite(str(crops_dir / name), crop)
        saved += 1

    report = {
        "weights": str(weights),
        "split_root": str(split_root),
        # Two error analyses of the *same* promoted weights, on the same split,
        # at the same confidence, came out at ball F1 0.878 and 0.756. Nothing
        # in either file could explain the gap, because neither recorded the
        # image size — and a 6 px ball is the one object whose detection is
        # decided by it. metrics.json had carried `imgsz` since the day that
        # lesson was learned for mAP; this file had not.
        "imgsz": imgsz,
        "device": device,
        "ultralytics": _ultralytics_version(),
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iou_threshold": iou_threshold,
        "conf_threshold": conf,
        "class_conf": dict(class_conf),
        "n_images": len(images),
        "true_positives": dict(counts["tp"]),
        "false_positives": dict(counts["fp"]),
        "false_negatives": dict(counts["fn"]),
        "misclassifications": dict(counts["misclass"].most_common(20)),
        "difficulty_conditions": dict(condition_counts.most_common()),
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "per_class_summary": _per_class_summary(counts),
        # Same predictions, re-scored at `detection.class_conf` — the
        # thresholds the pipeline runs. The flat summary above is what the
        # experiment tables compare, because a single threshold is comparable
        # across classes; this one is what the ball tracker is actually handed.
        "per_class_summary_at_operating_point": _per_class_summary(op_counts),
        "n_cases_saved": saved,
        "cases": [c.to_dict() for c in cases[:400]],
    }
    (out_dir / "error_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_error_markdown(report, out_dir / "error_analysis.md")
    log.info(
        "Error analysis: %d FP, %d FN, %d misclassifications across %d images -> %s",
        sum(counts["fp"].values()), sum(counts["fn"].values()),
        sum(counts["misclass"].values()), len(images), out_dir,
    )
    return report


def _per_class_summary(counts: dict[str, Counter]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for name in CLASS_NAMES:
        tp = counts["tp"][name]
        fp = counts["fp"][name]
        fn = counts["fn"][name]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        summary[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    return summary


def _write_error_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Detector error analysis",
        "",
        f"Images evaluated: **{report['n_images']}**  |  "
        f"IoU {report['iou_threshold']}  |  conf {report['conf_threshold']}",
        "",
        "## Per-class",
        "",
        "| Class | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["per_class_summary"].items():
        lines.append(
            f"| {name} | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
        )

    lines += ["", "## Difficulty conditions in failing cases", ""]
    conditions = report.get("difficulty_conditions", {})
    if conditions:
        lines += ["| Condition | Cases |", "| --- | ---: |"]
        lines += [f"| {k} | {v} |" for k, v in conditions.items()]
    else:
        lines.append("_No conditions recorded._")

    lines += ["", "## Most common misclassifications", ""]
    misclass = report.get("misclassifications", {})
    if misclass:
        lines += ["| Truth -> Prediction | Count |", "| --- | ---: |"]
        lines += [f"| {k} | {v} |" for k, v in misclass.items()]
    else:
        lines.append("_None._")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_experiment_target(experiment_id: str) -> tuple[Path, Path]:
    """The weights and dataset YAML belonging to one experiment.

    Evaluating a model against a dataset it was not trained for is a quiet way
    to publish a wrong number: E1 and E2 train on the primary dataset, which has
    only ball, batsman and bowler, so scoring them on the merged test split
    measures them on four classes they were never shown and drags the average
    down for a reason that has nothing to do with the model.
    """
    from cricketvision.detection.train import resolve_experiment

    cfg = load_config("training")
    spec = resolve_experiment(cfg, experiment_id)
    project = resolve_path(spec.params.get("project", "runs/detect"), must_exist=False)
    weights = project / spec.run_name / "weights" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(
            f"No trained weights for {experiment_id} at {weights}. Train it first:\n"
            f"  python scripts/train_detector.py --experiment {experiment_id}"
        )
    return weights, spec.dataset_yaml


def main() -> int:
    """CLI entry point: ``python -m cricketvision.detection.evaluate --split test``."""
    import argparse

    from cricketvision.logging_utils import setup_logging

    parser = argparse.ArgumentParser(description="Evaluate the cricket detector")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--data", default=None, help="dataset YAML")
    parser.add_argument(
        "--experiment", "-e", default=None,
        help="evaluate this experiment's weights on the dataset variant it was "
             "trained for (e.g. E1). Prevents scoring a primary-dataset model "
             "against the merged test split, which measures it on classes it "
             "never saw.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--errors", action="store_true", help="also run error analysis")
    parser.add_argument("--benchmark", action="store_true", help="also measure FPS")
    args = parser.parse_args()

    setup_logging()

    weights, data = args.weights, args.data
    if args.experiment:
        try:
            weights, data = resolve_experiment_target(args.experiment)
        except (KeyError, FileNotFoundError) as exc:
            log.error("%s", exc)
            return 1
        log.info("Experiment %s -> %s on %s", args.experiment, weights, data)

    # One image size for the whole invocation. The accuracy and the throughput
    # printed by a single command describe one configuration or they describe
    # nothing: this used to validate at the inference config's size (960) and
    # then benchmark at a hard-coded 640, so a row of the results table carried
    # a mAP measured at one resolution beside an FPS measured at another — and
    # the FPS, presented as "how fast a video will actually process",
    # overstated it, because the pipeline runs the detector at 960.
    imgsz = args.imgsz or int(load_config("inference").get("detection.imgsz", 640))
    log.info("Evaluating at imgsz %d", imgsz)

    # An experiment's results go in its own directory. Every evaluation used to
    # write to `outputs/detection/<split>/`, so scoring a second experiment
    # overwrote the first one's metrics, confusion matrix and PR curve in place
    # — including the ones `build_docs_assets.py` copies into the README for the
    # *promoted* detector. Scoring a control experiment that is deliberately not
    # promoted would have replaced the promoted model's figures with it.
    out_dir = None
    if args.experiment:
        out_dir = OUTPUTS_DIR / "detection" / args.experiment / args.split

    try:
        metrics = evaluate(
            weights, data, args.split, imgsz=imgsz, device=args.device, out_dir=out_dir
        )
    except FileNotFoundError as exc:
        # The usual cause is "no model trained yet", which deserves an
        # instruction rather than a traceback.
        log.error("%s", exc)
        log.error("Train a detector first:  python scripts/train_detector.py")
        return 1

    print(json.dumps(metrics, indent=2))

    if args.benchmark:
        bench = weights or resolve_path(load_config("inference").get("detection.weights"))
        print(json.dumps(benchmark_fps(bench, imgsz=imgsz), indent=2))

    if args.errors:
        cfg = load_config("training")
        dataset_yaml = resolve_path(data or cfg.get("dataset.yaml"))
        error_analysis(
            weights,
            dataset_yaml.parent / args.split,
            imgsz=imgsz,
            out_dir=(
                OUTPUTS_DIR / "detection" / args.experiment / "error_analysis"
                if args.experiment
                else None
            ),
        )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
