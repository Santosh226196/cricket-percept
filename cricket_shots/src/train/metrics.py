"""Evaluation metrics for shot classification and temporal segmentation."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..utils import temporal_iou

LOOKALIKE_PAIRS = (
    ("pull_shot", "hook_shot"),
    ("cover_drive", "square_drive"),
    ("flick_shot", "leg_glance"),
    ("block_shot", "forward_defence"),
)


def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Compute precision, recall and F1 from confusion counts."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)


def classification_metrics(
    targets: Sequence[int],
    predictions: Sequence[int],
    top3: Sequence[Sequence[int]],
    family_targets: Sequence[int],
    family_predictions: Sequence[int],
    ids: Sequence[str],
) -> Dict[str, object]:
    """Compute per-class and aggregate classification metrics."""
    y = np.asarray(targets, dtype=int)
    p = np.asarray(predictions, dtype=int)
    classes = sorted(set(y.tolist()) | set(p.tolist()))
    per_class: Dict[str, Dict[str, float]] = {}
    f1_scores: List[float] = []
    for class_index in classes:
        tp = int(((y == class_index) & (p == class_index)).sum())
        fp = int(((y != class_index) & (p == class_index)).sum())
        fn = int(((y == class_index) & (p != class_index)).sum())
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        name = ids[class_index] if class_index < len(ids) else str(class_index)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int((y == class_index).sum())}
        f1_scores.append(f1)

    top1 = float((y == p).mean()) if len(y) else 0.0
    top3_hits = 0
    for index, row in enumerate(top3):
        if y[index] in set(map(int, row)):
            top3_hits += 1
    family_accuracy = float(
        (np.asarray(family_targets, dtype=int) == np.asarray(family_predictions, dtype=int)).mean()
    ) if len(family_targets) else 0.0
    confusion = confusion_matrix(y, p, max_index=max([max(classes) if classes else 0, len(ids) - 1]))
    lookalike = {}
    id_to_index = {name: index for index, name in enumerate(ids)}
    for left, right in LOOKALIKE_PAIRS:
        if left in id_to_index and right in id_to_index:
            a, b = id_to_index[left], id_to_index[right]
            lookalike[f"{left}_vs_{right}"] = {
                "a_as_b": int(confusion[a][b]),
                "b_as_a": int(confusion[b][a]),
            }
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "top1": top1,
        "top3": float(top3_hits / len(y)) if len(y) else 0.0,
        "family_accuracy": family_accuracy,
        "confusion": confusion.tolist(),
        "lookalike_confusion": lookalike,
    }


def confusion_matrix(targets: Sequence[int], predictions: Sequence[int], max_index: int) -> np.ndarray:
    """Build a square confusion matrix."""
    size = max(0, int(max_index)) + 1
    matrix = np.zeros((size, size), dtype=np.int32)
    for actual, predicted in zip(targets, predictions):
        if 0 <= actual < size and 0 <= predicted < size:
            matrix[int(actual), int(predicted)] += 1
    return matrix


def segmentation_metrics(
    predicted: Sequence[Tuple[float, float]],
    ground_truth: Sequence[Tuple[float, float]],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute temporal IoU precision/recall/F1 at a matching threshold."""
    matched_gt: set[int] = set()
    ious: List[float] = []
    for start, end in predicted:
        best_iou, best_index = 0.0, -1
        for index, (gt_start, gt_end) in enumerate(ground_truth):
            if index in matched_gt:
                continue
            score = temporal_iou(start, end, gt_start, gt_end)
            if score > best_iou:
                best_iou, best_index = score, index
        if best_iou >= threshold and best_index >= 0:
            matched_gt.add(best_index)
            ious.append(best_iou)
    precision = len(ious) / len(predicted) if predicted else 0.0
    recall = len(ious) / len(ground_truth) if ground_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def save_confusion_png(matrix: Sequence[Sequence[int]], ids: Sequence[str], path: str) -> bool:
    """Save a confusion matrix figure when matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    from pathlib import Path

    array = np.asarray(matrix)
    figure, axes = plt.subplots(figsize=(8, 8))
    image = axes.imshow(array, interpolation="nearest", cmap="Blues")
    axes.set_xlabel("Predicted")
    axes.set_ylabel("Actual")
    axes.set_xticks(range(len(ids)))
    axes.set_yticks(range(len(ids)))
    axes.set_xticklabels(ids, rotation=90, fontsize=6)
    axes.set_yticklabels(ids, fontsize=6)
    figure.colorbar(image, ax=axes)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True
