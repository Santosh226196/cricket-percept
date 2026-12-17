"""Shot classifier training (spec sections 27-30, 50).

A straightforward but complete training loop: AMP, gradient accumulation to
reach an effective batch of 16 inside 12 GB, cosine schedule with warm-up,
label smoothing, a class-balanced sampler, backbone freezing for the first few
epochs, early stopping on validation macro-F1, and a full evaluation report
(per-class precision/recall/F1 plus a confusion matrix) at the end.

Macro-F1 rather than accuracy is the model-selection metric: the classes are
imbalanced, and a model that nails ``defense`` while missing ``late_cut``
entirely can post a respectable accuracy while being useless for the analytics
that follow.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cricketvision.config import Config, load_config, resolve_path
from cricketvision.constants import SHOT_CLASSES
from cricketvision.logging_utils import get_logger
from cricketvision.shots.dataset import CricketShotDataset, load_datasets
from cricketvision.shots.models import (
    build_model,
    count_parameters,
    freeze_backbone,
    native_imgsz,
)

log = get_logger(__name__)


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    val_macro_f1: float
    lr: float
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": round(self.train_loss, 4),
            "val_loss": round(self.val_loss, 4),
            "val_accuracy": round(self.val_accuracy, 4),
            "val_macro_f1": round(self.val_macro_f1, 4),
            "lr": round(self.lr, 7),
            "seconds": round(self.seconds, 1),
        }


@dataclass
class TrainingResult:
    best_epoch: int
    best_macro_f1: float
    best_accuracy: float
    history: list[EpochMetrics] = field(default_factory=list)
    checkpoint: str = ""
    test_report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "best_macro_f1": round(self.best_macro_f1, 4),
            "best_accuracy": round(self.best_accuracy, 4),
            "checkpoint": self.checkpoint,
            "history": [h.to_dict() for h in self.history],
            "test_report": self.test_report,
        }


def _build_loader(dataset: CricketShotDataset, cfg: Config, *, train: bool, n_classes: int):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    batch_size = int(cfg.get("train.batch_size", 8))
    workers = int(cfg.get("train.num_workers", 4))

    sampler = None
    shuffle = train
    if train and bool(cfg.get("train.class_balanced_sampling", True)):
        weights_per_class = dataset.class_weights(n_classes)
        sample_weights = [weights_per_class[r.label_id] for r in dataset.records]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=train and len(dataset) > batch_size,
        # Workers decoding video hold their frame caches warm between epochs.
        persistent_workers=workers > 0,
    )


def train_shot_classifier(
    config: str | Path = "shots",
    *,
    overrides: dict[str, Any] | None = None,
    resume: str | Path | None = None,
) -> TrainingResult:
    """Train the cricket shot classifier end to end."""
    import torch
    import torch.nn as nn

    cfg = load_config(config)
    if overrides:
        cfg = cfg.merged(overrides)

    classes = list(cfg.get("dataset.classes", SHOT_CLASSES))
    n_classes = len(classes)
    device_name = cfg.get("train.device", "cuda:0")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        log.warning("CUDA is unavailable — training on CPU will be extremely slow")

    seed = int(cfg.get("train.seed", 42))
    torch.manual_seed(seed)

    # Clip size follows the architecture unless the config names one explicitly.
    # `dataset.imgsz` is shared, but a Kinetics-pretrained 3D ResNet wants 112
    # and an ImageNet-backed 2D encoder wants 224, so defaulting both to one
    # number silently mis-scales one of them.
    arch = cfg.get("model.arch", "r2plus1d")
    if cfg.get("dataset.imgsz") is None:
        resolved_imgsz = native_imgsz(arch)
        log.info("Clip size %d px (native for %s)", resolved_imgsz, arch)
        cfg = cfg.merged({"dataset": {"imgsz": resolved_imgsz}})
    elif int(cfg.get("dataset.imgsz")) != native_imgsz(arch):
        log.warning(
            "dataset.imgsz is %s but %s was pretrained at %d px. This will work, "
            "but the pretrained filters are at the wrong scale and the cost per "
            "clip scales with the square of the size.",
            cfg.get("dataset.imgsz"), arch, native_imgsz(arch),
        )

    datasets = load_datasets(cfg)
    log.info(
        "Clips — train %d / val %d / test %d",
        len(datasets["train"]), len(datasets["val"]), len(datasets["test"]),
    )
    train_loader = _build_loader(datasets["train"], cfg, train=True, n_classes=n_classes)
    val_loader = _build_loader(datasets["val"], cfg, train=False, n_classes=n_classes)

    model = build_model(
        arch,
        n_classes,
        pretrained=bool(cfg.get("model.pretrained", True)),
        dropout=float(cfg.get("model.dropout", 0.5)),
    ).to(device)
    log.info("Model %s: %s", arch, count_parameters(model))

    freeze_epochs = int(cfg.get("model.freeze_backbone_epochs", 0))
    if freeze_epochs > 0:
        freeze_backbone(model, True)
        log.info("Backbone frozen for the first %d epoch(s)", freeze_epochs)

    epochs = int(cfg.get("train.epochs", 40))
    accumulate = max(1, int(cfg.get("train.accumulate", 1)))
    base_lr = float(cfg.get("train.lr", 3e-4))
    head_mult = float(cfg.get("train.head_lr_mult", 10.0))
    weight_decay = float(cfg.get("train.weight_decay", 0.01))

    # A higher LR on the randomly-initialised head than on the pretrained
    # backbone: the head has to learn from scratch, the backbone only adapts.
    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (head_params if _is_head(name) else backbone_params).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": base_lr},
            {"params": head_params, "lr": base_lr * head_mult},
        ],
        weight_decay=weight_decay,
    )

    steps_per_epoch = max(1, len(train_loader) // accumulate)
    warmup_epochs = int(cfg.get("train.warmup_epochs", 2))
    scheduler = _build_scheduler(cfg, optimizer, epochs, steps_per_epoch, warmup_epochs)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("train.label_smoothing", 0.0)))
    use_amp = bool(cfg.get("train.amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = resolve_path(cfg.get("output.dir", "models/shots"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = resolve_path(cfg.get("output.report_dir", "outputs/shots"))
    report_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_f1 = 0.0
    best_accuracy = 0.0
    best_epoch = -1
    history: list[EpochMetrics] = []
    patience = int(cfg.get("train.patience", 12))
    since_improved = 0

    if resume:
        checkpoint = torch.load(resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_f1 = checkpoint.get("best_macro_f1", 0.0)
        log.info("Resumed from %s at epoch %d", resume, start_epoch)

    for epoch in range(start_epoch, epochs):
        if freeze_epochs and epoch == freeze_epochs:
            freeze_backbone(model, False)
            log.info("Backbone unfrozen at epoch %d", epoch)
            # New parameters became trainable; rebuild the optimizer so they
            # are actually optimised (and get the backbone LR, not the head's).
            optimizer = torch.optim.AdamW(
                [
                    {"params": [p for n, p in model.named_parameters()
                                if p.requires_grad and not _is_head(n)], "lr": base_lr},
                    {"params": [p for n, p in model.named_parameters()
                                if p.requires_grad and _is_head(n)], "lr": base_lr * head_mult},
                ],
                weight_decay=weight_decay,
            )
            scheduler = _build_scheduler(
                cfg, optimizer, epochs - epoch, steps_per_epoch, 0
            )

        started = time.time()
        train_loss = _train_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            accumulate=accumulate, use_amp=use_amp, scheduler=scheduler, epoch=epoch,
        )
        val_loss, val_accuracy, val_f1, _ = _evaluate(
            model, val_loader, criterion, device, n_classes, use_amp
        )
        elapsed = time.time() - started

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            val_macro_f1=val_f1,
            lr=optimizer.param_groups[0]["lr"],
            seconds=elapsed,
        )
        history.append(metrics)
        log.info(
            "Epoch %2d/%d — train %.4f | val %.4f | acc %.4f | macroF1 %.4f | %.0fs",
            epoch + 1, epochs, train_loss, val_loss, val_accuracy, val_f1, elapsed,
        )

        if val_f1 > best_f1:
            best_f1, best_accuracy, best_epoch = val_f1, val_accuracy, epoch
            since_improved = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_macro_f1": best_f1,
                    "classes": classes,
                    "arch": arch,
                    "clip_len": int(cfg.get("dataset.clip_len", 16)),
                    "frame_stride": int(cfg.get("dataset.frame_stride", 2)),
                    "imgsz": int(cfg.get("dataset.imgsz", native_imgsz(arch))),
                    "normalise": cfg.section("augmentation.normalise").to_dict(),
                },
                out_dir / "best.pt",
            )
            log.info("  new best (macro-F1 %.4f) -> %s", best_f1, out_dir / "best.pt")
        else:
            since_improved += 1
            if since_improved >= patience:
                log.info("Early stopping: no improvement for %d epochs", patience)
                break

    result = TrainingResult(
        best_epoch=best_epoch,
        best_macro_f1=best_f1,
        best_accuracy=best_accuracy,
        history=history,
        checkpoint=str(out_dir / "best.pt"),
    )

    # Final test-set evaluation, using the best checkpoint rather than the last.
    if (out_dir / "best.pt").exists() and len(datasets["test"]):
        checkpoint = torch.load(out_dir / "best.pt", map_location=device)
        model.load_state_dict(checkpoint["model"])
        test_loader = _build_loader(datasets["test"], cfg, train=False, n_classes=n_classes)
        _, accuracy, macro_f1, confusion = _evaluate(
            model, test_loader, criterion, device, n_classes, use_amp
        )
        result.test_report = _build_report(confusion, classes, accuracy, macro_f1)
        log.info("Test — accuracy %.4f | macro-F1 %.4f", accuracy, macro_f1)
        _save_reports(result, report_dir, classes, confusion)

    (report_dir / "training_result.json").write_text(
        json.dumps(
            {
                **result.to_dict(),
                "arch": arch,
                "config": str(cfg.source),
                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def _is_head(param_name: str) -> bool:
    return param_name.startswith(("fc", "head", "classifier"))


def _build_scheduler(cfg: Config, optimizer, epochs: int, steps_per_epoch: int, warmup_epochs: int):
    import math

    import torch

    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(0, warmup_epochs * steps_per_epoch)
    kind = str(cfg.get("train.scheduler", "cosine")).lower()

    if kind == "cosine":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            # Floor at 1% of base LR rather than 0: a hard zero at the end
            # wastes the final epochs.
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, total_steps // 3), gamma=0.1
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


def _train_epoch(
    model, loader, optimizer, criterion, scaler, device, *,
    accumulate: int, use_amp: bool, scheduler, epoch: int,
) -> float:
    import torch

    model.train()
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad(set_to_none=True)

    for index, (clips, labels) in enumerate(loader):
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(clips)
            loss = criterion(logits, labels) / accumulate

        scaler.scale(loss).backward()
        if (index + 1) % accumulate == 0:
            scaler.unscale_(optimizer)
            # Clipping matters with the LSTM baseline, where the early
            # gradients through an unrolled sequence can be large.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item() * accumulate
        n_batches += 1

    return total_loss / max(1, n_batches)


def _evaluate(model, loader, criterion, device, n_classes: int, use_amp: bool):
    import torch

    model.eval()
    total_loss = 0.0
    n_batches = 0
    confusion = [[0] * n_classes for _ in range(n_classes)]

    with torch.no_grad():
        for clips, labels in loader:
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(clips)
                loss = criterion(logits, labels)
            total_loss += loss.item()
            n_batches += 1
            predictions = logits.argmax(dim=1)
            for truth, prediction in zip(labels.tolist(), predictions.tolist(), strict=True):
                confusion[truth][prediction] += 1

    total = sum(sum(row) for row in confusion)
    correct = sum(confusion[i][i] for i in range(n_classes))
    accuracy = correct / total if total else 0.0
    macro_f1 = _macro_f1(confusion, n_classes)
    return total_loss / max(1, n_batches), accuracy, macro_f1, confusion


def _macro_f1(confusion: list[list[int]], n_classes: int) -> float:
    f1s = []
    for i in range(n_classes):
        tp = confusion[i][i]
        fp = sum(confusion[j][i] for j in range(n_classes)) - tp
        fn = sum(confusion[i]) - tp
        if tp + fp + fn == 0:
            continue  # class absent from this split: excluded, not scored 0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def _build_report(
    confusion: list[list[int]], classes: list[str], accuracy: float, macro_f1: float
) -> dict[str, Any]:
    n = len(classes)
    per_class: dict[str, dict[str, float]] = {}
    for i, name in enumerate(classes):
        tp = confusion[i][i]
        fp = sum(confusion[j][i] for j in range(n)) - tp
        fn = sum(confusion[i]) - tp
        support = sum(confusion[i])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    # The most-confused pairs are the actionable output: visually similar
    # shots (pull vs hook, cut vs square cut) are expected to dominate.
    confusions = [
        {
            "truth": classes[i],
            "predicted": classes[j],
            "count": confusion[i][j],
            "rate": round(confusion[i][j] / sum(confusion[i]), 3) if sum(confusion[i]) else 0.0,
        }
        for i in range(n)
        for j in range(n)
        if i != j and confusion[i][j] > 0
    ]
    confusions.sort(key=lambda c: c["count"], reverse=True)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "classes": classes,
        "top_confusions": confusions[:12],
    }


def _save_reports(
    result: TrainingResult, report_dir: Path, classes: list[str], confusion: list[list[int]]
) -> None:
    """Write the confusion matrix and training curves as PNGs."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:  # pragma: no cover
        log.warning("matplotlib unavailable; skipping plots")
        return

    matrix = np.array(confusion, dtype=float)
    # Row-normalise: with imbalanced support, raw counts hide the errors on
    # the rare classes, which are exactly the ones worth seeing.
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Shot classification — confusion matrix (row-normalised)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                        fontsize=8, color="white" if normalised[i, j] > 0.5 else "black")
    fig.colorbar(image, ax=ax, fraction=0.045)
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    if result.history:
        epochs = [h.epoch for h in result.history]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        axes[0].plot(epochs, [h.train_loss for h in result.history], label="train")
        axes[0].plot(epochs, [h.val_loss for h in result.history], label="val")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, [h.val_accuracy for h in result.history], label="accuracy")
        axes[1].plot(epochs, [h.val_macro_f1 for h in result.history], label="macro-F1")
        axes[1].set_xlabel("Epoch")
        axes[1].set_title("Validation metrics")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(report_dir / "training_curves.png", dpi=140)
        plt.close(fig)

    log.info("Wrote confusion matrix and training curves -> %s", report_dir)
