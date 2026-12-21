"""Config-driven training loop for the temporal shot classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..data.dataset import FolderPerClassDataset, Sample, grouped_split, make_smoke_samples
from ..data.labels import LabelRegistry, load_default_labels
from ..models.temporal import ModelConfig, build_model, export_onnx, family_targets
from ..utils import config_path
from .metrics import classification_metrics, save_confusion_png


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional class weights."""

    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None) -> None:
        """Configure focal exponent and class weights."""
        super().__init__()
        self.gamma = float(gamma)
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the mean focal loss."""
        log_prob = torch.log_softmax(logits, dim=-1)
        probability = log_prob.exp()
        target_one_hot = torch.zeros_like(probability).scatter_(1, target.unsqueeze(1), 1.0)
        if self.weight is not None:
            weight = self.weight.to(logits.device)[target]
            target_one_hot = target_one_hot * weight.unsqueeze(1)
        loss = -(target_one_hot * (1.0 - probability).pow(self.gamma) * log_prob).sum(dim=1)
        return loss.mean()


class SampleDataset(Dataset):
    """Torch dataset over :class:`Sample` matrices."""

    def __init__(self, samples: Sequence[Sample], id_to_index: Dict[str, int]) -> None:
        """Store samples and label indices."""
        self.samples = list(samples)
        self.id_to_index = id_to_index

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int, int]:
        """Return ``(features, shot_index, family_index, sample_index)``."""
        sample = self.samples[index]
        family_names = sorted({item.family for item in getattr(self, "_families", [])})
        family_index = family_names.index(sample.family) if sample.family in family_names else 0
        return (
            torch.from_numpy(sample.matrix.astype(np.float32)),
            self.id_to_index[sample.shot_id],
            family_index,
            index,
        )


def load_yaml(path: str | Path) -> dict:
    """Load a YAML config file."""
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def class_weights(samples: Sequence[Sample], ids: Sequence[str]) -> torch.Tensor:
    """Inverse-frequency class weights, normalised to mean 1."""
    index = {shot_id: position for position, shot_id in enumerate(ids)}
    counts = np.zeros(len(ids), dtype=np.float32)
    for sample in samples:
        if sample.shot_id in index:
            counts[index[sample.shot_id]] += 1.0
    counts[counts == 0] = 1.0
    weights = counts.max() / counts
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class Trainer:
    """Train and evaluate :class:`TemporalShotModel`."""

    def __init__(self, config: dict, registry: Optional[LabelRegistry] = None) -> None:
        """Build model, optimiser and loss from config."""
        self.config = config
        self.registry = registry or load_default_labels()
        model_cfg = config.get("model", {})
        train_cfg = config.get("train", {})
        self.device = self._resolve_device(train_cfg.get("device", "auto"))
        self.model_cfg = ModelConfig(
            input_dim=int(model_cfg.get("input_dim", 130)),
            hidden_dim=int(model_cfg.get("hidden_dim", 128)),
            layers=int(model_cfg.get("layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.2)),
        )
        self.model = build_model(self.model_cfg, self.registry).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg.get("lr", 0.001)),
            weight_decay=float(train_cfg.get("weight_decay", 0.0001)),
        )
        self.loss_name = str(train_cfg.get("loss", "focal")).lower()
        self.gamma = float(train_cfg.get("focal_gamma", 2.0))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.patience = int(train_cfg.get("early_stop_patience", 5))
        self.id_to_index = {shot_id: index for index, shot_id in enumerate(self.registry.ids)}
        self.family_target = family_targets(self.registry).to(self.device)

    @staticmethod
    def _resolve_device(name: str) -> str:
        if name == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return str(name)

    def _criterion(self, train_samples: Sequence[Sample]) -> nn.Module:
        if self.loss_name == "focal":
            weight = class_weights(train_samples, self.registry.ids) if self.config.get("train", {}).get("class_weights") else None
            return FocalLoss(self.gamma, weight)
        weight = class_weights(train_samples, self.registry.ids) if self.config.get("train", {}).get("class_weights") else None
        return nn.CrossEntropyLoss(weight=weight)

    def _loader(self, samples: Sequence[Sample], weights: Sequence[float], shuffle: bool) -> DataLoader:
        dataset = SampleDataset(samples, self.id_to_index)
        dataset._families = [self.registry.require(shot_id) for shot_id in self.registry.ids]
        batch_size = max(1, int(self.config.get("train", {}).get("batch_size", 16)))
        if shuffle and self.config.get("train", {}).get("balanced_sampler") and len(weights) == len(samples):
            sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
            return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def _family_indices(self, samples: Sequence[Sample]) -> List[int]:
        names = list(self.registry.families)
        return [names.index(sample.family) if sample.family in names else 0 for sample in samples]

    def fit(
        self,
        train_samples: Sequence[Sample],
        val_samples: Sequence[Sample],
        test_samples: Optional[Sequence[Sample]] = None,
    ) -> Dict[str, object]:
        """Train with early stopping and return evaluation metrics."""
        if not train_samples:
            raise ValueError("No training samples provided")
        criterion = self._criterion(train_samples)
        weights = [1.0 / max(1, sum(s.shot_id == sample.shot_id for s in train_samples)) for sample in train_samples]
        loader = self._loader(train_samples, weights, shuffle=True)
        epochs = max(1, int(self.config.get("train", {}).get("epochs", 30)))
        best_loss = float("inf")
        stale = 0
        for epoch in range(epochs):
            self.model.train()
            running = 0.0
            for features, targets, _, _ in loader:
                features = features.to(self.device)
                targets = targets.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                family_logits, shot_logits, _ = self.model(features)
                shot_loss = criterion(shot_logits, targets)
                family_loss = nn.functional.cross_entropy(family_logits, self.family_target[targets])
                loss = shot_loss + 0.3 * family_loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                running += float(loss.item()) * len(features)
            val_loss = self._validation_loss(val_samples, criterion) if val_samples else running / len(train_samples)
            if val_loss < best_loss - 1e-4:
                best_loss, stale = val_loss, 0
                self._save_checkpoint()
            else:
                stale += 1
                if stale >= self.patience:
                    break
        return self.evaluate(test_samples if test_samples else val_samples)

    def _validation_loss(self, samples: Sequence[Sample], criterion: nn.Module) -> float:
        if not samples:
            return float("inf")
        loader = self._loader(samples, [], shuffle=False)
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for features, targets, _, _ in loader:
                features, targets = features.to(self.device), targets.to(self.device)
                family_logits, shot_logits, _ = self.model(features)
                loss = criterion(shot_logits, targets) + 0.3 * nn.functional.cross_entropy(
                    family_logits, self.family_target[targets]
                )
                total += float(loss.item()) * len(features)
        return total / len(samples)

    def evaluate(self, samples: Sequence[Sample]) -> Dict[str, object]:
        """Evaluate and return real metrics (no estimated or fabricated numbers)."""
        if not samples:
            return {"note": "no evaluation samples", "metrics": {}}
        loader = self._loader(samples, [], shuffle=False)
        self.model.eval()
        targets: List[int] = []
        predictions: List[int] = []
        top3: List[List[int]] = []
        family_predictions: List[int] = []
        with torch.no_grad():
            for features, shot_target, family_target, _ in loader:
                features = features.to(self.device)
                family_logits, shot_logits, _ = self.model(features)
                probs = torch.softmax(shot_logits, dim=-1).cpu().numpy()
                predictions.extend(np.argmax(probs, axis=1).tolist())
                top3.extend(np.argsort(probs, axis=1)[:, -3:][:, ::-1].tolist())
                family_predictions.extend(torch.argmax(family_logits, dim=-1).cpu().tolist())
                targets.extend(shot_target.tolist())
        metrics = classification_metrics(
            targets=targets,
            predictions=predictions,
            top3=top3,
            family_targets=self._family_indices(samples),
            family_predictions=family_predictions,
            ids=self.registry.ids,
        )
        return {"samples": len(samples), "metrics": metrics}

    def _save_checkpoint(self) -> None:
        output = self.config.get("output", {}).get("checkpoint", "runs/best.pt")
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.model.state_dict(),
            "model_config": self.model_cfg.__dict__,
            "ids": self.registry.ids,
            "families": self.registry.families,
        }, path)

    def export(self) -> bool:
        """Export ONNX if configured. Returns whether export succeeded."""
        output = self.config.get("output", {})
        onnx_path = output.get("onnx")
        if not onnx_path:
            return False
        try:
            export_onnx(self.model, str(onnx_path), self.model_cfg.input_dim, int(self.config.get("model", {}).get("max_frames", 120)))
            return True
        except Exception as exc:  # pragma: no cover - ONNX exporter optional
            print(f"ONNX export skipped: {exc}")
            return False

    def save_report(self, report: Dict[str, object]) -> None:
        """Write metrics JSON and confusion image."""
        output = self.config.get("output", {})
        metrics_path = Path(output.get("metrics_json", "runs/metrics.json"))
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        confusion = report.get("metrics", {}).get("confusion") if isinstance(report.get("metrics"), dict) else None
        if confusion:
            save_confusion_png(confusion, self.registry.ids, str(output.get("confusion_png", "runs/confusion.png")))


def run_smoke(registry: Optional[LabelRegistry] = None) -> Dict[str, object]:
    """Train and evaluate on tiny synthetic data to verify the full loop."""
    registry = registry or load_default_labels()
    config = load_yaml(config_path("train.yaml"))
    config["train"]["epochs"] = 2
    config["train"]["batch_size"] = 8
    config["train"]["early_stop_patience"] = 2
    samples = make_smoke_samples(registry, per_class=2, dim=int(config["model"]["input_dim"]))
    train, val, test = grouped_split(samples, val_frac=0.15, test_frac=0.15, seed=config["seed"])
    trainer = Trainer(config, registry)
    report = trainer.fit(train, val, test)
    trainer.save_report(report)
    exported = trainer.export()
    report["onnx_exported"] = exported
    return report


def train_from_config(config_path_value: str | Path, smoke: bool = False) -> Dict[str, object]:
    """Train from a YAML config, optionally with folder-per-class data."""
    config = load_yaml(config_path_value)
    registry = load_default_labels()
    if smoke:
        return run_smoke(registry)
    folder = config.get("data", {}).get("features_dir", "data/features")
    dataset = FolderPerClassDataset.from_dir(folder, registry)
    train, val, test = grouped_split(
        dataset.samples,
        val_frac=float(config.get("data", {}).get("val_frac", 0.15)),
        test_frac=float(config.get("data", {}).get("test_frac", 0.15)),
        seed=int(config.get("seed", 42)),
    )
    trainer = Trainer(config, registry)
    report = trainer.fit(train, val, test)
    trainer.save_report(report)
    report["onnx_exported"] = trainer.export()
    return report
