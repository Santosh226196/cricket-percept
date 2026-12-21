"""Lightweight temporal keypoint classifier with a hierarchical output head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from ..data.labels import LabelRegistry
from .rule_based import ShotPrediction


class TemporalShotModel(nn.Module):
    """BiLSTM over normalised keypoint features with family/specific heads."""

    def __init__(
        self,
        input_dim: int,
        num_shots: int,
        num_families: int,
        hidden_dim: int = 128,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """Create the temporal encoder and two classification heads."""
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=int(input_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(layers),
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if layers > 1 else 0.0,
        )
        width = hidden_dim * 2
        self.attention = nn.Sequential(nn.Linear(width, 1), nn.Tanh())
        self.norm = nn.LayerNorm(width)
        self.family_head = nn.Linear(width, int(num_families))
        self.shot_head = nn.Linear(width, int(num_shots))

    def forward(self, batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(family_logits, shot_logits, pooled_embedding)``."""
        encoded, _ = self.encoder(batch)
        weights = torch.softmax(self.attention(encoded), dim=1)
        pooled = torch.sum(encoded * weights, dim=1)
        pooled = self.norm(pooled)
        return self.family_head(pooled), self.shot_head(pooled), pooled


@dataclass
class ModelConfig:
    """Hyperparameters for :class:`TemporalShotModel`."""

    input_dim: int = 130
    hidden_dim: int = 128
    layers: int = 2
    dropout: float = 0.2


def build_model(config: ModelConfig, registry: LabelRegistry) -> TemporalShotModel:
    """Build a model sized for ``registry``."""
    return TemporalShotModel(
        input_dim=config.input_dim,
        num_shots=len(registry.ids),
        num_families=len(registry.families),
        hidden_dim=config.hidden_dim,
        layers=config.layers,
        dropout=config.dropout,
    )


def family_targets(registry: LabelRegistry) -> torch.Tensor:
    """Return a tensor mapping each shot index to its family index."""
    family_index = {name: index for index, name in enumerate(registry.families)}
    values = []
    for label in registry.canonical:
        primary = label.family if label.family in family_index else label.also_families[0]
        values.append(family_index[primary])
    return torch.tensor(values, dtype=torch.long)


def predict_top(
    model: TemporalShotModel,
    matrix: np.ndarray,
    registry: LabelRegistry,
    device: Optional[str] = None,
    top_k: int = 3,
    gate_by_family: bool = True,
) -> List[ShotPrediction]:
    """Run a single feature matrix and return ranked specific shots."""
    torch_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.asarray(matrix, dtype=np.float32)).unsqueeze(0).to(torch_device)
    model.eval()
    with torch.no_grad():
        family_logits, shot_logits, _ = model(x)
    family_probs = torch.softmax(family_logits, dim=-1)[0].cpu().numpy()
    shot_probs = torch.softmax(shot_logits, dim=-1)[0].cpu().numpy()
    if gate_by_family:
        families = family_targets(registry).numpy()
        gated = shot_probs * family_probs[families]
        total = gated.sum()
        if total > 1e-8:
            shot_probs = gated / total
    order = np.argsort(shot_probs)[::-1][:max(1, top_k)]
    predictions: List[ShotPrediction] = []
    for index in order:
        label = registry.canonical[int(index)]
        family_index = int(family_targets(registry)[int(index)])
        family = registry.families[family_index]
        predictions.append(ShotPrediction(
            label.id, label.display, family, float(shot_probs[index]), "learned temporal model"
        ))
    return predictions


def export_onnx(model: TemporalShotModel, path: str, input_dim: int, frames: int = 120) -> None:
    """Export a trained model to ONNX with a fixed ``(1, frames, input_dim)`` input."""
    model.eval()
    dummy = torch.zeros(1, int(frames), int(input_dim))
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["keypoints"],
        output_names=["family_logits", "shot_logits", "embedding"],
        dynamic_axes={"keypoints": {0: "batch"}},
        opset_version=13,
    )


def family_distribution(shot_probabilities: Sequence[float], registry: LabelRegistry) -> Dict[str, float]:
    """Sum specific-shot probabilities into family probabilities."""
    result: Dict[str, float] = {name: 0.0 for name in registry.families}
    targets = family_targets(registry).tolist()
    for index, probability in enumerate(shot_probabilities):
        if index >= len(targets):
            break
        result[registry.families[int(targets[index])]] += float(probability)
    return result
