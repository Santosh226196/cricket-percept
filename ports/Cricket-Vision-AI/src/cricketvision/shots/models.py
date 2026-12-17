"""Shot classification architectures (spec section 29).

Four options, spanning the spec's "baseline" and "advanced" tiers:

* ``cnn_lstm`` — the spec's stated baseline: a 2D CNN encodes each frame, an
  LSTM consumes the sequence. Cheap, interpretable, and a genuine baseline
  rather than a strawman (the encoder is ImageNet-pretrained).
* ``r3d18`` — 3D ResNet-18, Kinetics-400 pretrained. Learns spatio-temporal
  filters jointly.
* ``r2plus1d`` — factorises 3D convolution into 2D spatial + 1D temporal. Same
  parameter budget as r3d18 but consistently stronger, and the default here.
* ``timesformer_lite`` — a CNN encoder followed by a small transformer over the
  temporal axis. The spec's "Vision Transformer / video model" tier, sized to
  fit alongside everything else in 12 GB.

All four take ``(B, C, T, H, W)`` and return ``(B, n_classes)`` logits, so the
training loop is architecture-agnostic.
"""

from __future__ import annotations

from typing import Any

from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

ARCHITECTURES = ("cnn_lstm", "r3d18", "r2plus1d", "timesformer_lite")

#: The spatial size each architecture's pretrained weights were trained at.
#:
#: This is not a performance knob. The 3D ResNets are Kinetics-400 pretrained at
#: 112x112, so feeding them 224 both quadruples the cost of every clip and puts
#: the pretrained filters at the wrong scale — the thing the pretraining was
#: for. The 2D-encoder architectures wrap an ImageNet backbone and want 224 for
#: the same reason. A single shared `dataset.imgsz` cannot be right for both.
NATIVE_IMGSZ: dict[str, int] = {
    "cnn_lstm": 224,
    "timesformer_lite": 224,
    "r3d18": 112,
    "r2plus1d": 112,
    "mc3": 112,
}


def native_imgsz(arch: str) -> int:
    """The input size ``arch``'s pretrained weights expect."""
    return NATIVE_IMGSZ.get(arch.lower(), 224)


def build_model(
    arch: str = "r2plus1d",
    n_classes: int = 10,
    *,
    pretrained: bool = True,
    dropout: float = 0.5,
):
    """Construct a shot classifier by name."""
    arch = arch.lower()
    if arch == "cnn_lstm":
        return CNNLSTM(n_classes, pretrained=pretrained, dropout=dropout)
    if arch == "timesformer_lite":
        return TimeSformerLite(n_classes, pretrained=pretrained, dropout=dropout)
    if arch in {"r3d18", "r2plus1d", "mc3"}:
        return _build_torchvision_video(arch, n_classes, pretrained, dropout)
    raise ValueError(f"Unknown architecture {arch!r}. Available: {ARCHITECTURES}")


def _build_torchvision_video(arch: str, n_classes: int, pretrained: bool, dropout: float):
    import torch.nn as nn
    from torchvision.models import video as tv_video

    factories = {
        "r3d18": (tv_video.r3d_18, "R3D_18_Weights"),
        "r2plus1d": (tv_video.r2plus1d_18, "R2Plus1D_18_Weights"),
        "mc3": (tv_video.mc3_18, "MC3_18_Weights"),
    }
    factory, weights_enum_name = factories[arch]

    weights = None
    if pretrained:
        try:
            weights_enum = getattr(tv_video, weights_enum_name)
            weights = weights_enum.KINETICS400_V1
        except AttributeError:  # pragma: no cover - very old torchvision
            log.warning("Kinetics weights unavailable for %s; training from scratch", arch)

    model = factory(weights=weights)
    in_features = model.fc.in_features
    # Dropout before the head matters here: ~1,250 training clips against a
    # 33M-parameter backbone overfits within a handful of epochs otherwise.
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, n_classes))
    log.info("Built %s (pretrained=%s) with %d output classes", arch, bool(weights), n_classes)
    return model


class CNNLSTM:
    """Factory shim so the class can be referenced before torch is imported."""

    def __new__(cls, n_classes: int, *, pretrained: bool = True, dropout: float = 0.5):
        import torch
        import torch.nn as nn
        from torchvision import models

        class _CNNLSTM(nn.Module):
            """Frame encoder + LSTM sequence model (spec section 29 baseline)."""

            def __init__(self) -> None:
                super().__init__()
                weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                backbone = models.resnet18(weights=weights)
                self.feature_dim = backbone.fc.in_features
                backbone.fc = nn.Identity()
                self.encoder = backbone

                self.lstm = nn.LSTM(
                    input_size=self.feature_dim,
                    hidden_size=256,
                    num_layers=2,
                    batch_first=True,
                    bidirectional=True,
                    dropout=0.3,
                )
                # Attention pooling over time rather than taking the last hidden
                # state: the informative frames are around bat-ball contact, which
                # is rarely the final frame of the clip.
                self.attention = nn.Sequential(
                    nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 1)
                )
                self.head = nn.Sequential(
                    nn.Dropout(dropout), nn.Linear(512, n_classes)
                )

            def forward(self, x):  # x: (B, C, T, H, W)
                b, c, t, h, w = x.shape
                frames = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
                features = self.encoder(frames).view(b, t, self.feature_dim)
                sequence, _ = self.lstm(features)  # (B, T, 512)
                weights = torch.softmax(self.attention(sequence), dim=1)  # (B, T, 1)
                pooled = (sequence * weights).sum(dim=1)  # (B, 512)
                return self.head(pooled)

            def freeze_backbone(self, frozen: bool = True) -> None:
                for param in self.encoder.parameters():
                    param.requires_grad = not frozen

        model = _CNNLSTM()
        log.info("Built cnn_lstm (ResNet-18 encoder + BiLSTM, attention pooled)")
        return model


class TimeSformerLite:
    """CNN encoder + temporal transformer encoder."""

    def __new__(cls, n_classes: int, *, pretrained: bool = True, dropout: float = 0.5):
        import torch
        import torch.nn as nn
        from torchvision import models

        class _TimeSformerLite(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
                backbone = models.resnet34(weights=weights)
                self.feature_dim = backbone.fc.in_features
                backbone.fc = nn.Identity()
                self.encoder = backbone

                d_model = 384
                self.project = nn.Linear(self.feature_dim, d_model)
                self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
                # Learned positional embedding over a fixed 64-frame budget;
                # clips are 16 frames, so this leaves headroom for longer inputs.
                self.pos_embed = nn.Parameter(torch.zeros(1, 65, d_model))
                nn.init.trunc_normal_(self.cls_token, std=0.02)
                nn.init.trunc_normal_(self.pos_embed, std=0.02)

                layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=6,
                    dim_feedforward=d_model * 4,
                    dropout=0.1,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                self.transformer = nn.TransformerEncoder(layer, num_layers=4)
                self.norm = nn.LayerNorm(d_model)
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

            def forward(self, x):  # (B, C, T, H, W)
                b, c, t, h, w = x.shape
                frames = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
                features = self.encoder(frames).view(b, t, self.feature_dim)
                tokens = self.project(features)

                cls = self.cls_token.expand(b, -1, -1)
                tokens = torch.cat([cls, tokens], dim=1)
                tokens = tokens + self.pos_embed[:, : tokens.size(1)]
                encoded = self.transformer(tokens)
                return self.head(self.norm(encoded[:, 0]))

            def freeze_backbone(self, frozen: bool = True) -> None:
                for param in self.encoder.parameters():
                    param.requires_grad = not frozen

        model = _TimeSformerLite()
        log.info("Built timesformer_lite (ResNet-34 encoder + 4-layer temporal transformer)")
        return model


def freeze_backbone(model, frozen: bool = True) -> None:
    """Freeze/unfreeze the feature extractor of any of the architectures."""
    if hasattr(model, "freeze_backbone"):
        model.freeze_backbone(frozen)
        return
    # torchvision video models: everything except the classifier head.
    for name, param in model.named_parameters():
        if not name.startswith("fc"):
            param.requires_grad = not frozen


def count_parameters(model) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "total_millions": round(total / 1e6, 2),
        "trainable_millions": round(trainable / 1e6, 2),
    }
