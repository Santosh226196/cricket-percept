"""Factory for optional pose backends."""

from __future__ import annotations

from typing import Optional

from .base import PoseBackend


def available_backends() -> list[str]:
    """Return installed pose backend names."""
    names: list[str] = []
    try:
        import ultralytics  # noqa: F401

        names.append("yolo")
    except ImportError:
        pass
    try:
        import mediapipe  # noqa: F401

        names.append("mediapipe")
    except ImportError:
        pass
    return names


def create_pose_backend(name: str = "auto", model: str = "", confidence: float = 0.5) -> PoseBackend:
    """Create a pose backend by name, using the first available when ``auto``."""
    requested = (name or "auto").lower()
    installed = available_backends()
    if requested == "auto":
        requested = installed[0] if installed else "none"
    if requested == "yolo":
        from .yolo_backend import YoloPoseBackend

        return YoloPoseBackend(model=model or "yolo11n-pose.pt", confidence=confidence)
    if requested == "mediapipe":
        from .mediapipe_backend import MediaPipePoseBackend

        return MediaPipePoseBackend(min_detection_confidence=confidence)
    raise RuntimeError(
        f"No pose backend available (requested={name!r}, installed={installed}). "
        "Install ultralytics or mediapipe, or pass --smoke for synthetic data."
    )


def default_pose_model(name: Optional[str] = None) -> str:
    """Return the default checkpoint for a backend."""
    return "yolo11n-pose.pt" if name in (None, "auto", "yolo") else ""
