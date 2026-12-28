"""OpenCV-backed video readers and writers with FPS normalisation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


@dataclass
class VideoMeta:
    """Basic video metadata used by the pipeline."""

    fps: float
    frames: int
    width: int
    height: int
    duration_s: float


def _cv2():
    """Import OpenCV lazily so unit tests can run without video support."""
    import cv2

    return cv2


def open_video(path: str | Path) -> tuple[object, VideoMeta]:
    """Open a video file and return ``(capture, metadata)``."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps <= 1e-3:
        fps = 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frames / fps if frames > 0 else 0.0
    return cap, VideoMeta(fps=fps, frames=frames, width=width, height=height, duration_s=duration)


def resize_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale a frame so its width does not exceed ``max_width``."""
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    cv2 = _cv2()
    scale = max_width / float(frame.shape[1])
    size = (max_width, max(1, int(round(frame.shape[0] * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class VideoReader:
    """Iterate frames at a normalised target FPS."""

    def __init__(self, path: str | Path, target_fps: float = 30.0, max_width: int = 960) -> None:
        self.path = str(path)
        self.target_fps = float(target_fps) if target_fps > 0 else 30.0
        self.max_width = int(max_width)
        self.cap, self.meta = open_video(path)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield ``(frame_index, timestamp_s, frame)`` at the target FPS."""
        cv2 = _cv2()
        step = max(1.0, self.meta.fps / self.target_fps)
        index = 0
        taken = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            keep = (index + 1e-6) >= taken * step
            index += 1
            if not keep:
                continue
            frame = resize_frame(frame, self.max_width)
            yield taken, taken / self.target_fps, frame
            taken += 1

    def read_all(self, max_frames: Optional[int] = None) -> tuple[list[np.ndarray], VideoMeta]:
        """Read all normalised frames into memory (bounded by ``max_frames``)."""
        frames: list[np.ndarray] = []
        for _, _, frame in self:
            frames.append(frame)
            if max_frames is not None and len(frames) >= max_frames:
                break
        return frames, self.meta

    def release(self) -> None:
        """Release the underlying OpenCV capture."""
        self.cap.release()


class VideoWriter:
    """Write annotated frames to an MP4 file."""

    def __init__(self, path: str | Path, fps: float, width: int, height: int) -> None:
        cv2 = _cv2()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.size = (int(width), int(height))
        self.writer = cv2.VideoWriter(str(out), fourcc, float(fps), self.size)
        if not self.writer.isOpened():
            raise IOError(f"Could not open output video: {out}")

    def write(self, frame: np.ndarray) -> None:
        """Write one frame, resizing it to the writer's configured size."""
        cv2 = _cv2()
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def release(self) -> None:
        """Finalise the output file."""
        self.writer.release()
