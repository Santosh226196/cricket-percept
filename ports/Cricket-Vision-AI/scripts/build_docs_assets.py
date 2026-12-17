"""Collect the README's figures from the artefacts a real run produced.

Spec section 59 asks the repository's front page to show the system working:
sample detections, training curves, confusion matrices, and a clip of the
annotated video. Every one of those already exists somewhere under `runs/` or
`outputs/` after training and a pipeline run — this script copies and composes
them into `docs/assets/` so the README references one stable path rather than a
run directory whose name encodes an experiment ID.

Nothing here generates a figure from scratch. If an input is missing the
script says which command produces it and moves on, so a partial checkout
produces a partial gallery rather than an error.

    python scripts/build_docs_assets.py

The one figure it does compose is the demo GIF, sampled from the annotated
video. GIFs are large and this one is destined for a git repository, so it is
deliberately short, downscaled and frame-skipped; the full annotated MP4 stays
in `outputs/` for anyone who wants to watch the whole thing.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from cricketvision.constants import MODELS_DIR, OUTPUTS_DIR, PROJECT_ROOT
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

ASSETS = PROJECT_ROOT / "docs" / "assets"
RUNS = PROJECT_ROOT / "runs" / "detect"


@dataclass
class Figure:
    """One README figure: where it comes from and how to make it if absent."""

    name: str
    source: Path
    produced_by: str

    def copy_into(self, destination: Path) -> bool:
        if not self.source.exists():
            log.warning("Missing %s — produce it with: %s", self.name, self.produced_by)
            return False
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.source, destination / self.name)
        log.info("%s <- %s", self.name, self.source.relative_to(PROJECT_ROOT))
        return True


def _promotion_record() -> dict:
    """What `_promote()` wrote beside the promoted weights, or an empty dict."""
    record = MODELS_DIR / "detector" / "best.json"
    if not record.exists():
        return {}
    try:
        return json.loads(record.read_text(encoding="utf-8")) or {}
    except json.JSONDecodeError:
        log.warning("%s is not readable JSON; ignoring it", record)
        return {}


def _promoted_experiment() -> str | None:
    """The experiment id of the promoted detector, e.g. ``E3``."""
    return _promotion_record().get("experiment")


def _detector_run() -> Path:
    """The run that produced the *promoted* detector, whichever experiment it was.

    Read from the provenance file `_promote()` writes beside the weights, not
    inferred. The obvious inference — the most recently trained run — is right
    only while every run is promoted, and a control experiment is deliberately
    trained with `--no-promote`: E4 at 832 px exists to be compared against the
    promoted E3, so under the mtime rule its curves would have replaced E3's in
    the README the moment it finished, captioned with E3's numbers.

    The mtime rule survives as a fallback for a checkout whose detector was
    promoted before provenance was recorded, and says so when it is used.
    """
    record = _promotion_record()
    if record:
        run_dir = record.get("run_dir")
        if run_dir and Path(run_dir).exists():
            return Path(run_dir)
        log.warning("best.json names a run directory that is gone: %s", run_dir)

    candidates = sorted(
        (p for p in RUNS.glob("*") if (p / "results.png").exists()),
        key=lambda p: (p / "results.png").stat().st_mtime,
        reverse=True,
    )
    if candidates:
        log.warning(
            "No promotion record; falling back to the newest run, %s. If that is not "
            "the promoted detector, re-promote it to write models/detector/best.json.",
            candidates[0].name,
        )
        return candidates[0]
    return RUNS / "missing"


def _detector_evaluation() -> Path:
    """Where the *promoted* detector's test-split figures were written.

    Scoped by experiment, because every evaluation used to write to one shared
    `outputs/detection/test/` and scoring a second experiment overwrote the
    first one's confusion matrix and PR curve in place. A control experiment is
    scored precisely so it can be compared against the promoted model, so the
    act of comparing would have replaced the promoted model's figures with the
    control's — under a caption still naming the promoted one.

    Falls back to the unscoped directory, which is where an evaluation run
    before this change left its output.
    """
    experiment = _promoted_experiment()
    if experiment:
        scoped = OUTPUTS_DIR / "detection" / experiment / "test"
        if scoped.exists():
            return scoped
    return OUTPUTS_DIR / "detection" / "test"


def figures() -> list[Figure]:
    detector = _detector_run()
    evaluation = _detector_evaluation()
    experiment = _promoted_experiment() or "E3"
    reel = OUTPUTS_DIR / "demo_reel"
    return [
        Figure(
            "detector_training.png",
            detector / "results.png",
            f"python scripts/train_detector.py --experiment {experiment}",
        ),
        Figure(
            "detector_confusion.png",
            evaluation / "confusion_matrix_normalized.png",
            f"cricketvision detect-eval --experiment {experiment} --split test",
        ),
        Figure(
            "detector_pr_curve.png",
            evaluation / "BoxPR_curve.png",
            f"cricketvision detect-eval --experiment {experiment} --split test",
        ),
        Figure(
            "shots_confusion.png",
            OUTPUTS_DIR / "shots" / "confusion_matrix.png",
            "cricketvision shots-train",
        ),
        Figure(
            "shots_training.png",
            OUTPUTS_DIR / "shots" / "training_curves.png",
            "cricketvision shots-train",
        ),
        Figure(
            "ball_trajectories.png",
            reel / "charts" / "ball_trajectories.png",
            "cricketvision pipeline --video data/samples/demo_reel.mp4",
        ),
        Figure(
            "shot_distribution.png",
            reel / "charts" / "shot_distribution.png",
            "cricketvision pipeline --video data/samples/demo_reel.mp4",
        ),
        Figure(
            "player_movement.png",
            reel / "charts" / "player_movement.png",
            "cricketvision pipeline --video data/samples/demo_reel.mp4",
        ),
        Figure(
            "dataset_classes.png",
            OUTPUTS_DIR / "dataset" / "class_distribution.png",
            "cricketvision data",
        ),
        Figure(
            "dataset_object_sizes.png",
            OUTPUTS_DIR / "dataset" / "object_sizes.png",
            "cricketvision data",
        ),
    ]


def _without_letterbox(image, threshold: int = 18):
    """Trim the black bars a broadcaster left around the frame.

    Row-wise mean brightness rather than a bounding box of non-black pixels:
    a single bright scoreboard pixel inside the bar would defeat the latter,
    and these frames have scoreboards.
    """
    grey = image.convert("L")
    width, height = grey.size
    pixels = grey.load()
    rows = [
        y
        for y in range(height)
        if sum(pixels[x, y] for x in range(0, width, 8)) / max(1, width // 8) > threshold
    ]
    if not rows or len(rows) < height * 0.3:
        return image
    return image.crop((0, rows[0], width, rows[-1] + 1))


def build_detection_montage(destination: Path, columns: int = 2) -> bool:
    """A single image of several annotated predictions.

    One prediction is an anecdote and eight are a wall; a 2x2 of frames the
    detector has never seen is what a reader can actually take in.
    """
    from PIL import Image

    sources = sorted((OUTPUTS_DIR / "notebook").glob("pred_*.jpg"))[:4]
    if not sources:
        log.warning(
            "Missing detections.jpg — produce it by executing "
            "notebooks/02_detection_analysis.ipynb"
        )
        return False

    tile = (720, 405)
    # Fit rather than stretch: the sources are broadcast frames of several
    # aspect ratios, and squeezing a 4:3 frame into a 16:9 tile makes the
    # detector's boxes look wrong when they are not. The letterbox bars the
    # broadcasters baked in are cropped first, or half the montage is black.
    images = []
    for path in sources:
        image = _without_letterbox(Image.open(path).convert("RGB"))
        image.thumbnail(tile, Image.LANCZOS)
        padded = Image.new("RGB", tile, (12, 16, 23))
        padded.paste(image, ((tile[0] - image.width) // 2, (tile[1] - image.height) // 2))
        images.append(padded)
    rows = (len(images) + columns - 1) // columns
    gap = 8
    canvas = Image.new(
        "RGB",
        (columns * tile[0] + (columns - 1) * gap, rows * tile[1] + (rows - 1) * gap),
        (12, 16, 23),
    )
    for index, image in enumerate(images):
        x = (index % columns) * (tile[0] + gap)
        y = (index // columns) * (tile[1] + gap)
        canvas.paste(image, (x, y))

    destination.mkdir(parents=True, exist_ok=True)
    out = destination / "detections.jpg"
    canvas.save(out, quality=82, optimize=True)
    log.info("detections.jpg <- %d annotated predictions", len(images))
    return True


def build_demo_gif(
    destination: Path,
    *,
    seconds: float = 8.0,
    start_seconds: float = 0.0,
    width: int = 640,
    fps: int = 8,
) -> bool:
    """A short loop of the annotated video, sized for a git repository.

    The full annotated MP4 is 35 MB; this is a few seconds of it at a third of
    the frame rate and half the width. It exists to show that the overlay is
    real, not to replace watching the video.
    """
    import cv2
    from PIL import Image

    source = OUTPUTS_DIR / "demo_reel" / "demo_reel_analysed.mp4"
    if not source.exists():
        log.warning(
            "Missing demo.gif — produce the annotated video with: "
            "cricketvision pipeline --video data/samples/demo_reel.mp4"
        )
        return False

    capture = cv2.VideoCapture(str(source))
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(source_fps / fps))
    first = int(start_seconds * source_fps)
    wanted = int(seconds * source_fps / stride)

    frames: list[Image.Image] = []
    index = 0
    try:
        while len(frames) < wanted:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= first and (index - first) % stride == 0:
                height = round(frame.shape[0] * width / frame.shape[1])
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            index += 1
    finally:
        capture.release()

    if not frames:
        log.warning("Missing demo.gif — %s decoded no frames", source.name)
        return False

    destination.mkdir(parents=True, exist_ok=True)
    out = destination / "demo.gif"
    # An adaptive palette per frame would look better and triple the size; one
    # shared 128-colour palette is the right trade for a README.
    quantised = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    quantised[0].save(
        out,
        save_all=True,
        append_images=quantised[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    log.info("demo.gif <- %d frames (%.1f MB)", len(frames), out.stat().st_size / 1e6)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSETS)
    parser.add_argument("--gif-seconds", type=float, default=8.0)
    parser.add_argument("--gif-start", type=float, default=0.0)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    written = sum(figure.copy_into(args.output) for figure in figures())
    written += build_detection_montage(args.output)
    if not args.no_gif:
        written += build_demo_gif(
            args.output, seconds=args.gif_seconds, start_seconds=args.gif_start
        )

    log.info("Wrote %d asset(s) -> %s", written, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
