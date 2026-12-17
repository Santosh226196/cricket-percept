#!/usr/bin/env python
"""Build the cricket shot classification dataset (spec section 27).

Extracts the archive if needed, indexes every clip, honours the dataset's own
train/val/test split, probes each clip's duration, and writes
``datasets/shots/index.csv`` plus a summary.

    python scripts/prepare_shot_dataset.py
    python scripts/prepare_shot_dataset.py --verify   # decode-check every clip
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.config import load_config  # noqa: E402
from cricketvision.constants import DATASETS_DIR, RAW_DIR, SHOT_CLASSES  # noqa: E402
from cricketvision.data.download import extract_archive  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402
from cricketvision.shots.dataset import build_index, iter_clips  # noqa: E402

log = get_logger(__name__)


def verify_clips(records, sample: int | None = None) -> dict:
    """Open every clip and confirm it decodes, reporting any that do not."""
    import cv2

    subset = records if sample is None else records[:sample]
    broken: list[str] = []
    frame_counts: list[int] = []

    log.info("Verifying %d clip(s) decode correctly...", len(subset))
    for index, record in enumerate(subset):
        cap = cv2.VideoCapture(str(record.path))
        ok, frame = cap.read()
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ok or frame is None:
            broken.append(str(record.path))
        else:
            frame_counts.append(count)
        if (index + 1) % 250 == 0:
            log.info("  %d/%d verified", index + 1, len(subset))

    return {
        "checked": len(subset),
        "broken": broken,
        "n_broken": len(broken),
        "frames": {
            "min": min(frame_counts) if frame_counts else 0,
            "max": max(frame_counts) if frame_counts else 0,
            "mean": round(sum(frame_counts) / len(frame_counts), 1) if frame_counts else 0,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the cricket shot dataset")
    parser.add_argument("--source", default=None, help="directory containing the clips")
    parser.add_argument("--output", default=None, help="dataset output directory")
    parser.add_argument("--extract", action="store_true", help="extract the archive first")
    parser.add_argument("--copy", action="store_true",
                        help="copy clips into split directories (uses extra disk)")
    parser.add_argument("--verify", action="store_true", help="decode-check every clip")
    parser.add_argument("--verify-sample", type=int, default=None,
                        help="decode-check only the first N clips")
    parser.add_argument("--no-probe", action="store_true",
                        help="skip reading fps/duration (much faster)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config("shots")

    raw_root = RAW_DIR / "shots"
    source = Path(args.source) if args.source else raw_root / "extracted"
    output = Path(args.output) if args.output else DATASETS_DIR / "shots"

    # --- extract ------------------------------------------------------------
    archive = raw_root / "cricketshot.tar.gz"
    if args.extract or (not source.exists() and archive.exists()):
        if not archive.exists():
            log.error(
                "Archive not found at %s. Download it first:\n"
                "  python scripts/download_datasets.py --shots", archive,
            )
            return 1
        extract_archive(archive, source)

    if not source.exists():
        log.error(
            "No clips found at %s.\nDownload and extract the dataset first:\n"
            "  python scripts/download_datasets.py --shots", source,
        )
        return 1

    # --- index --------------------------------------------------------------
    print("=" * 78)
    print("Building the cricket shot dataset index")
    print("=" * 78)

    clips = iter_clips(source)
    print(f"\nFound {len(clips)} genuine video clip(s) under {source}")
    if not clips:
        log.error("No usable clips. The archive may have extracted incorrectly.")
        return 1

    records = build_index(
        source,
        output,
        classes=list(cfg.get("dataset.classes", SHOT_CLASSES)),
        ratios=dict(cfg.section("dataset.splits").to_dict() or {}) or None,
        seed=int(cfg.get("dataset.seed", 42)),
        copy_files=args.copy,
        probe_metadata=not args.no_probe,
    )

    # --- report -------------------------------------------------------------
    per_split: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    for record in records:
        per_split[record.split][record.label] += 1

    print(f"\n{'Class':<14}{'train':>8}{'val':>8}{'test':>8}{'total':>8}")
    print("-" * 46)
    for label in SHOT_CLASSES:
        train = per_split["train"][label]
        val = per_split["val"][label]
        test = per_split["test"][label]
        print(f"{label:<14}{train:>8}{val:>8}{test:>8}{train + val + test:>8}")
    print("-" * 46)
    totals = [sum(per_split[s].values()) for s in ("train", "val", "test")]
    print(f"{'TOTAL':<14}{totals[0]:>8}{totals[1]:>8}{totals[2]:>8}{sum(totals):>8}")

    durations = [r.duration for r in records if r.duration > 0]
    if durations:
        print(
            f"\nClip duration: mean {sum(durations) / len(durations):.2f}s, "
            f"min {min(durations):.2f}s, max {max(durations):.2f}s"
        )
        clip_len = int(cfg.get("dataset.clip_len", 16))
        stride = int(cfg.get("dataset.frame_stride", 2))
        needed = clip_len * stride
        short = [r for r in records if 0 < r.n_frames < needed]
        if short:
            # Worth surfacing: those clips get their last frame repeated, which
            # is handled but slightly weakens the temporal signal.
            print(
                f"\n{len(short)} clip(s) have fewer than the {needed} frames a "
                f"clip_len={clip_len} / stride={stride} window wants. Their final "
                f"frame is repeated to pad, which is handled but reduces motion "
                f"information — consider clip_len=8 or frame_stride=1 for these."
            )

    # --- verify -------------------------------------------------------------
    if args.verify or args.verify_sample:
        report = verify_clips(records, args.verify_sample)
        path = output / "verification.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if report["n_broken"]:
            print(f"\n{report['n_broken']} clip(s) failed to decode — see {path}")
        else:
            print(f"\nAll {report['checked']} checked clip(s) decode correctly.")

    print(f"\nIndex written to {output / 'index.csv'}")
    print("\nNext:  python scripts/train_shots.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
