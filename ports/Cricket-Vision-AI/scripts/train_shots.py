#!/usr/bin/env python
"""Train the cricket shot classifier (spec sections 27-30).

    python scripts/train_shots.py
    python scripts/train_shots.py --arch cnn_lstm --epochs 25
    python scripts/train_shots.py --arch r2plus1d --batch-size 8 --epochs 40

Architectures: ``cnn_lstm`` (the spec's baseline), ``r3d18``, ``r2plus1d``
(default) and ``timesformer_lite``. Running several and comparing is the point;
each run writes its confusion matrix and classification report to
``outputs/shots/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.config import load_config  # noqa: E402
from cricketvision.constants import DATASETS_DIR  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402
from cricketvision.shots.models import ARCHITECTURES, native_imgsz  # noqa: E402
from cricketvision.shots.train import train_shot_classifier  # noqa: E402

log = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the cricket shot classifier")
    parser.add_argument("--config", default="shots")
    parser.add_argument("--arch", choices=list(ARCHITECTURES), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--clip-len", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None, help="checkpoint directory")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="train from scratch (expect much worse results)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved config and exit")
    args = parser.parse_args()

    setup_logging()

    index = DATASETS_DIR / "shots" / "index.csv"
    if not index.exists():
        log.error(
            "Shot dataset index not found at %s.\nBuild it first:\n"
            "  python scripts/download_datasets.py --shots\n"
            "  python scripts/prepare_shot_dataset.py", index,
        )
        return 1

    overrides: dict = {}
    if args.arch:
        overrides.setdefault("model", {})["arch"] = args.arch
    if args.no_pretrained:
        overrides.setdefault("model", {})["pretrained"] = False
    for key, value in (
        ("epochs", args.epochs),
        ("batch_size", args.batch_size),
        ("lr", args.lr),
        ("num_workers", args.workers),
        ("device", args.device),
    ):
        if value is not None:
            overrides.setdefault("train", {})[key] = value
    for key, value in (("clip_len", args.clip_len), ("imgsz", args.imgsz)):
        if value is not None:
            overrides.setdefault("dataset", {})[key] = value
    if args.output:
        overrides.setdefault("output", {})["dir"] = args.output

    cfg = load_config(args.config).merged(overrides) if overrides else load_config(args.config)

    print("=" * 78)
    print("CricketVision AI — shot classifier training")
    print("=" * 78)
    print(f"  architecture : {cfg.get('model.arch')}")
    print(f"  pretrained   : {cfg.get('model.pretrained')}")
    print(f"  epochs       : {cfg.get('train.epochs')}")
    print(f"  batch size   : {cfg.get('train.batch_size')} "
          f"(x{cfg.get('train.accumulate')} accumulation)")
    arch = str(cfg.get("model.arch", "r2plus1d"))
    imgsz = cfg.get("dataset.imgsz")
    imgsz_note = f"{imgsz}px" if imgsz is not None else f"{native_imgsz(arch)}px (native)"
    print(f"  clip         : {cfg.get('dataset.clip_len')} frames, "
          f"stride {cfg.get('dataset.frame_stride')}, {imgsz_note}")
    print(f"  lr           : {cfg.get('train.lr')}")
    print(f"  device       : {cfg.get('train.device')}")
    print(f"  classes      : {len(cfg.get('dataset.classes', []))}")
    print("=" * 78)

    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=2, default=str))
        return 0

    result = train_shot_classifier(args.config, overrides=overrides, resume=args.resume)

    print("\n" + "=" * 78)
    print("Training complete")
    print("=" * 78)
    print(f"  best epoch      : {result.best_epoch}")
    print(f"  best macro-F1   : {result.best_macro_f1:.4f}")
    print(f"  best accuracy   : {result.best_accuracy:.4f}")
    print(f"  checkpoint      : {result.checkpoint}")

    report = result.test_report
    if report:
        print(f"\n  TEST accuracy   : {report['accuracy']:.4f}")
        print(f"  TEST macro-F1   : {report['macro_f1']:.4f}")
        print(f"\n  {'Class':<14}{'Prec':>8}{'Recall':>8}{'F1':>8}{'Support':>9}")
        print("  " + "-" * 47)
        for name, row in report["per_class"].items():
            print(f"  {name:<14}{row['precision']:>8.3f}{row['recall']:>8.3f}"
                  f"{row['f1']:>8.3f}{row['support']:>9}")

        confusions = report.get("top_confusions") or []
        if confusions:
            print("\n  Most common confusions:")
            for entry in confusions[:6]:
                print(f"    {entry['truth']:>12} -> {entry['predicted']:<12} "
                      f"{entry['count']:>3}  ({entry['rate'] * 100:.0f}% of that class)")

    print("\n  Reports and plots: outputs/shots/")
    print("\nNext:  python scripts/run_pipeline.py --video your_video.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
