#!/usr/bin/env python
"""Train the cricket object detector (spec sections 13, 14).

    python scripts/train_detector.py --experiment E1
    python scripts/train_detector.py --experiment E3 --epochs 150
    python scripts/train_detector.py --all            # run the whole sweep
    python scripts/train_detector.py --list

Experiments are defined in ``configs/training.yaml`` and each changes exactly
one factor from its predecessor, so the resulting table attributes the mAP
difference to a cause. Every run appends to
``outputs/experiments/experiments.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.config import load_config, resolve_path  # noqa: E402
from cricketvision.constants import MODELS_DIR  # noqa: E402
from cricketvision.detection.train import (  # noqa: E402
    resolve_experiment,
    run_all_experiments,
    train_detector,
)
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the cricket object detector")
    parser.add_argument("--config", default="training")
    parser.add_argument("--experiment", "-e", default="E1", help="experiment ID (see --list)")
    parser.add_argument("--all", action="store_true", help="run every experiment in order")
    parser.add_argument("--list", action="store_true", help="list the experiments and exit")
    parser.add_argument("--model", default=None, help="override the model, e.g. yolo11m.pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--data", default=None, help="override the dataset YAML")
    parser.add_argument("--resume", action="store_true",
                        help="continue this experiment from its last checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved config only")
    parser.add_argument("--no-promote", action="store_true",
                        help="do not copy the best weights to models/detector/best.pt")
    parser.add_argument("--promote-only", action="store_true",
                        help="promote this experiment's already-trained weights and exit")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    if args.list:
        print("Experiments in", cfg.source)
        print("-" * 78)
        for key in sorted(cfg.section("experiments")):
            spec = cfg.section(f"experiments.{key}")
            print(f"  {key}  {spec.get('name', '')}")
            print(f"      {spec.get('description', '')}")
            print(f"      model={spec.get('model')} imgsz={spec.get('imgsz')} "
                  f"aug={spec.get('augmentation')} data={spec.get('dataset_variant')}")
        return 0

    dataset_yaml = resolve_path(args.data or cfg.get("dataset.yaml"))
    if dataset_yaml is None or not dataset_yaml.exists():
        log.error(
            "Dataset config not found at %s.\nBuild the dataset first:\n"
            "  python scripts/download_datasets.py --detection\n"
            "  python scripts/prepare_detection_dataset.py", dataset_yaml,
        )
        return 1

    overrides: dict = {}
    for key, value in (
        ("model", args.model),
        ("epochs", args.epochs),
        ("batch", args.batch),
        ("imgsz", args.imgsz),
        ("device", args.device),
        ("workers", args.workers),
    ):
        if value is not None:
            overrides[key] = value

    if args.all:
        print("Running every experiment — this takes a while.")
        records = run_all_experiments(args.config)
        print("\n" + "=" * 78)
        print(f"{'Exp':<5}{'Model':<14}{'imgsz':>7}{'mAP50':>9}{'mAP50-95':>10}"
              f"{'P':>8}{'R':>8}")
        print("-" * 78)
        for record in records:
            if "error" in record:
                print(f"{record['experiment']:<5}{'FAILED':<14}{'':<42}")
                continue
            print(
                f"{record['experiment']:<5}{str(record.get('model', '')):<14}"
                f"{record.get('imgsz', ''):>7}{record.get('mAP50', 0):>9.4f}"
                f"{record.get('mAP50_95', 0):>10.4f}{record.get('precision', 0):>8.4f}"
                f"{record.get('recall', 0):>8.4f}"
            )
        print("=" * 78)
        best = max(
            (r for r in records if "error" not in r),
            key=lambda r: r.get("mAP50_95", 0),
            default=None,
        )
        if best and not args.no_promote:
            _promote(best.get("weights", ""), best)
        return 0

    try:
        spec = resolve_experiment(cfg, args.experiment)
    except KeyError as exc:
        log.error("%s", exc)
        return 1

    print("=" * 78)
    print(f"Experiment {spec.experiment_id} — {spec.name}")
    print(f"  {spec.description}")
    print("=" * 78)

    if args.promote_only:
        return _promote_only(spec)

    record = train_detector(
        args.config, args.experiment, overrides=overrides, dry_run=args.dry_run,
        resume=args.resume,
    )
    if args.dry_run:
        return 0

    print("\n" + "=" * 78)
    print("Training complete")
    print("=" * 78)
    print(f"  mAP@50      : {record.get('mAP50', 0):.4f}")
    print(f"  mAP@50-95   : {record.get('mAP50_95', 0):.4f}")
    print(f"  Precision   : {record.get('precision', 0):.4f}")
    print(f"  Recall      : {record.get('recall', 0):.4f}")
    if record.get("fps"):
        print(f"  Speed       : {record.get('total_ms_per_image', 0):.1f} ms/image "
              f"({record['fps']:.1f} FPS)")

    per_class = record.get("per_class_map50_95")
    if per_class:
        print("\n  Per-class mAP@50-95:")
        for name, value in sorted(per_class.items(), key=lambda kv: kv[1], reverse=True):
            print(f"    {name:<16}{value:.4f}")
    for name in record.get("classes_not_evaluated") or []:
        print(f"    {name:<16}     — no instances in the validation split")

    weights = record.get("weights", "")
    if weights and not args.no_promote:
        _promote(weights, record)

    print("\nNext:")
    print("  python -m cricketvision.detection.evaluate --split test --errors")
    print("  python scripts/run_pipeline.py --video your_video.mp4")
    return 0


def _promote_only(spec) -> int:
    """Promote an experiment that has already been trained, without retraining.

    The recommended workflow makes this necessary: a control experiment is run
    with `--no-promote` so it cannot displace the detector in service, and then
    — if it wins — it has to be promoted. Until now promotion happened only as a
    side effect of training, so the only ways to act on a control's result were
    to retrain it for hours or to copy `best.pt` by hand, which loses the
    provenance record that `build_docs_assets.py` reads to pick the README's
    figures.

    The experiment's metrics come from the row its own run appended to
    `experiments.csv`, so the promotion record carries the same numbers it would
    have carried at the end of training.
    """
    weights = Path(spec.params.get("project", "runs/detect")) / spec.run_name / "weights" / "best.pt"
    if not weights.exists():
        log.error(
            "No trained weights for %s at %s. Train it first:\n"
            "  python scripts/train_detector.py --experiment %s",
            spec.experiment_id, weights, spec.experiment_id,
        )
        return 1
    _promote(str(weights), _recorded_metrics(spec.experiment_id))
    return 0


def _recorded_metrics(experiment_id: str) -> dict:
    """The last row this experiment wrote to `experiments.csv`, if any."""
    import csv

    from cricketvision.constants import OUTPUTS_DIR

    path = OUTPUTS_DIR / "experiments" / "experiments.csv"
    if not path.exists():
        log.warning("No experiments.csv; promoting without recorded metrics")
        return {"experiment": experiment_id}
    rows = [
        row
        for row in csv.DictReader(path.open(encoding="utf-8"))
        if row.get("experiment") == experiment_id
    ]
    if not rows:
        log.warning("%s has no row in experiments.csv", experiment_id)
        return {"experiment": experiment_id}
    row = rows[-1]
    return {
        "experiment": row.get("experiment"),
        "name": row.get("name"),
        "save_dir": row.get("save_dir"),
        "mAP50": float(row["mAP50"]) if row.get("mAP50") else None,
        "mAP50_95": float(row["mAP50_95"]) if row.get("mAP50_95") else None,
    }


def _promote(weights: str, record: dict | None = None) -> None:
    """Copy the best checkpoint to the path the pipeline loads by default.

    A provenance file is written beside it, because the copy itself says
    nothing about where it came from. Without one, everything downstream has to
    guess which run produced the promoted detector — and the obvious guess, the
    most recently trained run, is wrong the moment an experiment is run with
    `--no-promote`, which is how a control experiment is supposed to be run.
    `scripts/build_docs_assets.py` was guessing that way, so E4 finishing would
    have put its training curves in the README under E3's numbers.

    The digest makes the record checkable rather than merely asserted: if
    someone drops a different `best.pt` in by hand, it no longer matches.
    """
    source = Path(weights)
    if not source.exists():
        log.warning("Best weights not found at %s; nothing promoted", source)
        return
    target = MODELS_DIR / "detector" / "best.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    record = record or {}
    provenance = {
        "experiment": record.get("experiment"),
        "name": record.get("name"),
        "run_dir": record.get("save_dir"),
        "source_weights": str(source),
        "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": _digest(target),
        "val_mAP50": record.get("mAP50"),
        "val_mAP50_95": record.get("mAP50_95"),
    }
    (target.parent / "best.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\n  Promoted weights -> {target}")
    print(f"  Provenance       -> {target.parent / 'best.json'}")
    print("  The pipeline and API will now use this detector instead of the COCO fallback.")


def _digest(path: Path) -> str:
    """SHA-256 of a file, read in chunks — these weights are tens of MB."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
