#!/usr/bin/env python
"""Build the unified cricket detection dataset (spec sections 8-10, 12).

Runs the full Phase 2 sequence over every dataset in ``data/raw/``:

    validate -> map onto the unified ontology -> merge -> split -> visualise

and writes ``datasets/cricket/cricket.yaml`` ready for training, plus a
validation report, dataset statistics, plots and annotated sample grids.

    python scripts/prepare_detection_dataset.py
    python scripts/prepare_detection_dataset.py --sources fast_nuces
    python scripts/prepare_detection_dataset.py --no-duplicate-check   # faster
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.config import load_config  # noqa: E402
from cricketvision.constants import (  # noqa: E402
    CLASS_NAMES,
    DATASETS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
)
from cricketvision.data.download import discover_local_datasets  # noqa: E402
from cricketvision.data.merge import merge_datasets, read_source_classes  # noqa: E402
from cricketvision.data.ontology import Ontology  # noqa: E402
from cricketvision.data.split import split_pool  # noqa: E402
from cricketvision.data.stats import compute_all_splits, plot_stats, save_stats  # noqa: E402
from cricketvision.data.validate import validate_dataset  # noqa: E402
from cricketvision.data.visualize import class_legend, sample_grid  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the unified detection dataset")
    parser.add_argument("--sources", nargs="*", default=None,
                        help="subset of data/raw/ directories to use")
    parser.add_argument("--output", default=None, help="dataset output directory")
    parser.add_argument("--no-validate", action="store_true", help="skip annotation validation")
    parser.add_argument("--no-duplicate-check", action="store_true",
                        help="skip duplicate detection (much faster on large sets)")
    parser.add_argument("--keep-negatives", action="store_true",
                        help="keep images that end up with no boxes")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config("training")
    ontology = Ontology()

    output_root = Path(args.output) if args.output else DATASETS_DIR / "cricket"
    # Each dataset variant gets its own report directory. Without this, building
    # the primary-only variant would silently overwrite the merged variant's
    # statistics and plots, and the two are not comparable.
    default_root = DATASETS_DIR / "cricket"
    report_dir = OUTPUTS_DIR / "dataset"
    if output_root.resolve() != default_root.resolve():
        report_dir = OUTPUTS_DIR / f"dataset_{output_root.name}"
    report_dir.mkdir(parents=True, exist_ok=True)

    # --- discover -----------------------------------------------------------
    available = discover_local_datasets()
    if args.sources:
        selected = {k: v for k, v in available.items() if k in set(args.sources)}
        missing = set(args.sources) - set(selected)
        if missing:
            log.error("Requested source(s) not found in data/raw/: %s", sorted(missing))
            return 1
    else:
        # The shot-clip directory lives under data/raw/ too but is not a
        # detection dataset; exclude it explicitly.
        selected = {k: v for k, v in available.items() if k != "shots"}

    print("=" * 78)
    print("CricketVision AI — detection dataset preparation")
    print("=" * 78)

    if not selected:
        log.error("No YOLO-format datasets found in data/raw/")
        print(
            "\nNothing to prepare. Get the datasets with either:\n"
            "  python scripts/download_datasets.py --detection   (needs ROBOFLOW_API_KEY)\n"
            "or download them manually in YOLOv11 format and unzip into data/raw/<name>/:\n"
            "  https://universe.roboflow.com/fast-nuces-secgb/cricket-player-detection-j9qnk\n"
            "  https://universe.roboflow.com/mai-ldivt/cricket-r97s2\n"
        )
        return 2

    print(f"\nSource datasets ({len(selected)}):")
    for key, path in selected.items():
        try:
            classes = read_source_classes(path)
            print(f"  {key:<18} {len(classes)} classes: {', '.join(classes[:8])}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {key:<18} could not read classes: {exc}")

    # --- validate -----------------------------------------------------------
    reports = {}
    if not args.no_validate:
        print("\n" + "-" * 78)
        print("Step 1 — validating annotations")
        print("-" * 78)
        for key, path in selected.items():
            try:
                classes = read_source_classes(path)
            except Exception as exc:  # noqa: BLE001
                log.error("Skipping %s: %s", key, exc)
                continue
            report = validate_dataset(
                path, classes, name=key, check_duplicates=not args.no_duplicate_check
            )
            reports[key] = report.to_dict()
            print(f"  {report.summary()}")
            if report.issues:
                kinds = {}
                for issue in report.issues:
                    kinds[issue.kind] = kinds.get(issue.kind, 0) + 1
                print(f"    issue types: {kinds}")

        (report_dir / "validation_report.json").write_text(
            json.dumps(reports, indent=2), encoding="utf-8"
        )
        print(f"\n  Full report -> {report_dir / 'validation_report.json'}")

    # --- map + merge --------------------------------------------------------
    print("\n" + "-" * 78)
    print("Step 2 — mapping onto the unified ontology and merging")
    print("-" * 78)
    print(f"  Unified classes: {', '.join(f'{i}:{n}' for i, n in enumerate(CLASS_NAMES))}")

    pool_root = PROCESSED_DIR / "pool"
    stats = merge_datasets(
        selected, pool_root, ontology, keep_negatives=args.keep_negatives, overwrite=True
    )

    unmapped = {k: v.unmapped_classes for k, v in stats.items() if v.unmapped_classes}
    if unmapped:
        print("\n  Unmapped source classes (their boxes were dropped):")
        for key, classes in unmapped.items():
            print(f"    {key}: {classes}")
        print("    Add aliases to configs/detection.yaml if these belong in the ontology.")

    total_images = sum(s.images_out for s in stats.values())
    if total_images == 0:
        log.error("Merging produced no images — check the validation report")
        return 1

    # --- split --------------------------------------------------------------
    print("\n" + "-" * 78)
    print("Step 3 — splitting into train / val / test")
    print("-" * 78)
    ratios = dict(cfg.section("dataset.splits").to_dict() or {}) or None
    result = split_pool(
        pool_root,
        output_root,
        ratios=ratios,
        seed=args.seed if args.seed is not None else int(cfg.get("dataset.seed", 42)),
        group_duplicates=not args.no_duplicate_check,
    )
    print(f"  train {result.counts.get('train', 0)} / "
          f"val {result.counts.get('val', 0)} / "
          f"test {result.counts.get('test', 0)}   "
          f"({result.n_groups} near-duplicate groups kept together)")
    print(f"  dataset config -> {result.yaml_path}")

    # --- statistics ---------------------------------------------------------
    print("\n" + "-" * 78)
    print("Step 4 — statistics")
    print("-" * 78)
    all_stats = compute_all_splits(output_root)
    save_stats(all_stats, report_dir)

    train_stats = all_stats.get("train")
    if train_stats:
        print(f"\n  {'Class':<16}{'boxes':>9}{'images':>9}{'median px @640':>16}")
        print("  " + "-" * 50)
        for name in CLASS_NAMES:
            boxes = train_stats.class_counts.get(name, 0)
            images = train_stats.images_per_class.get(name, 0)
            size = train_stats.box_area_stats.get(name, {}).get("median_side_px_at_640", 0)
            flag = "  <- small" if 0 < size < 32 else ""
            print(f"  {name:<16}{boxes:>9}{images:>9}{size:>16.1f}{flag}")

    if not args.no_plots:
        try:
            plot_stats(all_stats, report_dir)
            for split in ("train", "val"):
                if (output_root / split).is_dir():
                    sample_grid(output_root / split, report_dir / f"samples_{split}.jpg", n=12)
            # A grid focused on the rarest class is the one worth eyeballing.
            rarest = min(
                (c for c in CLASS_NAMES if train_stats and train_stats.class_counts.get(c, 0)),
                key=lambda c: train_stats.class_counts.get(c, 0),
                default=None,
            )
            if rarest:
                sample_grid(
                    output_root / "train",
                    report_dir / f"samples_{rarest}.jpg",
                    n=8, prefer_class=rarest,
                )
                print(f"\n  Sample grid for the rarest class ({rarest}) -> "
                      f"{report_dir / f'samples_{rarest}.jpg'}")
            class_legend(report_dir / "class_legend.png")
        except Exception as exc:  # noqa: BLE001
            log.warning("Plotting failed: %s", exc)

    print("\n" + "=" * 78)
    print(f"Dataset ready: {total_images} images -> {output_root}")
    print(f"Reports and plots: {report_dir}")
    print("=" * 78)
    print("\nNext:  python scripts/train_detector.py --experiment E1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
