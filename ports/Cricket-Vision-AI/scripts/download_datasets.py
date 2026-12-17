#!/usr/bin/env python
"""Download the project's datasets (spec sections 6, 7, 27).

    python scripts/download_datasets.py --all
    python scripts/download_datasets.py --detection --api-key YOUR_KEY
    python scripts/download_datasets.py --shots

The Roboflow detection datasets need a free API key (``ROBOFLOW_API_KEY`` in
``.env``, or ``--api-key``). If you would rather not create an account, the
manual path works identically: download each dataset in YOLOv11 format from the
Universe page this script prints, unzip it into ``data/raw/<name>/``, and the
preparation step will pick it up.

The Hugging Face shot dataset is public and needs no credentials.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.data.download import (  # noqa: E402
    ROBOFLOW_SOURCES,
    discover_local_datasets,
    download_all_roboflow,
    download_shot_dataset,
    extract_archive,
)
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)


def _load_dotenv() -> None:
    """Read .env without adding a python-dotenv dependency for one file."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Download CricketVision datasets")
    parser.add_argument("--all", action="store_true", help="download everything")
    parser.add_argument("--detection", action="store_true", help="Roboflow detection datasets")
    parser.add_argument("--shots", action="store_true", help="Hugging Face shot clips")
    parser.add_argument("--api-key", default=None, help="Roboflow API key")
    parser.add_argument("--overwrite", action="store_true", help="refetch even if present")
    parser.add_argument(
        "--no-extract", action="store_true", help="download the shot archive without extracting"
    )
    args = parser.parse_args()

    setup_logging()
    _load_dotenv()

    if not (args.all or args.detection or args.shots):
        parser.print_help()
        print("\nNothing selected. Use --all, --detection or --shots.")
        return 1

    exit_code = 0

    # --- detection ----------------------------------------------------------
    if args.all or args.detection:
        print("\n" + "=" * 78)
        print("Detection datasets (Roboflow Universe)")
        print("=" * 78)
        for key, source in ROBOFLOW_SOURCES.items():
            print(f"  {key:<16} {source.description}")
            print(f"  {'':<16} ~{source.approx_images} images — {source.universe_url}")

        api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not api_key:
            log.warning("No ROBOFLOW_API_KEY set")
            print(
                "\n  No Roboflow API key found.\n"
                "  Option A — get a free key at https://app.roboflow.com/settings/api\n"
                "             then put ROBOFLOW_API_KEY=... in .env and re-run.\n"
                "  Option B — download each dataset manually in YOLOv11 format from the\n"
                "             URLs above and unzip into data/raw/<name>/.\n"
                "             prepare_detection_dataset.py picks up whatever is there."
            )
            exit_code = 2
        else:
            results = download_all_roboflow(api_key, overwrite=args.overwrite)
            for key, path in results.items():
                print(f"  {key:<16} {'-> ' + str(path) if path else 'FAILED'}")
            if not any(results.values()):
                exit_code = 2

        local = discover_local_datasets()
        if local:
            print(f"\n  Datasets already present in data/raw/: {', '.join(local)}")

    # --- shots --------------------------------------------------------------
    if args.all or args.shots:
        print("\n" + "=" * 78)
        print("Cricket shot dataset (Hugging Face: rokmr/cricket-shot)")
        print("=" * 78)
        try:
            archive = download_shot_dataset(overwrite=args.overwrite)
            print(f"  archive -> {archive} ({archive.stat().st_size / 1e9:.2f} GB)")
            if not args.no_extract:
                target = archive.parent / "extracted"
                extract_archive(archive, target, overwrite=args.overwrite)
                print(f"  extracted -> {target}")
                print("\n  Next: python scripts/prepare_shot_dataset.py")
        except Exception as exc:  # noqa: BLE001
            log.error("Shot dataset download failed: %s", exc)
            exit_code = 3

    print("\nDone.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
