#!/usr/bin/env python3
"""CLI for training the temporal cricket-shot classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cricket_shots.src.train.trainer import train_from_config  # noqa: E402
from cricket_shots.src.utils import config_path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(config_path("train.yaml")))
    parser.add_argument("--smoke", action="store_true", help="Train with tiny synthetic data")
    parser.add_argument("--labels", default="", help="Optional labels file (informational)")
    args = parser.parse_args(argv)
    report = train_from_config(args.config, smoke=args.smoke)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
