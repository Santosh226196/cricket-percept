#!/usr/bin/env python3
"""Print the canonical-label merge report for the cricket shot taxonomy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from cricket_shots.src.data.labels import LabelRegistry
    from cricket_shots.src.utils import config_path
except ImportError:  # allow `python tools/report_label_merges.py` from inside cricket_shots
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cricket_shots.src.data.labels import LabelRegistry
    from cricket_shots.src.utils import config_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=str(config_path("labels.yaml")))
    parser.add_argument("--check", nargs="*", default=[], help="Names that must all resolve")
    args = parser.parse_args(argv)

    registry = LabelRegistry.from_yaml(args.labels)
    print(registry.merge_report())
    missing = [name for name in args.check if registry.resolve(name) is None]
    if missing:
        print("UNRESOLVED: " + ", ".join(missing), file=sys.stderr)
        return 2
    if args.check:
        print(f"Checked {len(args.check)} names: all resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
