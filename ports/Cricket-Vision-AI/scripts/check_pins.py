#!/usr/bin/env python
"""Compare the pins in ``requirements.txt`` against what is actually installed.

    python scripts/check_pins.py            # report drift, exit 1 if any
    python scripts/check_pins.py --quiet    # exit code only

A pinned requirements file is a claim about the environment that produced the
numbers in ``docs/experiments.md``. This checks the claim. It exists because
the failure it guards against was invisible: a Docker rebuild installed
Ultralytics 8.4.145 where every measurement had been made against 8.4.140, and
nothing said so — the requirement was ``>=8.3.0`` and both satisfied it.

Run it in the container as well as on the host. The point is not that the two
must match, but that a difference should be a thing someone decided rather
than a thing nobody noticed.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Port adaptation: the original pins are preserved in requirements.txt. On
# macOS the ultralytics pin conflicts with numpy 2.1.x, so the local installer
# uses requirements.local.txt. CV_REQUIREMENTS lets the pin checker and its
# tests validate whichever file was actually installed.
REQUIREMENTS = PROJECT_ROOT / os.getenv("CV_REQUIREMENTS", "requirements.txt")

#: ``name[extra]==version`` with the extras and any trailing comment stripped.
_PIN = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*(?:\[[^\]]*\])?\s*==\s*([^\s#;]+)")

#: Installed separately from the CUDA index, so they are not in the file --
#: but a torch that does not match is the single most consequential drift
#: there is, so it is checked against the version named in the file's header.
_EXTRA = {"torch": "2.5.1", "torchvision": "0.20.1"}


def parse_pins(path: Path = REQUIREMENTS) -> dict[str, str]:
    """Return ``{distribution: version}`` for every exact pin in the file."""
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _PIN.match(line)
        if match:
            pins[_normalise(match.group(1))] = match.group(2)
    return pins


def unpinned_requirements(path: Path = REQUIREMENTS) -> list[str]:
    """Requirement lines that are not exact pins — the thing being prevented."""
    loose = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#")[0].strip()
        if not stripped or stripped.startswith("-"):
            continue
        if not _PIN.match(stripped):
            loose.append(stripped)
    return loose


def _normalise(name: str) -> str:
    """PEP 503 normalisation: ``huggingface_hub`` and ``huggingface-hub`` are
    the same distribution and pip prints whichever the wheel happened to use."""
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check() -> tuple[list[tuple[str, str, str]], list[str]]:
    """Return ``(drifted, missing)``.

    ``drifted`` is ``(name, pinned, installed)``. A local torch build carries a
    ``+cu121`` suffix that the pin cannot name portably, so torch matches on
    its public version.
    """
    drifted: list[tuple[str, str, str]] = []
    missing: list[str] = []
    for name, pinned in {**parse_pins(), **_EXTRA}.items():
        found = installed_version(name)
        if found is None:
            missing.append(name)
        elif found.split("+")[0] != pinned:
            drifted.append((name, pinned, found))
    return drifted, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="exit code only")
    args = parser.parse_args()

    loose = unpinned_requirements()
    drifted, missing = check()

    if not args.quiet:
        pins = parse_pins()
        print(f"{len(pins)} pinned requirements + {len(_EXTRA)} installed from the CUDA index")
        if loose:
            print(f"\n{len(loose)} requirement(s) are not exact pins:")
            for line in loose:
                print(f"  {line}")
        if missing:
            print(f"\n{len(missing)} pinned package(s) are not installed here:")
            for name in sorted(missing):
                print(f"  {name}")
        if drifted:
            print(f"\n{len(drifted)} package(s) differ from their pin:")
            for name, pinned, found in sorted(drifted):
                print(f"  {name}: pinned {pinned}, installed {found}")
        if not (loose or missing or drifted):
            print("\nEvery pin matches what is installed.")

    return 1 if (loose or missing or drifted) else 0


if __name__ == "__main__":
    sys.exit(main())
