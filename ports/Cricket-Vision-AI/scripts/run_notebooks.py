"""Execute the analysis notebooks in place.

    python scripts/run_notebooks.py                 # all four, in order
    python scripts/run_notebooks.py 02 04           # just these
    python scripts/run_notebooks.py --check         # fail if any is stale

Why this exists rather than `jupyter nbconvert --execute`: on the machine this
project was built on, the `jupyter` console script is blocked by a Windows
Application Control policy — and it exits **0** while doing nothing, so a run
that appeared to succeed left the notebooks untouched and their outputs stale.
nbclient is the same execution machinery without the blocked launcher.

The notebooks are part of the project's evidence, not decoration: 01 contains
the dataset finding that governs how every detection result is read, and 02-04
show the detector, tracker and classifier on data none of them trained on. A
notebook committed with no outputs, or with outputs from an older model, is a
claim nobody checked — which is why `--check` exists and why the ordering
matters (03 reads a pipeline run, 04 reads the trained classifier).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cricketvision.constants import PROJECT_ROOT
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

NOTEBOOKS = PROJECT_ROOT / "notebooks"
#: In dependency order. 02 needs a trained detector, 03 a pipeline run, 04 a
#: trained shot classifier; 01 needs only the dataset.
ORDER = [
    "01_dataset_analysis.ipynb",
    "02_detection_analysis.ipynb",
    "03_tracking_analysis.ipynb",
    "04_shot_analysis.ipynb",
]


def _resolve(selectors: list[str]) -> list[Path]:
    if not selectors:
        return [NOTEBOOKS / name for name in ORDER]
    chosen: list[Path] = []
    for selector in selectors:
        candidate = Path(selector)
        if candidate.exists():
            chosen.append(candidate)
            continue
        matches = [name for name in ORDER if name.startswith(selector)]
        if not matches:
            raise SystemExit(f"No notebook matches {selector!r}. Known: {', '.join(ORDER)}")
        chosen.extend(NOTEBOOKS / name for name in matches)
    return chosen


def executed_cells(path: Path) -> tuple[int, int]:
    """``(executed, total)`` code cells, by execution count."""
    import nbformat

    notebook = nbformat.read(path, as_version=4)
    code = [c for c in notebook.cells if c.cell_type == "code"]
    return sum(1 for c in code if c.get("execution_count")), len(code)


def execute(path: Path, timeout: int) -> None:
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        # Cell 1 of every notebook resolves the project root from the working
        # directory, so the kernel has to start in `notebooks/`.
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.write(notebook, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="names or prefixes, e.g. 02")
    parser.add_argument("--timeout", type=int, default=1800, help="per-cell, seconds")
    parser.add_argument(
        "--check",
        action="store_true",
        help="report which notebooks have unexecuted cells and exit non-zero",
    )
    args = parser.parse_args()

    paths = _resolve(args.notebooks)

    if args.check:
        stale = []
        for path in paths:
            done, total = executed_cells(path)
            state = "ok" if done == total and total else f"{done}/{total} cells executed"
            log.info("%-32s %s", path.name, state)
            if done != total or not total:
                stale.append(path.name)
        if stale:
            log.error("Stale notebook(s): %s — run this script without --check", ", ".join(stale))
            return 1
        return 0

    failed = []
    for path in paths:
        log.info("Executing %s ...", path.name)
        try:
            execute(path, args.timeout)
        except Exception as error:  # noqa: BLE001 - report and continue to the next
            # Deliberately not fatal: one notebook missing its inputs should
            # not stop the others from being refreshed, and the failure is
            # reported with the cell's own error rather than swallowed.
            log.error("%s failed: %s", path.name, error)
            failed.append(path.name)
            continue
        done, total = executed_cells(path)
        log.info("%s: %d/%d code cells executed", path.name, done, total)

    if failed:
        log.error("Failed: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
