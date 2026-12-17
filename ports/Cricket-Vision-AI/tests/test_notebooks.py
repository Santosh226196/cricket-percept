"""The notebooks are part of the deliverable, so their code must at least resolve.

A notebook is the one kind of source file that can sit in the repository for
weeks referencing a function that does not exist, because nothing imports it and
nothing runs it. That has now happened twice: `03_tracking_analysis` imported
`cricketvision.format_helpers`, a module that was never written, and
`02_detection_analysis` read four result keys under names the code does not use.

These tests do not execute the notebooks — that needs a GPU and trained weights.
They check what is checkable statically and caught both bugs: every code cell
parses, every name imported from `cricketvision` actually exists, and the
committed notebook carries the outputs of a real execution rather than the
empty cells of one that was never run. That last one is the check that would
have caught the two notebooks which sat in the repository "repaired" but
unexecuted, and broken.

Refresh them with `make notebooks` (`scripts/run_notebooks.py`).
"""

from __future__ import annotations

import ast
import importlib
import json

import pytest

from cricketvision.constants import PROJECT_ROOT

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))


def _code_cells(path) -> list[str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in document.get("cells", [])
        if cell.get("cell_type") == "code"
    ]


def test_there_are_notebooks_to_check() -> None:
    # Guards against the glob silently matching nothing and every test below
    # passing vacuously.
    assert len(NOTEBOOKS) >= 4


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_every_code_cell_parses(path) -> None:
    for index, source in enumerate(_code_cells(path)):
        # IPython line magics and `!shell` are not Python; skip a cell that uses
        # them rather than reporting a syntax error we do not care about.
        if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
            continue
        try:
            ast.parse(source)
        except SyntaxError as exc:  # pragma: no cover - only on a real failure
            pytest.fail(f"{path.name} code cell {index} does not parse: {exc}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_every_cricketvision_import_resolves(path) -> None:
    for index, source in enumerate(_code_cells(path)):
        if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if not module.startswith("cricketvision"):
                    continue
                try:
                    imported = importlib.import_module(module)
                except ImportError as exc:  # pragma: no cover
                    pytest.fail(f"{path.name} cell {index} imports {module}: {exc}")
                for alias in node.names:
                    assert hasattr(imported, alias.name), (
                        f"{path.name} cell {index}: {module} has no {alias.name!r}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if not alias.name.startswith("cricketvision"):
                        continue
                    try:
                        importlib.import_module(alias.name)
                    except ImportError as exc:  # pragma: no cover
                        pytest.fail(f"{path.name} cell {index}: {alias.name}: {exc}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_notebook_carries_the_outputs_of_a_real_run(path) -> None:
    """A committed notebook with no outputs is a claim nobody checked.

    The notebooks are evidence — 01 holds the dataset finding that governs how
    every detection number is read, and 02-04 show the models on data they
    never trained on. Two of them were once committed after being "repaired"
    without being executed, and both were still broken; executing them is what
    found the remaining bugs.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in document.get("cells", []) if c.get("cell_type") == "code"]
    unexecuted = [i for i, cell in enumerate(code) if not cell.get("execution_count")]
    assert not unexecuted, (
        f"{path.name}: code cell(s) {unexecuted} have never been executed. "
        f"Run `python scripts/run_notebooks.py {path.name[:2]}` and commit the result."
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_notebook_committed_an_error(path) -> None:
    """An executed notebook can still be a broken one."""
    document = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(document.get("cells", [])):
        for output in cell.get("outputs", []) or []:
            assert output.get("output_type") != "error", (
                f"{path.name} cell {index} committed a {output.get('ename')}: "
                f"{output.get('evalue')}"
            )
