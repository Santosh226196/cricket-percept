"""``cricketvision`` command-line interface.

The ``scripts/`` files are the canonical definition of every task's options, so
this CLI does not restate them. It resolves a subcommand to the matching
script, swaps ``sys.argv`` and calls its ``main()``. That keeps one description
of ``--frame-skip`` in the codebase instead of two that can drift apart, and
means ``cricketvision pipeline --help`` and
``python scripts/run_pipeline.py --help`` can never disagree.

Usage::

    cricketvision verify
    cricketvision data --all
    cricketvision detect-train --experiment E2
    cricketvision pipeline --video match.mp4 --output outputs/
    cricketvision api --port 8000
"""

from __future__ import annotations

import importlib.util
import sys
from typing import NoReturn

import typer

from cricketvision import __version__
from cricketvision.constants import PROJECT_ROOT

app = typer.Typer(
    name="cricketvision",
    help="CricketVision AI — cricket computer vision, deep learning and analytics.",
    add_completion=False,
    no_args_is_help=True,
    context_settings={
        # Every subcommand forwards unrecognised flags to its script, so Typer
        # must not try to parse them itself.
        "allow_extra_args": True,
        "ignore_unknown_options": True,
        "help_option_names": ["-h", "--help"],
    },
)

SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _run_script(script: str, argv: list[str]) -> NoReturn:
    """Import ``scripts/<script>.py`` and run its ``main()`` with ``argv``."""
    path = SCRIPTS_DIR / f"{script}.py"
    if not path.exists():
        typer.secho(f"Script not found: {path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)

    spec = importlib.util.spec_from_file_location(f"_cv_script_{script}", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        typer.secho(f"Could not load {path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)

    module = importlib.util.module_from_spec(spec)
    original = sys.argv
    sys.argv = [str(path), *argv]
    try:
        spec.loader.exec_module(module)
        code = module.main()
    except SystemExit as exc:  # argparse --help and friends
        code = exc.code if isinstance(exc.code, int) else 0
    finally:
        sys.argv = original
    raise typer.Exit(int(code or 0))


def _forward(name: str):
    """Build a subcommand that forwards every argument to one script."""

    def command(ctx: typer.Context) -> None:
        _run_script(name, list(ctx.args))

    return command


# --- Pipeline phases, in the order of spec section 63 -----------------------
_COMMANDS: list[tuple[str, str, str]] = [
    ("verify", "verify_env", "Phase 1 — check GPU, CUDA and package versions"),
    ("download", "download_datasets", "Phase 2 — download the detection and shot datasets"),
    ("data", "prepare_detection_dataset", "Phase 2 — build the unified detection dataset"),
    ("shots-data", "prepare_shot_dataset", "Phase 8 — index the cricket shot clips"),
    ("demo-reel", "make_demo_reel", "Build a labelled cricket reel from held-out shot clips"),
    ("score-reel", "score_reel", "Score a pipeline run against a reel's ground-truth labels"),
    ("detect-train", "train_detector", "Phase 3 — train the cricket object detector"),
    ("shots-train", "train_shots", "Phase 8 — train the cricket shot classifier"),
    ("calibrate", "calibrate_pitch", "Phase 6 — build a pitch homography for physical units"),
    ("pipeline", "run_pipeline", "Phases 4-11 — run the full analysis on one video"),
]

# `help_option_names: []` disables Typer's own --help on the forwarding
# commands, so `cricketvision pipeline --help` reaches the script's argparse and
# shows the real option list rather than an empty Typer stub.
_FORWARD_CONTEXT = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "help_option_names": [],
}

for _name, _script, _help in _COMMANDS:
    app.command(_name, help=_help, context_settings=_FORWARD_CONTEXT)(_forward(_script))


@app.command(
    "detect-eval",
    help="Phase 3 — evaluate the detector on a held-out split",
    context_settings=_FORWARD_CONTEXT,
)
def detect_eval(ctx: typer.Context) -> None:
    """Delegate to ``python -m cricketvision.detection.evaluate``."""
    from cricketvision.detection import evaluate

    original = sys.argv
    sys.argv = ["cricketvision detect-eval", *ctx.args]
    try:
        code = evaluate.main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0
    finally:
        sys.argv = original
    raise typer.Exit(int(code or 0))


def _ensure_project_root_importable() -> None:
    """Put the project root on ``sys.path``.

    ``cricketvision`` is installed from ``src/``, but ``api`` is a plain
    top-level package that is not installed. When this CLI runs as an installed
    console script, ``sys.path[0]`` is the script's own directory
    (``.venv/Scripts``) rather than the working directory, so ``import api``
    fails with ``ModuleNotFoundError`` no matter where the user stands. Adding
    the root explicitly is what makes ``cricketvision api`` work from anywhere,
    exactly like ``python -m uvicorn api.main:app`` does from the root.

    ``PYTHONPATH`` is set too, because uvicorn's reloader spawns a fresh
    interpreter that would not inherit an in-process ``sys.path`` edit.
    """
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)

    import os

    existing = os.environ.get("PYTHONPATH", "")
    if root not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            f"{root}{os.pathsep}{existing}" if existing else root
        )


@app.command("api", help="Phase 11 — run the FastAPI backend")
def api(
    host: str = typer.Option("0.0.0.0", help="Bind address"),
    port: int = typer.Option(8000, help="Port"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes"),
) -> None:
    import uvicorn

    _ensure_project_root_importable()
    uvicorn.run("api.main:app", host=host, port=port, reload=reload)


@app.command("worker", help="Phase 11 — run the Celery GPU worker (needs Redis)")
def worker(
    loglevel: str = typer.Option("info", help="Celery log level"),
) -> None:
    _ensure_project_root_importable()
    from api.worker import celery_app

    # solo pool: one CUDA context, one GPU. Prefork would fork the CUDA
    # runtime, which does not survive a fork on Windows or Linux.
    celery_app.worker_main(["worker", f"--loglevel={loglevel}", "--pool=solo"])


@app.command("info", help="Show versions, paths and what this install can do")
def info() -> None:
    from cricketvision.config import load_config, resolve_path
    from cricketvision.constants import CLASS_NAMES, SHOT_CLASSES

    typer.secho(f"CricketVision AI {__version__}", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"  project root      {PROJECT_ROOT}")
    typer.echo(f"  python            {sys.version.split()[0]}")

    try:
        import torch

        cuda = torch.cuda.is_available()
        typer.echo(f"  torch             {torch.__version__}")
        typer.echo(
            f"  gpu               {torch.cuda.get_device_name(0) if cuda else 'not available'}"
        )
    except ImportError:
        typer.echo("  torch             not installed")

    cfg = load_config("inference")
    for label, key in (
        ("detector", "detection.weights"),
        ("pose", "pose.weights"),
        ("shot classifier", "shots.weights"),
        ("calibration", "ball.speed.calibration"),
    ):
        path = resolve_path(cfg.get(key))
        state = "ready" if path and path.exists() else "missing"
        colour = typer.colors.GREEN if state == "ready" else typer.colors.YELLOW
        typer.secho(f"  {label:17s} {state:8s} {path or '-'}", fg=colour)

    typer.echo(f"  detection classes {', '.join(CLASS_NAMES)}")
    typer.echo(f"  shot classes      {', '.join(SHOT_CLASSES)}")


@app.command("version", help="Print the version and exit")
def version() -> None:
    typer.echo(__version__)


def main() -> None:  # pragma: no cover - console-script shim
    app()


if __name__ == "__main__":  # pragma: no cover
    # Running the module directly needs the project root importable for `api`.
    sys.path.insert(0, str(PROJECT_ROOT))
    app()
