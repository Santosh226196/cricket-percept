"""Cricket object detector training (spec sections 13, 14, 51).

Training is organised around *named experiments* rather than one-off command
lines, because the spec is explicit that a single training run is not enough:
each experiment changes exactly one factor relative to its predecessor, so the
resulting table actually attributes the mAP delta to a cause.

Every run appends a row to ``outputs/experiments/experiments.csv`` with its
full hyper-parameter set and resulting metrics, which is the minimum viable
version of experiment tracking; MLflow can be switched on in the config once
runs become numerous.
"""

from __future__ import annotations

import csv
import json
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cricketvision.config import Config, load_config, resolve_path
from cricketvision.constants import OUTPUTS_DIR, PROJECT_ROOT
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class ExperimentSpec:
    """A fully-resolved training configuration."""

    experiment_id: str
    name: str
    description: str
    dataset_yaml: Path
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def run_name(self) -> str:
        return f"{self.experiment_id}_{self.name}"


def resolve_experiment(cfg: Config, experiment_id: str) -> ExperimentSpec:
    """Merge ``defaults`` + the experiment's overrides + its augmentation preset."""
    experiments = cfg.section("experiments")
    if experiment_id not in experiments:
        available = ", ".join(sorted(experiments))
        raise KeyError(f"Unknown experiment {experiment_id!r}. Available: {available}")

    exp = dict(experiments.section(experiment_id).to_dict())
    params: dict[str, Any] = dict(cfg.section("defaults").to_dict())

    aug_name = exp.pop("augmentation", "basic")
    aug = cfg.section(f"augmentation.{aug_name}").to_dict()
    if not aug:
        log.warning("Augmentation preset %r not found; using no overrides", aug_name)
    params.update(aug)

    name = exp.pop("name", experiment_id)
    description = exp.pop("description", "")
    # `dataset_variant` selects which prepared dataset to train on. E1/E2 use the
    # primary dataset alone and E3-E5 use the merged pool, so this has to pick a
    # different YAML — recording it as metadata while every run read the same
    # data would make the "merged datasets" row of the experiment table a lie.
    variant = exp.pop("dataset_variant", "merged")
    params.update(exp)

    variants = cfg.section("dataset.variants").to_dict() or {}
    dataset_yaml = resolve_path(variants.get(variant) or cfg.get("dataset.yaml"),
                                must_exist=False)
    if dataset_yaml is None:
        raise ValueError("training.yaml must set dataset.yaml")
    if variant in variants and not dataset_yaml.exists():
        raise FileNotFoundError(
            f"Experiment {experiment_id} needs the {variant!r} dataset variant at "
            f"{dataset_yaml}, which does not exist. Build it with:\n"
            f"  python scripts/prepare_detection_dataset.py"
            + ("" if variant == "merged" else " --sources fast_nuces"
               f" --output {dataset_yaml.parent}")
        )

    params["name"] = f"{experiment_id}_{name}"
    params["augmentation_preset"] = aug_name
    params["dataset_variant"] = variant

    # Ultralytics resolves a relative `project` against its own global
    # `runs_dir` setting, which on this machine points outside the repository —
    # so `runs/detect` landed checkpoints in ~/vision/runs/detect/runs/detect.
    # Anchor it to the project root so every artefact stays with the project.
    project = resolve_path(params.get("project", "runs/detect"), must_exist=False)
    if project is not None:
        params["project"] = str(project)
    return ExperimentSpec(
        experiment_id=experiment_id,
        name=name,
        description=description,
        dataset_yaml=dataset_yaml,
        params=params,
    )


#: Keys we carry for bookkeeping that Ultralytics' `train()` does not accept.
_NON_ULTRALYTICS_KEYS = {"augmentation_preset", "dataset_variant"}


def _last_checkpoint(spec: ExperimentSpec) -> Path | None:
    """The ``last.pt`` of this experiment's run directory, if one exists."""
    project = resolve_path(spec.params.get("project", "runs/detect"), must_exist=False)
    if project is None:
        return None
    candidate = project / spec.run_name / "weights" / "last.pt"
    return candidate if candidate.exists() else None


def train_detector(
    config: str | Path = "training",
    experiment_id: str = "E1",
    *,
    overrides: dict[str, Any] | None = None,
    dry_run: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Train one experiment and return its metrics.

    With ``resume``, continue an interrupted run from its ``last.pt`` instead of
    starting over. A hundred-epoch run is an hour or more of GPU time, and the
    machine it is meant to run on has 16 GB of RAM — an out-of-memory kill part
    way through is a realistic outcome, not an exotic one, and losing the whole
    run to it is avoidable.
    """
    cfg = load_config(config)
    spec = resolve_experiment(cfg, experiment_id)
    if overrides:
        spec.params.update(overrides)

    if not spec.dataset_yaml.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {spec.dataset_yaml}\n"
            f"Build it first with:  python scripts/prepare_detection_dataset.py"
        )

    log.info("=" * 78)
    log.info("Experiment %s — %s", spec.experiment_id, spec.name)
    log.info("%s", spec.description)
    log.info("Dataset: %s", spec.dataset_yaml)
    log.info(
        "Model=%s imgsz=%s epochs=%s batch=%s aug=%s",
        spec.params.get("model"), spec.params.get("imgsz"),
        spec.params.get("epochs"), spec.params.get("batch"),
        spec.params.get("augmentation_preset"),
    )
    log.info("=" * 78)

    if dry_run:
        log.info("Dry run — resolved parameters:\n%s", json.dumps(spec.params, indent=2, default=str))
        return {"experiment": spec.experiment_id, "dry_run": True, "params": spec.params}

    train_kwargs = {k: v for k, v in spec.params.items() if k not in _NON_ULTRALYTICS_KEYS}
    model_name = train_kwargs.pop("model")

    # The experiment table describes the *experiment*, not the mechanics of how
    # this particular process was started. Resuming swaps `model_name` for a
    # checkpoint path and empties `train_kwargs`, so the declared configuration
    # is captured first — otherwise a resumed run lands in the table with its
    # model recorded as ".../last.pt" and its image size, epochs and batch blank,
    # which is worse than no row at all.
    declared = {
        "model": model_name,
        "imgsz": train_kwargs.get("imgsz"),
        "epochs": train_kwargs.get("epochs"),
        "batch": train_kwargs.get("batch"),
        "optimizer": train_kwargs.get("optimizer"),
        "lr0": train_kwargs.get("lr0"),
    }

    if resume:
        checkpoint = _last_checkpoint(spec)
        if checkpoint is None:
            log.warning(
                "No checkpoint to resume for %s; starting from %s",
                spec.experiment_id, model_name,
            )
        else:
            log.info("Resuming %s from %s", spec.experiment_id, checkpoint)
            # Ultralytics reads the run's own args.yaml when resuming, so the
            # experiment's hyper-parameters come back with it; passing them
            # again would be ignored at best and conflict at worst.
            model_name = str(checkpoint)
            train_kwargs = {"resume": True}

    with _ultralytics_tensorboard(bool(cfg.get("tracking.tensorboard", False))):
        return _run_training(cfg, spec, model_name, train_kwargs, declared, resume)


@contextmanager
def _ultralytics_tensorboard(enabled: bool):
    """Turn Ultralytics' TensorBoard writer on for this run, then put it back.

    `tracking.tensorboard: true` in `configs/training.yaml` was read by nothing.
    Ultralytics decides whether to write TensorBoard logs from its own *global*
    settings file, which is off by default on this machine — so the config key
    described a feature that produced zero event files across four experiments,
    and the docs said TensorBoard worked.

    The setting is global and shared with every other Ultralytics project on the
    machine, which is why this restores it rather than just switching it on:
    this project already refuses to "fix" Ultralytics' global `runs_dir` for the
    same reason. Any failure here is swallowed, because a tracking side-channel
    must never be able to take down a five-hour training run.
    """
    previous = None
    changed = False
    try:
        from ultralytics import settings

        previous = settings.get("tensorboard")
        if enabled and previous is not True:
            settings.update({"tensorboard": True})
            changed = True
            log.info("Enabled Ultralytics TensorBoard logging for this run")
    except Exception as exc:  # noqa: BLE001 - never fail a run over telemetry
        log.warning("Could not enable TensorBoard logging: %s", exc)

    try:
        yield
    finally:
        if changed:
            try:
                from ultralytics import settings

                settings.update({"tensorboard": previous})
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not restore the TensorBoard setting: %s", exc)


def _run_training(cfg, spec, model_name, train_kwargs, declared, resume) -> dict[str, Any]:
    """Run the training itself and record the result.

    Split out of `train_detector` only so the TensorBoard setting can wrap it in
    a context manager and be restored afterwards.
    """
    from ultralytics import YOLO

    model = YOLO(model_name)
    started = time.time()
    if train_kwargs.get("resume"):
        results = model.train(resume=True)
    else:
        results = model.train(data=str(spec.dataset_yaml), **train_kwargs)
    elapsed = time.time() - started

    metrics = _extract_metrics(results)
    weights_dir = Path(getattr(results, "save_dir", "runs/detect")) / "weights"
    best = weights_dir / "best.pt"

    record = {
        "experiment": spec.experiment_id,
        "name": spec.name,
        "description": spec.description,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **declared,
        "resumed": bool(resume),
        "augmentation": spec.params.get("augmentation_preset"),
        "dataset_variant": spec.params.get("dataset_variant"),
        "train_seconds": round(elapsed, 1),
        "weights": str(best) if best.exists() else "",
        "save_dir": str(getattr(results, "save_dir", "")),
        "host": platform.node(),
        **metrics,
    }

    _append_experiment_row(cfg, record)
    _log_to_mlflow(cfg, spec, record)

    log.info(
        "Experiment %s finished in %.1f min — mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f",
        spec.experiment_id, elapsed / 60,
        record.get("mAP50", 0.0), record.get("mAP50_95", 0.0),
        record.get("precision", 0.0), record.get("recall", 0.0),
    )
    if best.exists():
        log.info("Best weights: %s", best)
    return record


def _extract_metrics(results: Any) -> dict[str, Any]:
    """Pull the headline metrics out of an Ultralytics results object.

    The attribute layout has shifted across Ultralytics versions, so this reads
    defensively rather than assuming one shape.
    """
    out: dict[str, Any] = {
        "mAP50": 0.0,
        "mAP50_95": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "fitness": 0.0,
    }
    box = getattr(getattr(results, "box", None), "__dict__", None)
    metrics_box = getattr(results, "box", None)
    if metrics_box is not None:
        out["mAP50"] = float(getattr(metrics_box, "map50", 0.0) or 0.0)
        out["mAP50_95"] = float(getattr(metrics_box, "map", 0.0) or 0.0)
        out["precision"] = float(getattr(metrics_box, "mp", 0.0) or 0.0)
        out["recall"] = float(getattr(metrics_box, "mr", 0.0) or 0.0)
    elif box:
        pass

    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, dict):
        mapping = {
            "metrics/mAP50(B)": "mAP50",
            "metrics/mAP50-95(B)": "mAP50_95",
            "metrics/precision(B)": "precision",
            "metrics/recall(B)": "recall",
            "fitness": "fitness",
        }
        for src, dst in mapping.items():
            if src in results_dict:
                out[dst] = float(results_dict[src])

    speed = getattr(results, "speed", None)
    if isinstance(speed, dict):
        total_ms = sum(float(v) for v in speed.values() if isinstance(v, (int, float)))
        out["inference_ms"] = round(float(speed.get("inference", 0.0)), 3)
        out["total_ms_per_image"] = round(total_ms, 3)
        out["fps"] = round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0

    # Per-class mAP50-95, so rare classes can be reported honestly.
    #
    # Ultralytics initialises `box.maps` to `np.zeros(nc) + box.map`, so every
    # class with no instances in the validation split comes back carrying the
    # dataset mean rather than a real score. Reporting that verbatim invents a
    # number for classes the model was never measured on — which is exactly the
    # kind of flattering average this table exists to prevent. `ap_class_index`
    # lists the classes that were actually evaluated; the rest are recorded as
    # absent so the gap is visible.
    try:
        names = getattr(results, "names", {}) or {}
        box_metrics = getattr(results, "box", None)
        per_class = getattr(box_metrics, "maps", None)
        measured = getattr(box_metrics, "ap_class_index", None)
        if per_class is not None and names:
            if measured is not None:
                indices = [int(i) for i in measured]
            else:  # pragma: no cover - older ultralytics
                indices = list(range(len(per_class)))
            out["per_class_map50_95"] = {
                names[i]: round(float(per_class[i]), 4)
                for i in indices
                if i in names and i < len(per_class)
            }
            missing = [names[i] for i in sorted(names) if i not in set(indices)]
            if missing:
                out["classes_not_evaluated"] = missing
                log.warning(
                    "No validation instances for %s — these classes have no mAP. "
                    "The overall average is over %d classes, not %d.",
                    ", ".join(missing), len(indices), len(names),
                )
    except Exception:  # noqa: BLE001 - purely informational
        pass

    return out


def _append_experiment_row(cfg: Config, record: dict[str, Any]) -> None:
    """Append the run to the experiment CSV, widening columns as needed."""
    csv_path = resolve_path(cfg.get("tracking.csv", "outputs/experiments/experiments.csv"))
    if csv_path is None:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    flat = {
        k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
        for k, v in record.items()
    }

    existing_rows: list[dict[str, Any]] = []
    fieldnames: list[str] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            existing_rows = list(reader)

    new_fields = [k for k in flat if k not in fieldnames]
    if new_fields and existing_rows:
        # A later experiment introduced a column; rewrite the file so old rows
        # keep their values instead of silently misaligning.
        fieldnames = fieldnames + new_fields
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in existing_rows:
                writer.writerow(row)
            writer.writerow(flat)
    else:
        fieldnames = fieldnames or list(flat)
        write_header = not csv_path.exists()
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(flat)

    log.info("Recorded experiment -> %s", csv_path)

    json_path = csv_path.with_suffix(".jsonl")
    with json_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def _log_to_mlflow(cfg: Config, spec: ExperimentSpec, record: dict[str, Any]) -> None:
    if not cfg.get("tracking.mlflow.enabled", False):
        return
    try:
        import mlflow
    except ImportError:
        log.warning("MLflow tracking is enabled but mlflow is not installed")
        return

    mlflow.set_tracking_uri(cfg.get("tracking.mlflow.tracking_uri", "file:./mlruns"))
    mlflow.set_experiment(cfg.get("tracking.mlflow.experiment_name", "cricketvision"))
    with mlflow.start_run(run_name=spec.run_name):
        mlflow.log_params(
            {k: v for k, v in spec.params.items() if isinstance(v, (str, int, float, bool))}
        )
        mlflow.log_metrics(
            {k: float(v) for k, v in record.items() if isinstance(v, (int, float))}
        )
    log.info("Logged run to MLflow")


def run_all_experiments(config: str | Path = "training") -> list[dict[str, Any]]:
    """Run every configured experiment in order and return the results table."""
    cfg = load_config(config)
    records = []
    for experiment_id in sorted(cfg.section("experiments")):
        try:
            records.append(train_detector(config, experiment_id))
        except Exception as exc:  # noqa: BLE001 - one failure must not stop the sweep
            log.error("Experiment %s failed: %s", experiment_id, exc)
            records.append({"experiment": experiment_id, "error": str(exc)})
    _write_markdown_table(records)
    return records


def _write_markdown_table(records: list[dict[str, Any]]) -> Path:
    """Write the experiment comparison table from spec section 14."""
    out = OUTPUTS_DIR / "experiments" / "experiments.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "| Experiment | Model | Image Size | Augmentation | mAP50 | mAP50-95 | "
        "Precision | Recall | FPS |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    lines = []
    for r in records:
        if "error" in r:
            lines.append(f"| {r['experiment']} | — | — | — | FAILED | — | — | — | — |")
            continue
        lines.append(
            "| {experiment} | {model} | {imgsz} | {augmentation} | {mAP50:.4f} | "
            "{mAP50_95:.4f} | {precision:.4f} | {recall:.4f} | {fps} |".format(
                experiment=r.get("experiment", ""),
                model=r.get("model", ""),
                imgsz=r.get("imgsz", ""),
                augmentation=r.get("augmentation", ""),
                mAP50=r.get("mAP50", 0.0),
                mAP50_95=r.get("mAP50_95", 0.0),
                precision=r.get("precision", 0.0),
                recall=r.get("recall", 0.0),
                fps=r.get("fps", "—"),
            )
        )
    out.write_text(
        "# Detection experiments\n\n"
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
        + header + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    log.info("Wrote experiment table -> %s", out.relative_to(PROJECT_ROOT))
    return out
