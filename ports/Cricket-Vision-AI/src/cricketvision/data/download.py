"""Dataset acquisition (spec sections 6, 7, 9.1, 27).

Three sources:

* **Roboflow Universe** — the two object-detection datasets. These need a free
  API key (``ROBOFLOW_API_KEY``); Roboflow does not serve dataset archives
  anonymously. Without a key we fail loudly with the exact URL to visit,
  rather than silently producing an empty dataset.
* **Hugging Face** — ``rokmr/cricket-shot``, ~1,750 shot clips, public.
* **Local drop-in** — any YOLO-format dataset the user unzips into
  ``data/raw/<name>/`` is picked up by the preparation step, so a manual
  download from the Roboflow web UI works just as well as the API path.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from cricketvision.constants import RAW_DIR
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class RoboflowSource:
    """A Roboflow Universe dataset, addressed by workspace/project/version."""

    key: str
    workspace: str
    project: str
    version: int
    fmt: str = "yolov11"
    description: str = ""
    approx_images: int = 0

    @property
    def universe_url(self) -> str:
        return f"https://universe.roboflow.com/{self.workspace}/{self.project}"

    @property
    def target_dir(self) -> Path:
        return RAW_DIR / self.key


#: The two detection datasets named in the spec.
ROBOFLOW_SOURCES: dict[str, RoboflowSource] = {
    "fast_nuces": RoboflowSource(
        key="fast_nuces",
        workspace="fast-nuces-secgb",
        project="cricket-player-detection-j9qnk",
        version=1,
        description="FAST NUCES Cricket Player Detection (ball/batsman/bowler/scorecard)",
        approx_images=3113,
    ),
    "cricket_7class": RoboflowSource(
        key="cricket_7class",
        workspace="mai-ldivt",
        project="cricket-r97s2",
        version=1,
        description="Cricket 7-class set (adds fielder/umpire/wicket/wicket_keeper)",
        approx_images=297,
    ),
}

HF_SHOT_REPO = "rokmr/cricket-shot"
HF_SHOT_ARCHIVE = "cricketshot.tar.gz"


# ---------------------------------------------------------------------------
# Roboflow
# ---------------------------------------------------------------------------


class MissingCredentials(RuntimeError):
    """Raised when a download needs an API key that is not configured."""


def download_roboflow(
    source: RoboflowSource,
    api_key: str | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Download one Roboflow dataset in YOLO format into ``data/raw/<key>``."""
    api_key = api_key or os.environ.get("ROBOFLOW_API_KEY", "").strip()
    target = source.target_dir

    if target.exists() and any(target.iterdir()) and not overwrite:
        log.info("%s already present at %s — skipping (use --overwrite to refetch)",
                 source.key, target)
        return target

    if not api_key:
        raise MissingCredentials(
            f"ROBOFLOW_API_KEY is not set, so {source.key!r} cannot be downloaded "
            f"automatically.\n"
            f"  Option A: get a free key at https://app.roboflow.com/settings/api "
            f"and put it in .env\n"
            f"  Option B: download the dataset manually in YOLOv11 format from\n"
            f"            {source.universe_url}\n"
            f"            and unzip it into {target}"
        )

    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "The `roboflow` package is not installed. Run: pip install roboflow"
        ) from exc

    log.info("Downloading %s from Roboflow (%s)...", source.key, source.universe_url)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and overwrite:
        shutil.rmtree(target)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(source.workspace).project(source.project)
    version = project.version(source.version)
    # Roboflow writes into a directory it names itself; point it at ours.
    dataset = version.download(source.fmt, location=str(target), overwrite=True)

    log.info("Downloaded %s -> %s", source.key, dataset.location)
    _write_provenance(
        target,
        {
            "source": "roboflow",
            "key": source.key,
            "workspace": source.workspace,
            "project": source.project,
            "version": source.version,
            "format": source.fmt,
            "url": source.universe_url,
            "description": source.description,
        },
    )
    return target


def download_all_roboflow(
    api_key: str | None = None, *, overwrite: bool = False
) -> dict[str, Path | None]:
    """Download every configured Roboflow source, tolerating individual failures.

    A missing key for one dataset should not prevent the other from being
    fetched, so failures are logged and reported rather than raised.
    """
    results: dict[str, Path | None] = {}
    for key, source in ROBOFLOW_SOURCES.items():
        try:
            results[key] = download_roboflow(source, api_key, overwrite=overwrite)
        except MissingCredentials as exc:
            log.warning("Skipping %s:\n%s", key, exc)
            results[key] = None
        except Exception as exc:  # noqa: BLE001 - report and continue
            log.error("Failed to download %s: %s", key, exc)
            results[key] = None
    return results


# ---------------------------------------------------------------------------
# Hugging Face — cricket shot clips
# ---------------------------------------------------------------------------


def download_shot_dataset(*, overwrite: bool = False, token: str | None = None) -> Path:
    """Download the ``rokmr/cricket-shot`` archive into ``data/raw/shots``."""
    target = RAW_DIR / "shots"
    target.mkdir(parents=True, exist_ok=True)
    archive = target / HF_SHOT_ARCHIVE

    if archive.exists() and not overwrite:
        log.info("Shot archive already present (%.1f GB) — skipping download",
                 archive.stat().st_size / 1e9)
        return archive

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "The `huggingface_hub` package is not installed. Run: pip install huggingface-hub"
        ) from exc

    token = token or os.environ.get("HF_TOKEN") or None
    log.info("Downloading %s from Hugging Face (~5.8 GB, this takes a while)...",
             HF_SHOT_REPO)
    for filename in ("class_mapping.json", HF_SHOT_ARCHIVE):
        path = hf_hub_download(
            repo_id=HF_SHOT_REPO,
            filename=filename,
            repo_type="dataset",
            local_dir=str(target),
            token=token,
        )
        log.info("  fetched %s", Path(path).name)

    _write_provenance(
        target,
        {
            "source": "huggingface",
            "repo_id": HF_SHOT_REPO,
            "repo_type": "dataset",
            "license": "apache-2.0",
            "url": f"https://huggingface.co/datasets/{HF_SHOT_REPO}",
        },
    )
    return archive


def extract_archive(archive: Path, target: Path, *, overwrite: bool = False) -> Path:
    """Extract a .tar.gz or .zip archive, skipping if already extracted.

    Archive members are validated against path traversal before extraction --
    a tarball is untrusted input, and ``..`` members would otherwise write
    outside the target directory.
    """
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".extracted"
    if marker.exists() and not overwrite:
        log.info("%s already extracted to %s — skipping", archive.name, target)
        return target

    log.info("Extracting %s -> %s", archive.name, target)
    if archive.suffix == ".zip" or archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                _assert_safe_member(member)
            zf.extractall(target)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                _assert_safe_member(member.name)
            tf.extractall(target)

    marker.write_text(archive.name, encoding="utf-8")
    return target


def _assert_safe_member(name: str) -> None:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Refusing to extract unsafe archive member: {name!r}")


def _write_provenance(target: Path, info: dict) -> None:
    """Record where a dataset came from, next to the data itself."""
    target.mkdir(parents=True, exist_ok=True)
    (target / "SOURCE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def discover_local_datasets() -> dict[str, Path]:
    """Find YOLO-format datasets already sitting in ``data/raw/``.

    Detected by the presence of a ``data.yaml`` (Roboflow's export layout) or
    an ``images/`` + ``labels/`` pair. This is what makes the manual-download
    path work identically to the API path.
    """
    found: dict[str, Path] = {}
    if not RAW_DIR.exists():
        return found
    for entry in sorted(RAW_DIR.iterdir()):
        if not entry.is_dir():
            continue
        has_yaml = any(entry.glob("*.yaml")) or any(entry.glob("*.yml"))
        has_pairs = (entry / "images").is_dir() or any(
            (entry / split / "images").is_dir() for split in ("train", "valid", "val", "test")
        )
        if has_yaml or has_pairs:
            found[entry.name] = entry
    return found
