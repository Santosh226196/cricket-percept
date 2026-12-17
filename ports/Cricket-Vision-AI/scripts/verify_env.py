#!/usr/bin/env python
"""Phase 1 acceptance check (spec section 11).

Verifies the environment can actually train and run the models: Python
version, PyTorch + CUDA, the GPU's name and VRAM, every required package, and
a real GPU matmul plus a real YOLO forward pass. Package-import checks alone
would pass on a machine where CUDA is broken at runtime.

    python scripts/verify_env.py
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

OK = "\033[92mOK\033[0m"
WARN = "\033[93mWARN\033[0m"
FAIL = "\033[91mFAIL\033[0m"

#: (import name, human name, required?)
PACKAGES = [
    ("torch", "PyTorch", True),
    ("torchvision", "torchvision", True),
    ("ultralytics", "Ultralytics YOLO", True),
    ("cv2", "OpenCV", True),
    ("numpy", "NumPy", True),
    ("pandas", "pandas", True),
    ("sklearn", "scikit-learn", True),
    ("scipy", "SciPy", True),
    ("matplotlib", "Matplotlib", True),
    ("yaml", "PyYAML", True),
    ("fastapi", "FastAPI", True),
    ("sqlalchemy", "SQLAlchemy", True),
    ("pydantic", "Pydantic", True),
    ("mediapipe", "MediaPipe", False),
    ("xgboost", "XGBoost", False),
    ("lap", "lap (ByteTrack association)", False),
    ("celery", "Celery", False),
    ("redis", "redis-py", False),
    ("mlflow", "MLflow", False),
    ("huggingface_hub", "Hugging Face Hub", False),
]


def line(status: str, label: str, detail: str = "") -> None:
    print(f"  [{status}] {label:<34} {detail}")


def check_python() -> bool:
    version = sys.version_info
    detail = f"{platform.python_version()} ({platform.machine()})"
    # PyTorch wheels lag new Python releases; 3.10-3.12 is the safe window.
    if (3, 10) <= (version.major, version.minor) <= (3, 12):
        line(OK, "Python version", detail)
        return True
    line(WARN, "Python version", f"{detail} — 3.10-3.12 recommended for PyTorch wheels")
    return True


def check_packages() -> tuple[int, int]:
    print("\nPackages")
    missing_required = 0
    missing_optional = 0
    for module, name, required in PACKAGES:
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "")
            line(OK, name, version)
        except ImportError:
            if required:
                missing_required += 1
                line(FAIL, name, "not installed (required)")
            else:
                missing_optional += 1
                line(WARN, name, "not installed (optional)")
    return missing_required, missing_optional


def check_torch_cuda() -> bool:
    print("\nGPU / CUDA")
    try:
        import torch
    except ImportError:
        line(FAIL, "PyTorch", "not installed")
        return False

    line(OK, "torch.__version__", torch.__version__)
    available = torch.cuda.is_available()
    if not available:
        line(FAIL, "torch.cuda.is_available()", "False — training will run on CPU")
        print(
            "\n  Reinstall the CUDA build:\n"
            "    pip uninstall -y torch torchvision\n"
            "    pip install torch torchvision --index-url "
            "https://download.pytorch.org/whl/cu121\n"
        )
        return False

    line(OK, "torch.cuda.is_available()", "True")
    name = torch.cuda.get_device_name(0)
    line(OK, "torch.cuda.get_device_name(0)", name)
    line(OK, "CUDA runtime", torch.version.cuda or "unknown")
    line(OK, "cuDNN", str(torch.backends.cudnn.version()))

    properties = torch.cuda.get_device_properties(0)
    vram_gb = properties.total_memory / 1024**3
    detail = f"{vram_gb:.1f} GB, compute {properties.major}.{properties.minor}"
    if vram_gb >= 10:
        line(OK, "VRAM", detail)
    else:
        line(
            WARN,
            "VRAM",
            f"{detail} — reduce batch size in configs/training.yaml",
        )

    # A real computation: `is_available()` can be True while the driver is
    # broken in a way that only surfaces on the first kernel launch.
    try:
        started = time.perf_counter()
        a = torch.randn(4096, 4096, device="cuda")
        b = torch.randn(4096, 4096, device="cuda")
        c = a @ b
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        tflops = (2 * 4096**3) / elapsed / 1e12
        line(OK, "GPU matmul (4096^3)", f"{elapsed * 1000:.0f} ms (~{tflops:.1f} TFLOPS)")
        del a, b, c
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "GPU computation", str(exc)[:80])
        return False

    try:
        with torch.amp.autocast("cuda"):
            x = torch.randn(64, 64, device="cuda")
            _ = x @ x
        line(OK, "Mixed precision (AMP)", "working")
    except Exception as exc:  # noqa: BLE001
        line(WARN, "Mixed precision (AMP)", str(exc)[:60])
    return True


def check_yolo(run_inference: bool) -> bool:
    print("\nUltralytics YOLO")
    try:
        from ultralytics import YOLO
    except ImportError:
        line(FAIL, "ultralytics", "not installed")
        return False

    if not run_inference:
        line(WARN, "YOLO forward pass", "skipped (--no-download)")
        return True

    try:
        import numpy as np
        import torch

        model = YOLO("yolo11n.pt")  # ~5 MB, downloaded once
        frame = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        started = time.perf_counter()
        results = model.predict(frame, device=device, verbose=False)
        elapsed = time.perf_counter() - started
        line(OK, "YOLO forward pass", f"{elapsed * 1000:.0f} ms on {device}")
        line(OK, "Model classes", f"{len(model.names)} COCO classes")
        return bool(results)
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "YOLO forward pass", str(exc)[:80])
        return False


def check_project() -> None:
    print("\nProject")
    from cricketvision.constants import (
        CLASS_NAMES,
        DATASETS_DIR,
        MODELS_DIR,
        PROJECT_ROOT,
        RAW_DIR,
        SHOT_CLASSES,
    )

    line(OK, "Project root", str(PROJECT_ROOT))
    line(OK, "Detection classes", f"{len(CLASS_NAMES)}: {', '.join(CLASS_NAMES)}")
    line(OK, "Shot classes", f"{len(SHOT_CLASSES)}: {', '.join(SHOT_CLASSES)}")

    try:
        from cricketvision.config import load_config

        for name in ("detection", "training", "inference", "shots"):
            cfg = load_config(name)
            line(OK, f"configs/{name}.yaml", f"{len(cfg)} top-level keys")
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "Config loading", str(exc)[:80])

    print("\nData & models")
    detection_yaml = DATASETS_DIR / "cricket" / "cricket.yaml"
    if detection_yaml.exists():
        line(OK, "Detection dataset", str(detection_yaml))
    else:
        line(WARN, "Detection dataset", "not built — run scripts/prepare_detection_dataset.py")

    shot_index = DATASETS_DIR / "shots" / "index.csv"
    extracted = RAW_DIR / "shots" / "extracted"
    if shot_index.exists():
        rows = sum(1 for _ in shot_index.open(encoding="utf-8")) - 1
        line(OK, "Shot dataset index", f"{rows} clips")
    elif extracted.exists():
        line(WARN, "Shot dataset index", "clips extracted but not indexed — "
                                         "run scripts/prepare_shot_dataset.py")
    else:
        line(WARN, "Shot dataset", "not downloaded — run scripts/download_datasets.py --shots")

    detector = MODELS_DIR / "detector" / "best.pt"
    if detector.exists():
        line(OK, "Trained detector", f"{detector.stat().st_size / 1e6:.1f} MB")
    else:
        line(WARN, "Trained detector", "not found — pipeline will use the COCO fallback")

    shot_model = MODELS_DIR / "shots" / "best.pt"
    if shot_model.exists():
        line(OK, "Shot classifier", f"{shot_model.stat().st_size / 1e6:.1f} MB")
    else:
        line(WARN, "Shot classifier", "not found — shot classification will be skipped")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the CricketVision AI environment")
    parser.add_argument(
        "--no-download", action="store_true", help="skip the YOLO weight download / forward pass"
    )
    args = parser.parse_args()

    print("=" * 78)
    print("CricketVision AI — environment verification")
    print("=" * 78)
    print(f"\nHost: {platform.node()} — {platform.system()} {platform.release()}")
    print("\nRuntime")
    check_python()

    missing_required, missing_optional = check_packages()
    cuda_ok = check_torch_cuda()
    yolo_ok = check_yolo(not args.no_download)
    check_project()

    print("\n" + "=" * 78)
    if missing_required:
        print(f"{FAIL}  {missing_required} required package(s) missing.")
        print("      Run:  pip install -r requirements.txt")
        return 1
    if not cuda_ok:
        print(f"{FAIL}  CUDA is not usable. Training will be impractically slow on CPU.")
        return 1
    if not yolo_ok:
        print(f"{WARN}  YOLO check did not complete, but the core environment is fine.")
        return 0
    print(f"{OK}    Environment verified — GPU training and inference are ready.")
    if missing_optional:
        print(f"      ({missing_optional} optional package(s) missing; some features degrade.)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
