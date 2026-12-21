#!/usr/bin/env python3
"""Fine-tune a small YOLO detector on the cricket_bat dataset.

Runs from the service virtualenv (ultralytics is already installed there).
The dataset YAML `path: .` is resolved to the dataset folder here, because
Ultralytics resolves relative dataset paths against its own datasets dir.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def resolve_yaml(data_path: Path) -> Path:
    """Return a YAML copy with an absolute dataset root path."""
    if yaml is None:
        raise SystemExit("PyYAML is missing in this environment.")
    data = yaml.safe_load(data_path.read_text())
    root = Path(data.get("path") or ".")
    if str(root) in (".", "./"):
        root = data_path.parent
    elif not root.is_absolute():
        root = (data_path.parent / root).resolve()
    data["path"] = str(root)
    for split in ("train", "val"):
        folder = root / data[split]
        if not folder.exists() or not any(folder.iterdir()):
            raise SystemExit(f"No images in {folder}. Run prepare_dataset.py first.")
    out = data_path.with_name(data_path.stem + ".resolved.yaml")
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return out


def main():
    root = Path(__file__).resolve().parent
    service_dir = root.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(root / "cricket_bat.yaml"))
    ap.add_argument("--model", default="yolo11n.pt",
                    help="Starting weights (yolo11n.pt / yolo11s.pt / an existing .pt).")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280, help="Keep >= 1280: bats are small.")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="", help="mps, cpu, cuda:0, or empty for auto.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--project", default=str(root / "runs"))
    ap.add_argument("--name", default="bat")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--install", action="store_true",
                    help="Copy best.pt to service/models/cricket-bat-yolov8.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    data_yaml = resolve_yaml(Path(args.data))
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed. Run with service/.venv/bin/python.")
    trainer_model = Path(args.project) / args.name / "weights" / "last.pt" if args.resume else None
    if args.resume and trainer_model.exists():
        model = YOLO(str(trainer_model))
    else:
        model = YOLO(args.model)
    kwargs = dict(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=args.patience, project=args.project, name=args.name, seed=args.seed,
        workers=args.workers, exist_ok=True, plots=True, verbose=True,
        # Small-object training: keep mosaic but close it at the end.
        mosaic=1.0, close_mosaic=15, cos_lr=True, pretrained=True,
    )
    if args.device:
        kwargs["device"] = args.device
    if args.resume:
        kwargs["resume"] = True
    result = model.train(**kwargs)
    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", None) or
                    Path(args.project) / args.name)
    best = save_dir / "weights" / "best.pt"
    print(f"\nTraining finished. Best weights: {best}")
    if args.install:
        if not best.exists():
            raise SystemExit(f"best.pt not found at {best}")
        dest = service_dir / "models" / "cricket-bat-yolov8.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dest)
        print(f"Installed: {dest}")
        print("Vision overlay will pick it up on the next service start (or set BAT_MODEL).")
    else:
        print("Add --install to copy best.pt to service/models/cricket-bat-yolov8.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
