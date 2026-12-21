#!/usr/bin/env python3
"""Minimal OpenCV labelling UI for shot start/end boundaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from cricket_shots.src.data.labels import LabelRegistry
    from cricket_shots.src.utils import config_path, write_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cricket_shots.src.data.labels import LabelRegistry
    from cricket_shots.src.utils import config_path, write_jsonl


def main(argv: list[str] | None = None) -> int:
    """Open a scrubber and write labelled shot windows to JSONL."""
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--labels", default=str(config_path("labels.yaml")))
    parser.add_argument("--out", default="annotations.jsonl")
    args = parser.parse_args(argv)

    registry = LabelRegistry.from_yaml(args.labels)
    labels = list(registry.ids)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    state = {"frame": 0, "start": None, "end": None, "label": 0}
    window = "cricket_shots annotate"

    def on_trackbar(value: int) -> None:
        state["frame"] = int(value)

    cv2.namedWindow(window)
    cv2.createTrackbar("frame", window, 0, max(1, total - 1), on_trackbar)
    rows = []
    print("Keys: s=start e=end up/down=label enter=save q=quit")
    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, state["frame"])
            ok, frame = cap.read()
            if not ok:
                break
            label_id = labels[state["label"]]
            info = f"{label_id}  start={state['start']} end={state['end']}  frame={state['frame']}/{total}"
            cv2.putText(frame, info, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (240, 250, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == 82:  # up
                state["label"] = min(len(labels) - 1, state["label"] + 1)
            elif key == 84:  # down
                state["label"] = max(0, state["label"] - 1)
            elif key == ord("s"):
                state["start"] = state["frame"]
            elif key == ord("e"):
                state["end"] = state["frame"]
            elif key in (10, 13) and state["start"] is not None and state["end"] is not None:
                start, end = sorted((state["start"], state["end"]))
                rows.append({
                    "video": str(args.video), "label": label_id,
                    "start_frame": start, "end_frame": end,
                    "start_s": round(start / fps, 3), "end_s": round(end / fps, 3),
                })
                print(f"Saved {label_id} [{start/fps:.2f}, {end/fps:.2f}]")
                state["start"] = state["end"] = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        write_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} labels to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
