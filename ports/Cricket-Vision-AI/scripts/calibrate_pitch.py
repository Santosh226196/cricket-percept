#!/usr/bin/env python
"""Camera calibration for physical units (spec sections 23, 24).

Without a calibration, every speed is in px/s and every distance in pixels.
This script produces the pitch homography that turns those into km/h and
metres, and unlocks the real pitch map.

Interactive (recommended):
    python scripts/calibrate_pitch.py --video match.mp4

    Click the pitch landmarks the prompt names, in order. Four is the minimum;
    more improves the fit. Press u to undo, s to save, q to quit.

Automatic (best-effort, from detected wickets):
    python scripts/calibrate_pitch.py --video match.mp4 --auto

From known coordinates:
    python scripts/calibrate_pitch.py --points points.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.ball.calibration import (  # noqa: E402
    PITCH_LANDMARKS,
    PitchCalibration,
    auto_calibrate,
)
from cricketvision.constants import MODELS_DIR  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)

#: The landmarks to ask for, in the order easiest to identify on screen.
PROMPT_ORDER = [
    "striker_crease_left",
    "striker_crease_right",
    "bowler_crease_left",
    "bowler_crease_right",
    "striker_stumps",
    "bowler_stumps",
]

DESCRIPTIONS = {
    "striker_crease_left": "Striker's popping crease — LEFT end of the line",
    "striker_crease_right": "Striker's popping crease — RIGHT end of the line",
    "bowler_crease_left": "Bowler's popping crease — LEFT end of the line",
    "bowler_crease_right": "Bowler's popping crease — RIGHT end of the line",
    "striker_stumps": "Base of the striker's middle stump",
    "bowler_stumps": "Base of the bowler's-end middle stump",
}


def grab_frame(video: Path, frame_index: int):
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video}")
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {frame_index} from {video}")
    return frame


def interactive_calibration(frame) -> dict[str, tuple[float, float]]:
    """Click landmarks on a still frame."""
    import cv2

    points: dict[str, tuple[float, float]] = {}
    order = list(PROMPT_ORDER)
    display = frame.copy()
    window = "CricketVision — pitch calibration"

    def redraw() -> None:
        nonlocal display
        display = frame.copy()
        for name, (x, y) in points.items():
            cv2.circle(display, (int(x), int(y)), 6, (0, 220, 255), -1)
            cv2.circle(display, (int(x), int(y)), 9, (0, 0, 0), 2)
            cv2.putText(display, name, (int(x) + 12, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2, cv2.LINE_AA)

        index = len(points)
        if index < len(order):
            prompt = f"Click: {DESCRIPTIONS[order[index]]}"
            colour = (0, 220, 255)
        else:
            prompt = "All landmarks set. Press 's' to save, 'u' to undo, 'q' to quit."
            colour = (0, 255, 0)

        cv2.rectangle(display, (0, 0), (display.shape[1], 62), (24, 24, 24), -1)
        cv2.putText(display, prompt, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
                    cv2.LINE_AA)
        cv2.putText(display, f"{len(points)}/{len(order)} set   "
                             f"[u]ndo  [s]ave  [q]uit  (4 minimum)",
                    (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow(window, display)

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(order):
            points[order[len(points)]] = (float(x), float(y))
            redraw()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    # Fit a 4K frame onto a normal monitor.
    height, width = frame.shape[:2]
    scale = min(1.0, 1400 / width)
    cv2.resizeWindow(window, int(width * scale), int(height * scale))
    cv2.setMouseCallback(window, on_mouse)
    redraw()

    print("\nClick each landmark as prompted in the window.")
    print("  u = undo last point   s = save   q = quit without saving\n")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            points.clear()
            break
        if key == ord("u") and points:
            points.pop(order[len(points) - 1])
            redraw()
        elif key == ord("s"):
            if len(points) < 4:
                print(f"  Need at least 4 points, have {len(points)}.")
                continue
            break

    cv2.destroyAllWindows()
    return points


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the camera to the pitch")
    parser.add_argument("--video", default=None, help="video to calibrate from")
    parser.add_argument("--frame", type=int, default=0, help="frame index to use")
    parser.add_argument("--auto", action="store_true",
                        help="attempt automatic calibration from detected wickets")
    parser.add_argument("--points", default=None,
                        help="JSON file of {landmark: [x, y]} image points")
    parser.add_argument("--output", default=None, help="output JSON path")
    args = parser.parse_args()

    setup_logging()
    output = Path(args.output) if args.output else MODELS_DIR / "pitch_calibration.json"

    print("=" * 78)
    print("CricketVision AI — pitch calibration")
    print("=" * 78)
    print("\nKnown landmarks (metres, origin at the striker's middle stump):")
    for name, (x, y) in PITCH_LANDMARKS.items():
        print(f"  {name:<26} x={x:>6.2f}  y={y:>6.2f}")

    calibration: PitchCalibration | None = None

    # --- from a points file --------------------------------------------------
    if args.points:
        data = json.loads(Path(args.points).read_text(encoding="utf-8"))
        image_points = {k: (float(v[0]), float(v[1])) for k, v in data.items()}
        calibration = PitchCalibration.from_points(image_points, method="file")

    # --- automatic -----------------------------------------------------------
    elif args.auto:
        if not args.video:
            log.error("--auto requires --video")
            return 1
        frame = grab_frame(Path(args.video), args.frame)

        from cricketvision.detection.predict import CricketDetector

        detector = CricketDetector()
        detections = detector.predict_frame(frame, args.frame)
        wickets = [
            d.bbox.as_xyxy()
            for d in detections
            if d.class_name == "wicket"
        ]
        print(f"\nDetected {len(wickets)} wicket(s) in frame {args.frame}")
        if detector.is_fallback:
            print(
                "  Note: running the COCO fallback detector, which has no 'wicket'\n"
                "  class at all — automatic calibration cannot work without a\n"
                "  trained cricket detector. Use interactive calibration instead."
            )
        calibration = auto_calibrate(wickets, frame.shape[:2])
        if calibration is None:
            print(
                "\nAutomatic calibration was not confident enough and was refused.\n"
                "That is the right outcome: a wrong homography would produce precise,\n"
                "confident, wrong measurements. Run without --auto to click the\n"
                "landmarks manually."
            )
            return 2

    # --- interactive ---------------------------------------------------------
    else:
        if not args.video:
            log.error("Provide --video for interactive calibration, or --points")
            parser.print_help()
            return 1
        frame = grab_frame(Path(args.video), args.frame)
        image_points = interactive_calibration(frame)
        if len(image_points) < 4:
            print("\nCancelled — no calibration saved.")
            return 1
        calibration = PitchCalibration.from_points(image_points, method="interactive")

    # --- report + save -------------------------------------------------------
    print("\n" + "=" * 78)
    print("Calibration result")
    print("=" * 78)
    print(f"  landmarks used      : {calibration.n_points}")
    print(f"  reprojection error  : {calibration.reprojection_error_px:.2f} px")
    print(f"  confidence          : {calibration.confidence:.2f}")
    print(f"  method              : {calibration.method}")

    if calibration.reprojection_error_px > 15:
        print(
            "\n  WARNING: the reprojection error is high. Re-check the landmark\n"
            "  positions before trusting any metre-based output."
        )

    # A concrete sanity check the user can judge: the pitch should measure
    # ~20.12 m end to end. If it does not, the landmarks were misplaced.
    try:
        striker = calibration.to_image(0.0, 0.0)
        bowler = calibration.to_image(0.0, 20.12)
        measured = calibration.distance_m(striker, bowler)
        print(f"\n  Sanity check: stump-to-stump measures {measured:.2f} m "
              f"(should be 20.12 m)")
        if abs(measured - 20.12) > 1.0:
            print("    That is off by more than a metre — the landmarks are likely wrong.")
    except Exception:  # noqa: BLE001
        pass

    calibration.save(output)
    print(f"\n  Saved -> {output}")
    print("\nUse it with:")
    print(f"  python scripts/run_pipeline.py --video match.mp4 --calibration {output}")
    print("\nSpeeds will now be reported in km/h and distances in metres, and the")
    print("pitch map will show real line and length bands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
