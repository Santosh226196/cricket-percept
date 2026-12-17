#!/usr/bin/env python
"""Score a pipeline run against a demo reel's ground-truth labels.

`make_demo_reel.py` writes a sidecar recording which shot occupies which frame
range. This reads that sidecar together with the `analysis.json` from a pipeline
run and reports what the system actually got right:

    python scripts/score_reel.py \\
        --labels data/samples/demo_reel.labels.json \\
        --analysis outputs/demo_reel/analysis.json

Every predicted shot window is assigned to the labelled segment it overlaps
most; a prediction overlapping no segment is a false positive, and a segment
with no prediction is a miss. Both are reported, because accuracy computed only
over the deliveries the system happened to find is a flattering number: a model
that classifies one shot correctly and misses eleven is not a 100% model.

Two numbers come out of that, and they answer different questions. *Accuracy
over matched* is per prediction — of the windows that landed on a real shot,
how many were labelled right. *Accuracy over all shots* is per labelled shot:
each segment is judged by the single prediction that covers it most, so a
delivery the proposer split into three windows still counts once. Without that
last rule the second number is not a proportion at all — an over-segmenting run
can score more correct predictions than there are shots in the reel.

The reel is stitched from unrelated broadcast clips, so tracking continuity
across segment boundaries is meaningless by construction and is not scored.

It also scores **delivery segmentation**, which needs no extra labelling: each
source clip in the reel is exactly one delivery, so the sidecar's frame ranges
are delivery boundaries already. That gives three things the shot accuracy does
not — how many real deliveries the event chain found, how many windows it spent
finding them, and how far its boundaries sit from the real ones.

Read the boundary offsets with their floor in mind. A segment boundary is where
the source dataset trimmed the clip, not the frame the bowler released the ball,
so a perfectly timed delivery does not score zero: a clip opens before release
and closes after the shot. The offsets measure alignment to the clip, and their
sign is the informative part — a positive start offset means the system began
the delivery *inside* the clip, which is what a correct one should do.

One thing here is exact rather than approximate: a delivery window must never
span a segment boundary. The boundaries are hard cuts between unrelated
broadcast clips, so a window crossing one is describing two different matches as
a single delivery, and is wrong with no interpretation needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.constants import SHOT_DISPLAY_NAMES  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)


def _overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Frames shared by two inclusive ranges."""
    return max(0, min(a_end, b_end) - max(a_start, b_start) + 1)


def _assign(predictions: list[dict], segments: list[dict]) -> tuple[list[tuple], list[dict]]:
    """Match each prediction to the segment it overlaps most.

    Returns (matched pairs, unmatched predictions).
    """
    matched: list[tuple[dict, dict, int]] = []
    unmatched: list[dict] = []
    for prediction in predictions:
        best, best_overlap = None, 0
        for segment in segments:
            frames = _overlap(
                int(prediction["start_frame"]), int(prediction["end_frame"]),
                int(segment["start_frame"]), int(segment["end_frame"]),
            )
            if frames > best_overlap:
                best, best_overlap = segment, frames
        if best is None:
            unmatched.append(prediction)
        else:
            matched.append((prediction, best, best_overlap))
    return matched, unmatched


def _primary(pairs: list[tuple]) -> list[tuple]:
    """Keep one pair per labelled segment: the prediction covering it most.

    The window proposer can emit several windows for one delivery, and every
    one of them is a fair per-prediction judgement. But a labelled shot is
    still one shot, so the per-shot number has to pick a single prediction to
    stand for it, or the count of correct ones can pass the number of shots
    that exist. Ties go to the prediction the pipeline emitted first.
    """
    best: dict[int, tuple] = {}
    for pair in pairs:
        key = id(pair[1])
        incumbent = best.get(key)
        if incumbent is None or pair[2] > incumbent[2]:
            best[key] = pair
    return list(best.values())


def _score_deliveries(deliveries: list[dict], segments: list[dict]) -> dict:
    """How well the event chain segmented the reel into deliveries.

    Each source clip is one delivery, so this needs no labelling beyond the
    sidecar that already exists. Three separate things are measured and kept
    separate, because a single "delivery accuracy" would hide all of them:

    * **recall** — segments that got at least one delivery;
    * **cost** — how many windows were spent finding them, since proposing four
      windows for one delivery finds it and is still wrong;
    * **boundary offsets** — where the proposed window starts and ends relative
      to the clip, measured against the *union* of a segment's deliveries
      rather than one of them, because two windows covering one delivery
      between them have collectively found its extent.

    A window crossing a segment boundary is counted on its own. It is the only
    unambiguous error here: the boundaries are cuts between unrelated clips.
    """
    matched, _ = _assign(deliveries, segments)

    by_segment: dict[int, list[dict]] = defaultdict(list)
    for delivery, segment, _ in matched:
        by_segment[segment["order"]].append(delivery)

    crossing = [
        delivery
        for delivery in deliveries
        if any(
            int(delivery["start_frame"]) <= int(segment["start_frame"]) - 1
            and int(delivery["end_frame"]) >= int(segment["start_frame"])
            for segment in segments
            if int(segment["start_frame"]) > 0
        )
    ]

    rows = []
    for segment in segments:
        found = sorted(by_segment.get(segment["order"], []), key=lambda d: int(d["start_frame"]))
        if not found:
            rows.append({"order": segment["order"], "shot_type": segment["shot_type"], "n": 0})
            continue
        rows.append(
            {
                "order": segment["order"],
                "shot_type": segment["shot_type"],
                "n": len(found),
                "start_offset": int(found[0]["start_frame"]) - int(segment["start_frame"]),
                "end_offset": int(found[-1]["end_frame"]) - int(segment["end_frame"]),
            }
        )

    covered = [row for row in rows if row["n"]]
    starts = [row["start_offset"] for row in covered]
    ends = [row["end_offset"] for row in covered]
    return {
        "segments": len(segments),
        "deliveries": len(deliveries),
        "segments_covered": len(covered),
        "segments_missed": [row["order"] for row in rows if not row["n"]],
        "segments_over_split": [row["order"] for row in covered if row["n"] > 1],
        "deliveries_crossing_a_cut": len(crossing),
        "rows": rows,
        "start_offset_mean": round(sum(starts) / len(starts), 1) if starts else None,
        "end_offset_mean": round(sum(ends) / len(ends), 1) if ends else None,
        "start_offset_max": max(starts, key=abs) if starts else None,
        "end_offset_max": max(ends, key=abs) if ends else None,
    }


def _report_deliveries(scored: dict, fps: float) -> None:
    print("\n" + "=" * 78)
    print("Delivery segmentation")
    print("=" * 78)
    print(f"  real deliveries (one per clip): {scored['segments']}")
    print(f"  deliveries proposed           : {scored['deliveries']}")
    print(
        f"  found                         : {scored['segments_covered']}/{scored['segments']}"
        f"  ({scored['segments_covered'] / max(1, scored['segments']):.1%})"
    )
    if scored["segments_missed"]:
        print(f"  missed                        : segments {scored['segments_missed']}")
    print(
        f"  split across several windows  : {len(scored['segments_over_split'])}"
        f"  (segments {scored['segments_over_split']})"
    )
    print(
        f"  spanning a scene cut          : {scored['deliveries_crossing_a_cut']}"
        "   <- the only unambiguous error here"
    )

    if scored["start_offset_mean"] is None:
        return
    print("\n  Boundary offsets, in frames (+ = inside the clip):")
    print(
        f"    start  mean {scored['start_offset_mean']:+.1f}"
        f"  ({scored['start_offset_mean'] / fps:+.2f} s)"
        f"   largest {scored['start_offset_max']:+d}"
    )
    print(
        f"    end    mean {scored['end_offset_mean']:+.1f}"
        f"  ({scored['end_offset_mean'] / fps:+.2f} s)"
        f"   largest {scored['end_offset_max']:+d}"
    )
    print("\n  A clip boundary is where the dataset trimmed the clip, not the frame")
    print("  of release, so zero is not the target and these are not errors against")
    print("  a true delivery start. A positive start offset is the expected sign:")
    print("  the delivery begins inside the clip that contains it.")


def _confusion(pairs: list[tuple], classes: list[str]) -> dict[str, Counter]:
    matrix: dict[str, Counter] = {name: Counter() for name in classes}
    for prediction, segment, _ in pairs:
        matrix.setdefault(segment["shot_type"], Counter())[prediction["shot_type"]] += 1
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a run against reel ground truth")
    parser.add_argument("--labels", required=True, help="the reel's .labels.json sidecar")
    parser.add_argument("--analysis", required=True, help="analysis.json from a pipeline run")
    parser.add_argument("--output", default=None, help="write the report as JSON here")
    args = parser.parse_args()

    setup_logging()

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    segments = labels["segments"]
    predictions = analysis.get("shots") or []

    classes = sorted({segment["shot_type"] for segment in segments})
    matched, unmatched = _assign(predictions, segments)
    primary = _primary(matched)
    covered = {id(segment) for _, segment, _ in matched}
    missed = [segment for segment in segments if id(segment) not in covered]
    extra_windows = len(matched) - len(primary)

    correct = sum(1 for p, s, _ in matched if p["shot_type"] == s["shot_type"])
    shots_right = sum(1 for p, s, _ in primary if p["shot_type"] == s["shot_type"])

    print("=" * 78)
    print("Reel scoring")
    print("=" * 78)
    print(f"  labelled shots      : {len(segments)}")
    print(f"  predicted shots     : {len(predictions)}")
    print(f"  matched to a segment: {len(matched)}")
    print(f"  extra windows       : {extra_windows}  (second prediction on a shot already covered)")
    print(f"  false positives     : {len(unmatched)}  (overlapped no labelled shot)")
    print(f"  missed segments     : {len(missed)}  (no prediction overlapped them)")

    if not matched:
        print("\n  Nothing to score: no prediction overlapped any labelled shot.")
        if not predictions:
            print("  The run produced no shot predictions at all — check whether a")
            print("  shot classifier was trained and whether deliveries were segmented.")
        return 0

    accuracy = correct / len(matched)
    # Over every labelled shot, each judged once by the prediction that
    # covers it most -- not once per window the proposer emitted for it.
    end_to_end = shots_right / len(segments)
    print(f"\n  Accuracy over matched  : {accuracy:.1%}  ({correct}/{len(matched)} predictions)")
    print(f"  Accuracy over all shots: {end_to_end:.1%}  ({shots_right}/{len(segments)} shots)")
    print("\n  The second number is the honest one. The first is computed only over")
    print("  the deliveries the pipeline happened to find, and rises as the system")
    print("  finds fewer of them. The second counts each labelled shot once, so a")
    print("  delivery split into three windows still counts once.")

    matrix = _confusion(matched, classes)
    predicted_classes = sorted({p["shot_type"] for p, _, _ in matched})
    if predicted_classes:
        print("\n  Confusion (rows = truth, columns = predicted):")
        width = max(12, max(len(c) for c in classes) + 1)
        header = " " * width + "".join(f"{c[:8]:>9}" for c in predicted_classes)
        print("  " + header)
        for truth in classes:
            row = matrix.get(truth, Counter())
            cells = "".join(f"{row.get(c, 0):>9}" for c in predicted_classes)
            print(f"  {truth:<{width}}{cells}")

    per_class: dict[str, dict] = defaultdict(lambda: {"n": 0, "correct": 0})
    for prediction, segment, _ in matched:
        entry = per_class[segment["shot_type"]]
        entry["n"] += 1
        entry["correct"] += int(prediction["shot_type"] == segment["shot_type"])

    print("\n  Per-class, over matched shots:")
    for name in classes:
        entry = per_class.get(name)
        display = SHOT_DISPLAY_NAMES.get(name, name)
        if not entry or entry["n"] == 0:
            print(f"    {display:<16}  — not matched by any prediction")
            continue
        print(f"    {display:<16}{entry['correct']}/{entry['n']}")

    deliveries = _score_deliveries(analysis.get("deliveries") or [], segments)
    _report_deliveries(deliveries, float(labels.get("fps") or 25.0))

    report = {
        "labelled_shots": len(segments),
        "predicted_shots": len(predictions),
        "matched": len(matched),
        "extra_windows": extra_windows,
        "false_positives": len(unmatched),
        "missed_segments": len(missed),
        "correct": correct,
        "shots_correct": shots_right,
        "accuracy_over_matched": round(accuracy, 4),
        "accuracy_over_all_labelled": round(end_to_end, 4),
        "confusion": {truth: dict(row) for truth, row in matrix.items()},
        "per_class": {k: dict(v) for k, v in per_class.items()},
        "delivery_segmentation": deliveries,
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n  Report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
