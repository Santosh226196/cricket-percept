"""Scoring a pipeline run against the demo reel's ground truth.

The point of this script is one distinction: **accuracy over the shots the
pipeline found** versus **accuracy over the shots that were actually there**.
The first is the number a model reports about itself and it rises as the system
finds fewer deliveries — a run that classifies one shot correctly and misses
eleven scores 100% on it. These tests pin the second number, and pin that
misses and false positives are counted rather than quietly dropped.
"""

from __future__ import annotations

import importlib.util
import sys

import pytest

from cricketvision.constants import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "_score_reel", PROJECT_ROOT / "scripts" / "score_reel.py"
)
score_reel = importlib.util.module_from_spec(_spec)
sys.modules["_score_reel"] = score_reel
_spec.loader.exec_module(score_reel)


def segment(index: int, shot: str, start: int, end: int) -> dict:
    return {
        "order": index,
        "source": f"{shot}_{index}.avi",
        "shot_type": shot,
        "start_frame": start,
        "end_frame": end,
    }


def prediction(shot: str, start: int, end: int) -> dict:
    return {"shot_type": shot, "start_frame": start, "end_frame": end, "confidence": 0.8}


SEGMENTS = [
    segment(0, "cover", 0, 49),
    segment(1, "pull", 50, 99),
    segment(2, "sweep", 100, 149),
]


class TestOverlap:
    def test_overlapping_ranges(self) -> None:
        assert score_reel._overlap(0, 10, 5, 15) == 6

    def test_touching_ranges_share_one_frame(self) -> None:
        assert score_reel._overlap(0, 10, 10, 20) == 1

    def test_disjoint_ranges_share_nothing(self) -> None:
        assert score_reel._overlap(0, 10, 11, 20) == 0


class TestAssignment:
    def test_a_prediction_goes_to_the_segment_it_overlaps_most(self) -> None:
        # Straddles the boundary, but sits mostly in the second segment.
        matched, unmatched = score_reel._assign(
            [prediction("pull", 45, 70)], SEGMENTS
        )
        assert unmatched == []
        _, seg, _ = matched[0]
        assert seg["shot_type"] == "pull"

    def test_a_prediction_overlapping_nothing_is_a_false_positive(self) -> None:
        matched, unmatched = score_reel._assign(
            [prediction("cover", 500, 540)], SEGMENTS
        )
        assert matched == []
        assert len(unmatched) == 1

    def test_two_predictions_may_share_a_segment(self) -> None:
        """Not an error — the window proposer can emit two windows per delivery."""
        matched, _ = score_reel._assign(
            [prediction("cover", 0, 20), prediction("cover", 25, 45)], SEGMENTS
        )
        assert len(matched) == 2
        assert {id(s) for _, s, _ in matched} == {id(SEGMENTS[0])}


class TestPrimary:
    """One prediction per labelled shot, for the per-shot number."""

    def test_the_widest_overlap_represents_the_segment(self) -> None:
        narrow = prediction("pull", 0, 5)
        wide = prediction("cover", 0, 40)
        primary = score_reel._primary(
            score_reel._assign([narrow, wide], SEGMENTS)[0]
        )
        assert len(primary) == 1
        assert primary[0][0] is wide

    def test_distinct_segments_are_kept_apart(self) -> None:
        primary = score_reel._primary(
            score_reel._assign(
                [prediction("cover", 0, 49), prediction("pull", 50, 99)], SEGMENTS
            )[0]
        )
        assert len(primary) == 2


class TestReporting:
    def _run(self, capsys, predictions, tmp_path):
        import json

        labels = tmp_path / "reel.labels.json"
        labels.write_text(json.dumps({"segments": SEGMENTS}), encoding="utf-8")
        analysis = tmp_path / "analysis.json"
        analysis.write_text(json.dumps({"shots": predictions}), encoding="utf-8")
        report = tmp_path / "report.json"

        sys.argv = [
            "score_reel", "--labels", str(labels),
            "--analysis", str(analysis), "--output", str(report),
        ]
        assert score_reel.main() == 0
        out = capsys.readouterr().out
        return out, json.loads(report.read_text(encoding="utf-8")) if report.exists() else None

    def test_finding_one_shot_correctly_is_not_a_perfect_score(
        self, capsys, tmp_path
    ) -> None:
        """The distinction the whole script exists for."""
        out, report = self._run(capsys, [prediction("cover", 0, 49)], tmp_path)

        assert report["accuracy_over_matched"] == 1.0
        assert report["accuracy_over_all_labelled"] == pytest.approx(1 / 3, abs=1e-4)
        assert report["missed_segments"] == 2
        assert "Accuracy over all shots" in out

    def test_a_wrong_label_is_counted_wrong(self, capsys, tmp_path) -> None:
        _, report = self._run(capsys, [prediction("hook", 50, 99)], tmp_path)
        assert report["correct"] == 0
        assert report["matched"] == 1
        assert report["confusion"]["pull"]["hook"] == 1

    def test_false_positives_are_reported(self, capsys, tmp_path) -> None:
        _, report = self._run(
            capsys,
            [prediction("cover", 0, 49), prediction("sweep", 900, 940)],
            tmp_path,
        )
        assert report["false_positives"] == 1
        # ...and do not inflate the accuracy, which is computed over matches.
        assert report["accuracy_over_matched"] == 1.0

    def test_over_segmenting_cannot_score_above_100_percent(
        self, capsys, tmp_path
    ) -> None:
        """Three windows on one shot is still one shot got right.

        The reel run that prompted this test produced 18 windows for 12
        labelled deliveries. Counting each window against a denominator of 12
        reported 108.3% — not a proportion, and flattering in exactly the
        direction over-segmentation pushes.
        """
        out, report = self._run(
            capsys,
            [
                prediction("cover", 0, 20),
                prediction("cover", 21, 35),
                prediction("cover", 36, 49),
            ],
            tmp_path,
        )

        assert report["correct"] == 3, "every window is judged, per prediction"
        assert report["shots_correct"] == 1, "but they are all the same shot"
        assert report["extra_windows"] == 2
        assert report["accuracy_over_matched"] == 1.0
        assert report["accuracy_over_all_labelled"] == pytest.approx(1 / 3, abs=1e-4)
        assert "1/3 shots" in out

    def test_the_per_shot_number_never_exceeds_one(self, capsys, tmp_path) -> None:
        """The bound, stated directly rather than inferred from one case."""
        _, report = self._run(
            capsys,
            [prediction("cover", start, start + 4) for start in range(0, 45, 5)]
            + [prediction("pull", start, start + 4) for start in range(50, 95, 5)],
            tmp_path,
        )
        assert report["accuracy_over_all_labelled"] <= 1.0
        assert report["shots_correct"] <= report["labelled_shots"]

    def test_a_shot_is_judged_by_its_widest_window(self, capsys, tmp_path) -> None:
        """A short wrong window does not overturn the one that covers the shot."""
        _, report = self._run(
            capsys,
            [prediction("hook", 0, 3), prediction("cover", 0, 49)],
            tmp_path,
        )
        assert report["shots_correct"] == 1
        assert report["correct"] == 1, "the stray window is still counted wrong"

    def test_no_predictions_at_all_says_so(self, capsys, tmp_path) -> None:
        out, _ = self._run(capsys, [], tmp_path)
        assert "no shot predictions at all" in out
        assert "missed segments     : 3" in out


def delivery(start: int, end: int) -> dict:
    return {"start_frame": start, "end_frame": end}


class TestDeliverySegmentation:
    """Each source clip is one delivery, so the sidecar already has the labels.

    The point of scoring this separately from shot accuracy is that finding a
    delivery, spending four windows to find it, and putting its boundaries in
    the right place are three different things, and one combined number would
    let a bad result hide inside a good one.
    """

    def test_one_delivery_per_segment_is_a_clean_sweep(self) -> None:
        scored = score_reel._score_deliveries(
            [delivery(2, 48), delivery(52, 98), delivery(104, 148)], SEGMENTS
        )
        assert scored["segments_covered"] == 3
        assert scored["segments_missed"] == []
        assert scored["segments_over_split"] == []
        assert scored["deliveries_crossing_a_cut"] == 0

    def test_a_segment_with_no_delivery_is_a_miss(self) -> None:
        scored = score_reel._score_deliveries([delivery(2, 48)], SEGMENTS)
        assert scored["segments_covered"] == 1
        assert scored["segments_missed"] == [1, 2]

    def test_two_windows_on_one_delivery_are_reported_as_a_split(self) -> None:
        """Not as two deliveries found, and not as an error either — as a cost."""
        scored = score_reel._score_deliveries(
            [delivery(2, 20), delivery(22, 48), delivery(52, 98), delivery(104, 148)],
            SEGMENTS,
        )
        assert scored["segments_covered"] == 3
        assert scored["segments_over_split"] == [0]
        assert scored["deliveries"] == 4

    def test_a_window_spanning_a_scene_cut_is_caught(self) -> None:
        """The one unambiguous error: the cut joins two unrelated broadcasts."""
        scored = score_reel._score_deliveries([delivery(40, 60)], SEGMENTS)
        assert scored["deliveries_crossing_a_cut"] == 1

    def test_a_window_ending_exactly_on_the_last_frame_does_not_cross(self) -> None:
        """Off-by-one here would report every well-formed delivery as an error."""
        scored = score_reel._score_deliveries([delivery(0, 49), delivery(50, 99)], SEGMENTS)
        assert scored["deliveries_crossing_a_cut"] == 0

    def test_offsets_are_measured_against_the_union_of_a_segments_windows(self) -> None:
        """Two windows covering one delivery have collectively found its extent."""
        scored = score_reel._score_deliveries([delivery(5, 20), delivery(22, 45)], SEGMENTS[:1])
        row = scored["rows"][0]
        assert row["start_offset"] == 5, "first window's start, not the last one's"
        assert row["end_offset"] == -4, "last window's end, not the first one's"
