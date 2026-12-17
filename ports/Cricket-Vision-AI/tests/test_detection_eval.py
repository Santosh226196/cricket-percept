"""Error analysis: the matching, the thresholds, and what the report records.

Spec section 16. This file exists because of a contradiction that could not be
resolved from the artefacts: two error analyses of the *same* promoted weights,
on the same 182-image split, at the same confidence, reported the ball at
F1 0.878 and F1 0.756. Both were committed. Neither recorded the image size, the
library version or when it ran, so there was no way to tell which described the
detector the project was publishing numbers for — and a 6 px ball is precisely
the object whose detection turns on image size.

**That contradiction is now resolved, and the image size was the cause.** The
0.878 came from the CLI, which resolves one size for the whole invocation; the
0.756 came from `notebooks/02_detection_analysis.ipynb`, which calls
`error_analysis()` directly and so got its hard-coded `imgsz=640` default while
the metrics in the cell above it were measured at 960. `TestImageSizeDefaults`
at the bottom of this file is what stops that default coming back.

The greedy matcher is also tested directly here, because it is now run twice
over the same predictions (at a flat threshold and at the pipeline's per-class
ones) and a divergence between those two passes would look like a result.
"""

from __future__ import annotations

import inspect
from collections import Counter

import pytest

from cricketvision.config import load_config
from cricketvision.constants import CLASS_NAMES, CLASS_TO_ID, PROJECT_ROOT
from cricketvision.detection.evaluate import (
    _count_outcomes,
    _greedy_match,
    _per_class_summary,
    _ultralytics_version,
    benchmark_fps,
    error_analysis,
)
from cricketvision.schema import BBox, Detection

BALL = CLASS_TO_ID["ball"]
BATSMAN = CLASS_TO_ID["batsman"]
BOWLER = CLASS_TO_ID["bowler"]


def pred(class_id: int, conf: float, box: tuple[float, float, float, float]) -> Detection:
    return Detection(0, class_id, conf, BBox(*box))


def counts() -> dict[str, Counter]:
    return {"tp": Counter(), "fp": Counter(), "fn": Counter(), "misclass": Counter()}


def tally(outcomes, truths) -> dict[str, dict]:
    c = counts()
    _count_outcomes(outcomes, truths, c)
    return {k: dict(v) for k, v in c.items()}


class TestGreedyMatching:
    def test_an_overlapping_box_of_the_same_class_is_a_true_positive(self) -> None:
        truths = [(BALL, BBox(100, 100, 106, 106))]
        out = _greedy_match([pred(BALL, 0.9, (100, 100, 106, 106))], truths, 0.5)
        assert tally(out, truths)["tp"] == {"ball": 1}

    def test_an_overlapping_box_of_another_class_is_a_misclassification(self) -> None:
        """Counting it as one FP plus one FN would hide *which* pair confused
        the detector, which is the actionable part."""
        truths = [(BATSMAN, BBox(0, 0, 50, 120))]
        out = _greedy_match([pred(BOWLER, 0.9, (0, 0, 50, 120))], truths, 0.5)
        result = tally(out, truths)
        assert result["misclass"] == {"batsman->bowler": 1}
        assert result["fp"] == {} and result["fn"] == {}

    def test_a_box_matching_nothing_is_a_false_positive(self) -> None:
        truths = [(BALL, BBox(0, 0, 6, 6))]
        out = _greedy_match([pred(BALL, 0.9, (900, 900, 906, 906))], truths, 0.5)
        result = tally(out, truths)
        assert result["fp"] == {"ball": 1}
        assert result["fn"] == {"ball": 1}, "the real ball is still missed"

    def test_unmatched_ground_truth_is_a_false_negative(self) -> None:
        truths = [(BALL, BBox(0, 0, 6, 6))]
        assert tally(_greedy_match([], truths, 0.5), truths)["fn"] == {"ball": 1}

    def test_one_truth_absorbs_only_one_prediction(self) -> None:
        """Two boxes on one ball is one hit and one false alarm, not two hits."""
        truths = [(BALL, BBox(100, 100, 110, 110))]
        preds = [
            pred(BALL, 0.9, (100, 100, 110, 110)),
            pred(BALL, 0.8, (101, 101, 111, 111)),
        ]
        result = tally(_greedy_match(preds, truths, 0.5), truths)
        assert result["tp"] == {"ball": 1}
        assert result["fp"] == {"ball": 1}

    def test_matching_is_confidence_ordered(self) -> None:
        """The caller sorts by confidence, and the matcher must respect that
        order — otherwise which of two overlapping boxes becomes the TP depends
        on the order Ultralytics happened to return them in."""
        truths = [(BALL, BBox(100, 100, 110, 110))]
        strong = pred(BALL, 0.9, (100, 100, 110, 110))
        weak = pred(BALL, 0.3, (102, 102, 112, 112))
        out = _greedy_match([strong, weak], truths, 0.5)
        kinds = {id(p): kind for kind, p, _ in out if p is not None}
        assert kinds[id(strong)] == "tp"
        assert kinds[id(weak)] == "fp"

    def test_the_iou_threshold_is_honoured(self) -> None:
        truths = [(BALL, BBox(0, 0, 10, 10))]
        barely = [pred(BALL, 0.9, (7, 7, 17, 17))]  # IoU well under 0.5
        assert tally(_greedy_match(barely, truths, 0.5), truths)["tp"] == {}
        assert tally(_greedy_match(barely, truths, 0.01), truths)["tp"] == {"ball": 1}

    def test_every_prediction_and_truth_is_accounted_for(self) -> None:
        """No outcome may be dropped: the counts have to reconcile."""
        truths = [(BALL, BBox(0, 0, 6, 6)), (BATSMAN, BBox(200, 200, 260, 320))]
        preds = [
            pred(BATSMAN, 0.9, (200, 200, 260, 320)),
            pred(BOWLER, 0.5, (800, 800, 860, 920)),
        ]
        out = _greedy_match(preds, truths, 0.5)
        result = tally(out, truths)
        n_pred_outcomes = sum(
            sum(result[k].values()) for k in ("tp", "fp", "misclass")
        )
        assert n_pred_outcomes == len(preds)
        assert sum(result["fn"].values()) == 1


class TestPerClassThresholds:
    """The pipeline does not run the detector at one flat confidence.

    `detection.class_conf` gives the ball 0.12 and the players 0.35, because a
    six-pixel object never reaches a threshold set for a person. An error
    analysis run at a flat 0.25 is a fair cross-class comparison but it is not
    the operating point, and the E4 write-up leans on it being the operating
    point. Both are now reported, from one set of predictions.
    """

    def _preds(self) -> list[Detection]:
        return [
            pred(BATSMAN, 0.90, (200, 200, 260, 320)),  # above every threshold
            pred(BALL, 0.20, (100, 100, 106, 106)),  # ball: kept at 0.12, cut at 0.25
            pred(BOWLER, 0.30, (400, 400, 460, 520)),  # player: kept at 0.25, cut at 0.35
        ]

    def _truths(self) -> list[tuple[int, BBox]]:
        return [
            (BATSMAN, BBox(200, 200, 260, 320)),
            (BALL, BBox(100, 100, 106, 106)),
            (BOWLER, BBox(400, 400, 460, 520)),
        ]

    def test_the_flat_threshold_loses_the_ball(self) -> None:
        truths = self._truths()
        kept = [p for p in self._preds() if p.confidence >= 0.25]
        result = tally(_greedy_match(kept, truths, 0.5), truths)
        assert result["fn"].get("ball") == 1
        assert result["tp"].get("bowler") == 1

    def test_the_operating_point_keeps_the_ball_and_drops_the_weak_player(self) -> None:
        class_conf = {"ball": 0.12, "bowler": 0.35, "batsman": 0.35}
        truths = self._truths()
        kept = [
            p for p in self._preds() if p.confidence >= class_conf.get(p.class_name, 0.25)
        ]
        result = tally(_greedy_match(kept, truths, 0.5), truths)
        assert result["tp"].get("ball") == 1, "0.12 is what lets a 6 px ball through"
        assert result["fn"].get("bowler") == 1, "0.35 is a real cost on the players"

    def test_the_two_views_disagree_which_is_the_whole_reason_to_report_both(
        self,
    ) -> None:
        class_conf = {"ball": 0.12, "bowler": 0.35, "batsman": 0.35}
        truths = self._truths()
        flat = tally(
            _greedy_match([p for p in self._preds() if p.confidence >= 0.25], truths, 0.5),
            truths,
        )
        operating = tally(
            _greedy_match(
                [
                    p
                    for p in self._preds()
                    if p.confidence >= class_conf.get(p.class_name, 0.25)
                ],
                truths,
                0.5,
            ),
            truths,
        )
        assert flat != operating


class TestPerClassSummary:
    def test_precision_recall_and_f1_are_derived_consistently(self) -> None:
        c = counts()
        c["tp"]["ball"] = 3
        c["fp"]["ball"] = 1
        c["fn"]["ball"] = 1
        summary = _per_class_summary(c)["ball"]
        assert summary["tp"] == 3 and summary["fp"] == 1 and summary["fn"] == 1
        assert summary["precision"] == pytest.approx(0.75, abs=1e-4)
        assert summary["recall"] == pytest.approx(0.75, abs=1e-4)
        assert summary["f1"] == pytest.approx(0.75, abs=1e-4)

    def test_a_class_with_no_predictions_does_not_divide_by_zero(self) -> None:
        c = counts()
        c["fn"]["wicket"] = 4
        summary = _per_class_summary(c)["wicket"]
        assert summary["precision"] == 0
        assert summary["recall"] == 0
        assert summary["f1"] == 0


class TestReportProvenance:
    """Every number the report carries must say what produced it."""

    SOURCE = (
        PROJECT_ROOT / "src" / "cricketvision" / "detection" / "evaluate.py"
    ).read_text(encoding="utf-8")

    def _report_literal(self) -> str:
        start = self.SOURCE.index('    report = {\n        "weights"')
        return self.SOURCE[start : self.SOURCE.index("\n    }", start)]

    @pytest.mark.parametrize(
        "key", ["imgsz", "device", "ultralytics", "generated", "class_conf"]
    )
    def test_the_error_report_records_its_configuration(self, key: str) -> None:
        assert f'"{key}"' in self._report_literal()

    def test_it_reports_both_threshold_views(self) -> None:
        literal = self._report_literal()
        assert '"per_class_summary"' in literal
        assert '"per_class_summary_at_operating_point"' in literal

    def test_the_recorded_library_version_is_the_one_in_use(self) -> None:
        import ultralytics

        assert _ultralytics_version() == ultralytics.__version__

    def test_the_operating_point_defaults_to_the_pipelines_thresholds(self) -> None:
        """Not a copy of them: read from the same config key the pipeline reads,
        so the two cannot drift apart."""
        assert 'cfg.section("detection.class_conf")' in self.SOURCE
        declared = load_config("inference").section("detection.class_conf").to_dict()
        assert set(declared) <= set(CLASS_NAMES)
        assert declared["ball"] < declared["batsman"], "the ball needs a lower bar"


class TestImageSizeDefaults:
    """The contradiction in this file's docstring had a cause, and it was here.

    `main()` resolves one image size for a whole invocation, so the CLI was
    consistent. But `error_analysis` and `benchmark_fps` each carried a
    hard-coded `imgsz=640` default, and every caller that did not go through the
    CLI got it — `notebooks/02_detection_analysis.ipynb` most visibly, which
    evaluated at 960 and then error-analysed the same weights at 640 in the next
    cell. That is the F1 0.878 / F1 0.756 pair: same model, same images, same
    threshold, two resolutions.

    Both now default to the size the pipeline actually runs the detector at.
    """

    SOURCE = TestReportProvenance.SOURCE

    @pytest.mark.parametrize("func", [error_analysis, benchmark_fps])
    def test_the_image_size_is_not_hard_coded(self, func) -> None:
        default = inspect.signature(func).parameters["imgsz"].default
        assert default is None, (
            f"{func.__name__} pins an image size in its signature. A caller that "
            "does not pass one would silently measure a different configuration "
            "from the rest of the invocation."
        )

    @pytest.mark.parametrize("func", ["error_analysis", "benchmark_fps"])
    def test_it_falls_back_to_the_deployed_image_size(self, func: str) -> None:
        start = self.SOURCE.index(f"def {func}(")
        body = self.SOURCE[start : start + 4000]
        assert 'detection.imgsz' in body, (
            f"{func} must resolve its default from the same config key the "
            "pipeline reads, not from a literal."
        )

    def test_the_deployed_size_is_not_the_old_literal(self) -> None:
        """If these ever coincide the test above stops proving anything, and the
        bug it guards becomes invisible again."""
        assert int(load_config("inference").get("detection.imgsz")) != 640
