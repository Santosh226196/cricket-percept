"""Experiment resolution and metric extraction for the detector.

The experiment table in `docs/experiments.md` is the project's claim about what
was measured and under what conditions. These tests exist because that claim is
easy to break silently: a `dataset_variant` that is recorded but never read, a
per-class score that Ultralytics filled in for a class it never evaluated, or a
resumed run that overwrites its own hyper-parameters with the mechanics of how
it was restarted. Each of those produces a table that looks complete and is
wrong, which is worse than a table with gaps in it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from cricketvision.config import load_config
from cricketvision.constants import PROJECT_ROOT
from cricketvision.detection.train import _extract_metrics, resolve_experiment


@pytest.fixture
def cfg():
    return load_config("training")


class TestExperimentResolution:
    def test_every_experiment_resolves(self, cfg) -> None:
        for experiment_id in cfg.section("experiments"):
            spec = resolve_experiment(cfg, experiment_id)
            assert spec.experiment_id == experiment_id
            assert spec.params["model"]
            assert spec.params["imgsz"]

    def test_an_unknown_experiment_lists_the_real_ones(self, cfg) -> None:
        with pytest.raises(KeyError, match="E1"):
            resolve_experiment(cfg, "E99")

    def test_the_dataset_variant_selects_a_different_dataset(self, cfg) -> None:
        """E1/E2 are declared 'primary dataset only' and E3-E5 'merged'.

        If both resolve to the same YAML, the experiment table's "merged
        datasets" row describes a change that never happened.
        """
        primary = resolve_experiment(cfg, "E1")
        merged = resolve_experiment(cfg, "E3")

        assert primary.params["dataset_variant"] == "primary"
        assert merged.params["dataset_variant"] == "merged"
        assert primary.dataset_yaml != merged.dataset_yaml

    def test_a_missing_variant_says_how_to_build_it(self, cfg) -> None:
        broken = cfg.merged(
            {"dataset": {"variants": {"primary": "datasets/does_not_exist/cricket.yaml"}}}
        )
        with pytest.raises(FileNotFoundError, match="prepare_detection_dataset"):
            resolve_experiment(broken, "E1")

    def test_the_run_directory_stays_inside_the_project(self, cfg) -> None:
        """Ultralytics resolves a relative `project` against its own global
        `runs_dir`, which can point anywhere on the machine."""
        spec = resolve_experiment(cfg, "E1")
        assert Path(spec.params["project"]).is_absolute()
        assert Path(spec.params["project"]).is_relative_to(PROJECT_ROOT)

    def test_augmentation_presets_actually_differ(self, cfg) -> None:
        basic = resolve_experiment(cfg, "E1")
        advanced = resolve_experiment(cfg, "E2")
        assert basic.params["augmentation_preset"] == "basic"
        assert advanced.params["augmentation_preset"] == "advanced"
        # E1 -> E2 is meant to isolate augmentation, so nothing else may move.
        for key in ("model", "imgsz", "epochs", "batch", "dataset_variant"):
            assert basic.params[key] == advanced.params[key], key

    def test_cricket_augmentation_never_flips_vertically(self, cfg) -> None:
        """Broadcast cricket is always upright; an upside-down frame is a scene
        the model will never meet at inference time."""
        for experiment_id in cfg.section("experiments"):
            spec = resolve_experiment(cfg, experiment_id)
            assert spec.params.get("flipud", 0.0) == 0.0, experiment_id


def _results(names: dict[int, str], maps: list[float], measured: list[int]):
    """A stand-in for an Ultralytics results object.

    `maps` is indexed by class id and, as Ultralytics does, pre-filled with the
    dataset mean for classes that had no instances; `ap_class_index` lists the
    classes actually evaluated.
    """
    return SimpleNamespace(
        names=names,
        box=SimpleNamespace(
            map50=0.93,
            map=0.67,
            mp=0.94,
            mr=0.87,
            maps=maps,
            ap_class_index=measured,
        ),
        results_dict={},
        speed={"preprocess": 0.1, "inference": 2.1, "postprocess": 0.8},
    )


class TestMetricExtraction:
    NAMES = {
        0: "ball", 1: "batsman", 2: "bowler", 3: "fielder",
        4: "wicket", 5: "wicket_keeper", 6: "umpire",
    }

    def test_headline_metrics_are_read(self) -> None:
        out = _extract_metrics(_results(self.NAMES, [0.43, 0.75, 0.83] + [0.67] * 4, [0, 1, 2]))
        assert out["mAP50"] == pytest.approx(0.93)
        assert out["mAP50_95"] == pytest.approx(0.67)
        assert out["precision"] == pytest.approx(0.94)
        assert out["recall"] == pytest.approx(0.87)

    def test_classes_with_no_instances_get_no_score(self) -> None:
        """The bug this pins.

        Ultralytics initialises `maps` to `zeros(nc) + box.map`, so a class with
        no validation instances comes back carrying the dataset mean. Reported
        verbatim, the primary-dataset runs claimed a fielder, wicket, keeper and
        umpire score identical to the overall average — for four classes that do
        not appear in that dataset at all.
        """
        out = _extract_metrics(
            _results(self.NAMES, [0.43, 0.75, 0.83] + [0.67] * 4, [0, 1, 2])
        )
        per_class = out["per_class_map50_95"]

        assert set(per_class) == {"ball", "batsman", "bowler"}
        assert per_class["ball"] == pytest.approx(0.4322, abs=0.01)
        assert out["classes_not_evaluated"] == [
            "fielder", "wicket", "wicket_keeper", "umpire",
        ]
        # And specifically: no class carries the overall average by accident.
        assert 0.67 not in per_class.values()

    def test_all_classes_measured_leaves_nothing_unevaluated(self) -> None:
        out = _extract_metrics(
            _results(self.NAMES, [0.4, 0.7, 0.8, 0.5, 0.3, 0.6, 0.55], list(range(7)))
        )
        assert len(out["per_class_map50_95"]) == 7
        assert "classes_not_evaluated" not in out

    def test_speed_is_summed_over_every_stage(self) -> None:
        """FPS quoted from inference time alone overstates throughput."""
        out = _extract_metrics(_results(self.NAMES, [0.4] * 7, list(range(7))))
        assert out["total_ms_per_image"] == pytest.approx(3.0)
        assert out["fps"] == pytest.approx(1000 / 3.0, rel=0.01)


class TestEvaluationTargets:
    """Each model must be scored on the dataset it was trained for.

    E1 and E2 train on the primary dataset, which contains only ball, batsman
    and bowler. Evaluating them against the merged test split measures them on
    four classes they were never shown — the average drops for a reason that has
    nothing to do with the model, and the resulting table invites exactly the
    wrong conclusion about the merged-data experiments.
    """

    @staticmethod
    def _pretend_weights_exist(monkeypatch) -> None:
        """Only ``best.pt`` is faked. Patching `Path.exists` wholesale also
        makes config loading resolve the wrong file."""
        real_exists = Path.exists
        monkeypatch.setattr(
            Path, "exists",
            lambda self: True if self.name == "best.pt" else real_exists(self),
        )

    def test_it_pairs_weights_with_the_right_variant(self, cfg, monkeypatch) -> None:
        from cricketvision.detection import evaluate as evaluate_module

        self._pretend_weights_exist(monkeypatch)
        _, primary_data = evaluate_module.resolve_experiment_target("E1")
        _, merged_data = evaluate_module.resolve_experiment_target("E3")

        assert primary_data == resolve_experiment(cfg, "E1").dataset_yaml
        assert merged_data == resolve_experiment(cfg, "E3").dataset_yaml
        assert primary_data != merged_data

    def test_weights_come_from_that_experiment_s_run(self, cfg, monkeypatch) -> None:
        from cricketvision.detection import evaluate as evaluate_module

        self._pretend_weights_exist(monkeypatch)
        weights, _ = evaluate_module.resolve_experiment_target("E2")
        assert weights.name == "best.pt"
        assert resolve_experiment(cfg, "E2").run_name in str(weights)

    def test_an_untrained_experiment_says_how_to_train_it(
        self, cfg, tmp_path, monkeypatch
    ) -> None:
        """The missing-weights branch, without depending on what is trained yet.

        This used to name E5 as the experiment that had not been run. That is a
        test asserting the project stays unfinished — it passed only until
        someone trained E5, and then failed for the best possible reason. The
        same trap as the `is_fallback is True` assertion recorded in
        `docs/STATUS.md`. The condition is constructed instead: a real
        experiment, pointed at a directory that genuinely holds no weights.
        """
        from cricketvision.detection import evaluate as evaluate_module
        from cricketvision.detection import train as train_module

        real = train_module.resolve_experiment

        def elsewhere(config, experiment_id):
            spec = real(config, experiment_id)
            spec.params["project"] = str(tmp_path / "no_runs_here")
            return spec

        # `resolve_experiment_target` imports this from the train module at
        # call time, so that is where it has to be replaced.
        monkeypatch.setattr(train_module, "resolve_experiment", elsewhere)
        with pytest.raises(FileNotFoundError, match="train_detector"):
            evaluate_module.resolve_experiment_target("E1")

    def test_an_unknown_experiment_is_rejected(self) -> None:
        from cricketvision.detection import evaluate as evaluate_module

        with pytest.raises(KeyError):
            evaluate_module.resolve_experiment_target("E99")


class TestBenchmarkPrecision:
    """FPS is a headline number, so the way it asks for FP16 matters.

    Ultralytics 8.4 deprecated `half=` in favour of `quantize=`. The deprecated
    flag still runs, but it is re-resolved on every `predict` call: measured
    here it cost ~95 ms per frame, roughly ten times the inference itself. The
    benchmark reported **10 FPS** for a model Ultralytics' own timer clocked at
    9 ms, and that number was on its way into the results table as a real
    measurement of the model rather than of the wrapper.
    """

    def test_it_does_not_pass_the_deprecated_half_flag(self) -> None:
        from cricketvision.detection.evaluate import precision_kwargs

        kwargs = precision_kwargs(True)
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
        except ImportError:  # pragma: no cover
            pytest.skip("ultralytics not installed")

        if "quantize" in DEFAULT_CFG_DICT:
            assert kwargs == {"quantize": 16}
            assert "half" not in kwargs
        else:  # pragma: no cover - older ultralytics
            assert kwargs == {"half": True}

    def test_disabling_half_clears_the_precision_rather_than_passing_false(self) -> None:
        from cricketvision.detection.evaluate import precision_kwargs

        kwargs = precision_kwargs(False)
        # `quantize=None` means FP32; `quantize=False` would be a different,
        # version-dependent thing.
        assert kwargs in ({"quantize": None}, {"half": False})

    def test_the_benchmark_calls_predict_without_half(self) -> None:
        """Pinned against the source, because the cost only shows on a GPU."""
        source = (
            PROJECT_ROOT / "src" / "cricketvision" / "detection" / "evaluate.py"
        ).read_text(encoding="utf-8")
        benchmark = source[source.index("def benchmark_fps") :]
        benchmark = benchmark[: benchmark.index("\ndef ", 1)]
        assert "half=half" not in benchmark, (
            "benchmark_fps must not pass the deprecated half= to predict; "
            "use precision_kwargs()"
        )
        assert benchmark.count("**precision") == 2, "both warm-up and timed loop"

    def test_batched_throughput_is_reported_per_frame(self) -> None:
        """A batch of 16 that took 80 ms is 5 ms per frame, not 80.

        The reason the option exists at all: at batch 1 this model costs about
        10 ms per frame at every image size from 640 to 960, because a single
        frame is dominated by fixed per-call overhead rather than by pixels.
        Read alone that says resolution is free — and E4 exists precisely
        because it is not.
        """
        source = (
            PROJECT_ROOT / "src" / "cricketvision" / "detection" / "evaluate.py"
        ).read_text(encoding="utf-8")
        benchmark = source[source.index("def benchmark_fps") :]
        benchmark = benchmark[: benchmark.index(chr(10) + "def ", 1)]
        assert "elapsed / (iterations * batch)" in benchmark, (
            "per-frame cost must divide by the batch size as well as the "
            "iteration count"
        )
        assert '"batch": batch' in benchmark, (
            "the batch size has to travel with the number it produced"
        )


class TestPromotionProvenance:
    """Which run produced `models/detector/best.pt` has to be recorded, not guessed.

    The README's training curves are selected from it. Inferring it from the
    newest run directory is right only while every run is promoted — and a
    control experiment is deliberately trained with `--no-promote`, which is
    exactly when the inference goes wrong and nothing says so.
    """

    @staticmethod
    def _load(name: str):
        """Import a `scripts/` module by path; they are entry points, not a package.

        Registered in `sys.modules` before execution because a module that
        defines a dataclass has to be importable by its own name while its
        annotations are being resolved.
        """
        import importlib.util
        import sys

        path = PROJECT_ROOT / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_the_promotion_record_beats_the_newest_run(self, tmp_path, monkeypatch) -> None:
        import json

        runs = tmp_path / "runs" / "detect"
        promoted = runs / "E3_promoted"
        newest = runs / "E4_no_promote"
        for run in (promoted, newest):
            run.mkdir(parents=True)
            (run / "results.png").write_bytes(b"x")
        # E4 finished after E3, which is the whole point of the trap.
        import os
        import time

        os.utime(newest / "results.png", (time.time() + 60, time.time() + 60))

        models = tmp_path / "models"
        (models / "detector").mkdir(parents=True)
        (models / "detector" / "best.json").write_text(
            json.dumps({"experiment": "E3", "run_dir": str(promoted)}), encoding="utf-8"
        )

        module = self._load("build_docs_assets")
        monkeypatch.setattr(module, "RUNS", runs)
        monkeypatch.setattr(module, "MODELS_DIR", models)
        assert module._detector_run() == promoted

    def test_the_evaluation_figures_are_scoped_to_the_promoted_experiment(
        self, tmp_path, monkeypatch
    ) -> None:
        """Scoring a control experiment must not replace the promoted one's figures.

        Every evaluation wrote to one shared `outputs/detection/<split>/`, so a
        second experiment overwrote the first one's confusion matrix and PR
        curve in place. A control is scored precisely to be compared against the
        promoted model, so the act of comparing would have put the control's
        figures in the README under a caption naming the promoted one.
        """
        import json

        outputs = tmp_path / "outputs"
        for experiment in ("E3", "E4"):
            (outputs / "detection" / experiment / "test").mkdir(parents=True)
        models = tmp_path / "models"
        (models / "detector").mkdir(parents=True)
        (models / "detector" / "best.json").write_text(
            json.dumps({"experiment": "E3", "run_dir": str(tmp_path)}), encoding="utf-8"
        )

        module = self._load("build_docs_assets")
        monkeypatch.setattr(module, "OUTPUTS_DIR", outputs)
        monkeypatch.setattr(module, "MODELS_DIR", models)
        assert module._detector_evaluation() == outputs / "detection" / "E3" / "test"

    def test_the_evaluation_directory_falls_back_when_unscoped(
        self, tmp_path, monkeypatch
    ) -> None:
        """A checkout evaluated before the scoping still finds its figures."""
        outputs = tmp_path / "outputs"
        (outputs / "detection" / "test").mkdir(parents=True)

        module = self._load("build_docs_assets")
        monkeypatch.setattr(module, "OUTPUTS_DIR", outputs)
        monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "models")
        assert module._detector_evaluation() == outputs / "detection" / "test"

    def test_without_a_record_it_falls_back_and_says_so(self, tmp_path, monkeypatch, caplog) -> None:
        runs = tmp_path / "runs" / "detect"
        only = runs / "E1_baseline"
        only.mkdir(parents=True)
        (only / "results.png").write_bytes(b"x")

        module = self._load("build_docs_assets")
        monkeypatch.setattr(module, "RUNS", runs)
        monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "models")
        with caplog.at_level("WARNING"):
            assert module._detector_run() == only
        assert "No promotion record" in caplog.text

    def test_promotion_writes_the_record_beside_the_weights(self, tmp_path, monkeypatch) -> None:
        import json

        module = self._load("train_detector")

        source = tmp_path / "run" / "weights" / "best.pt"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"weights")
        monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "models")

        module._promote(str(source), {"experiment": "E9", "save_dir": str(tmp_path / "run")})

        record = json.loads((tmp_path / "models" / "detector" / "best.json").read_text())
        assert record["experiment"] == "E9"
        assert record["run_dir"] == str(tmp_path / "run")
        assert record["sha256"] == module._digest(tmp_path / "models" / "detector" / "best.pt")


class TestPromotingAnAlreadyTrainedExperiment:
    """A control is run with `--no-promote`, so promoting the winner needs a way in.

    Promotion happened only as a side effect of training, so acting on a
    control's result meant retraining it for hours or copying `best.pt` by hand
    — and the hand copy loses the provenance record that decides which run's
    figures the README shows.
    """

    @staticmethod
    def _load():
        import importlib.util
        import sys

        path = PROJECT_ROOT / "scripts" / "train_detector.py"
        spec = importlib.util.spec_from_file_location("_train_detector_promote", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    def test_it_refuses_when_the_experiment_was_never_trained(self, tmp_path) -> None:
        from types import SimpleNamespace

        module = self._load()
        spec = SimpleNamespace(
            experiment_id="E9", run_name="E9_nothing",
            params={"project": str(tmp_path)},
        )
        assert module._promote_only(spec) == 1
        assert not (tmp_path / "models").exists()

    def test_it_promotes_and_records_the_experiment(self, tmp_path, monkeypatch) -> None:
        import json
        from types import SimpleNamespace

        weights = tmp_path / "E9_run" / "weights" / "best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"weights")

        module = self._load()
        monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(module, "_recorded_metrics", lambda _id: {"experiment": "E9"})

        spec = SimpleNamespace(
            experiment_id="E9", run_name="E9_run", params={"project": str(tmp_path)}
        )
        assert module._promote_only(spec) == 0

        record = json.loads(
            (tmp_path / "models" / "detector" / "best.json").read_text(encoding="utf-8")
        )
        assert record["experiment"] == "E9"
        assert record["sha256"]

    def test_metrics_come_from_the_experiments_table(self) -> None:
        """So the promotion record carries the numbers training would have."""
        module = self._load()
        recorded = module._recorded_metrics("E3")
        assert recorded["experiment"] == "E3"
        assert recorded["mAP50_95"] is not None

    def test_an_experiment_with_no_row_still_promotes(self) -> None:
        """A missing row is a gap in the record, not a reason to refuse."""
        module = self._load()
        assert module._recorded_metrics("E_nonexistent") == {
            "experiment": "E_nonexistent"
        }


class TestOneImageSizePerEvaluation:
    """A published row must describe one configuration.

    `--experiment` resolved the weights and the dataset variant so a model is
    never scored on classes it never saw. It did not resolve the image size:
    validation used the *inference* config's 960 while the benchmark in the same
    command used a hard-coded 640. So a row of the results table carried a mAP
    measured at one resolution beside an FPS measured at another, and the FPS —
    documented as "how fast a video will actually process" — was measured at a
    size the pipeline never uses.
    """

    def _run_main(self, monkeypatch, argv: list[str]) -> dict:
        """Drive the CLI with the two measurements stubbed, and record their args."""
        import sys

        from cricketvision.detection import evaluate as module

        seen: dict[str, dict] = {}

        def record(key):
            def stub(*args, **kwargs):
                seen[key] = kwargs
                return {}

            return stub

        monkeypatch.setattr(module, "evaluate", record("val"))
        monkeypatch.setattr(module, "benchmark_fps", record("bench"))
        monkeypatch.setattr(sys, "argv", ["evaluate.py", *argv])
        assert module.main() == 0
        return seen

    def test_the_benchmark_uses_the_same_size_as_the_validation(self, monkeypatch) -> None:
        seen = self._run_main(monkeypatch, ["--split", "test", "--benchmark"])
        assert seen["val"]["imgsz"] == seen["bench"]["imgsz"]

    def test_an_explicit_size_drives_both(self, monkeypatch) -> None:
        seen = self._run_main(
            monkeypatch, ["--split", "test", "--benchmark", "--imgsz", "704"]
        )
        assert seen["val"]["imgsz"] == 704
        assert seen["bench"]["imgsz"] == 704

    def test_the_default_is_the_size_the_pipeline_runs_at(self, monkeypatch) -> None:
        """Not 640: the detector runs at `detection.imgsz`, and the numbers
        published for it have to describe that."""
        from cricketvision.config import load_config

        expected = int(load_config("inference").get("detection.imgsz", 640))
        seen = self._run_main(monkeypatch, ["--split", "test", "--benchmark"])
        assert seen["val"]["imgsz"] == expected

    def test_the_report_records_which_size_produced_it(self) -> None:
        """A number whose resolution is not recorded cannot be compared later."""
        source = (
            PROJECT_ROOT / "src" / "cricketvision" / "detection" / "evaluate.py"
        ).read_text(encoding="utf-8")
        report = source[source.index("report: dict[str, Any] = {") :]
        assert '"imgsz"' in report[:600]


class TestTensorBoardSettingIsRestored:
    """`tracking.tensorboard: true` described a feature that did nothing.

    Ultralytics decides whether to write TensorBoard logs from its own *global*
    settings file, which is off by default on this machine — so the config key
    was read by no code, four experiments produced zero event files, and the
    docs said TensorBoard worked.

    The setting is shared with every other Ultralytics project on the machine,
    which is why it is restored rather than simply switched on: this project
    already refuses to "fix" Ultralytics' global `runs_dir` for the same reason.
    """

    def _ctx(self):
        from cricketvision.detection.train import _ultralytics_tensorboard

        return _ultralytics_tensorboard

    def test_it_enables_and_restores(self, monkeypatch) -> None:
        from ultralytics import settings

        before = settings.get("tensorboard")
        try:
            settings.update({"tensorboard": False})
            with self._ctx()(True):
                assert settings.get("tensorboard") is True
            assert settings.get("tensorboard") is False, "the global setting was left changed"
        finally:
            settings.update({"tensorboard": before})

    def test_it_leaves_the_setting_alone_when_disabled(self) -> None:
        from ultralytics import settings

        before = settings.get("tensorboard")
        try:
            settings.update({"tensorboard": False})
            with self._ctx()(False):
                assert settings.get("tensorboard") is False
        finally:
            settings.update({"tensorboard": before})

    def test_it_restores_even_when_the_run_raises(self) -> None:
        """A crashed training run must not leave the machine's settings edited."""
        from ultralytics import settings

        before = settings.get("tensorboard")
        try:
            settings.update({"tensorboard": False})
            with pytest.raises(RuntimeError), self._ctx()(True):
                raise RuntimeError("training blew up")
            assert settings.get("tensorboard") is False
        finally:
            settings.update({"tensorboard": before})

    def test_telemetry_failure_never_stops_a_run(self, monkeypatch) -> None:
        """Five hours of GPU time must not be lost to a tracking side-channel."""
        import cricketvision.detection.train as module

        monkeypatch.setattr(
            module, "log", SimpleNamespace(info=lambda *a, **k: None,
                                           warning=lambda *a, **k: None)
        )
        import builtins

        real_import = builtins.__import__

        def explode(name, *args, **kwargs):
            if name == "ultralytics":
                raise ImportError("no ultralytics here")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", explode)
        with self._ctx()(True):
            pass  # must not raise
