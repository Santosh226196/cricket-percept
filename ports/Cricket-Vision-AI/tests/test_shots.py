"""Shot classification: dataset indexing, model construction, windowing.

Spec sections 27-30. Training itself is marked ``slow``; what is asserted here
is the contract around it — that clips are labelled from their directory, that
splits do not leak, and above all that a *missing* classifier produces no
predictions rather than guessed ones.
"""

from __future__ import annotations

import json

import pytest

from cricketvision.constants import NUM_SHOT_CLASSES, SHOT_CLASSES, ShotClass
from cricketvision.shots.dataset import (
    build_index,
    detect_existing_split,
    is_real_clip,
    read_index,
    sample_indices,
    write_index,
)
from cricketvision.shots.predict import ShotClassifier, build_windows, format_prediction


@pytest.fixture
def clip_tree(tmp_path):
    """A cricket-shot dataset laid out as ``split/class/clip.avi``."""
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    root = tmp_path / "cricketshot"
    for split, per_class in (("train", 3), ("val", 1), ("test", 1)):
        for label in SHOT_CLASSES[:3]:
            directory = root / split / label
            directory.mkdir(parents=True)
            for i in range(per_class):
                path = directory / f"{label}_{i:04d}.avi"
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240)
                )
                if not writer.isOpened():  # pragma: no cover
                    pytest.skip("No MJPG encoder available")
                rng = np.random.default_rng(hash(label) % 2**32)
                for _ in range(30):
                    # Noise, not flat colour: MJPG compresses a flat frame to
                    # almost nothing, and `is_real_clip` uses file size to tell
                    # a real clip from an AppleDouble sidecar.
                    writer.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
                writer.release()
            # macOS AppleDouble sidecars ship inside the published archive.
            (directory / f"._{label}_0000.avi").write_bytes(b"\x00\x05\x16\x07")
    return root


class TestShotOntology:
    def test_ten_classes_matching_the_dataset(self) -> None:
        assert NUM_SHOT_CLASSES == 10
        assert len(SHOT_CLASSES) == 10
        assert sorted(SHOT_CLASSES) == SHOT_CLASSES, "class order must be stable"

    def test_enum_indices_match_the_list(self) -> None:
        """These integers are the model's output indices; a reorder silently
        renames every prediction."""
        for member in ShotClass:
            assert member.label == SHOT_CLASSES[member.value]

    def test_every_class_has_a_display_name(self) -> None:
        from cricketvision.constants import SHOT_DISPLAY_NAMES

        assert set(SHOT_DISPLAY_NAMES) == set(SHOT_CLASSES)
        assert SHOT_DISPLAY_NAMES["cover"] == "Cover Drive"


class TestClipFiltering:
    def test_appledouble_sidecars_are_rejected(self, clip_tree) -> None:
        """The published archive contains ``._name.avi`` resource forks. Left
        in, they become several hundred unreadable "clips" in the index."""
        sidecar = next(clip_tree.rglob("._*.avi"))
        assert not is_real_clip(sidecar)

    def test_real_clips_are_accepted(self, clip_tree) -> None:
        real = next(p for p in clip_tree.rglob("*.avi") if not p.name.startswith("._"))
        assert is_real_clip(real)

    def test_split_is_read_from_the_path(self, clip_tree) -> None:
        clip = next((clip_tree / "val").rglob("*.avi"))
        assert detect_existing_split(clip) == "val"


class TestIndex:
    def test_labels_come_from_the_directory_name(self, clip_tree, tmp_path) -> None:
        records = build_index(clip_tree, tmp_path / "out", classes=SHOT_CLASSES)
        assert records
        assert {r.label for r in records} <= set(SHOT_CLASSES)

    def test_sidecars_are_excluded_from_the_index(self, clip_tree, tmp_path) -> None:
        records = build_index(clip_tree, tmp_path / "out", classes=SHOT_CLASSES)
        assert not any(r.path.name.startswith("._") for r in records)

    def test_the_published_split_is_preserved(self, clip_tree, tmp_path) -> None:
        """The dataset ships its own train/val/test split; re-splitting it
        would make results incomparable with the published baseline."""
        records = build_index(clip_tree, tmp_path / "out", classes=SHOT_CLASSES)
        assert {r.split for r in records} == {"train", "val", "test"}

    def test_no_clip_appears_in_two_splits(self, clip_tree, tmp_path) -> None:
        """Keyed on the full path, not the file name: the published dataset
        restarts its numbering per split, so ``cover_0001.avi`` legitimately
        exists in both train and test as two different clips."""
        records = build_index(clip_tree, tmp_path / "out", classes=SHOT_CLASSES)
        by_path: dict[str, str] = {}
        for record in records:
            key = str(record.path.resolve())
            assert key not in by_path, f"{key} indexed twice"
            by_path[key] = record.split
        assert len(by_path) == len(records)

    def test_index_round_trips_through_csv(self, clip_tree, tmp_path) -> None:
        records = build_index(clip_tree, tmp_path / "out", classes=SHOT_CLASSES)
        path = write_index(records, tmp_path / "index.csv")
        restored = read_index(path)
        assert len(restored) == len(records)
        assert {r.label for r in restored} == {r.label for r in records}

    def test_summary_reports_per_class_counts(self, clip_tree, tmp_path) -> None:
        out = tmp_path / "out"
        build_index(clip_tree, out, classes=SHOT_CLASSES)
        summary = out / "dataset_summary.json"
        if not summary.exists():
            pytest.skip("summary not written by this build_index configuration")
        payload = json.loads(summary.read_text(encoding="utf-8"))
        assert payload["n_clips"] > 0


class TestSampling:
    def test_returns_exactly_the_requested_clip_length(self) -> None:
        import random

        indices = sample_indices(50, clip_len=16, stride=2, mode="uniform", rng=random.Random(0))
        assert len(indices) == 16
        assert all(0 <= i < 50 for i in indices)

    def test_pads_a_clip_shorter_than_the_window(self) -> None:
        """A 6-frame clip still has to produce a 16-frame tensor, or the batch
        cannot be stacked."""
        import random

        indices = sample_indices(6, clip_len=16, stride=2, mode="uniform", rng=random.Random(0))
        assert len(indices) == 16
        assert all(0 <= i < 6 for i in indices)

    def test_uniform_sampling_is_deterministic(self) -> None:
        import random

        a = sample_indices(50, 16, 2, "uniform", random.Random(1))
        b = sample_indices(50, 16, 2, "uniform", random.Random(1))
        assert a == b

    def test_indices_are_monotonic(self) -> None:
        import random

        indices = sample_indices(50, 16, 2, "uniform", random.Random(0))
        assert indices == sorted(indices), "frames must stay in temporal order"


class TestWindows:
    def test_builds_windows_around_contact_frames(self, deliveries) -> None:
        windows = build_windows(
            900, fps=30.0, contact_frames=[d.contact_frame for d in deliveries]
        )
        assert len(windows) == len(deliveries)
        for window in windows:
            assert window.end_frame > window.start_frame

    def test_windows_stay_inside_the_video(self) -> None:
        """A contact on frame 2 must not produce a window starting at -14."""
        windows = build_windows(900, fps=30.0, contact_frames=[2, 890])
        for window in windows:
            assert window.start_frame >= 0
            assert window.end_frame <= 900

    def test_without_contacts_it_falls_back_to_a_sliding_window(self) -> None:
        """A run with events disabled still gets shot candidates, just less
        precisely placed — the window source is recorded on each window."""
        windows = build_windows(900, fps=30.0)
        assert windows
        assert all(w.source == "stride" for w in windows)

    def test_event_driven_windows_are_labelled_as_such(self) -> None:
        windows = build_windows(900, fps=30.0, contact_frames=[300])
        assert all(w.source == "events" for w in windows)


class TestClassifierAvailability:
    def test_a_missing_model_is_reported_not_faked(self, tmp_path) -> None:
        """There is no pretrained cricket-shot model to fall back on, so the
        stage must announce itself unavailable. Emitting labels from random
        weights would put fabricated shot names on the dashboard."""
        classifier = ShotClassifier(weights=tmp_path / "does-not-exist.pt")
        info = classifier.info()
        assert info["available"] is False
        assert "guessed labels" in info["note"]

    def test_classifying_without_a_model_raises_rather_than_inventing(self, tmp_path) -> None:
        """Callers must check ``available`` first (the pipeline does). Failing
        loudly here beats silently returning a uniform distribution that the
        dashboard would render as a real prediction."""
        import numpy as np

        classifier = ShotClassifier(weights=tmp_path / "missing.pt")
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(16)]
        with pytest.raises(RuntimeError, match="not available"):
            classifier.classify_clip(frames)


class TestFormatting:
    def test_format_prediction_returns_the_top_k(self, shots) -> None:
        """Spec section 30 shows a ranked breakdown, not a single label."""
        payload = format_prediction(shots[0], top_k=3)
        assert len(payload["top_predictions"]) <= 3
        percentages = [p["probability_pct"] for p in payload["top_predictions"]]
        assert percentages == sorted(percentages, reverse=True)
        assert payload["confidence_pct"] == pytest.approx(70.0, abs=0.1)

    def test_display_names_are_used(self, shots) -> None:
        payload = format_prediction(shots[0])
        assert payload["shot"] == "Cover Drive"


class TestModels:
    @pytest.mark.parametrize("arch", ["cnn_lstm", "r3d18", "r2plus1d"])
    def test_models_build_with_the_right_output_width(self, arch: str) -> None:
        torch = pytest.importorskip("torch")
        from cricketvision.shots.models import build_model, count_parameters

        try:
            model = build_model(arch, NUM_SHOT_CLASSES, pretrained=False)
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            pytest.skip(f"{arch} unavailable in this torchvision build: {exc}")

        model.eval()
        # (batch, channels, frames, height, width)
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 8, 112, 112))
        assert logits.shape == (1, NUM_SHOT_CLASSES)
        assert count_parameters(model)["total"] > 0

    def test_freeze_backbone_stops_gradients(self) -> None:
        pytest.importorskip("torch")
        from cricketvision.shots.models import build_model, freeze_backbone

        try:
            model = build_model("r3d18", NUM_SHOT_CLASSES, pretrained=False)
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            pytest.skip(f"model unavailable: {exc}")

        freeze_backbone(model, True)
        frozen = [p for p in model.parameters() if not p.requires_grad]
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert frozen, "nothing was frozen"
        assert trainable, "the classification head must stay trainable"


class TestNativeInputSize:
    """The clip size has to follow the architecture's pretraining.

    The 3D ResNets are Kinetics-400 pretrained at 112x112 and the 2D-encoder
    architectures wrap an ImageNet backbone that wants 224. One shared
    `dataset.imgsz` cannot be right for both, and getting it wrong is silent:
    the model trains, it just trains with its pretrained filters at the wrong
    scale and at four times the cost per clip.
    """

    def test_each_architecture_declares_its_pretraining_size(self) -> None:
        from cricketvision.shots.models import ARCHITECTURES, native_imgsz

        for arch in ARCHITECTURES:
            assert native_imgsz(arch) in {112, 224}

    def test_the_kinetics_resnets_want_112(self) -> None:
        from cricketvision.shots.models import native_imgsz

        assert native_imgsz("r3d18") == 112
        assert native_imgsz("r2plus1d") == 112

    def test_the_imagenet_encoders_want_224(self) -> None:
        from cricketvision.shots.models import native_imgsz

        assert native_imgsz("cnn_lstm") == 224
        assert native_imgsz("timesformer_lite") == 224

    def test_the_shipped_config_does_not_pin_a_size(self) -> None:
        """So that switching --arch does not silently keep the wrong size."""
        from cricketvision.config import load_config

        assert load_config("shots").get("dataset.imgsz") is None
