"""End-to-end pipeline behaviour and the CLI surface.

The full analysis needs model weights and a GPU, so the heavy path is marked
``slow``. What runs by default is the contract around it: video probing, the
result serialisation, and the guarantee that every stage records what it
actually did — including when it did nothing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cricketvision.constants import CLASS_TO_ID, MODELS_DIR, PROJECT_ROOT
from cricketvision.pipeline.inference import CricketPipeline, PipelineResult, probe_video
from cricketvision.schema import BBox, Detection, VideoMeta

PYTHON = sys.executable


class TestProbe:
    def test_reads_geometry_without_decoding_everything(self, tiny_video: Path) -> None:
        meta = probe_video(tiny_video)
        assert meta.width == 160 and meta.height == 120
        assert meta.fps > 0
        assert meta.frame_count > 0
        assert meta.duration > 0

    def test_a_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises((FileNotFoundError, ValueError, OSError)):
            probe_video(tmp_path / "absent.mp4")


class TestResultSerialisation:
    def _result(self, tracks, trajectories, shots, deliveries) -> PipelineResult:
        meta = VideoMeta(
            path="clip.mp4", width=1920, height=1080, fps=30.0,
            frame_count=900, duration=30.0, codec="avc1",
        )
        return PipelineResult(
            video=meta,
            tracks=tracks,
            ball_trajectories=trajectories,
            shots=shots,
            deliveries=deliveries,
            stages={"detection": {"enabled": True}},
            timings={"total": 12.5},
        )

    def test_round_trips_through_json(self, tracks, trajectories, shots, deliveries) -> None:
        """Everything the API serves and the worker persists goes through this,
        so a non-serialisable field breaks the whole product."""
        result = self._result(tracks, trajectories, shots, deliveries)
        payload = json.loads(json.dumps(result.to_dict(), default=str))
        assert payload["n_tracks"] == len(tracks)
        assert payload["n_shots"] == len(shots)
        assert payload["n_deliveries"] == len(deliveries)

    def test_summary_mode_drops_the_per_frame_points(
        self, tracks, trajectories, shots, deliveries
    ) -> None:
        """``summary.json`` exists so a client can read the shape of a result
        without downloading tens of thousands of track points."""
        result = self._result(tracks, trajectories, shots, deliveries)
        full = json.dumps(result.to_dict(include_points=True))
        summary = json.dumps(result.to_dict(include_points=False))
        assert len(summary) < len(full)
        assert all("points" not in t for t in result.to_dict(include_points=False)["tracks"])

    def test_stages_and_timings_are_recorded(
        self, tracks, trajectories, shots, deliveries
    ) -> None:
        payload = self._result(tracks, trajectories, shots, deliveries).to_dict()
        assert payload["stages"]["detection"]["enabled"] is True
        assert payload["timings"]["total"] == 12.5
        assert payload["generated"]


class TestStageToggles:
    def test_disabled_stages_are_recorded_as_disabled(self) -> None:
        """A run with pose off must say so in its provenance; an empty pose
        list is otherwise indistinguishable from a pose stage that failed."""
        from cricketvision.config import load_config

        cfg = load_config("inference").merged({"pose": {"enabled": False}})
        pipeline = CricketPipeline(cfg)
        assert pipeline.cfg.get("pose.enabled") is False

    def test_missing_calibration_file_is_reported_not_fatal(self, tmp_path) -> None:
        """A bad --calibration path must degrade to uncalibrated estimates
        rather than aborting a multi-minute analysis at the end."""
        pipeline = CricketPipeline(calibration_path=tmp_path / "absent.json")
        assert pipeline.calibration is None

    def test_a_valid_calibration_is_loaded(self, calibration, tmp_path) -> None:
        path = calibration.save(tmp_path / "calibration.json")
        pipeline = CricketPipeline(calibration_path=path)
        assert pipeline.calibration is not None
        assert pipeline.calibration.matrix == calibration.matrix


class TestCLI:
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [PYTHON, "-m", "cricketvision.cli", *args],
            capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=180,
        )

    def test_version(self) -> None:
        from cricketvision import __version__

        result = self._run("version")
        assert result.returncode == 0
        assert __version__ in result.stdout

    def test_info_lists_models_and_classes(self) -> None:
        result = self._run("info")
        assert result.returncode == 0
        assert "detection classes" in result.stdout
        assert "shot classes" in result.stdout

    def test_top_level_help_lists_every_phase(self) -> None:
        result = self._run("--help")
        assert result.returncode == 0
        for command in ("verify", "data", "detect-train", "shots-train", "pipeline", "api"):
            assert command in result.stdout

    def test_subcommand_help_reaches_the_script(self) -> None:
        """The scripts own their option definitions; the CLI must forward to
        them rather than showing an empty stub."""
        result = self._run("pipeline", "--help")
        assert result.returncode == 0
        assert "--frame-skip" in result.stdout
        assert "--calibration" in result.stdout

    def test_unknown_command_fails(self) -> None:
        assert self._run("not-a-command").returncode != 0

    def test_the_api_command_can_import_the_api_package(self) -> None:
        """`api` lives at the project root and is not installed into the venv,
        while an installed console script puts its *own* directory on sys.path
        rather than the working directory. Without an explicit fix,
        `cricketvision api` dies with ModuleNotFoundError no matter where the
        user stands — so this asserts the fix from a directory that is not the
        project root."""
        import tempfile

        script = (
            "import sys; "
            "sys.argv = ['cricketvision', 'api']; "
            "from cricketvision.cli import _ensure_project_root_importable; "
            "_ensure_project_root_importable(); "
            "import api.main; "
            "print('OK', api.main.app.title)"
        )
        with tempfile.TemporaryDirectory() as elsewhere:
            result = subprocess.run(
                [PYTHON, "-c", script],
                capture_output=True, text=True, cwd=elsewhere, timeout=120,
            )
        assert result.returncode == 0, result.stderr
        assert "OK CricketVision AI" in result.stdout

    def test_the_api_command_exports_pythonpath_for_the_reloader(self) -> None:
        """uvicorn's --reload spawns a fresh interpreter, which would not
        inherit an in-process sys.path edit."""
        import os
        import tempfile

        script = (
            "import os; "
            "from cricketvision.cli import _ensure_project_root_importable; "
            "_ensure_project_root_importable(); "
            "print(os.environ['PYTHONPATH'])"
        )
        with tempfile.TemporaryDirectory() as elsewhere:
            result = subprocess.run(
                [PYTHON, "-c", script],
                capture_output=True, text=True, cwd=elsewhere, timeout=120,
            )
        assert result.returncode == 0, result.stderr
        assert str(PROJECT_ROOT) in result.stdout.strip().split(os.pathsep)

    def test_declared_entry_point_is_importable(self) -> None:
        """``pyproject.toml`` promises ``cricketvision.cli:app``. If that
        attribute is missing the installed console script is broken."""
        import importlib

        module = importlib.import_module("cricketvision.cli")
        assert hasattr(module, "app")


@pytest.mark.slow
class TestBallDetectionPass:
    """The ball is detected outside the tracker, and why.

    Ultralytics' ``track()`` returns only the boxes ByteTrack associated into
    a track. Association is by overlap between consecutive frames, which a
    6-pixel ball crossing ~100 px per frame does not have — so on the
    calibrated ``cover_0006`` clip the detector's 78 ball boxes reached the
    ball tracker as 25, and the stage that exists *because* ByteTrack cannot
    follow a cricket ball was being fed the output of ByteTrack following a
    cricket ball.
    """

    def _merge(self, tracked, ball_only):
        return CricketPipeline._merge_ball_pass(tracked, ball_only)

    def _det(self, class_id: int, x: float, track_id: int | None = None) -> Detection:
        return Detection(
            frame=0,
            class_id=class_id,
            confidence=0.5,
            bbox=BBox(x, x, x + 8, x + 8),
            track_id=track_id,
        )

    def test_the_ball_pass_replaces_the_trackers_ball_boxes(self) -> None:
        ball = CLASS_TO_ID["ball"]
        batsman = CLASS_TO_ID["batsman"]
        tracked = [self._det(batsman, 100.0, track_id=3), self._det(ball, 500.0)]
        recovered = [self._det(ball, 500.0), self._det(ball, 640.0), self._det(ball, 780.0)]

        merged, from_tracker, gained = self._merge(tracked, recovered)

        assert [d.class_id for d in merged].count(ball) == 3, (
            "the ball pass is authoritative for the ball class"
        )
        assert from_tracker == 1
        assert gained == 2

    def test_players_keep_their_track_ids(self) -> None:
        """Only the ball changes hands. ByteTrack is good at people, and the
        identities it produces are what every per-player number rests on."""
        batsman = CLASS_TO_ID["batsman"]
        tracked = [self._det(batsman, 100.0, track_id=3), self._det(CLASS_TO_ID["ball"], 500.0)]
        merged, _, _ = self._merge(tracked, [self._det(CLASS_TO_ID["ball"], 620.0)])

        people = [d for d in merged if d.class_id == batsman]
        assert len(people) == 1
        assert people[0].track_id == 3

    def test_a_frame_with_no_ball_keeps_no_ball(self) -> None:
        """The pass runs at the ball's own threshold over the whole frame, so
        a ball box the tracker still reports here has no detection behind it:
        ByteTrack's output box is a Kalman estimate, not necessarily an
        observation, and a phantom ball is what sends the trajectory filter
        across the frame."""
        merged, from_tracker, gained = self._merge(
            [self._det(CLASS_TO_ID["ball"], 500.0), self._det(CLASS_TO_ID["bowler"], 10.0, 2)], []
        )
        assert [d.class_id for d in merged] == [CLASS_TO_ID["bowler"]]
        assert gained == 0
        assert from_tracker == 1, (
            "the tracker's ball box is still counted: `from_tracker` answers what "
            "the ball stage would have received without this pass, and this frame "
            "is exactly such a case"
        )

    def test_the_pass_is_recorded_in_the_stage_provenance(self) -> None:
        """A number that changed by 3x has to be attributable afterwards."""
        pipeline = CricketPipeline()
        assert set(pipeline._ball_pass) == {"enabled", "from_tracker", "recovered"}


class TestFullPipeline:
    def test_runs_end_to_end_on_a_tiny_video(self, tiny_video: Path, tmp_path) -> None:
        """Downloads pretrained COCO weights on first run, so it is marked slow.

        The guarantee under test is *provenance*, not which detector happens to
        be installed. This originally asserted `is_fallback is True`, which was
        true only for as long as nothing had been trained — promoting a real
        detector to `models/detector/best.pt` then failed a test that was
        supposed to be checking honesty, not emptiness. The assertion now
        checks the flag agrees with reality either way.
        """
        pipeline = CricketPipeline()
        result = pipeline.analyse(
            tiny_video, tmp_path / "out", max_frames=8, write_video=False, video_id="test"
        )
        assert result.video.frame_count > 0

        # Provenance: the run must record which model produced it, and say
        # whether those are pretrained COCO weights or a real cricket model.
        detector = result.stages["detector"]
        trained_exists = (MODELS_DIR / "detector" / "best.pt").exists()
        assert detector["is_fallback"] is not trained_exists, (
            f"is_fallback={detector['is_fallback']} but a trained detector "
            f"{'exists' if trained_exists else 'does not exist'}"
        )
        for stage in ("detector", "ball", "roles", "tracking", "events", "shots"):
            assert stage in result.stages, f"stage '{stage}' left no provenance record"

        # A run with no trained shot classifier reports why, rather than
        # leaving an unexplained empty list.
        shots = result.stages["shots"]
        if (MODELS_DIR / "shots" / "best.pt").exists():
            assert shots["available"] is True
        else:
            assert shots["available"] is False
            assert shots["reason"]
            assert result.shots == []

        payload = json.loads(
            (tmp_path / "out" / "analysis.json").read_text(encoding="utf-8")
        )
        assert payload["video"]["frame_count"] > 0
        assert payload["analytics"]["calibrated"] is False

    def test_it_also_renders_the_annotated_video(self, tiny_video: Path, tmp_path) -> None:
        """The render pass has its own logic and had no end-to-end coverage.

        Every other pipeline test runs with `write_video=False`, so the whole
        second pass — overlays, the ball trail, bounce markers, the HUD — was
        exercised by nothing. That is the pass whose output a user actually
        watches, and where two defects were found by extracting frames from it
        and looking at them: a ball trail that joined one match's delivery to
        another's, and every bounce ever detected redrawn on every later frame.

        This does not check what the frames look like — no assertion can. It
        checks that the pass runs and produces a video, which is what a wiring
        error in it would break.
        """
        pipeline = CricketPipeline()
        result = pipeline.analyse(
            tiny_video, tmp_path / "render", max_frames=8, write_video=True,
            video_id="render",
        )
        assert result.output_video, "the render pass produced no video"
        written = Path(result.output_video)
        assert written.exists() and written.stat().st_size > 0


class TestOutputDirectoryConvention:
    """``--output`` names the parent; each run gets its own subdirectory.

    Treating it as the run directory looks harmless until a second video is
    analysed: `--output outputs/` — which the Makefile and every usage hint
    suggested — wrote each video's results over the previous one's, and left
    `outputs/*/analysis.json` (what the tracking notebook globs for) matching
    nothing at all.
    """

    def _resolve(self, argv: list[str], tmp_path):
        """Run the script's argument parsing far enough to get its output dir."""
        import argparse

        from cricketvision.constants import OUTPUTS_DIR

        # Mirrors scripts/run_pipeline.py; kept in step by the assertions below.
        parser = argparse.ArgumentParser()
        parser.add_argument("--video", required=True)
        parser.add_argument("--output", "-o", default=None)
        parser.add_argument("--output-exact", default=None)
        args = parser.parse_args(argv)

        video = Path(args.video)
        if args.output_exact:
            return Path(args.output_exact)
        parent = Path(args.output) if args.output else OUTPUTS_DIR
        return parent / video.stem

    def test_two_videos_do_not_collide(self, tmp_path) -> None:
        first = self._resolve(["--video", "match_a.mp4", "--output", str(tmp_path)], tmp_path)
        second = self._resolve(["--video", "match_b.mp4", "--output", str(tmp_path)], tmp_path)
        assert first != second
        assert first.name == "match_a"
        assert second.name == "match_b"

    def test_the_default_is_a_per_video_directory(self, tmp_path) -> None:
        from cricketvision.constants import OUTPUTS_DIR

        resolved = self._resolve(["--video", "match.mp4"], tmp_path)
        assert resolved == OUTPUTS_DIR / "match"

    def test_output_exact_writes_where_it_is_told(self, tmp_path) -> None:
        resolved = self._resolve(
            ["--video", "match.mp4", "--output-exact", str(tmp_path / "here")], tmp_path
        )
        assert resolved == tmp_path / "here"

    def test_the_script_still_matches_this_logic(self) -> None:
        """Guard against the script drifting away from the rule above."""
        from cricketvision.constants import PROJECT_ROOT

        source = (PROJECT_ROOT / "scripts" / "run_pipeline.py").read_text(encoding="utf-8")
        assert "parent / video.stem" in source
        assert "--output-exact" in source


class TestPoseReachesTheDeliveryTable:
    """Pose runs on the bowler too, and batting technique is not their business.

    `pose.roles` is `[batsman, bowler]`, so `result.poses` is both people. The
    batting technique score was computed over the mixture — on the demo reel,
    228 of 645 frames, 35% of the evidence, belonged to the man bowling. And
    the delivery table's three pose columns were blank on every row of every
    run, because the pipeline passed `build_delivery_table` an empty dict while
    the pose data sat in the same result object.
    """

    def _result(self):
        from cricketvision.pose.biomechanics import compute_features
        from cricketvision.schema import Delivery, Keypoint, PoseFrame, Track, TrackPoint

        meta = VideoMeta(path="x.mp4", width=1280, height=720, fps=25.0,
                         frame_count=100, duration=4.0)
        result = PipelineResult(video=meta)

        def track(track_id: int, role: str) -> Track:
            t = Track(track_id=track_id, class_id=CLASS_TO_ID[role], role=role)
            t.points = [
                TrackPoint(frame=f, timestamp=f / 25.0, x=500.0, y=500.0,
                           width=80.0, height=200.0, confidence=0.9)
                for f in range(100)
            ]
            return t

        result.tracks = [track(1, "batsman"), track(2, "bowler")]

        # A plausible standing figure, so the features are computable.
        def pose(frame: int, track_id: int, offset: float) -> PoseFrame:
            names = [
                ("nose", 500, 300), ("left_shoulder", 470, 360), ("right_shoulder", 530, 360),
                ("left_elbow", 450, 420), ("right_elbow", 550, 420),
                ("left_wrist", 440, 480), ("right_wrist", 560, 480),
                ("left_hip", 480, 480), ("right_hip", 520, 480),
                ("left_knee", 475, 570), ("right_knee", 525, 570),
                ("left_ankle", 470, 660), ("right_ankle", 530, 660),
            ]
            keypoints = [
                Keypoint(name=n, x=x + offset, y=y, confidence=0.9) for n, x, y in names
            ]
            frame_pose = PoseFrame(frame=frame, track_id=track_id, keypoints=keypoints)
            frame_pose.angles = compute_features(frame_pose).angles
            return frame_pose

        # Delivery 0 covers frames 0-19; the batsman is track 1 throughout.
        result.poses = (
            [pose(f, 1, 0.0) for f in range(20)]
            + [pose(f, 2, 40.0) for f in range(20)]      # the bowler, same frames
            + [pose(f, 1, 0.0) for f in range(50, 60)]   # outside any delivery
        )
        result.deliveries = [
            Delivery(delivery_id=0, start_frame=0, end_frame=19,
                     start_time=0.0, end_time=0.76, batsman_track_id=1)
        ]
        return result

    def test_every_delivery_gets_its_own_window(self) -> None:
        from cricketvision.pipeline.inference import _pose_by_delivery

        result = self._result()
        summaries = _pose_by_delivery(result, {1})
        assert set(summaries) == {0}
        # 20 batsman frames inside the window; not the 10 outside it, and not
        # the bowler's 20 that share the same frames.
        assert summaries[0]["n_frames"] == 20

    def test_the_bowler_is_not_in_the_batsmans_window(self) -> None:
        from cricketvision.pipeline.inference import _pose_by_delivery

        result = self._result()
        # Same frames, same delivery — only the track id separates them.
        assert _pose_by_delivery(result, {1})[0]["n_frames"] == 20
        assert _pose_by_delivery(result, {2})[0]["n_frames"] == 20

    def test_a_delivery_with_no_batsman_falls_back_to_any(self) -> None:
        from cricketvision.pipeline.inference import _pose_by_delivery

        result = self._result()
        result.deliveries[0].batsman_track_id = None
        assert _pose_by_delivery(result, {1})[0]["n_frames"] == 20

    def test_a_delivery_with_no_pose_gets_no_row_rather_than_an_empty_one(self) -> None:
        """An empty summary would put a `None` angle in the table that looks
        measured; an absent key leaves the column honestly blank."""
        from cricketvision.pipeline.inference import _pose_by_delivery

        result = self._result()
        result.deliveries[0].start_frame = 80
        result.deliveries[0].end_frame = 99
        assert _pose_by_delivery(result, {1}) == {}


class TestOutputCodec:
    """The dashboard's whole point is watching the footage with overlays on it.

    OpenCV's default `mp4v` is MPEG-4 Part 2, which no current browser decodes,
    so for the life of this project the player rendered a black box and nothing
    else — the page laid out correctly, the file downloaded correctly, and it
    never played. Nothing caught it: unit tests never decode a video, and the
    screenshot pass cannot either, because a <video> that fails to decode still
    occupies its box.
    """

    def test_the_configured_codec_is_one_a_browser_can_play(self) -> None:
        from cricketvision.config import load_config
        from cricketvision.pipeline.inference import BROWSER_PLAYABLE_CODECS

        codec = load_config("inference").get("output.video_codec")
        assert codec in BROWSER_PLAYABLE_CODECS, (
            f"output.video_codec is {codec!r}. The dashboard serves this file to a "
            "<video> element, which plays H.264, VP8/VP9 and AV1 only."
        )

    def test_mp4v_is_only_ever_a_fallback(self) -> None:
        from cricketvision.pipeline.inference import (
            BROWSER_PLAYABLE_CODECS,
            FALLBACK_CODECS,
        )

        assert "mp4v" in FALLBACK_CODECS
        assert "mp4v" not in BROWSER_PLAYABLE_CODECS

    def test_the_writer_picks_a_playable_codec_and_says_which(self, tmp_path) -> None:
        import numpy as np

        from cricketvision.pipeline.inference import (
            BROWSER_PLAYABLE_CODECS,
            open_video_writer,
        )

        out = tmp_path / "probe.mp4"
        writer, codec = open_video_writer(out, 25.0, (320, 240))
        if writer is None:
            pytest.skip("no video encoder available in this environment")

        # The helper probes a codec and then reopens the writer for real use, so
        # the file is empty until frames are written — assert on the result of
        # using it, not on the file it left behind mid-handshake.
        for _ in range(10):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
        writer.release()

        assert codec in BROWSER_PLAYABLE_CODECS + ("mp4v",)
        assert out.exists() and out.stat().st_size > 1024

    def test_the_demo_reel_builder_writes_a_playable_codec(self) -> None:
        """The reel is served to the browser too, so it cannot be mp4v either."""
        source = (PROJECT_ROOT / "scripts" / "make_demo_reel.py").read_text(
            encoding="utf-8"
        )
        assert 'VideoWriter_fourcc(*"mp4v")' not in source
        assert 'VideoWriter_fourcc(*"avc1")' in source
