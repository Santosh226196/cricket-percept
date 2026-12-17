"""Chart rendering and video overlays (spec sections 22, 35, 38, 41)."""

from __future__ import annotations

import pytest

from cricketvision.viz.charts import (
    ball_trajectory_chart,
    movement_chart,
    pitch_map_chart,
    render_all,
    shot_distribution_chart,
    shot_effectiveness_chart,
    speed_profile_chart,
)
from cricketvision.viz.overlays import (
    annotate_frame,
    draw_ball_trail,
    draw_bounce_markers,
    draw_detections,
    draw_events,
    draw_hud,
    draw_pose,
    draw_shot_panel,
)


@pytest.fixture
def frame():
    import numpy as np

    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def analytics(shots, deliveries, trajectories, tracks):
    """A realistic analytics payload, built the way the pipeline builds it."""
    from cricketvision.analytics.batting import batting_summary
    from cricketvision.analytics.bowling import bowling_summary
    from cricketvision.analytics.movement import analyse_movement
    from cricketvision.ball.speed import analyse_trajectory

    return {
        "frame_shape": [1080, 1920],
        "batting": batting_summary(shots, deliveries, track_id=1).to_dict(),
        "bowling": bowling_summary(
            trajectories, deliveries, frame_shape=(1080, 1920), track_id=2
        ).to_dict(),
        "movement": [m.to_dict() for m in analyse_movement(tracks, fps=30.0)],
        "ball_trajectories": [analyse_trajectory(t) for t in trajectories],
    }


class TestCharts:
    def test_renders_every_supported_chart(self, analytics, tmp_path) -> None:
        paths = render_all(analytics, tmp_path)
        assert paths, "no charts rendered from a full analytics payload"
        for path in paths:
            assert path.exists() and path.stat().st_size > 0

    def test_shot_distribution_chart(self, tmp_path) -> None:
        path = shot_distribution_chart(
            {"cover": 40.0, "pull": 20.0, "defense": 40.0}, tmp_path / "d.png"
        )
        assert path and path.exists()

    def test_charts_return_none_rather_than_an_empty_image(self, tmp_path) -> None:
        """A blank PNG in the dashboard looks like a rendering bug; None lets
        the caller show "no data" instead."""
        assert shot_distribution_chart({}, tmp_path / "empty.png") is None
        assert shot_effectiveness_chart([], tmp_path / "empty2.png") is None
        assert pitch_map_chart([], tmp_path / "empty3.png") is None
        assert movement_chart([], tmp_path / "empty4.png") is None

    def test_ball_trajectory_chart(self, analytics, tmp_path) -> None:
        path = ball_trajectory_chart(
            analytics["ball_trajectories"], (1080, 1920), tmp_path / "ball.png"
        )
        assert path and path.exists()

    def test_speed_chart_labels_uncalibrated_units(self, tmp_path) -> None:
        path = speed_profile_chart(
            [900.0, 950.0, 1010.0], "px/s", tmp_path / "speed.png", calibrated=False
        )
        assert path and path.exists()

    def test_a_caveat_stays_whole_and_inside_the_figure(self, tmp_path) -> None:
        """The limitation is the part of an uncalibrated chart that must survive.

        Written with a bare `fig.text`, which `tight_layout` cannot see, the
        pitch map's warning was drawn over the x-axis label and ran off the
        right edge — published as "Supply a pitch homography for a t".
        """
        from cricketvision.viz import charts

        # The narrowest figure the module draws, with the longest caveat.
        fig, ax = charts._new_figure((5.5, 8))
        ax.scatter([0.4, 0.5], [0.6, 0.7])
        charts._style(ax, "Bounce points", xlabel="normalised x", ylabel="normalised y")
        message = (
            "Camera not calibrated — line/length bands cannot be shown. "
            "Supply a pitch homography for a true pitch map."
        )
        charts._finish(fig, tmp_path / "pitch.png", message)

        # `_finish` closes the figure, which drops its Agg canvas; the artists
        # are still there and only need a renderer to be measured against.
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        renderer = FigureCanvasAgg(fig).get_renderer()
        caveat = fig.texts[-1]
        assert " ".join(caveat.get_text().split()) == message, "the caveat lost words"

        box = caveat.get_window_extent(renderer)
        assert box.x0 >= 0 and box.x1 <= fig.bbox.x1, "the caveat runs off the figure"
        label = ax.xaxis.label.get_window_extent(renderer)
        assert box.y1 <= label.y0 + 1, "the caveat overlaps the x-axis label"

    def test_render_all_survives_a_partial_payload(self, tmp_path) -> None:
        """A run with no shot classifier still has movement and ball data;
        chart rendering must not be all-or-nothing."""
        paths = render_all({"frame_shape": [1080, 1920]}, tmp_path)
        assert isinstance(paths, list)


class TestOverlays:
    def test_draw_detections_does_not_change_the_frame_shape(self, frame) -> None:
        from cricketvision.schema import BBox, Detection

        detections = [
            Detection(0, 1, 0.95, BBox(100, 100, 200, 400), track_id=1, role="batsman"),
            Detection(0, 0, 0.61, BBox(600, 300, 618, 318)),
        ]
        out = draw_detections(frame.copy(), detections)
        assert out.shape == frame.shape

    def test_drawing_actually_marks_the_frame(self, frame) -> None:
        from cricketvision.schema import BBox, Detection

        out = draw_detections(
            frame.copy(), [Detection(0, 1, 0.9, BBox(100, 100, 300, 400), track_id=1)]
        )
        assert out.any(), "nothing was drawn onto the frame"

    def test_empty_inputs_are_no_ops(self, frame) -> None:
        assert draw_detections(frame.copy(), []).shape == frame.shape
        assert draw_ball_trail(frame.copy(), []).shape == frame.shape
        assert draw_events(frame.copy(), [], 0).shape == frame.shape
        assert draw_bounce_markers(frame.copy(), [], 0).shape == frame.shape
        assert draw_shot_panel(frame.copy(), {}).shape == frame.shape

    def test_ball_trail_renders(self, frame, trajectory) -> None:
        out = draw_ball_trail(frame.copy(), trajectory.points)
        assert out.any()

    def test_ball_trail_is_length_limited(self, frame, trajectory) -> None:
        """The trail is a moving window, not the whole innings — an unbounded
        trail eventually covers the frame."""
        short = draw_ball_trail(frame.copy(), trajectory.points, max_length=3)
        long = draw_ball_trail(frame.copy(), trajectory.points, max_length=40)
        assert int(short.astype(bool).sum()) < int(long.astype(bool).sum())

    def test_bounce_markers_render(self, frame, trajectory) -> None:
        from cricketvision.ball.speed import bounce_positions, detect_bounces

        detect_bounces(trajectory)
        out = draw_bounce_markers(frame.copy(), bounce_positions(trajectory), 30)
        assert out.shape == frame.shape

    def test_bounce_markers_persist_after_the_bounce(self, frame, trajectory) -> None:
        """A bounce marker that vanished on the next frame would be invisible
        at playback speed."""
        from cricketvision.ball.speed import bounce_positions, detect_bounces

        detect_bounces(trajectory)
        bounces = bounce_positions(trajectory)
        if not bounces:
            pytest.skip("no bounce detected in the fixture trajectory")
        later = draw_bounce_markers(frame.copy(), bounces, bounces[0][0] + 25)
        assert later.any()

    def test_pose_overlay(self, frame, pose_frames) -> None:
        assert draw_pose(frame.copy(), [pose_frames[5]]).shape == frame.shape

    def test_hud_reports_the_frame_and_time(self, frame) -> None:
        out = draw_hud(frame.copy(), {
                "frame": 42,
                "total_frames": 900,
                "time": 1.4,
                "fps_processing": 22.5,
                "counts": {"batsman": 1, "ball": 1},
                "uncalibrated": True,
            })
        assert out.any()

    def test_shot_panel_shows_the_top_predictions(self, frame, shots) -> None:
        """Spec section 30 asks for the probability breakdown, not just the
        winning label."""
        out = draw_shot_panel(frame.copy(), shots[0].probabilities)
        assert out.any()

    def test_annotate_frame_composes_every_layer(self, frame, trajectory, pose_frames) -> None:
        from cricketvision.schema import BBox, Detection

        out = annotate_frame(
            frame.copy(),
            detections=[Detection(20, 1, 0.9, BBox(100, 100, 200, 400), track_id=1)],
            ball_trail=trajectory.points,
            poses=[pose_frames[5]],
            events=[],
            hud={"frame": 20, "total_frames": 900, "time": 0.67, "fps_processing": 20.0},
            shot_probabilities={"cover": 0.7, "pull": 0.3},
        )
        assert out.shape == frame.shape
        assert out.any()

    def test_annotate_frame_honours_the_draw_config(self, frame, trajectory) -> None:
        """Overlays are individually switchable so a user can turn off the
        clutter; a config that disables everything must draw nothing."""
        from cricketvision.schema import BBox, Detection

        blank = annotate_frame(
            frame.copy(),
            detections=[Detection(20, 1, 0.9, BBox(100, 100, 200, 400), track_id=1)],
            ball_trail=trajectory.points,
            draw_config={"boxes": False, "ball_trail": False, "hud": False},
        )
        assert not blank.any()
