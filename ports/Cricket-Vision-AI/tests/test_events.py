"""Cricket event inference and delivery segmentation (spec sections 32, 33)."""

from __future__ import annotations

import pytest

from cricketvision.ball.speed import detect_bounces
from cricketvision.constants import EventType
from cricketvision.events.detector import (
    EventDetector,
    attach_shots,
    build_deliveries,
    contact_frames,
)
from cricketvision.schema import BallPoint, BallTrajectory, CricketEvent
from helpers import FPS, make_delivery_trajectory


@pytest.fixture
def detector() -> EventDetector:
    return EventDetector(fps=FPS, frame_width=1920)


class TestEventDetection:
    def test_a_delivery_produces_a_start_event(self, detector, trajectories, tracks) -> None:
        events = detector.detect(trajectories, tracks)
        types = {e.event_type for e in events}
        assert EventType.DELIVERY_START.value in types, types

    def test_a_bouncing_delivery_produces_a_bounce_event(self, detector, tracks) -> None:
        """The detector reads ``trajectory.bounce_frames`` rather than
        recomputing them, which is why the pipeline's ball stage runs
        ``detect_bounces`` before the event stage."""
        trajectory = make_delivery_trajectory(0, bounce_at=22, n=40)
        detect_bounces(trajectory)
        events = detector.detect([trajectory], tracks)
        assert EventType.BALL_BOUNCE.value in {e.event_type for e in events}

    def test_a_trajectory_with_no_marked_bounces_yields_no_bounce_events(
        self, detector, tracks
    ) -> None:
        trajectory = make_delivery_trajectory(0, bounce_at=22, n=40)
        assert trajectory.bounce_frames == []
        events = detector.detect([trajectory], tracks)
        assert EventType.BALL_BOUNCE.value not in {e.event_type for e in events}

    def test_every_event_carries_a_confidence(self, detector, trajectories, tracks) -> None:
        """Spec section 32: a single camera cannot resolve all events, so the
        uncertainty has to be in the payload rather than implied."""
        for event in detector.detect(trajectories, tracks):
            assert 0.0 <= event.confidence <= 1.0

    def test_events_are_ordered_and_uniquely_identified(
        self, detector, trajectories, tracks
    ) -> None:
        events = detector.detect(trajectories, tracks)
        frames = [e.frame for e in events]
        assert frames == sorted(frames)
        assert [e.event_id for e in events] == list(range(len(events)))

    def test_no_trajectories_means_no_events(self, detector, tracks) -> None:
        assert detector.detect([], tracks) == []

    def test_a_one_point_trajectory_is_not_a_delivery(self, detector, tracks) -> None:
        stub = BallTrajectory(0, [BallPoint(0, 0.0, 100.0, 100.0, 0.5)])
        assert detector.detect([stub], tracks) == []

    def test_duplicate_events_are_suppressed(self, detector, tracks) -> None:
        """Two bounces two frames apart are one bounce seen twice."""
        trajectory = make_delivery_trajectory(0, bounce_at=22, n=40)
        detect_bounces(trajectory)
        events = detector.detect([trajectory], tracks)
        bounces = [e.frame for e in events if e.event_type == EventType.BALL_BOUNCE.value]
        assert all(b - a > 2 for a, b in zip(bounces, bounces[1:], strict=False))


class TestDeliveries:
    def test_groups_events_into_one_delivery_per_start(
        self, detector, trajectories, tracks
    ) -> None:
        events = detector.detect(trajectories, tracks)
        deliveries = build_deliveries(events, trajectories, fps=FPS)
        n_starts = sum(1 for e in events if e.event_type == EventType.DELIVERY_START.value)
        assert len(deliveries) == n_starts

    def test_deliveries_do_not_overlap(self, detector, trajectories, tracks) -> None:
        events = detector.detect(trajectories, tracks)
        deliveries = build_deliveries(events, trajectories, fps=FPS)
        for previous, current in zip(deliveries, deliveries[1:], strict=False):
            assert previous.end_frame < current.start_frame

    def test_ids_are_sequential(self, detector, trajectories, tracks) -> None:
        events = detector.detect(trajectories, tracks)
        deliveries = build_deliveries(events, trajectories, fps=FPS)
        assert [d.delivery_id for d in deliveries] == list(range(len(deliveries)))

    def test_runs_are_never_populated_by_the_vision_system(
        self, detector, trajectories, tracks
    ) -> None:
        """The system reads no scoreboard. Every delivery must leave here with
        runs unknown, so nothing downstream can mistake a guess for data."""
        events = detector.detect(trajectories, tracks)
        for delivery in build_deliveries(events, trajectories, fps=FPS):
            assert delivery.runs is None
            assert delivery.outcome is None

    def test_track_ids_are_carried_through(self, detector, trajectories, tracks) -> None:
        events = detector.detect(trajectories, tracks)
        deliveries = build_deliveries(
            events, trajectories, fps=FPS, batsman_track_id=1, bowler_track_id=2
        )
        assert all(d.batsman_track_id == 1 for d in deliveries)
        assert all(d.bowler_track_id == 2 for d in deliveries)

    def test_no_start_events_means_no_deliveries(self, trajectories) -> None:
        events = [CricketEvent(0, EventType.BALL_BOUNCE.value, 10, 0.33, 0.8)]
        assert build_deliveries(events, trajectories, fps=FPS) == []


class TestAttachShots:
    def test_a_shot_inside_a_delivery_window_is_attached(self, deliveries, shots) -> None:
        attach_shots(deliveries, shots)
        assert any(d.shot_type is not None for d in deliveries)

    def test_a_shot_outside_every_window_is_not_attached(self, deliveries) -> None:
        from cricketvision.schema import ShotPrediction

        far_away = ShotPrediction(
            0, 100_000, 100_016, 3333.0, 3333.5, "cover", 0.9, {"cover": 0.9}
        )
        attach_shots(deliveries, [far_away])
        assert all(d.shot_type is None for d in deliveries)

    def test_attaching_carries_the_confidence_too(self, deliveries, shots) -> None:
        """A label without its confidence would be presented as certain."""
        attach_shots(deliveries, shots)
        for delivery in deliveries:
            if delivery.shot_type is not None:
                assert delivery.shot_confidence is not None
                assert 0.0 <= delivery.shot_confidence <= 1.0


class TestContactFrames:
    def test_filters_by_confidence(self) -> None:
        events = [
            CricketEvent(0, EventType.BAT_CONTACT.value, 10, 0.33, 0.9),
            CricketEvent(1, EventType.BAT_CONTACT.value, 40, 1.33, 0.2),
        ]
        assert contact_frames(events, min_confidence=0.45) == [10]

    def test_ignores_other_event_types(self) -> None:
        events = [CricketEvent(0, EventType.BALL_BOUNCE.value, 10, 0.33, 0.99)]
        assert contact_frames(events) == []


class TestRolesAreResolvedPerTrajectory:
    """Edited footage has many batsmen, and each ball was faced by one of them.

    `build_deliveries` has resolved roles per scene since roles were found to
    be rationed across a whole video. `detect()` had not: it took the first
    track labelled batsman and used it for every trajectory in the video. On a
    reel of twelve unrelated clips that is one person who is on screen for
    frames 0-41, so `_detect_contact` could not locate the batsman on any other
    frame and **no `bat_contact` event fired anywhere** — invisibly, because an
    event that never fires looks like a delivery nobody hit.
    """

    def _reel(self):
        """Two clips, each with its own batsman and its own ball."""
        from helpers import make_track

        first = make_track(1, 1, start=(950.0, 820.0), frames=40, first_frame=0)
        second = make_track(2, 1, start=(950.0, 820.0), frames=40, first_frame=200)
        trajectories = [
            make_delivery_trajectory(0, first_frame=0),
            make_delivery_trajectory(1, first_frame=200),
        ]
        return [first, second], trajectories

    def test_each_trajectory_gets_the_batsman_who_was_there(self, detector) -> None:
        tracks, trajectories = self._reel()
        assert detector._role_over(tracks, "batsman", trajectories[0]).track_id == 1
        assert detector._role_over(tracks, "batsman", trajectories[1]).track_id == 2

    def test_the_second_clips_batsman_is_not_the_first_ones(self, detector) -> None:
        """The bug in one line: the first labelled track is not always right."""
        tracks, trajectories = self._reel()
        first_labelled = next(t for t in tracks if t.label == "batsman")
        assert first_labelled.track_id == 1
        assert detector._role_over(tracks, "batsman", trajectories[1]) is not first_labelled

    def test_a_trajectory_with_no_overlapping_batsman_falls_back(self, detector) -> None:
        """One continuous clip has one batsman, and that answer is still right."""
        tracks, trajectories = self._reel()
        orphan = make_delivery_trajectory(2, first_frame=500)
        assert detector._role_over(tracks, "batsman", orphan) is None
        # detect() substitutes the default, so the trajectory is still examined.
        assert detector.detect(trajectories + [orphan], tracks)


class TestContactProximityIsMeasuredToTheBox:
    """A track's position is the middle of the player; the bat is not.

    Bat-ball contact happens most of a body-height from the box centre, so a
    centre-distance threshold smaller than the batsman's own half-height cannot
    fire at all. On the demo reel the ball reaches within 9 px of the batsman's
    silhouette on eight of thirteen deliveries while sitting 95-190 px from the
    centre on those same frames.
    """

    def test_a_point_inside_the_box_is_at_zero_distance(self) -> None:
        from cricketvision.events.detector import _distance_to_box
        from cricketvision.schema import TrackPoint

        sample = TrackPoint(frame=0, timestamp=0.0, x=100.0, y=100.0,
                            width=60.0, height=170.0, confidence=0.9)
        assert _distance_to_box(sample, 100.0, 170.0) == 0.0

    def test_distance_is_measured_from_the_edge_not_the_centre(self) -> None:
        from cricketvision.events.detector import _distance_to_box
        from cricketvision.schema import TrackPoint

        sample = TrackPoint(frame=0, timestamp=0.0, x=100.0, y=100.0,
                            width=60.0, height=170.0, confidence=0.9)
        # 100 px below the centre is 15 px below the bottom of an 170 px box.
        assert _distance_to_box(sample, 100.0, 200.0) == pytest.approx(15.0)

    def test_reach_scales_with_the_batsman(self, detector) -> None:
        """Near and far batsmen are different numbers of pixels tall."""
        from cricketvision.schema import TrackPoint

        near = TrackPoint(frame=0, timestamp=0.0, x=0, y=0, width=120, height=300,
                          confidence=0.9)
        far = TrackPoint(frame=0, timestamp=0.0, x=0, y=0, width=40, height=100,
                         confidence=0.9)
        assert detector._reach(near) > detector._reach(far)

    def test_a_track_with_no_box_keeps_the_old_fixed_radius(self, detector) -> None:
        """With no box, distance to the box is distance to the centre, so the
        fallback is the previous behaviour exactly rather than a new one."""
        from cricketvision.schema import TrackPoint

        sample = TrackPoint(frame=0, timestamp=0.0, x=0, y=0, width=0, height=0,
                            confidence=0.9)
        assert detector._reach(sample) == detector.contact_distance_px


class TestContactIsNotABounce:
    """A bounce passes both contact tests, so it has to be excluded explicitly.

    The ball reverses direction when it pitches — that is what the bounce
    detector looks for — and a delivery pitching near the batsman's feet is
    inside their bounding box, satisfying proximity too. On the demo reel four
    of nine candidate contacts sat within a frame of a bounce the ball tracker
    had already found, three of them on the very same frame.
    """

    def _contacts(self, detector, trajectory, tracks):
        events = detector.detect([trajectory], tracks)
        return [e for e in events if e.event_type == EventType.BAT_CONTACT.value]

    def test_a_candidate_on_a_bounce_frame_is_not_a_contact(
        self, detector, tracks, batsman_track
    ) -> None:
        from cricketvision.ball.speed import detect_bounces

        # A ball that pitches right where the batsman is standing.
        trajectory = make_delivery_trajectory(0, bounce_at=22, n=40)
        detect_bounces(trajectory)
        assert trajectory.bounce_frames, "the fixture must actually bounce"

        with_guard = self._contacts(detector, trajectory, tracks)
        for event in with_guard:
            nearest = min(abs(event.frame - f) for f in trajectory.bounce_frames)
            assert nearest > detector.contact_bounce_guard, (
                f"contact at {event.frame} is the bounce at {trajectory.bounce_frames}"
            )

    def test_the_guard_is_narrow_enough_to_keep_a_later_contact(self, detector) -> None:
        """A ball really is pitched and then hit, a few frames apart."""
        assert detector.contact_bounce_guard <= 3


class TestSpeedingUpIsNotContact:
    """A bat changes the ball's direction.

    A ball that carries on the way it was going, only faster, has not been hit:
    it has come out of an occlusion, or the tracker has bridged a gap. Admitting
    it put three contacts on the reel with 3-13 degrees of deflection.
    """

    #: The frame at which the ball's pace changes, arranged (via ``_straight``)
    #: to be the frame at which it is level with the batsman — otherwise the
    #: proximity gate rejects it and the direction rule is never reached.
    CHANGE_AT = 12

    def _straight(self, before: float, after: float) -> BallTrajectory:
        """A ball crossing the batsman in a straight line, never deflecting.

        Its pace changes from ``before`` to ``after`` px/frame exactly as it
        reaches the batsman. Only the *sign* of that change differs between the
        two cases below, so it is the only thing the tests can be responding to.
        """
        # Land the change on the batsman, who stands at x ~= 950.
        x = 950.0 - before * self.CHANGE_AT
        points = []
        for i in range(24):
            x += before if i < self.CHANGE_AT else after
            points.append(
                BallPoint(frame=i, timestamp=i / FPS, x=x, y=820.0,
                          confidence=0.9, interpolated=False)
            )
        return BallTrajectory(trajectory_id=0, points=points)

    def _contacts(self, detector, trajectory, tracks):
        return [
            e for e in detector.detect([trajectory], tracks)
            if e.event_type == EventType.BAT_CONTACT.value
        ]

    def _assert_reaches_the_batsman(self, detector, trajectory, batsman_track) -> None:
        """The premise both tests depend on: proximity is satisfied.

        Without this, a test that expects no contact passes whether the
        direction rule works or not.
        """
        from cricketvision.events.detector import _distance_to_box, _track_sample_at

        point = trajectory.points[self.CHANGE_AT]
        sample = _track_sample_at(batsman_track, point.frame)
        assert sample is not None
        assert _distance_to_box(sample, point.x, point.y) <= detector._reach(sample)

    def test_a_ball_that_only_speeds_up_is_not_a_contact(
        self, detector, tracks, batsman_track
    ) -> None:
        trajectory = self._straight(before=8.0, after=20.0)
        self._assert_reaches_the_batsman(detector, trajectory, batsman_track)
        assert self._contacts(detector, trajectory, tracks) == []

    def test_a_ball_that_is_stopped_dead_still_counts(
        self, detector, tracks, batsman_track
    ) -> None:
        """A defensive shot kills the pace without redirecting the ball much.

        Same geometry, same absence of deflection — only the direction of the
        speed change is reversed.
        """
        trajectory = self._straight(before=20.0, after=4.0)
        self._assert_reaches_the_batsman(detector, trajectory, batsman_track)
        assert self._contacts(detector, trajectory, tracks), (
            "the ball's pace being killed at the batsman is a defensive shot"
        )


class TestTheBestShotWinsADelivery:
    """A delivery covered by two windows has to choose, not take the last one.

    The window proposer splits deliveries — 4 of 12 on the demo reel — so more
    than one classified shot lands on the same delivery routinely. Letting each
    match overwrite the previous one handed the delivery whichever window came
    last in frame order, which says nothing about the shot.
    """

    def _delivery(self):
        from cricketvision.schema import Delivery

        return Delivery(delivery_id=0, start_frame=0, end_frame=100,
                        start_time=0.0, end_time=4.0)

    def _shot(self, shot_type: str, start: int, confidence: float):
        from cricketvision.schema import ShotPrediction

        return ShotPrediction(
            shot_id=start, start_frame=start, end_frame=start + 32,
            start_time=start / FPS, end_time=(start + 32) / FPS,
            shot_type=shot_type, confidence=confidence,
            probabilities={shot_type: confidence},
        )

    def test_the_more_confident_window_wins(self) -> None:
        delivery = self._delivery()
        attach_shots([delivery], [self._shot("pull", 10, 0.95),
                                  self._shot("sweep", 40, 0.40)])
        assert delivery.shot_type == "pull"
        assert delivery.shot_confidence == pytest.approx(0.95)

    def test_order_does_not_decide_it(self) -> None:
        """The same two shots, swapped, must give the same answer."""
        first, second = self._delivery(), self._delivery()
        attach_shots([first], [self._shot("pull", 10, 0.95),
                               self._shot("sweep", 40, 0.40)])
        attach_shots([second], [self._shot("sweep", 40, 0.40),
                                self._shot("pull", 10, 0.95)])
        assert first.shot_type == second.shot_type == "pull"

    def test_a_single_shot_is_still_attached(self) -> None:
        delivery = self._delivery()
        attach_shots([delivery], [self._shot("cover", 10, 0.6)])
        assert delivery.shot_type == "cover"

    def test_deliveries_do_not_take_each_others_shots(self) -> None:
        from cricketvision.schema import Delivery

        early = Delivery(delivery_id=0, start_frame=0, end_frame=50,
                         start_time=0.0, end_time=2.0)
        late = Delivery(delivery_id=1, start_frame=51, end_frame=100,
                        start_time=2.0, end_time=4.0)
        attach_shots([early, late], [self._shot("pull", 10, 0.9),
                                     self._shot("sweep", 60, 0.5)])
        assert early.shot_type == "pull"
        assert late.shot_type == "sweep", "the lower-confidence shot still owns its own delivery"
