"""Cricket event detection (spec section 32).

Infers the sequence

    delivery_start -> ball_bounce -> bat_contact -> shot -> fielding_event

from the ball trajectory and the tracked players. Each event carries a
confidence, because the spec is explicit that not all events are reliably
detectable from a single camera, and a confident-looking event stream would be
the most misleading thing this system could produce.

The signals used:

* **delivery_start** — the ball's speed crosses a release threshold near the
  bowler, after a period of being slow or absent.
* **ball_bounce** — a vertical velocity reversal in the trajectory (computed in
  ``ball.speed``), which happens where the ball pitches.
* **bat_contact** — the ball is close to the batsman *and* its direction of
  travel changes sharply. Proximity alone is not enough: the ball passes close
  to the batsman on every play-and-miss. The direction change is what
  distinguishes contact from a near miss.
* **shot** — emitted when a bat contact is subsequently classified.
* **fielding_event** — the ball's path bends near a fielder, well away from the
  batsman.
* **boundary** — a *candidate* only. Whether the ball reached the rope is
  usually off-camera, so this is emitted with low confidence and named
  accordingly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from cricketvision.config import Config, load_config
from cricketvision.constants import EventType
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BallPoint, BallTrajectory, CricketEvent, Delivery, Track

log = get_logger(__name__)


@dataclass
class _Kinematics:
    """Per-frame ball speed and heading, computed once and reused."""

    frame: int
    x: float
    y: float
    speed: float  # px per frame
    heading: float  # radians
    interpolated: bool


def _kinematics(points: list[BallPoint], frame_width: int) -> list[_Kinematics]:
    """Speed (normalised by frame width) and heading along a trajectory."""
    out: list[_Kinematics] = []
    for prev, curr in zip(points, points[1:], strict=False):
        dt = max(1, curr.frame - prev.frame)
        dx = (curr.x - prev.x) / dt
        dy = (curr.y - prev.y) / dt
        out.append(
            _Kinematics(
                frame=curr.frame,
                x=curr.x,
                y=curr.y,
                # Normalising by frame width makes the thresholds resolution
                # independent, so the same config works for 720p and 4K.
                speed=math.hypot(dx, dy) / max(1, frame_width),
                heading=math.atan2(dy, dx),
                interpolated=curr.interpolated or prev.interpolated,
            )
        )
    return out


def _angle_difference(a: float, b: float) -> float:
    """Smallest absolute angle between two headings, in radians."""
    diff = abs(a - b) % (2 * math.pi)
    return min(diff, 2 * math.pi - diff)


def _track_sample_at(track: Track, frame: int):
    """The track's sample at a frame, or the nearest one within 5 frames."""
    best: tuple[int, Any] | None = None
    for point in track.points:
        distance = abs(point.frame - frame)
        if distance > 5:
            continue
        if best is None or distance < best[0]:
            best = (distance, point)
    return best[1] if best else None


def _track_position_at(track: Track, frame: int) -> tuple[float, float] | None:
    """Position of a track at a frame, or the nearest sample within 5 frames."""
    point = _track_sample_at(track, frame)
    return (point.x, point.y) if point is not None else None


def _distance_to_box(point, x: float, y: float) -> float:
    """How far (x, y) lies outside a track sample's bounding box, in pixels.

    Zero when the point is inside the box. This is the right measure for
    bat-ball proximity and the centre is not: a track's position is the middle
    of the player's box, and contact happens at the bat — most of a body-height
    away from it. On the demo reel the ball reaches within 9 px of the
    batsman's silhouette on eight of thirteen deliveries while sitting 95-190 px
    from the box centre on the same frames, so a centre-based threshold smaller
    than the batsman's own half-height cannot fire at all.
    """
    half_width = (getattr(point, "width", 0.0) or 0.0) / 2.0
    half_height = (getattr(point, "height", 0.0) or 0.0) / 2.0
    dx = max(abs(x - point.x) - half_width, 0.0)
    dy = max(abs(y - point.y) - half_height, 0.0)
    return math.hypot(dx, dy)


class EventDetector:
    """Infers cricket events from ball and player trajectories."""

    def __init__(self, cfg: Config | None = None, fps: float = 30.0, frame_width: int = 1920):
        cfg = cfg or load_config("inference")
        section = cfg.section("events")
        self.fps = fps if fps > 0 else 30.0
        self.frame_width = frame_width or 1920
        self.release_speed_thresh = float(section.get("release_speed_thresh", 0.010))
        self.contact_distance_px = float(section.get("contact_distance_px", 90))
        self.contact_reach_frac = float(section.get("contact_reach_frac", 0.35))
        self.contact_bounce_guard = int(section.get("contact_bounce_guard_frames", 2))
        self.contact_direction_flip = float(section.get("contact_direction_flip", 2.2)) / 10.0
        self.min_event_gap = int(section.get("min_event_gap_frames", 12))
        self.boundary_speed_thresh = float(section.get("boundary_speed_thresh", 0.030))
        self._next_id = 0

    def _event(
        self, event_type: EventType, frame: int, confidence: float, **metadata: Any
    ) -> CricketEvent:
        event = CricketEvent(
            event_id=self._next_id,
            event_type=event_type.value,
            frame=frame,
            timestamp=frame / self.fps,
            confidence=max(0.0, min(1.0, confidence)),
            metadata=metadata,
        )
        self._next_id += 1
        return event

    # --- detection ----------------------------------------------------------
    def detect(
        self,
        trajectories: list[BallTrajectory],
        tracks: list[Track],
        *,
        batsman_track_id: int | None = None,
        bowler_track_id: int | None = None,
    ) -> list[CricketEvent]:
        """Detect all events across every ball trajectory.

        The batsman and bowler are resolved *per trajectory*, from the tracks
        that overlap it. A single pair for the whole video is right for one
        continuous clip and wrong for anything edited: on a reel of twelve
        unrelated clips there are 28 tracks labelled batsman, and picking the
        first one binds every trajectory in the video to a person who is on
        screen for frames 0-41. `_detect_contact` then cannot locate the
        batsman on any other frame, returns nothing, and **no `bat_contact`
        event fires anywhere in the video** — silently, because an event that
        never fires looks exactly like a delivery nobody hit.

        `build_deliveries` below already resolves roles this way, for the same
        reason. This is the same rule applied one stage earlier.
        """
        events: list[CricketEvent] = []
        by_id = {t.track_id: t for t in tracks}
        # The explicit ids, and the first labelled track, are the fallback for
        # footage with no per-scene answer — a single continuous clip, where
        # they are also the right answer.
        default_batsman = by_id.get(batsman_track_id) if batsman_track_id is not None else None
        default_bowler = by_id.get(bowler_track_id) if bowler_track_id is not None else None
        if default_batsman is None:
            default_batsman = next((t for t in tracks if t.label == "batsman"), None)
        if default_bowler is None:
            default_bowler = next((t for t in tracks if t.label == "bowler"), None)

        for trajectory in trajectories:
            batsman = self._role_over(tracks, "batsman", trajectory) or default_batsman
            bowler = self._role_over(tracks, "bowler", trajectory) or default_bowler
            events.extend(self._detect_in_trajectory(trajectory, batsman, bowler, tracks))

        events.sort(key=lambda e: e.frame)
        events = self._suppress_duplicates(events)
        for i, event in enumerate(events):
            event.event_id = i

        summary: dict[str, int] = {}
        for event in events:
            summary[event.event_type] = summary.get(event.event_type, 0) + 1
        log.info("Detected %d event(s): %s", len(events), summary or "none")
        return events

    @staticmethod
    def _role_over(
        tracks: list[Track], role: str, trajectory: BallTrajectory
    ) -> Track | None:
        """The track with this role that overlaps the trajectory most.

        Overlap rather than presence: on edited footage two clips' worth of
        batsmen exist, and the one that shares the most frames with this ball's
        flight is the one who played at it.
        """
        best: Track | None = None
        best_overlap = 0
        for track in tracks:
            if track.label != role:
                continue
            overlap = min(track.last_frame, trajectory.end_frame) - max(
                track.first_frame, trajectory.start_frame
            )
            if overlap > best_overlap:
                best, best_overlap = track, overlap
        return best

    def _detect_in_trajectory(
        self,
        trajectory: BallTrajectory,
        batsman: Track | None,
        bowler: Track | None,
        tracks: list[Track],
    ) -> list[CricketEvent]:
        points = trajectory.points
        if len(points) < 4:
            return []

        kinematics = _kinematics(points, self.frame_width)
        if not kinematics:
            return []
        events: list[CricketEvent] = []

        # --- delivery start --------------------------------------------------
        for i, k in enumerate(kinematics):
            if k.interpolated or k.speed < self.release_speed_thresh:
                continue
            # Require the preceding frames to be genuinely slower, so we catch
            # the release rather than an arbitrary mid-flight frame.
            preceding = kinematics[max(0, i - 3) : i]
            if preceding and all(p.speed < self.release_speed_thresh * 0.6 for p in preceding):
                confidence = 0.55
                if bowler is not None:
                    position = _track_position_at(bowler, k.frame)
                    if position:
                        distance = math.hypot(k.x - position[0], k.y - position[1])
                        # Close to the bowler at release is strong corroboration.
                        confidence += 0.3 * max(0.0, 1.0 - distance / (self.frame_width * 0.25))
                events.append(
                    self._event(
                        EventType.DELIVERY_START, k.frame, confidence,
                        speed_normalised=round(k.speed, 5),
                        trajectory_id=trajectory.trajectory_id,
                    )
                )
                break
        if not events:
            # No clean release signature: fall back to the trajectory start,
            # flagged with low confidence.
            events.append(
                self._event(
                    EventType.DELIVERY_START, trajectory.start_frame, 0.3,
                    trajectory_id=trajectory.trajectory_id,
                    note="Inferred from trajectory start; no clear release signature",
                )
            )

        # --- bounces ---------------------------------------------------------
        for frame in trajectory.bounce_frames:
            events.append(
                self._event(
                    EventType.BALL_BOUNCE, frame, 0.6,
                    trajectory_id=trajectory.trajectory_id,
                )
            )

        # --- bat contact -----------------------------------------------------
        if batsman is not None:
            events.extend(self._detect_contact(kinematics, batsman, trajectory))

        # --- fielding --------------------------------------------------------
        events.extend(self._detect_fielding(kinematics, tracks, batsman, trajectory))

        # --- boundary candidate ----------------------------------------------
        tail = kinematics[-4:]
        if tail and all(k.speed > self.boundary_speed_thresh for k in tail):
            last = tail[-1]
            near_edge = (
                last.x < self.frame_width * 0.08 or last.x > self.frame_width * 0.92
            )
            if near_edge:
                events.append(
                    self._event(
                        EventType.BOUNDARY, last.frame, 0.25,
                        trajectory_id=trajectory.trajectory_id,
                        note=(
                            "Boundary CANDIDATE only: the ball left the frame at speed. "
                            "Whether it reached the rope is not observable from this camera."
                        ),
                        exit_speed_normalised=round(last.speed, 5),
                    )
                )
        return events

    def _reach(self, sample) -> float:
        """How far outside the batsman's box the ball may be and still be hit.

        Derived from the batsman rather than fixed in pixels, because "near the
        batsman" is a different number of pixels at the striker's end and at the
        bowler's. A bat is roughly a third of a person's height, so the reach is
        a fraction of the batsman's own box height — which shrinks with them as
        they get further from the camera, as a fixed pixel radius does not.

        `contact_distance_px` is kept for a track whose samples carry no box
        size, where it means exactly what it always did: with no box, distance
        to the box *is* distance to the centre, so that branch is unchanged.
        """
        height = getattr(sample, "height", 0.0) or 0.0
        if height <= 0:
            return self.contact_distance_px
        return self.contact_reach_frac * height

    def _detect_contact(
        self, kinematics: list[_Kinematics], batsman: Track, trajectory: BallTrajectory
    ) -> list[CricketEvent]:
        """Find bat-ball contact: proximity *and* a sharp direction change.

        A bounce is excluded first, because it passes both tests. The ball
        reverses direction when it pitches — that is exactly what the bounce
        detector looks for — and a delivery pitching near the batsman's feet is
        *inside* their bounding box, so the proximity test is satisfied too. On
        the demo reel four of nine candidate contacts landed within a frame of a
        bounce the ball tracker had already found, three of them on the very
        same frame. One physical event should produce one label, and between the
        two tests the bounce is the more specific: it looks for a vertical
        reversal at the ground, which a bat contact does not generally have.

        The guard is deliberately narrow. A ball really is bounced and then hit,
        a few frames apart, and suppressing a window wide enough to cover that
        would discard the contacts this is meant to find.
        """
        bounces = set(trajectory.bounce_frames or ())
        events: list[CricketEvent] = []
        for i in range(1, len(kinematics) - 1):
            curr = kinematics[i]
            if curr.interpolated:
                continue  # an invented point cannot evidence a direction change
            if any(abs(curr.frame - frame) <= self.contact_bounce_guard for frame in bounces):
                continue  # already explained as a bounce

            sample = _track_sample_at(batsman, curr.frame)
            if sample is None:
                continue
            distance = _distance_to_box(sample, curr.x, curr.y)
            if distance > self._reach(sample):
                continue

            before = kinematics[i - 1]
            after = kinematics[i + 1]
            direction_change = _angle_difference(before.heading, after.heading)
            speed_ratio = after.speed / max(1e-6, before.speed)

            # Either a sharp deflection, or the ball's pace being killed — a
            # defensive shot stops it without redirecting it much.
            #
            # The ball *gaining* speed is deliberately not a trigger on its own.
            # A bat changes the ball's direction; a ball that carries on the way
            # it was going, only faster, has not been hit — it has come out of
            # an occlusion, or the tracker has bridged a gap. Admitting it put
            # three contacts on the reel with 3-13 degrees of deflection, on
            # deliveries whose shots deflect the ball by definition. Where the
            # ball really is hit hard, it deflects too, and `deflected` fires.
            deflected = direction_change > self.contact_direction_flip
            stopped = speed_ratio < 0.45
            if not (deflected or stopped):
                continue
            speed_changed = stopped or speed_ratio > 1.6

            confidence = 0.4
            confidence += 0.3 * min(1.0, direction_change / math.pi)
            confidence += 0.2 * max(0.0, 1.0 - distance / max(1e-6, self._reach(sample)))
            if speed_changed:
                confidence += 0.1

            events.append(
                self._event(
                    EventType.BAT_CONTACT, curr.frame, confidence,
                    trajectory_id=trajectory.trajectory_id,
                    batsman_track_id=batsman.track_id,
                    distance_px=round(distance, 1),
                    direction_change_deg=round(math.degrees(direction_change), 1),
                    speed_ratio=round(speed_ratio, 2),
                )
            )
        return events

    def _detect_fielding(
        self,
        kinematics: list[_Kinematics],
        tracks: list[Track],
        batsman: Track | None,
        trajectory: BallTrajectory,
    ) -> list[CricketEvent]:
        """A trajectory bend near a fielder, away from the batsman."""
        fielders = [
            t for t in tracks if t.label in {"fielder", "wicket_keeper"} and t.length > 4
        ]
        if not fielders:
            return []

        events: list[CricketEvent] = []
        for i in range(1, len(kinematics) - 1):
            curr = kinematics[i]
            if curr.interpolated:
                continue
            direction_change = _angle_difference(
                kinematics[i - 1].heading, kinematics[i + 1].heading
            )
            # A gentler bar than bat contact: a fielder stopping the ball
            # decelerates it more than it deflects it.
            if direction_change < 1.0 and kinematics[i + 1].speed > kinematics[i - 1].speed * 0.5:
                continue

            if batsman is not None:
                batsman_position = _track_position_at(batsman, curr.frame)
                if batsman_position and math.hypot(
                    curr.x - batsman_position[0], curr.y - batsman_position[1]
                ) < self.contact_distance_px * 1.5:
                    continue  # too close to the batsman; that is a bat contact

            for fielder in fielders:
                position = _track_position_at(fielder, curr.frame)
                if position is None:
                    continue
                distance = math.hypot(curr.x - position[0], curr.y - position[1])
                if distance <= self.contact_distance_px:
                    events.append(
                        self._event(
                            EventType.FIELDING_EVENT, curr.frame,
                            0.35 + 0.25 * max(0.0, 1.0 - distance / self.contact_distance_px),
                            trajectory_id=trajectory.trajectory_id,
                            fielder_track_id=fielder.track_id,
                            fielder_label=fielder.label,
                            distance_px=round(distance, 1),
                        )
                    )
                    break
        return events

    def _suppress_duplicates(self, events: list[CricketEvent]) -> list[CricketEvent]:
        """Keep the highest-confidence event of each type within a short window."""
        kept: list[CricketEvent] = []
        for event in events:
            replaced = False
            for i, existing in enumerate(kept):
                if (
                    existing.event_type == event.event_type
                    and abs(existing.frame - event.frame) < self.min_event_gap
                ):
                    if event.confidence > existing.confidence:
                        kept[i] = event
                    replaced = True
                    break
            if not replaced:
                kept.append(event)
        return kept


# ---------------------------------------------------------------------------
# Deliveries
# ---------------------------------------------------------------------------


def build_deliveries(
    events: list[CricketEvent],
    trajectories: list[BallTrajectory],
    fps: float = 30.0,
    *,
    batsman_track_id: int | None = None,
    bowler_track_id: int | None = None,
    cut_frames: Iterable[int] | None = None,
    tracks: list[Track] | None = None,
    role_assignment: dict[int, tuple[str, float]] | None = None,
) -> list[Delivery]:
    """Group events into deliveries — the analytical unit (spec section 33).

    A delivery runs from one ``delivery_start`` to the next, and collects the
    bounce, contact and trajectory that fall inside it.

    ``cut_frames`` bounds a delivery to its own scene. Without it, a delivery on
    edited footage runs from a release in one match to the next release several
    cuts later, and everything attached to it — the bounce, the contact, the
    duration used for its speed — is collected from unrelated scenes.

    ``tracks`` and ``role_assignment`` let each delivery name the batsman and
    bowler *from its own scene*. The single pair passed via ``batsman_track_id``
    and ``bowler_track_id`` is right for one continuous clip, and is used as the
    fallback when no per-scene answer is available.
    """
    starts = sorted(
        (e for e in events if e.event_type == EventType.DELIVERY_START.value),
        key=lambda e: e.frame,
    )
    if not starts:
        return []

    cuts = sorted({int(f) for f in (cut_frames or ())})
    trajectory_by_id = {t.trajectory_id: t for t in trajectories}
    deliveries: list[Delivery] = []

    def scene_end(frame: int) -> int | None:
        """Last frame of the scene containing ``frame``."""
        following = [c for c in cuts if c > frame]
        return following[0] - 1 if following else None

    def role_in(role: str, start_frame: int, end_frame: int) -> int | None:
        """A track with this role that overlaps the delivery."""
        if not tracks or not role_assignment:
            return None
        best, best_overlap = None, 0
        for track in tracks:
            assigned = role_assignment.get(track.track_id)
            if not assigned or assigned[0] != role:
                continue
            overlap = min(track.last_frame, end_frame) - max(track.first_frame, start_frame)
            if overlap > best_overlap:
                best, best_overlap = track.track_id, overlap
        return best

    for index, start in enumerate(starts):
        end_frame = (
            starts[index + 1].frame - 1
            if index + 1 < len(starts)
            else max((t.end_frame for t in trajectories), default=start.frame)
        )
        boundary = scene_end(start.frame)
        if boundary is not None:
            end_frame = min(end_frame, boundary)
        end_frame = max(end_frame, start.frame)
        window = [e for e in events if start.frame <= e.frame <= end_frame]

        contact = next(
            (e for e in window if e.event_type == EventType.BAT_CONTACT.value), None
        )
        bounce = next(
            (e for e in window if e.event_type == EventType.BALL_BOUNCE.value), None
        )
        trajectory_id = start.metadata.get("trajectory_id")
        trajectory = trajectory_by_id.get(trajectory_id) if trajectory_id is not None else None

        bounce_x = bounce_y = None
        if bounce and trajectory:
            point = next((p for p in trajectory.points if p.frame == bounce.frame), None)
            if point:
                bounce_x, bounce_y = point.x, point.y

        deliveries.append(
            Delivery(
                delivery_id=index,
                start_frame=start.frame,
                end_frame=end_frame,
                start_time=start.frame / fps,
                end_time=end_frame / fps,
                bowler_track_id=role_in("bowler", start.frame, end_frame)
                or bowler_track_id,
                batsman_track_id=role_in("batsman", start.frame, end_frame)
                or batsman_track_id,
                ball_trajectory_id=trajectory_id,
                bounce_x=bounce_x,
                bounce_y=bounce_y,
                contact_frame=contact.frame if contact else None,
            )
        )

    log.info("Assembled %d deliver%s", len(deliveries), "y" if len(deliveries) == 1 else "ies")
    return deliveries


def attach_shots(deliveries: list[Delivery], shots: list) -> None:
    """Attach the best classified shot to each delivery it belongs to.

    A delivery is often covered by more than one window: the proposer splits
    deliveries, which is measured against the reel and reported. So "the shot
    for this delivery" has to be *chosen*, and this used to let each matching
    shot overwrite the one before it — handing the delivery whichever window
    came last in frame order, which is a property of the windowing and not of
    the shot. The most confident prediction wins instead, which is the rule
    used everywhere else a competing answer has to be resolved.
    """
    best: dict[int, Any] = {}
    for shot in shots:
        for index, delivery in enumerate(deliveries):
            if delivery.start_frame <= shot.start_frame <= delivery.end_frame or (
                delivery.contact_frame is not None
                and shot.start_frame <= delivery.contact_frame <= shot.end_frame
            ):
                incumbent = best.get(index)
                if incumbent is None or shot.confidence > incumbent.confidence:
                    best[index] = shot
                break

    for index, shot in best.items():
        deliveries[index].shot_type = shot.shot_type
        deliveries[index].shot_confidence = shot.confidence


def contact_frames(events: list[CricketEvent], min_confidence: float = 0.45) -> list[int]:
    """Bat-contact frames, for centring shot-classification windows."""
    return [
        e.frame
        for e in events
        if e.event_type == EventType.BAT_CONTACT.value and e.confidence >= min_confidence
    ]
