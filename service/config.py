"""Central, environment-overridable vision thresholds.

One place for the numbers that decide whether evidence is strong enough to ship.
Defaults are the values measured on the real front-camera corpus; changing one
here changes every caller, so a tuned value cannot drift between the ball, the
person and the batter-selection passes.

This module never claims accuracy. It only names the operating points.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _number(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


def _flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _choice(name: str, default: str, options) -> str:
    value = (os.getenv(name, default) or "").strip().lower()
    return value if value in options else default


@dataclass(frozen=True)
class VisionConfig:
    """Runtime thresholds shared by the clip, player and quality layers."""

    work_width: int
    ball_hires_side: int
    person_hires_side: int
    person_conf: float
    camera_end_boundary: float
    flicker_floor: float
    contact_hint_tolerance_s: float
    min_ball_points: int
    long_range_s: float


def vision_config() -> VisionConfig:
    """Read the current configuration (cheap enough to call per analysis)."""
    return VisionConfig(
        work_width=_integer('WORK_WIDTH', 640),
        ball_hires_side=_integer('BALL_HIRES_SIDE', 1600),
        person_hires_side=_integer('PERSON_HIRES_SIDE', 2400),
        person_conf=_number('PERSON_CONF', 0.12),
        camera_end_boundary=_number('CAMERA_END_BOUNDARY', 0.75),
        flicker_floor=_number('FLICKER_FLOOR', 0.15),
        contact_hint_tolerance_s=_number('CONTACT_HINT_TOLERANCE', 0.09),
        min_ball_points=_integer('MIN_BALL_POINTS', 4),
        long_range_s=_number('LONG_RANGE_S', 4.2),
    )


@dataclass(frozen=True)
class RoleConfig:
    """Operating points for person detection and batsman/bowler role picking.

    All values can be overridden with environment variables so a different
    camera (behind bowler vs behind batter), pitch distance or frame rate does
    not need code edits. The vision overlay reads this through role_config().
    """

    # Which end is the striker (batsman)? "far" = camera behind the bowler
    # looking down the pitch; "near" = camera behind the batsman.
    striker_end: str
    # Whole-frame person pass (pose model).
    person_conf: float
    person_imgsz: int
    max_people: int
    # Second pass on a cropped striker-end band, upscaled, to recover the
    # small far batsman. Boxes are mapped back to full-frame pixels.
    roi_conf: float
    roi_imgsz: int
    roi_far_band: tuple
    roi_near_band: tuple
    # Temporal hysteresis: samples a role must lead before it is locked, and
    # samples a challenger must lead before an already locked role switches.
    lock_frames: int
    switch_frames: int
    switch_margin: float
    min_role_score: float
    # Cue weights for the per-candidate score.
    bat_weight: float
    striker_end_weight: float
    ball_end_weight: float
    static_weight: float
    stump_weight: float
    near_bowler_weight: float
    near_penalty_batsman: float
    ball_start_weight: float
    motion_weight: float
    arm_weight: float
    ran_weight: float
    # A person this close to the camera at the bowling end is never batsman.
    near_bowler_min: float
    # Bat detector (fine-tuned small YOLO on cricket bat frames).
    bat_conf: float
    bat_imgsz: int
    bat_iou: float
    # Bat-holding association: wrist near handle is strongest, box overlap
    # weaker, orientation smallest. A bat holder needs this many frames in a row.
    hold_threshold: float
    hold_min_frames: int
    hold_weight_hand: float
    hold_weight_box: float
    hold_weight_orient: float
    # Off by default: when on, every eligible track keeps a role (no uniqueness).
    multi_player: bool
    debug: bool


def _pair(name: str, default: tuple) -> tuple:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        a, b = [float(v) for v in raw.split(',')]
        if 0.0 <= a < b <= 1.0:
            return (a, b)
    except (TypeError, ValueError):
        pass
    return default


def role_config() -> RoleConfig:
    """Read role-detection thresholds (cheap; called per analysis)."""
    return RoleConfig(
        striker_end=_choice('VISION_STRIKER_END', 'far', {'far', 'near'}),
        person_conf=_number('VISION_PERSON_CONF', 0.25),
        person_imgsz=_integer('VISION_PERSON_IMGSZ', 640),
        max_people=_integer('VISION_MAX_PEOPLE', 8),
        roi_conf=_number('VISION_ROI_CONF', 0.15),
        roi_imgsz=_integer('VISION_ROI_IMGSZ', 960),
        roi_far_band=_pair('VISION_ROI_FAR_BAND', (0.28, 0.74)),
        roi_near_band=_pair('VISION_ROI_NEAR_BAND', (0.55, 1.0)),
        lock_frames=_integer('VISION_ROLE_LOCK_FRAMES', 3),
        switch_frames=_integer('VISION_ROLE_SWITCH_FRAMES', 4),
        switch_margin=_number('VISION_ROLE_SWITCH_MARGIN', 4.0),
        min_role_score=_number('VISION_ROLE_MIN_SCORE', 8.0),
        bat_weight=_number('VISION_BAT_WEIGHT', 12.0),
        striker_end_weight=_number('VISION_STRIKER_END_WEIGHT', 10.0),
        ball_end_weight=_number('VISION_BALL_END_WEIGHT', 8.0),
        static_weight=_number('VISION_STATIC_WEIGHT', 4.0),
        stump_weight=_number('VISION_STUMP_WEIGHT', 8.0),
        near_bowler_weight=_number('VISION_NEAR_BOWLER_WEIGHT', 10.0),
        near_penalty_batsman=_number('VISION_NEAR_PENALTY_BATSMAN', 12.0),
        ball_start_weight=_number('VISION_BALL_START_WEIGHT', 10.0),
        motion_weight=_number('VISION_MOTION_WEIGHT', 6.0),
        arm_weight=_number('VISION_ARM_WEIGHT', 3.0),
        ran_weight=_number('VISION_RAN_WEIGHT', 4.0),
        near_bowler_min=_number('VISION_NEAR_BOWLER_MIN', 0.5),
        bat_conf=_number('VISION_BAT_CONF', 0.25),
        bat_imgsz=_integer('VISION_BAT_IMGSZ', 960),
        bat_iou=_number('VISION_BAT_IOU', 0.5),
        hold_threshold=_number('VISION_HOLD_CONF', 0.55),
        hold_min_frames=_integer('VISION_HOLD_FRAMES', 5),
        hold_weight_hand=_number('VISION_HOLD_WEIGHT_HAND', 0.60),
        hold_weight_box=_number('VISION_HOLD_WEIGHT_BOX', 0.25),
        hold_weight_orient=_number('VISION_HOLD_WEIGHT_ORIENT', 0.15),
        multi_player=_flag('VISION_MULTI_PLAYER', False),
        debug=_flag('VISION_DEBUG', False),
    )
