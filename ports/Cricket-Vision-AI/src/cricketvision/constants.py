"""Project-wide constants: paths, the class ontology and canonical enums.

The unified detection ontology (spec section 8) lives here rather than being
re-derived from YAML at every call site, so that a typo in one config file
cannot silently shift class IDs between training and inference.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

# --- Paths ------------------------------------------------------------------
# src/cricketvision/constants.py -> src/cricketvision -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = PROJECT_ROOT / "runs"


# --- Detection ontology (spec section 8) ------------------------------------
class CricketClass(int, Enum):
    """Unified cricket detection classes. The integer values are the YOLO IDs."""

    BALL = 0
    BATSMAN = 1
    BOWLER = 2
    FIELDER = 3
    WICKET = 4
    WICKET_KEEPER = 5
    UMPIRE = 6

    @property
    def label(self) -> str:
        return CLASS_NAMES[self.value]

    @property
    def display(self) -> str:
        return self.label.replace("_", " ").title()


CLASS_NAMES: list[str] = [
    "ball",
    "batsman",
    "bowler",
    "fielder",
    "wicket",
    "wicket_keeper",
    "umpire",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

#: Classes that represent a human being. Used by pose estimation, movement
#: analytics and role assignment, all of which are meaningless for ball/wicket.
PERSON_CLASSES: frozenset[str] = frozenset(
    {"batsman", "bowler", "fielder", "wicket_keeper", "umpire"}
)

#: BGR draw colours (OpenCV order), keyed by class name.
CLASS_COLOURS: dict[str, tuple[int, int, int]] = {
    "ball": (0, 220, 255),
    "batsman": (0, 200, 0),
    "bowler": (255, 120, 0),
    "fielder": (200, 200, 200),
    "wicket": (0, 0, 255),
    "wicket_keeper": (255, 0, 200),
    "umpire": (255, 255, 0),
}


# --- Shot classification ontology (spec section 27) -------------------------
class ShotClass(int, Enum):
    """Cricket shot classes, ordered to match the source dataset's mapping."""

    COVER = 0
    DEFENSE = 1
    FLICK = 2
    HOOK = 3
    LATE_CUT = 4
    LOFTED = 5
    PULL = 6
    SQUARE_CUT = 7
    STRAIGHT = 8
    SWEEP = 9

    @property
    def label(self) -> str:
        return SHOT_CLASSES[self.value]

    @property
    def display(self) -> str:
        return SHOT_DISPLAY_NAMES[self.label]


SHOT_CLASSES: list[str] = [
    "cover",
    "defense",
    "flick",
    "hook",
    "late_cut",
    "lofted",
    "pull",
    "square_cut",
    "straight",
    "sweep",
]
NUM_SHOT_CLASSES = len(SHOT_CLASSES)

SHOT_DISPLAY_NAMES: dict[str, str] = {
    "cover": "Cover Drive",
    "defense": "Defensive Shot",
    "flick": "Flick",
    "hook": "Hook",
    "late_cut": "Late Cut",
    "lofted": "Lofted Drive",
    "pull": "Pull",
    "square_cut": "Square Cut",
    "straight": "Straight Drive",
    "sweep": "Sweep",
}

#: Shots that are attacking in intent. Used by the batting analytics to compute
#: an attacking-shot ratio without hard-coding the list at the call site.
AGGRESSIVE_SHOTS: frozenset[str] = frozenset(
    {"cover", "flick", "hook", "lofted", "pull", "square_cut", "straight", "sweep"}
)
DEFENSIVE_SHOTS: frozenset[str] = frozenset({"defense", "late_cut"})


# --- Cricket events (spec section 32) ---------------------------------------
class EventType(str, Enum):
    DELIVERY_START = "delivery_start"
    BALL_BOUNCE = "ball_bounce"
    BAT_CONTACT = "bat_contact"
    SHOT = "shot"
    FIELDING_EVENT = "fielding_event"
    BOUNDARY = "boundary"


#: COCO class name -> unified cricket class, used by the pretrained fallback
#: detector so the pipeline runs before a custom model exists.
COCO_TO_CRICKET: dict[str, str] = {
    "person": "fielder",
    "sports ball": "ball",
}

#: Standard cricket pitch geometry in metres, used for homography calibration.
PITCH_LENGTH_M = 20.12  # stump to stump (22 yards)
PITCH_WIDTH_M = 3.05  # width of the prepared strip
CREASE_WIDTH_M = 2.64  # return crease to return crease (4 ft 4 in each side)
#: The popping crease is 4 ft in *front* of the stumps, towards the other end.
#: It is not on the stump line, and treating it as though it were shrinks the
#: modelled pitch: the two popping creases are 17.68 m apart, not 20.12 m, so
#: calibrating from crease points placed at the stumps would scale every
#: down-pitch distance — and therefore every speed — by 14%.
CREASE_FROM_STUMPS_M = 1.22
#: Distance between the two popping creases.
CREASE_TO_CREASE_M = PITCH_LENGTH_M - 2 * CREASE_FROM_STUMPS_M
STUMP_WIDTH_M = 0.2286
STUMP_HEIGHT_M = 0.71
