"""Tests for the canonical shot label registry."""

from __future__ import annotations

import unittest

from cricket_shots.src.data.labels import load_default_labels

SOURCE_NAMES = [
    # FRONT-FOOT
    "Straight Drive", "Cover Drive", "Off Drive", "On Drive", "Square Drive",
    "Front-Foot Flick", "Front-Foot Punch", "Forward Defence", "Lofted Drive",
    "Lofted Cover Drive", "Check Drive", "Front-Foot Leg Glance",
    # BACK-FOOT
    "Back-Foot Drive", "Back-Foot Punch", "Back-Foot Defence", "Back-Foot Flick",
    "Back-Foot Cut", "Back-Foot Square Drive", "Back-Foot Leg Glance", "Back-Foot Lofted Shot",
    # CUT
    "Square Cut", "Late Cut", "Upper Cut", "Backward Point Cut", "Fine Cut",
    # PULL/HOOK
    "Pull Shot", "Hook Shot", "Half-Pull Shot", "Lofted Pull", "Fine Hook",
    # LEG-SIDE
    "Leg Glance", "Flick Shot", "Wristy Flick", "On-Side Flick", "Clip Shot",
    "Whip Shot", "Pick-Up Shot", "Fine Leg Shot",
    # SWEEP
    "Sweep", "Reverse Sweep", "Slog Sweep", "Paddle Sweep", "Fine Sweep",
    "Conventional Sweep", "Switch Sweep",
    # LOFTED/POWER
    "Lofted Straight Drive", "Lofted Cover Drive", "Lofted On Drive", "Lofted Off Drive",
    "Slog", "Slog Sweep", "Long-On Hit", "Long-Off Hit", "Midwicket Hit",
    # INNOVATIVE/MODERN
    "Scoop Shot", "Paddle Scoop", "Ramp Shot", "Fine Scoop", "Dilscoop",
    "Helicopter Shot", "Switch Hit", "Reverse Hit", "Reverse Lap", "360-Degree Shot",
    "Falling Sweep", "Lap Shot", "Marillier Shot", "Inside-Out Shot", "Outside-In Shot",
    "Upper-Body Ramp",
    # DEFENSIVE/OTHER
    "Forward Defence", "Back-Foot Defence", "Dead-Bat Defence", "Soft-Hands Defence",
    "Leave", "Shoulder Arms", "Drop-and-Run", "Check Shot", "Block Shot", "Pad Play",
]


class LabelTests(unittest.TestCase):
    """Verify no source name is dropped and every merge is visible."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = load_default_labels()

    def test_all_source_names_resolve(self) -> None:
        """Every one of the original 80 taxonomy entries must resolve."""
        missing = [name for name in SOURCE_NAMES if self.registry.resolve(name) is None]
        self.assertEqual(missing, [], f"unresolved labels: {missing}")

    def test_source_count_is_80(self) -> None:
        """The prompt's taxonomy contains 80 entries including duplicates."""
        self.assertEqual(len(SOURCE_NAMES), 80)

    def test_exact_duplicates_are_reported(self) -> None:
        """All four exact duplicate groups must be present in the report."""
        report = self.registry.merge_report()
        for label in ("Forward Defence", "Back-Foot Defence", "Lofted Cover Drive", "Slog Sweep"):
            self.assertIn(label, report)
        self.assertEqual(len(self.registry.exact_duplicates), 4)

    def test_near_synonyms_are_flagged(self) -> None:
        """Every near-synonym group must carry a decision."""
        self.assertGreaterEqual(len(self.registry.near_synonyms), 8)
        for row in self.registry.near_synonyms:
            self.assertIn(row.get("decision"), ("merge", "keep"))
            self.assertTrue(row.get("group"))
            self.assertIn(str(row.get("canonical")), self.registry.ids)

    def test_lofted_drive_alias_merges(self) -> None:
        """Lofted Drive resolves to the canonical straight lofted drive."""
        self.assertEqual(self.registry.resolve("Lofted Drive").id, "lofted_straight_drive")
        self.assertEqual(self.registry.resolve("Conventional Sweep").id, "sweep")


if __name__ == "__main__":
    unittest.main()
