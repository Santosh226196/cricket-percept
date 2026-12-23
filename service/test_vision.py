"""Tests for the unified local vision endpoint (players, ball, pose bones)."""
import numpy as np
from fastapi.testclient import TestClient

from main import app
from vision import (
    _assign_roles,
    _filter_players,
    _infer_bat_from_pose,
    _track_people,
    _visible_stumps,
)

client = TestClient(app)


def test_health_reports_vision_and_object_models():
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["visionModel"]["available"] is True
    assert len(body["visionModel"]["joints"]) == 17
    assert len(body["visionModel"]["bones"]) >= 8
    assert body["visionModel"]["objectModel"]["available"] is True
    assert body["visionModel"]["roles"] == ["batsman", "bowler"]
    assert body["visionModel"]["classes"] == ["batsman", "bowler", "ball", "bat", "wicket"]


def test_detect_pose_returns_structured_frames():
    with open("sample.mp4", "rb") as fh:
        body = fh.read()
    response = client.post(
        "/detect-pose?start_seconds=0&end_seconds=2&max_frames=8",
        content=body,
        headers={"Content-Type": "video/mp4"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["ok"] is True
    assert result["width"] > 0 and result["height"] > 0
    assert 1 <= result["frameCount"] <= 8
    assert isinstance(result["frames"], list) and result["frames"]
    assert result["joints"][5] == "left_shoulder"
    assert [5, 7] in result["bones"]
    assert all(0 <= i < len(result["joints"]) for edge in result["bones"] for i in edge)
    assert result["roles"] == ["batsman", "bowler"]
    assert result["classes"] == ["batsman", "bowler", "ball", "bat", "wicket"]
    assert "wickets" in result
    assert "pitchLine" in result
    assert isinstance(result["roleTracks"], dict)
    assert "wicket" in result and "wicketZone" in result
    assert result["objectModel"]["available"] is True
    first = result["frames"][0]
    assert "t" in first and isinstance(first["people"], list) and isinstance(first["balls"], list)
    assert isinstance(first.get("bats"), list)
    assert all("role" in person for person in first["people"])


def test_detect_pose_rejects_bad_window():
    response = client.post(
        "/detect-pose?start_seconds=-1",
        content=b"video",
        headers={"Content-Type": "video/mp4"},
    )
    assert response.status_code == 400


def test_roles_assign_batter_from_bat_and_bowler_from_ball_start():
    frames = [
        {"t": 0.0, "balls": [{"u": 100.0, "v": 300.0}], "bats": [],
         "people": [{"box": [10.0, 100.0, 60.0, 300.0], "keypoints": []}]},
        {"t": 1.0, "balls": [{"u": 500.0, "v": 120.0}],
         "bats": [{"box": [420.0, 60.0, 445.0, 150.0]}],
         "people": [{"box": [400.0, 50.0, 450.0, 200.0], "keypoints": []}]},
    ]
    tracks = _track_people(frames, 640, 360)
    roles = _assign_roles(frames, tracks, 640, 360)
    assert sorted(roles.values()) == ["batsman", "bowler"]
    assert roles[str(tracks[0]["id"])] == "bowler"
    assert roles[str(tracks[1]["id"])] == "batsman"


def test_roles_ignore_one_frame_flickers_in_a_long_window():
    frames = [{"t": float(i), "balls": [], "bats": [], "people": []} for i in range(12)]
    frames[0]["bats"] = [{"box": [20.0, 20.0, 40.0, 80.0]}]
    frames[0]["people"] = [{"box": [10.0, 20.0, 30.0, 90.0], "keypoints": []}]
    tracks = _track_people(frames, 640, 360)
    assert _assign_roles(frames, tracks, 640, 360) == {}


def test_roles_do_not_swap_bowler_non_striker_and_batsman():
    # Typical camera: bowler near release, non-striker near wicket, striker near
    # ball end with bat/wrist cue. Non-striker must never be labelled bowler.
    frames = [
        {"t": 0.0, "balls": [{"u": 100.0, "v": 300.0}], "bats": [],
         "people": [
             {"box": [80.0, 250.0, 140.0, 360.0], "keypoints": []},   # bowler
             {"box": [420.0, 40.0, 470.0, 170.0], "keypoints": []},   # non-striker
             {"box": [500.0, 60.0, 560.0, 200.0], "keypoints": []},   # batsman
         ]},
        {"t": 0.5, "balls": [{"u": 320.0, "v": 180.0}], "bats": [],
         "people": [
             {"box": [82.0, 252.0, 142.0, 362.0], "keypoints": []},
             {"box": [422.0, 42.0, 472.0, 172.0], "keypoints": []},
             {"box": [502.0, 62.0, 562.0, 202.0], "keypoints": []},
         ]},
        {"t": 1.0, "balls": [{"u": 520.0, "v": 120.0}], "bats": [{"box": [500.0, 90.0, 530.0, 150.0]}],
         "people": [
             {"box": [84.0, 254.0, 144.0, 364.0], "keypoints": []},
             {"box": [424.0, 44.0, 474.0, 174.0], "keypoints": []},
             {"box": [504.0, 64.0, 564.0, 204.0],
              "keypoints": ([[0, 0, 0]] * 9 + [[520, 130, 0.9], [545, 140, 0.9]] + [[0, 0, 0]] * 6)},
         ]},
    ]
    tracks = _track_people(frames, 640, 360)
    roles = _assign_roles(frames, tracks, 640, 360, wicket_zone=[430, 60, 500, 170])
    assert roles[str(tracks[0]["id"])] == "bowler"
    assert roles.get(str(tracks[1]["id"])) is None
    assert roles[str(tracks[2]["id"])] == "batsman"


def test_visible_stumps_detector_finds_three_posts():
    frame = np.full((240, 320, 3), (55, 145, 65), dtype=np.uint8)
    for x in (130, 160, 190):
        frame[55:180, x:x + 5] = (235, 245, 250)
    found = _visible_stumps(frame, t=1.0)
    assert found is not None
    assert found["kind"] == "stumps"
    assert len(found["box"]) == 4
    assert found["box"][2] - found["box"][0] > 40


def test_visible_stumps_rejects_tight_stripes_that_are_not_stumps():
    frame = np.full((240, 320, 3), (55, 145, 65), dtype=np.uint8)
    for x in (150, 153, 156):
        frame[55:180, x:x + 2] = (235, 245, 250)
    assert _visible_stumps(frame, t=1.0) is None


def test_filter_players_keeps_only_named_players_and_merges_duplicates():
    frame = {"people": [
        {"box": [0, 0, 10, 10], "role": "fielder", "score": 0.9, "keypoints": []},
        {"box": [20, 20, 60, 60], "role": "batsman", "score": 0.5,
         "keypoints": [[0, 0, 1]]},
        {"box": [21, 21, 59, 59], "role": "batsman", "score": 0.9,
         "keypoints": [[1, 1, 1]]},
    ]}
    _filter_players([frame])
    assert len(frame["people"]) == 1
    assert frame["people"][0]["role"] == "batsman"


def test_pose_bat_inference_finds_wood_beyond_the_wrist():
    frame = np.full((200, 320, 3), (55, 145, 65), dtype=np.uint8)
    frame[76:86, 160:220] = (40, 150, 220)  # wood-coloured strip
    person = {
        "box": [100, 50, 150, 110],
        "keypoints": [[0, 0, 0] for _ in range(17)],
    }
    person["keypoints"][7] = [120, 80, 0.9]
    person["keypoints"][9] = [145, 80, 0.9]
    bats = _infer_bat_from_pose(frame, person)
    assert bats
    assert bats[0]["source"] == "pose-wood"
    assert bats[0]["box"][2] - bats[0]["box"][0] > 30


def test_wicketkeeper_behind_the_batsman_is_not_the_batsman():
    # Boxes as measured on a real clip: the keeper overlaps the batsman, and the
    # ball's last sightings are on the keeper.
    batsman, keeper = [292.0, 628.0, 346.0, 732.0], [250.0, 627.0, 310.0, 712.0]
    for people in ([keeper, batsman], [batsman, keeper]):
        frames = [{"t": i / 8, "bats": [], "balls": [{"u": 330.0 - 6 * i, "v": 560.0 + 12 * i}],
                   "people": [{"box": [c + (i % 2) for c in b], "keypoints": []} for b in people]}
                  for i in range(10)]
        tracks = _track_people(frames, 640, 1138)
        roles = _assign_roles(frames, tracks, 640, 1138, striker_end="far")
        named = [t for t in tracks if roles.get(str(t["id"])) == "batsman"]
        assert len(named) == 1
        assert abs(named[0]["box"][3] - batsman[3]) < 3


def test_one_person_seen_twice_is_not_split_into_batsman_and_keeper():
    twice = [[292.0, 628.0, 346.0, 732.0], [290.0, 630.0, 348.0, 731.0]]
    frames = [{"t": i / 8, "bats": [], "balls": [], "people": [{"box": list(b), "keypoints": []} for b in twice]}
              for i in range(10)]
    tracks = _track_people(frames, 640, 1138)
    _assign_roles(frames, tracks, 640, 1138, striker_end="far")
    assert not any(t.get("behindBatsman") for t in tracks)
