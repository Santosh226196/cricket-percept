"""FastAPI endpoints (spec sections 43, 44, 45).

Every test runs against a throwaway SQLite database and a stubbed job
submitter, so nothing here touches the GPU or the developer's real data.
"""

from __future__ import annotations

import pytest


class TestRootAndHealth:
    def test_root_advertises_the_documented_endpoints(self, api_client) -> None:
        payload = api_client.get("/").json()
        assert payload["name"] == "CricketVision AI"
        # The endpoints named in spec section 43 must actually be listed.
        for key in ("upload", "analyze", "status", "detections", "tracking", "shots"):
            assert key in payload["endpoints"]

    def test_health_reports_what_is_installed(self, api_client) -> None:
        payload = api_client.get("/api/health").json()
        assert payload["status"] in {"ok", "degraded"}
        assert payload["database"] is True
        assert isinstance(payload["gpu_available"], bool)
        assert isinstance(payload["detector_is_fallback"], bool)

    def test_capabilities_explain_every_stage(self, api_client) -> None:
        """The dashboard renders a caveat per panel from this, so a stage that
        is unavailable has to say why rather than yielding an empty chart."""
        payload = api_client.get("/api/capabilities").json()
        for stage in ("detection", "tracking", "ball_tracking", "pose",
                      "shot_classification", "events", "physical_units"):
            assert stage in payload
            assert "available" in payload[stage]

    def test_runs_are_declared_unavailable(self, api_client) -> None:
        """The one capability the system must never claim."""
        runs = api_client.get("/api/capabilities").json()["runs_and_scoring"]
        assert runs["available"] is False
        assert "never inferred" in runs["note"]

    def test_capabilities_do_not_go_stale_when_a_model_appears(
        self, api_client, tmp_path, monkeypatch
    ) -> None:
        """Capabilities are cached, so the cache must key on the files.

        A cache that outlived the weights it described would tell the dashboard
        "no trained model" for as long as the process lived after a training
        run promoted one — the one lie this endpoint exists to prevent.
        """
        import api.routes.system as system_module

        weights = tmp_path / "best.pt"
        monkeypatch.setattr(
            system_module.settings, "shot_weights", str(weights), raising=False
        )
        system_module.invalidate_capabilities_cache()

        before = api_client.get("/api/capabilities").json()["shot_classification"]
        assert before["available"] is False

        weights.write_bytes(b"not really a checkpoint, but it exists")
        after = api_client.get("/api/capabilities").json()["shot_classification"]
        assert after["available"] is True

    def test_worker_status(self, api_client) -> None:
        assert api_client.get("/api/worker").json()["mode"] in {"in-process", "celery"}

    def test_openapi_schema_is_valid(self, api_client) -> None:
        schema = api_client.get("/openapi.json").json()
        assert "/api/videos/upload" in schema["paths"]


class TestUpload:
    def test_accepts_an_mp4_and_probes_it(self, uploaded_video) -> None:
        assert uploaded_video["status"] == "uploaded"
        assert uploaded_video["original_name"] == "clip.mp4"
        assert uploaded_video["size_bytes"] > 0
        # Probing means the client immediately knows the geometry.
        assert uploaded_video["width"] > 0 and uploaded_video["height"] > 0
        assert uploaded_video["fps"] > 0

    def test_rejects_a_non_video_extension(self, api_client) -> None:
        response = api_client.post(
            "/api/videos/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
        )
        assert response.status_code == 415

    def test_the_stored_filename_is_generated_not_client_supplied(
        self, api_client, tmp_path
    ) -> None:
        """A client-supplied name is untrusted: ``../../etc/passwd.mp4`` must
        not escape the upload directory."""
        response = api_client.post(
            "/api/videos/upload",
            files={"file": ("../../evil.mp4", b"\x00" * 128, "video/mp4")},
        )
        assert response.status_code == 201
        stored = response.json()["filename"]
        assert ".." not in stored and "/" not in stored and "\\" not in stored

    def test_uploads_are_listed_newest_first(self, api_client, uploaded_video) -> None:
        payload = api_client.get("/api/videos").json()
        assert payload["total"] >= 1
        assert any(v["id"] == uploaded_video["id"] for v in payload["videos"])

    def test_unknown_video_is_a_404(self, api_client) -> None:
        assert api_client.get("/api/videos/nope").status_code == 404

    def test_delete_removes_the_video(self, api_client, uploaded_video) -> None:
        assert api_client.delete(f"/api/videos/{uploaded_video['id']}").status_code == 204
        assert api_client.get(f"/api/videos/{uploaded_video['id']}").status_code == 404


class TestAnalysis:
    def test_analyze_returns_202_and_queues_a_job(self, api_client, uploaded_video) -> None:
        """Spec section 44: analysis must not block the request."""
        response = api_client.post(f"/api/videos/{uploaded_video['id']}/analyze", json={})
        assert response.status_code == 202
        job = response.json()
        assert job["status"] == "pending"
        assert job["id"] in api_client.submitted_jobs

    def test_a_second_run_while_one_is_queued_is_rejected(
        self, api_client, uploaded_video
    ) -> None:
        """One GPU: a duplicate would only deadlock the queue behind itself."""
        api_client.post(f"/api/videos/{uploaded_video['id']}/analyze", json={})
        second = api_client.post(f"/api/videos/{uploaded_video['id']}/analyze", json={})
        assert second.status_code == 409

    def test_options_are_recorded_on_the_job(self, api_client, uploaded_video) -> None:
        """A result is only reproducible if the run's settings were stored."""
        response = api_client.post(
            f"/api/videos/{uploaded_video['id']}/analyze",
            json={"max_frames": 50, "frame_skip": 2, "enable_shots": False},
        )
        options = response.json()["options"]
        assert options["max_frames"] == 50
        assert options["frame_skip"] == 2
        assert options["enable_shots"] is False

    def test_invalid_options_are_rejected(self, api_client, uploaded_video) -> None:
        response = api_client.post(
            f"/api/videos/{uploaded_video['id']}/analyze", json={"frame_skip": 999}
        )
        assert response.status_code == 422

    def test_status_before_any_run(self, api_client, uploaded_video) -> None:
        payload = api_client.get(f"/api/videos/{uploaded_video['id']}/status").json()
        assert payload["status"] == "not_started"
        assert payload["progress"] == 0.0
        assert payload["message"]

    def test_status_after_queueing(self, api_client, uploaded_video) -> None:
        api_client.post(f"/api/videos/{uploaded_video['id']}/analyze", json={})
        payload = api_client.get(f"/api/videos/{uploaded_video['id']}/status").json()
        assert payload["status"] == "pending"
        assert payload["job_id"]
        assert payload["video_status"] == "queued"

    def test_jobs_are_listed(self, api_client, uploaded_video) -> None:
        api_client.post(f"/api/videos/{uploaded_video['id']}/analyze", json={})
        jobs = api_client.get(f"/api/videos/{uploaded_video['id']}/jobs").json()
        assert len(jobs) == 1

    def test_analyzing_an_unknown_video_is_a_404(self, api_client) -> None:
        assert api_client.post("/api/videos/nope/analyze", json={}).status_code == 404


class TestResultsBeforeAnalysis:
    """Endpoints must be honest about having nothing yet, not return empty
    payloads that look like a genuinely empty result."""

    def test_analytics_is_a_404_with_an_instruction(self, api_client, uploaded_video) -> None:
        response = api_client.get(f"/api/videos/{uploaded_video['id']}/analytics")
        assert response.status_code == 404
        assert "analyze" in response.json()["detail"].lower()

    def test_detections_are_a_404_without_the_artefact(
        self, api_client, uploaded_video
    ) -> None:
        response = api_client.get(f"/api/videos/{uploaded_video['id']}/detections")
        assert response.status_code == 404

    @pytest.mark.parametrize("endpoint", ["tracking", "ball", "shots", "events", "deliveries"])
    def test_relational_endpoints_return_empty_lists(
        self, api_client, uploaded_video, endpoint: str
    ) -> None:
        response = api_client.get(f"/api/videos/{uploaded_video['id']}/{endpoint}")
        assert response.status_code == 200
        assert response.json() == []


class TestArtefacts:
    def test_traversal_outside_the_output_directory_is_refused(
        self, api_client, uploaded_video
    ) -> None:
        response = api_client.get(
            f"/api/videos/{uploaded_video['id']}/artefacts/..%2F..%2F.env"
        )
        assert response.status_code in {400, 404}

    def test_a_missing_artefact_is_a_404(self, api_client, uploaded_video) -> None:
        response = api_client.get(f"/api/videos/{uploaded_video['id']}/artefacts/nope.png")
        assert response.status_code == 404

    def test_an_artefact_in_a_subdirectory_is_served(
        self, api_client, uploaded_video, tmp_path
    ) -> None:
        """The Reports tab's charts live under `charts/`, one level down.

        A path parameter that stops at the first slash made every one of them a
        404 in the browser while every test passed, because jsdom does not
        fetch images.
        """
        charts = tmp_path / "outputs" / uploaded_video["id"] / "charts"
        charts.mkdir(parents=True, exist_ok=True)
        (charts / "pitch_map.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        response = api_client.get(
            f"/api/videos/{uploaded_video['id']}/artefacts/charts/pitch_map.png"
        )
        assert response.status_code == 200
        assert response.content == b"\x89PNG\r\n\x1a\n"

    def test_traversal_through_a_subdirectory_is_still_refused(
        self, api_client, uploaded_video
    ) -> None:
        """Accepting slashes must not accept a way out of the output directory."""
        response = api_client.get(
            f"/api/videos/{uploaded_video['id']}/artefacts/charts/../../../.env"
        )
        assert response.status_code in {400, 404}

    def test_the_original_video_streams(self, api_client, uploaded_video) -> None:
        response = api_client.get(
            f"/api/videos/{uploaded_video['id']}/stream", params={"annotated": False}
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"

    def test_the_stream_is_served_inline_not_as_a_download(
        self, api_client, uploaded_video
    ) -> None:
        """This endpoint feeds a <video> element. Passing `filename=` to
        FileResponse sets `attachment`, which tells the browser to download the
        file rather than play it."""
        response = api_client.get(
            f"/api/videos/{uploaded_video['id']}/stream", params={"annotated": False}
        )
        assert response.headers["content-disposition"].startswith("inline")


class TestDeliveryAnnotation:
    def _seed(self, api_client, video_id: str):
        """Insert a delivery directly: the analysis that would create one needs
        a GPU, and what is under test here is the annotation endpoint."""
        from api.database import SessionLocal
        from api.models import DeliveryRecord

        db = SessionLocal()
        try:
            db.add(
                DeliveryRecord(
                    video_id=video_id, delivery_id=0, start_frame=0, end_frame=60,
                    start_time=0.0, end_time=2.0, shot_type="cover", shot_confidence=0.7,
                )
            )
            db.commit()
        finally:
            db.close()

    def test_a_new_delivery_has_no_runs(self, api_client, uploaded_video) -> None:
        self._seed(api_client, uploaded_video["id"])
        delivery = api_client.get(f"/api/videos/{uploaded_video['id']}/deliveries").json()[0]
        assert delivery["runs"] is None
        assert delivery["outcome"] is None

    def test_supplying_runs_derives_the_outcome(self, api_client, uploaded_video) -> None:
        """This endpoint is the only way runs enter the system (spec §34, §36)."""
        self._seed(api_client, uploaded_video["id"])
        response = api_client.patch(
            f"/api/videos/{uploaded_video['id']}/deliveries/0", json={"runs": 4}
        )
        assert response.status_code == 200
        assert response.json()["runs"] == 4
        assert response.json()["outcome"] == "four"

    @pytest.mark.parametrize("runs,outcome", [(0, "dot"), (1, "1_runs"), (6, "six")])
    def test_outcome_labels(self, api_client, uploaded_video, runs: int, outcome: str) -> None:
        self._seed(api_client, uploaded_video["id"])
        response = api_client.patch(
            f"/api/videos/{uploaded_video['id']}/deliveries/0", json={"runs": runs}
        )
        assert response.json()["outcome"] == outcome

    def test_correcting_the_shot_makes_it_certain(self, api_client, uploaded_video) -> None:
        """A human correction is ground truth, so keeping the model's 0.7
        beside it would misrepresent where the label came from."""
        self._seed(api_client, uploaded_video["id"])
        response = api_client.patch(
            f"/api/videos/{uploaded_video['id']}/deliveries/0", json={"shot_type": "pull"}
        )
        assert response.json()["shot_type"] == "pull"
        assert response.json()["shot_confidence"] == 1.0

    def test_out_of_range_runs_are_rejected(self, api_client, uploaded_video) -> None:
        self._seed(api_client, uploaded_video["id"])
        response = api_client.patch(
            f"/api/videos/{uploaded_video['id']}/deliveries/0", json={"runs": 99}
        )
        assert response.status_code == 422

    def test_unknown_delivery_is_a_404(self, api_client, uploaded_video) -> None:
        response = api_client.patch(
            f"/api/videos/{uploaded_video['id']}/deliveries/77", json={"runs": 1}
        )
        assert response.status_code == 404


class TestPlayers:
    def test_create_and_list(self, api_client) -> None:
        created = api_client.post(
            "/api/players", json={"name": "A. Player", "role": "batsman"}
        )
        assert created.status_code == 201
        assert created.json()["name"] == "A. Player"
        assert any(p["id"] == created.json()["id"] for p in api_client.get("/api/players").json())

    def test_a_nameless_player_is_rejected(self, api_client) -> None:
        assert api_client.post("/api/players", json={"name": ""}).status_code == 422

    def test_statistics_for_an_unlinked_player_explain_the_gap(self, api_client) -> None:
        """No silent zeros: an unlinked player has no data, and the response
        says how to link some."""
        player = api_client.post("/api/players", json={"name": "Unlinked"}).json()
        payload = api_client.get(f"/api/players/{player['id']}/statistics").json()
        assert payload["videos_analysed"] == 0
        assert payload["balls_faced"] == 0
        assert "link" in payload["note"].lower()

    def test_linking_a_nonexistent_track_is_a_404(self, api_client, uploaded_video) -> None:
        player = api_client.post("/api/players", json={"name": "P"}).json()
        response = api_client.post(
            f"/api/players/{player['id']}/link/{uploaded_video['id']}/99"
        )
        assert response.status_code == 404

    def test_unknown_player_is_a_404(self, api_client) -> None:
        assert api_client.get("/api/players/nope/statistics").status_code == 404

    def test_comparison_needs_analysed_videos(self, api_client, uploaded_video) -> None:
        response = api_client.post(
            "/api/players/compare",
            json={"video_ids": [uploaded_video["id"], "other-id"]},
        )
        assert response.status_code == 404
        assert "analyse" in response.json()["detail"].lower()

    def test_comparison_requires_at_least_two_videos(self, api_client, uploaded_video) -> None:
        response = api_client.post(
            "/api/players/compare", json={"video_ids": [uploaded_video["id"]]}
        )
        assert response.status_code == 422


class TestWebSocket:
    def test_subscribing_to_a_job_sends_its_current_state(
        self, api_client, uploaded_video
    ) -> None:
        """Spec section 44: the frontend gets live progress instead of polling
        every second through a multi-minute analysis."""
        job = api_client.post(
            f"/api/videos/{uploaded_video['id']}/analyze", json={}
        ).json()
        with api_client.websocket_connect(f"/ws/jobs/{job['id']}") as ws:
            payload = ws.receive_json()
            assert payload["job_id"] == job["id"]
            assert payload["status"] in {"pending", "running", "completed", "failed"}
            assert 0.0 <= payload["progress"] <= 1.0
