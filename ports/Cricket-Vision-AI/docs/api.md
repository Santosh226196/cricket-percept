# API reference

Base URL `http://localhost:8000`. Interactive docs at `/docs`, OpenAPI schema at
`/openapi.json`.

---

## Reading the responses

Three conventions run through every endpoint. They are worth understanding before
consuming any of them.

**`null` means unknown, not zero.** A `runs` of `null` means nobody has told the
system what happened; a `runs` of `0` means a dot ball was recorded. Do not coalesce
them.

**Physical quantities arrive as estimates.**

```json
{ "value": 940.2, "unit": "px/s", "calibrated": false,
  "confidence": 0.8, "note": "Uncalibrated image-plane estimate" }
```

`calibrated: false` means the number is an image-plane proxy. Render the unit; do
not convert it to km/h.

**Read the estimate's own `calibrated`, not the payload's.** A video *can* be
calibrated while a particular speed is not. A pitch homography maps the ground
plane, so a ball in the air projects as though it were rolling down the pitch;
where that implies a speed above 200 km/h the system refuses to publish a km/h
figure at all and returns the px/s estimate in its place. The bowling summary
then carries `calibrated: true` — line and length are still calibrated, because
a bounce really is on the ground — alongside `speed_calibrated: false` and
`speeds_rejected: <n>`, and each speed `Estimate` carries `"unit": "px/s"` with
its own `calibrated: false`. A client that keys speed units off the summary's
`calibrated` will print pixels labelled km/h; one that keys off the estimate
will not.

A ball trajectory's `speed` block reports the same refusal per trajectory:

```json
{ "calibration_rejected": { "reason": "ground_plane_projection_implausible",
                            "kmh": 9849.2, "limit_kmh": 200.0 } }
```

The key is absent when nothing was rejected.

**Check `/api/capabilities` first.** It reports which stages have trained models. An
empty `shots` array means something different depending on whether a shot classifier
exists, and only this endpoint can tell you which.

---

## System

### `GET /api/health`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "database": true,
  "gpu_available": true,
  "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
  "detector_ready": false,
  "detector_is_fallback": true,
  "shot_classifier_ready": false,
  "worker": "in-process"
}
```

`detector_is_fallback: true` means pretrained COCO weights remapped into the cricket
ontology — the pipeline runs, but ball detection will be poor.

### `GET /api/capabilities`

Per-stage availability with a human-readable reason for anything limited.

```json
{
  "detection":  { "available": true, "trained": false, "mode": "coco_fallback",
                  "note": "Running pretrained COCO weights remapped into..." },
  "ball_tracking": { "available": true, "trained_detector": false,
                  "detection_pass": true,
                  "note": "The ball is detected in a pass of its own..." },
  "shot_classification": { "available": false,
                  "note": "No trained model. There is no pretrained model for cricket shots..." },
  "physical_units": { "available": false,
                  "note": "Uncalibrated: speeds are image-plane px/s..." },
  "runs_and_scoring": { "available": false,
                  "note": "Runs are never inferred from video. Supply them per delivery..." }
}
```

### `GET /api/worker`

Queue mode, depth and the currently running job.

### `GET /`

An index of the endpoints above, plus the version. Useful as a liveness probe that
does not touch the database, and as the one URL you can hand someone with no
documentation.

---

## Videos

### `GET /api/videos`

```
GET /api/videos?limit=50&offset=0
```

```json
{ "videos": [ { "id": "...", "filename": "...", "status": "completed", ... } ],
  "total": 12 }
```

Newest upload first. `limit` is 1-200 (default 50) and `total` is the unpaginated
count, so a client can page without guessing when to stop.

### `GET /api/videos/{id}`

One video record: filename, status, duration, fps, resolution and upload time.
**Errors:** `404` when the id is unknown.

### `POST /api/videos/upload`

`multipart/form-data` with a `file` field. Accepts `.mp4 .avi .mov .mkv .webm .m4v`,
up to `CV_MAX_UPLOAD_MB` (default 2048).

Returns `201` with the video record, already probed for duration, fps and
resolution. The stored filename is generated from a UUID, never the client-supplied
name.

**Errors:** `415` unsupported format, `413` too large.

### `POST /api/videos/{id}/analyze`

```json
{
  "max_frames": 900,
  "frame_skip": 1,
  "write_video": true,
  "enable_pose": true,
  "enable_shots": true,
  "enable_events": true,
  "calibration_path": "models/calibration.json"
}
```

Returns `202` with the job record. **Errors:** `409` when a run is already queued or
in flight for this video — with one GPU a duplicate would only deadlock the queue
behind itself.

### `GET /api/videos/{id}/status`

```json
{ "video_id": "...", "video_status": "processing", "job_id": "...",
  "status": "running", "progress": 0.62, "stage": "ball",
  "message": "Reconstructing ball trajectories", "error": "" }
```

`status` is `not_started` before the first run.

The job's `stages.ball` block accounts for where the ball detections went —
found, accepted by the motion model, rejected by its gate, runs formed, runs
too short — plus `detection_pass`, which reports how many detections came from
the ball's own untracked pass rather than from the tracker:

```json
{ "raw_ball_detections": 551, "n_trajectories": 16,
  "detections_accepted": 224, "detections_rejected_by_gate": 256,
  "detection_pass": { "enabled": true, "from_tracker": 126, "recovered": 425 } }
```

`from_tracker` is what ByteTrack's association kept, and it is the number the
ball tracker would have received on its own. The gap between it and
`raw_ball_detections` is the reason the pass exists.

### `WS /ws/jobs/{job_id}`

Pushes the same payload on every stage change. Sends `{"type": "ping"}` every 30 s
so idle proxies do not drop the connection, and closes once the job reaches a
terminal state.

Note that Next's HTTP rewrites do not proxy WebSocket upgrades — connect to the API
directly, and keep a slow poll as a fallback.

### `GET /api/videos/{id}/jobs`

Every analysis run for this video, newest first — including failed ones, with the
`error` that ended them and the `stages` record of what each run actually did. A
video can be analysed more than once (different frame limits, a calibration added
later), and this is the only place the earlier runs remain visible.

`GET .../status` answers "what is happening now"; this answers "what has been
tried".

### `GET /api/videos/{id}/detections`

Per-frame boxes, served from the analysis JSON artefact rather than the database:
these are tens of thousands of rows that only the video player needs, and storing
them relationally would bloat the database for no query value.

Query: `frame` (single frame), `limit` (default 2000, max 50000). The response
carries `truncated` when the limit was hit.

### `GET /api/videos/{id}/tracking`

One row per tracked object, with role, role confidence, distance covered (with its
unit and `calibrated` flag) and a sub-sampled path.

### `GET /api/videos/{id}/ball`

Reconstructed trajectories.

```json
[{ "trajectory_id": 0, "start_frame": 120, "end_frame": 168,
   "n_points": 48, "observed_points": 41, "detection_rate": 0.854,
   "bounce_frames": [142],
   "points": [{ "frame": 120, "x": 941.2, "y": 302.5, "interpolated": false }],
   "speed": { "release_speed": { "value": 1180.4, "unit": "px/s", "calibrated": false } } }]
```

`detection_rate` is the honest quality metric: what fraction was measured rather
than filled in. `interpolated` points were reconstructed — draw them differently.

### `GET /api/videos/{id}/shots`

Classified shots with the full probability vector. Empty when no classifier is
trained; check `/api/capabilities` to tell that apart from "no shots played".

### `GET /api/videos/{id}/events`

Inferred events with per-event confidence and supporting metadata. A `boundary`
event is a *candidate* — the note says so.

### `GET /api/videos/{id}/deliveries`

The analytical table, one row per delivery. `runs` and `outcome` are `null` until
supplied. `length` and `line` are `null` without a calibration.

### `PATCH /api/videos/{id}/deliveries/{delivery_id}`

**The only route by which runs enter the system.**

```json
{ "runs": 4, "shot_type": "cover" }
```

- `runs` (0–8) derives `outcome` automatically (`dot`, `four`, `six`, `n_runs`).
- `shot_type` corrects the classifier. Because a human correction is ground truth, it
  supersedes the model's confidence rather than keeping a stale number beside it —
  the response comes back with `shot_confidence: 1.0`.

Supplying runs unlocks strike rate, shot effectiveness, boundary and dot
percentages, economy and the outcome model.

### `PATCH /api/videos/{id}/deliveries`

Scores several deliveries in one request.

```json
{ "updates": [
    { "delivery_id": 0, "runs": 4 },
    { "delivery_id": 1, "runs": 1 },
    { "delivery_id": 2, "runs": 0, "shot_type": "sweep" }
] }
```

Each update takes the same fields as the single-delivery route. The difference
is what happens afterwards: the run-dependent analytics are re-aggregated
**once** for the whole batch rather than once per row, so scoring a sixty-ball
innings costs one recompute instead of sixty. The result is identical either
way — the batch route is a cost optimisation, not a different behaviour.

```json
{ "updated": 3, "not_found": [], "deliveries": [ ... ] }
```

An ID that does not exist on this video is reported in `not_found` rather than
failing the request, so one stale ID cannot discard the rest of the batch.
**`404`** only when none of the IDs exist.

The dashboard's Deliveries tab uses this route: taps are applied locally and
flushed as one batch after a short pause, so scoring an over is one request and
the buttons respond without waiting for a round trip. A failed flush puts the
edits back in the queue rather than dropping them.

### `GET /api/videos/{id}/analytics`

The full payload: `batting`, `bowling`, `movement`, `movement_summary`,
`technique_score`, `shot_timeline`, `statistics`, `ball_trajectories`,
`fielding_positions`, `movement_heatmap`, `delivery_table`, plus a top-level
`calibrated` flag.

`bowling` carries `speed_calibrated` and `speeds_rejected` beside `calibrated`;
see *Reading the responses* for why those are three different questions.

`statistics.tests[]` carries **three** fields that are easy to conflate.
`valid` says whether the test could be run at all; `significant` is `true`,
`false`, or **`null` when it could not**; `conclusion` is the sentence to show.
"Not significant" is a finding — the test ran and found no effect — and a test
that never ran has none, so a client that treats a missing or null
`significant` as `false` reports a statistical result about data that does not
exist. Both this repository's dashboard and its notebook did exactly that.

**`404`** with an instruction when the video has not been analysed — deliberately,
rather than an empty payload that would look like a genuinely empty result.

### `GET /api/videos/{id}/stream?annotated=true`

Serves the rendered output video when one exists, otherwise the source.

### `GET /api/videos/{id}/artefacts/{name}`

Downloads a generated file — `analysis.json`, `deliveries.csv`, `charts/*.png`.
Paths are containment-checked against the video's own output directory.

### `DELETE /api/videos/{id}`

Removes the video, its analysis records and its artefacts. `204`.

---

## Players

### `GET /api/players`

Every registered player. Players are created by hand — the system never invents
one from a track.

### `GET /api/players/{id}`

One player record. **Errors:** `404` when the id is unknown.

### `POST /api/players`

```json
{ "name": "A. Player", "role": "batsman", "handedness": "right", "team": "Club XI" }
```

### `POST /api/players/{player_id}/link/{video_id}/{track_id}`

Associates a tracked object with a named player. Track IDs are per-video, so
cross-video statistics need a human to say "track #3 here is the same person as track
#7 there". The system never guesses this: matching people by appearance across videos
is person re-identification, which the project avoids on privacy grounds.

### `GET /api/players/{id}/statistics`

Aggregated across every linked video, weighting each video's shot distribution by how
many shots it contributed. Returns a `note` explaining any unavailable metric.

### `POST /api/players/compare`

```json
{ "video_ids": ["abc…", "def…"], "labels": ["Session 1", "Session 2"] }
```

Returns one row per metric. Two fields deserve attention:

- `comparable: false` — the metric could not be compared (usually because it needs
  run data). Do not rank on it.
- `higher_is_better: null` — the metric is descriptive, not evaluative. Attacking
  shot percentage describes intent, not quality; showing a winner would be a
  judgement the data cannot support.

**Errors:** `404` when any video has no analytics, `422` for fewer than two ids.

---

## Error format

```json
{ "detail": "Video abc123 not found" }
```

Validation errors (`422`) return FastAPI's field-level list. Unhandled errors return
a structured `500` with the exception type and path — never a stack trace.
