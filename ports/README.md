# Full reference ports

This directory keeps full, isolated copies of the three desktop reference
projects. They are **source references only**: the main app does not start them,
and there are no separate dashboards, ports or URLs to open.

| Port | Source | Purpose |
|---|---|---|
| `Cricket-Vision-AI/` | `~/Desktop/Cricket-Vision-AI` | Full CV/ML pipeline, FastAPI API, Next.js dashboard, training/evaluation scripts |
| `cricket-shot-classification/` | `~/Desktop/cricket-shot-classification` | EfficientNet-B0 + BiGRU attention Streamlit shot classifier |
| `CricPose360/` | `~/Desktop/CricPose360` | Pose-enhanced cricket-shot notebooks and YOLOv8 pose demo |

Their working features are integrated into the main app:

- `service/shot_model.py` + `POST /predict-shot` use the trained shot classifier.
- `service/vision.py` + `POST /detect-pose` return player boxes, ball candidates
  and 17-point COCO pose skeletons/bones for the selected video window.
- `web/src/components/VisionOverlay.jsx` draws those boxes, bones and ball points
  directly on the Match Centre video.
- `web/src/lib/poseLandmarker.js` keeps the local MediaPipe swing-point fallback.

Each port still has its own README with the original install/run/test commands
if you want to study or rebuild a feature in isolation. Large generated
artifacts and duplicate model weights are intentionally not copied; where
needed the ports use the shared checkpoint in `service/models/`.

Use the root-level `bash run-and-test-all.sh` for the verified all-in-one setup.
It installs dependencies, runs the main web and service test suites, smoke-tests
the integrated shot/detection/pose endpoints, then starts one app at
`http://localhost:3000`.
