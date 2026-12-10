# Cricket Percept – Accurate Cricket Analysis Project Plan (60-Day)

> **Project:** Cricket Percept – AI-Powered Cricket Batting & Bowling Analysis  
> **Date:** 2026-12-08  
> **Version:** 2.0 (60-Day Plan)  
> **Rule:** Mark `[x]` only after the day's task is completed **and** tested as perfect/correct.  
> **Tracking rule:** After completing each day's task, mark the checkbox in **both** `PROJECT_PLAN.md` and `Cricket_Percept_Project_Plan.docx` so improvement is visible.

---

## Current Status (Audited)

**Automated tests (passed):**
- [x] Python service tests passing (53 tests, OK).
- [x] Web tests passing (168 pass, 0 fail).

**Real-world accuracy (NOT confirmed yet):**
- [ ] Video Upload mode accurate on real footage.
- [ ] Live Camera mode accurate on real footage.
- [ ] Behind Wicket camera position accurate.
- [ ] Front of Batsman camera position accurate.
- [ ] RH/LH batsman detection and side mapping accurate.
- [ ] Bat-ball contact accurate.
- [ ] Ball ground contact/bounce accurate.
- [ ] Bat movement accurate.
- [ ] Player movement accurate.
- [ ] 60-shot detection accurate.

**Already present in code (needs real-footage verification/fixes):**
- [x] Video upload analysis flow exists.
- [x] Live camera/record analysis flow exists.
- [x] Ball tracking pipeline exists (YOLO + motion fallback).
- [x] Bounce/line/length/swing metrics logic exists.
- [x] Bat-ball contact heuristic exists.
- [x] Player/batsman detection modules exist.
- [x] 3D replay, wagon wheel, pitch map, Hawk-Eye style views exist.
- [x] RH/LH handling exists in parts of UI/logic.
- [x] Project plan/docs created.

---

## Real-Life Testing Recommendation (Important for Accurate Model)

Use **real-life net session** and **turf session** testing to collect accurate data and improve the model.

- [ ] **Net session testing (recommended):** Record real balls in cricket nets from both camera positions (Behind Wicket + Front of Batsman). Capture RH and LH batsmen, different bowlers, different shot types, edges/misses/defence.
- [ ] **Turf session testing (recommended):** Record on turf pitch/match-practice conditions for realistic bounce, seam, swing, and shot outcomes.
- [ ] Record in good lighting, stable camera, high FPS (60fps preferred), and clear ball visibility.
- [ ] Capture balanced dataset: RH/LH, fast/spin, full/short/good/yorker, defensive/attacking shots, contacts/misses.
- [ ] For every result, manually verify (Correct/Incorrect). Approve only correct results for training.
- [ ] Add wrong-but-corrected samples to training dataset (approved only).
- [ ] Retrain model on approved real-life net/turf data regularly to improve accuracy.

---

## 60-Day Step-Wise Plan (Task + Improvement + Testing)

| Day | Phase | Task (What to do) | Improvement (What to improve) | Testing (How to verify) | Done |
|---|---|---|---|---|---|
| 1 | P1 Setup | Set up project, run service+web, review code/modules. | Create clean baseline setup notes. | Run app locally; confirm both services start. | [x] |
| 2 | P1 Setup | Run automated tests and record baseline status. | Fix failing tests/env issues if any. | Python tests + web tests pass. | [x] |
| 3 | P1 Setup | Create/confirm 2 modes + 2 camera positions + RH/LH scope in docs. | Improve requirement clarity and acceptance checklist. | Review doc with checklist complete. | [x] |
| 4 | P1 Setup | Collect sample videos (upload/live, behind/front, RH/LH). | Build balanced test clip folder. | Verify clips open and are labeled correctly. | [ ] |
| 5 | P1 Video | Test Video Upload mode end-to-end on sample clips. | Improve upload error handling/messages. | Upload clip -> analysis result shown. | [ ] |
| 6 | P1 Video | Validate frame-by-frame review and clip section selection. | Improve frame navigation/trim UX. | Select section, step frames, re-analyze. | [ ] |
| 7 | P1 Video | Fix video upload accuracy issues found in real clips. | Improve confidence/warning when track is weak. | Re-test same clips; wrong outputs reduced. | [ ] |
| 8 | P1 Live | Test Live Camera mode on desktop browser. | Improve camera start/stop/status UX. | Record one ball -> auto analysis appears. | [ ] |
| 9 | P1 Live | Test Live mode on mobile/tablet (same network). | Improve mobile layout and capture flow. | Mobile records ball and gets result. | [ ] |
| 10 | P1 Live | Fix live capture/trigger/analysis bugs. | Improve stability and result logging. | 10 live test balls recorded without failure. | [ ] |
| 11 | P2 Camera 1 | Add/confirm "Behind Wicket" camera position setting. | Improve camera-position selection UI. | User can select Behind Wicket and it is saved. | [ ] |
| 12 | P2 Camera 1 | Calibrate Behind Wicket view (stumps/pitch reference). | Improve calibration guide overlay. | Calibration aligns with known pitch/stump points. | [ ] |
| 13 | P2 Camera 1 | Validate line/length detection from Behind Wicket clips. | Tune line/length thresholds. | Compare with manual observation on 10 clips. | [ ] |
| 14 | P2 Camera 1 | Validate bounce/swing detection from Behind Wicket clips. | Improve bounce/swing accuracy. | Manual frame check confirms bounce/swing. | [ ] |
| 15 | P2 Camera 2 | Add/confirm "Front of Batsman" camera position setting. | Improve camera-position selection UI. | User can select Front of Batsman and it is saved. | [ ] |
| 16 | P2 Camera 2 | Calibrate Front of Batsman view (batsman/bat/ground). | Improve front-view guide overlay. | Calibration matches batsman/bat/ground reference. | [ ] |
| 17 | P2 Camera 2 | Validate bat/body visibility and tracking in front view. | Improve detection in close-up/front angle. | Bat and batsman detected in 10 clips. | [ ] |
| 18 | P2 Camera 2 | Fix front-view perspective/scaling issues. | Improve front-view metric reliability. | Re-test clips; alignment improved. | [ ] |
| 19 | P2 RH/LH | Implement/verify RH/LH auto-detection. | Improve hand-detection confidence. | RH/LH detected correctly on test clips. | [ ] |
| 20 | P2 RH/LH | Add manual RH/LH override and re-analysis. | Improve quick correction UX. | Change RH/LH -> result/labels update correctly. | [ ] |
| 21 | P2 RH/LH | Fix off/leg-side mapping for RH batsman. | Improve label/mirroring consistency. | RH clips show correct off/leg sides. | [ ] |
| 22 | P2 RH/LH | Fix off/leg-side mapping for LH batsman (mirror). | Improve wagon wheel/field mirroring. | LH clips show correct mirrored sides. | [ ] |
| 23 | P3 Ball | Tune ball detection for small/fast balls. | Improve detection confidence on real footage. | Ball detected in 20 real clips. | [ ] |
| 24 | P3 Ball | Improve ball trajectory tracking continuity. | Reduce missing frames/gaps. | Track continuity verified frame-by-frame. | [ ] |
| 25 | P3 Ball | Fix false ball detections/noise. | Improve filtering (camera shake/background). | False positives reduced on test set. | [ ] |
| 26 | P3 Ball | Improve track stitching when ball is hidden. | Better merge of split tracks. | Occluded-ball clips produce one usable track. | [ ] |
| 27 | P3 Bounce | Detect bounce frame/time accurately. | Improve bounce event timing. | Manual frame check matches bounce frame. | [ ] |
| 28 | P3 Bounce | Detect bounce point on pitch map (line+length). | Improve pitch-map plotting accuracy. | Bounce marker matches video location. | [ ] |
| 29 | P3 Bounce | Classify length (yorker/full/good/short/bouncer). | Tune length thresholds. | Length labels correct on test clips. | [ ] |
| 30 | P3 Bounce | Measure pre/post-bounce angle and deviation. | Improve seam/spin deviation calculation. | Deviation values match observed movement. | [ ] |
| 31 | P3 Contact | Detect bat-ball contact frame/time. | Improve contact timing precision. | Contact frame matches manual review. | [ ] |
| 32 | P3 Contact | Capture contact point/height/line details. | Improve contact info completeness. | Contact fields populated in report. | [ ] |
| 33 | P3 Contact | Capture pre/post-contact speed and direction. | Improve impact metrics accuracy. | Speed/direction values reasonable and verified. | [ ] |
| 34 | P3 Contact | Fix missed/false contact cases. | Improve contact confidence logic. | Missed/false contacts reduced on test set. | [ ] |
| 35 | P4 Bat/Player | Detect bat and track bat swing path. | Improve bat overlay visibility. | Bat path visible and matches swing. | [ ] |
| 36 | P4 Bat/Player | Detect backswing/downswing/follow-through phases. | Improve swing-phase segmentation. | Phases match manual video review. | [ ] |
| 37 | P4 Bat/Player | Estimate bat speed/angle (where possible). | Improve bat metric stability/confidence. | Metrics shown with confidence; sanity-checked. | [ ] |
| 38 | P4 Bat/Player | Track batsman movement/stance/footwork. | Improve movement classification. | Front/back-foot movement correctly labeled. | [ ] |
| 39 | P4 Bat/Player | Track movement before/during/after contact. | Improve movement timeline. | Timeline matches clip events. | [ ] |
| 40 | P4 Bat/Player | Fix player/bat detection errors in difficult clips. | Improve robustness (occlusion/blur). | Re-test difficult clips; fewer failures. | [ ] |
| 41 | P5 Shots | Implement/verify core shots (drive, defence, cut, pull, sweep). | Improve core-shot accuracy. | Core shots correctly detected on test clips. | [ ] |
| 42 | P5 Shots | Implement/verify hook, flick/glance, lofted drives. | Improve mid-complex shot accuracy. | Verified on real clips (RH/LH). | [ ] |
| 43 | P5 Shots | Implement/verify sweep family (reverse/paddle/slog/fine). | Improve sweep classification. | Sweep variants labeled correctly. | [ ] |
| 44 | P5 Shots | Implement/verify ramp/scoop/lap/periscope/Dilscoop etc. | Improve unorthodox shot detection. | Unorthodox shots verified on clips. | [ ] |
| 45 | P5 Shots | Implement/verify switch/reverse/360/helicopter/no-look etc. | Improve rare-shot handling and fallback labels. | Rare shots labeled/flagged correctly. | [ ] |
| 46 | P5 Shots | Complete all 60-shot mapping and manual correction. | Improve shot label confidence + correction flow. | All 60 shots have test status entries. | [ ] |
| 47 | P5 Metrics | Validate batting metrics (angle, exit speed, launch, carry, power). | Tune batting metric formulas. | Metrics match observed outcomes reasonably. | [ ] |
| 48 | P5 Metrics | Validate bowling metrics (pace, line, length, swing, seam). | Tune bowling metric formulas. | Metrics verified on behind-wicket clips. | [ ] |
| 49 | P5 Metrics | Validate outcome/runs/wagon wheel/field zone mapping. | Improve outcome and zone logic. | Runs/zone suggestions verified manually. | [ ] |
| 50 | P6 UI/Report | Improve 3D replay overlays (ball, bounce, contact, bat path). | Make analysis visuals clear and accurate. | Overlay positions/timing match video. | [ ] |
| 51 | P6 UI/Report | Improve per-ball report (contact, bounce, movement, shot). | Complete missing report fields. | Report shows all required fields. | [ ] |
| 52 | P6 Training | Add manual verification UI (Correct/Incorrect per field). | Improve review workflow. | Reviewer can mark correct/incorrect. | [ ] |
| 53 | P6 Training | Add "Approve for Training" and correction save flow. | Ensure only approved data is trainable. | Approved/corrected records saved properly. | [ ] |
| 54 | P6 Training | Build training dataset storage/export (approved-only). | Add metadata/versioning. | Dataset manifest exports correctly. | [ ] |
| 55 | P7 Real Test | **Net session testing (real-life):** collect RH/LH + mixed shots. | Improve model with real net data. | Clips recorded, analyzed, manually verified. | [ ] |
| 56 | P7 Real Test | **Turf session testing (real-life):** collect bounce/swing/shot data. | Improve realism/accuracy on turf conditions. | Turf clips analyzed and verified. | [ ] |
| 57 | P7 Real Test | Fix accuracy issues found from net/turf sessions. | Retrain/tune using approved samples. | Re-test same scenarios; accuracy improved. | [ ] |
| 58 | P7 Real Test | Model retraining + validation (approved data only). | Version model and compare metrics. | New model beats old model on test set. | [ ] |
| 59 | P7 UAT | End-to-end UAT (both modes, both cameras, RH/LH). | Fix final usability/accuracy issues. | UAT checklist passed. | [ ] |
| 60 | P7 Release | Final demo, docs update, sign-off. | Finalize handover and next-iteration backlog. | All deliverables accepted/signed off. | [ ] |

---

## Daily Completion Rule (Use Every Day)

- [ ] Task completed.
- [ ] Improvement completed.
- [ ] Testing completed and result is perfect/correct.
- [ ] Mark day checkbox in `PROJECT_PLAN.md`.
- [ ] Mark same day checkbox in `Cricket_Percept_Project_Plan.docx`.
- [ ] Add note/issues in log if any bug found.

---

## Manual Verification & Training Approval Log

| Date | Clip/Ball ID | Mode (Upload/Live) | Camera (Pos1/Pos2) | Hand (RH/LH) | Detected Result | Correct? (Y/N) | Corrected Result | Approved for Training | Reviewer |
|---|---|---|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |  | [ ] |  |
|  |  |  |  |  |  |  |  | [ ] |  |

## Issue / Fix Log

| Date | Day | Issue | Fix | Retested | Status |
|---|---|---|---|---|---|
|  |  |  |  | [ ] |  |

## 60-Shot Checklist (Check After Project Is Functionally Correct)

> After the project is functionally correct, test each shot on real clips (both RH/LH batsmen, both camera positions where possible). Mark `[x]` only when manually verified as correct.

- [ ] 1. Straight Drive
- [ ] 2. Cover Drive
- [ ] 3. Off Drive
- [ ] 4. On Drive
- [ ] 5. Square Drive
- [ ] 6. Lofted Drive
- [ ] 7. Back-Foot Drive
- [ ] 8. Back-Foot Punch
- [ ] 9. Front-Foot Punch
- [ ] 10. Flick Shot
- [ ] 11. Leg Flick
- [ ] 12. Back-Foot Flick
- [ ] 13. Leg Glance
- [ ] 14. Square Cut
- [ ] 15. Late Cut
- [ ] 16. Upper Cut
- [ ] 17. Pull Shot
- [ ] 18. Hook Shot
- [ ] 19. Sweep Shot
- [ ] 20. Reverse Sweep
- [ ] 21. Slog Sweep
- [ ] 22. Paddle Sweep
- [ ] 23. Fine Sweep
- [ ] 24. Reverse Paddle
- [ ] 25. Slog
- [ ] 26. Lofted Slog
- [ ] 27. Inside-Out Shot
- [ ] 28. Outside-In Shot
- [ ] 29. Ramp Shot
- [ ] 30. Fine-Leg Ramp
- [ ] 31. Scoop Shot
- [ ] 32. Paddle Scoop
- [ ] 33. Dilscoop
- [ ] 34. Helicopter Shot
- [ ] 35. Switch Hit
- [ ] 36. Reverse Hit
- [ ] 37. 360-Degree Shot
- [ ] 38. Lap Shot
- [ ] 39. Marillier Shot
- [ ] 40. Dilshan Scoop
- [ ] 41. Periscope Shot
- [ ] 42. Nataraja Shot
- [ ] 43. No-Look Shot
- [ ] 44. Falling Sweep
- [ ] 45. Reverse Lap
- [ ] 46. Reverse Scoop
- [ ] 47. Back-Foot Cut
- [ ] 48. Check Drive
- [ ] 49. Defensive Push
- [ ] 50. Forward Defence
- [ ] 51. Backward Defence
- [ ] 52. Dead-Bat Shot
- [ ] 53. Soft-Handed Defence
- [ ] 54. Leave Shot
- [ ] 55. Shoulder-Arms
- [ ] 56. Drop-and-Run
- [ ] 57. Block-and-Deflect
- [ ] 58. Ramp Scoop
- [ ] 59. Tennis Shot
- [ ] 60. Walk-Across Flick
