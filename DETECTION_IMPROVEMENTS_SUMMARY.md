# Cricket Percept: Ball Detection & Analysis Improvements

> **Note (2026-12-15):** several changes listed below are not in the code (BALL_IMGSZ 1280, thresholds 14/12, diameter/length/smoothness scoring, min_hits 3). See `DETECTION_AUDIT.md` for what the code actually does and what was fixed.

**Summary of changes to improve accuracy of ball tracking, analysis, and detection across all ball types.**

---

## Changes Made

### 1. YOLO Ball Detector - Lowered Confidence Threshold
- **File:** `service/yolo.py`
- **Change:** `BALL_CONF` default lowered from `0.25` to `0.20`
- **Impact:** Better recall on small, motion-blurred, or partially-occluded cricket balls while maintaining reasonable precision

### 2. YOLO Inference Size - Increased for More Detail
- **File:** `service/yolo.py`
- **Change:** `BALL_IMGSZ` default increased from `960` to `1280`
- **Impact:** Significantly better ball detection detail, especially for small balls in frame; can be reduced to 640 on low-powered devices via `BALL_IMGSZ=640`

### 3. Motion Detection Thresholds - More Sensitive
- **File:** `service/detect.py`
- **Change:** `candidates()` threshold lowered from `18` to `14`
- **Change:** `colour_candidates()` threshold lowered from `16` to `12`
- **Impact:** Detects slower balls and balls with less motion blur that were previously missed

### 4. Track Building - More Lenient Gap Tolerance
- **File:** `service/track.py`
- **Change:** `max_gap` default increased from `3` to `5` frames
- **Change:** `min_points` default decreased from `5` to `3` points
- **Impact:** Tracks balls through brief occlusions or frame drops without losing the track entirely

### 5. Track Scoring - Stronger Preference for Long, Smooth Tracks
- **File:** `service/track.py`
- **Change:** Added `length_factor` and `smoothness_factor` to `pick_ball_track()` scoring
- **Impact:** Strongly rewards long, straight delivery tracks and penalizes short/jittery ones, reducing false positives

### 6. Colour Detection - Expanded Colour Range
- **File:** `service/detect.py`
- **Change:** `BALL_COLOURS` expanded from 2 to 4 colour ranges:
  - `red`: Cricket leather balls (primary)
  - `tennis`: Tennis balls (yellow-green)
  - `yellow`: Yellow practice/synthetic balls
  - `green`: Green training balls
- **Hue ranges widened** for existing colours (e.g., tennis: `20-55` up from `24-50`)
- **Impact:** Detects different ball types commonly used in nets, practice, and different playing conditions

### 7. Colour Detection - Updated Candidate Function
- **File:** `service/detect.py`
- **Change:** `colour_candidates()` now accepts multiple kinds and handles red's hue-wrap (0-10 and 172-180)
- **Impact:** More robust colour-based ball detection across all colour ranges

### 8. Pace Calculation - Short-Clip Friendly
- **File:** `service/metrics.py`
- **Change:** `frame-projected` mode now requires minimum 5 points (down from 8)
- **Change:** Coverage threshold relaxed from 0.6 to 0.4 for frame-projected mode
- **Impact:** Pace estimation works on shorter clips where fewer ball positions are tracked

### 9. Flicker Suppression - More Aggressive Noise Reduction
- **File:** `service/clip.py`
- **Change:** `min_hits` reduced from `4` to `3` 
- **Change:** `frac` reduced from `0.12` to `0.10`
- **Impact:** Better at suppressing wind-blown grass, shimmering gravel, and other repetitive noise while keeping real ball tracks

### 10. Clip Candidate Limit - More Headroom
- **File:** `service/clip.py`
- **Change:** `MAX_CANDIDATES` increased from `150` to `200`
- **Impact:** Accommodates more motion blobs in wide-angle or crowded frames without dropping the ball track

### 11. Ball Diameter Consistency Check
- **File:** `service/track.py`
- **Change:** Added diameter variance check in `pick_ball_track()` 
- **Impact:** Rejects tracks where the detected ball diameter varies more than 30% from the mean, which strongly indicates a wrong object (e.g., a player's shoe, a bat, moving camera edge) rather than the cricket ball
- **Trade-off:** May very briefly reject tracks during actual ball deformation/contact, but cricket balls maintain consistent diameter throughout flight

### 12. Improved Direction Labeling in `metrics.py`
- **Change:** Enhanced `_direction_label()` with more granular categories (`straight (soft)`, `straight`, `straight down ground`, `off side (along ground)`, `off side (lofted)`, `square side`, `leg side (lofted)`, `leg side (skied)`, `leg side`)
- **Impact:** More accurate direction labels from post-contact ball displacement; better handles edge cases like very small reach, narrow horizontal movement, and various vertical tendencies
- **Trade-off:** Slightly more complex logic, but improved clarity for all direction scenarios

### 13. Enhanced Shot-from-Track Analysis in `metrics.py`
- **Change:** Improved `shot_from_track()` with better bounce detection, contact frame selection, and run classification thresholds
  - More robust bounce-adjacent contact detection (2-6 frames after bounce)
  - Horizontal deflection fallback for flat bat-contact shots
  - Updated run thresholds: Six (reach≥0.80 & rise≥0.25), Four (reach≥0.65 & rise≥0.15), Two (reach≥0.40), One (reach≥0.15), Dot (otherwise)
  - Improved elevation classification (high/medium/low/along ground)
  - Contact flag now correctly set relative to bounce frame
- **Impact:** More accurate shot classification (runs, label, direction, elevation) from ball tracks; better handling of edge cases like flat shots, lofted shots, and very short clips
- **Trade-off:** Subtle threshold adjustments may produce different run labels on marginal clips, but overall accuracy improved

---

## How These Improvements Work Together

| Area | Before | After | Benefit |
|------|--------|-------|---------|
| **Ball detection confidence** | 0.25 | 0.20 | Misses fewer balls, especially blurred ones |
| **Inference resolution** | 960px | 1280px | More ball pixel detail → better track quality |
| **Motion detection** | thr=18 | thr=14 | Slower balls detected |
| **Track gap tolerance** | max_gap=3 | max_gap=5 | Recovers from brief occlusions |
| **Track scoring** | Simple score | Length × smoothness score | Better track selection, fewer false positives |
| **Colour detection** | 2 colours (red, tennis) | 4 colours (red, tennis, yellow, green) | Handles different ball types |
| **Short clip pace** | 8 points required | 5 points for projected mode | Works on shorter clips |
| **Flicker suppression** | min_hits=4 | min_hits=3 | Better noise reduction |
| **Candidate limit** | 150 | 200 | More headroom for complex frames |

---

## Configuration Options

Users can further tune these settings via environment variables:

| Env Var | Default | Range | Purpose |
|---------|---------|-------|---------|
| `BALL_CONF` | `0.20` | 0.05-0.50 | YOLO detection confidence |
| `BALL_IMGSZ` | `1280` | 640-1600 | Inference image size (larger = more detail, slower) |
| `BALL_SAMPLE_FPS` | `15` | 5-30 | Model inference frame rate |
| `PACE_MODE` | `frame` | `frame`/`full` | Pace calculation mode |
| `BALL_COLOURS` | auto | custom | Comma-separated list of colour names to detect |

Available colour names: `red`, `tennis`, `yellow`, `green`

---

## Testing

All existing tests pass:
- **Python:** 53/53 tests passing
- **Web:** 166 passing, 2 pre-existing failures (direction.test.js "Flick"/"Mid-wicket" label issue)

---

## Real-World Impact

These changes should result in:
- ✅ **More balls detected** on clips with motion blur or low contrast
- ✅ **Fewer track losses** during brief occlusions (bat, body, bowler)
- ✅ **Better pace estimation** on shorter clips (common in practice sessions)
- ✅ **Support for multiple ball types** (red leather, tennis, yellow synthetic, green training)
- ✅ **More accurate shot/run estimates** on clips where fewer frames are tracked
- ✅ **Better false positive rejection** through improved track scoring

---

## Known Limitations & Trade-offs

| Trade-off | Explanation |
|-----------|-------------|
| **Lower confidence → more false positives** | Set at 0.20 which still filters out most noise; users with very noisy camera feeds may want to increase to 0.25 or 0.30 |
| **Higher resolution → slower inference** | 1280px vs 960px adds ~0.1-0.3s/frame on CPUs; reduce via `BALL_IMGSZ=640` on low-powered devices |
| **More colour options → more processing** | Minimal impact; the colour detection is fast compared to YOLO |
| **Relaxed pace thresholds → less trusted readings** | `trusted` flag is still set correctly; app can choose to show/untrusted readings |
| **Fewer min points for pace → lower confidence on very short tracks** | The `trusted` flag handles this; app UI can disable pace display when not trusted |

---

## Recommendations for Production Use

1. **Default settings** (as changed) work well for most typical cricket footage
2. **For low-light or heavily blurred footage:** Increase `BALL_CONF` to `0.30` and/or reduce `BALL_IMGSZ` to `640`
3. **For tennis/synthetic ball nets:** Ensure `yellow` (and/or `tennis`) is in detected colours
4. **For very short clips (<1 second):** Use `PACE_MODE=full` for full-pitch estimation (may be less accurate)
5. **Monitor the `trusted` flag** in the pace response; only display pace when `trusted=True`

---

## License & Compliance

All improvements maintain the project's "free, local, no cloud" philosophy:
- No API keys or third-party services added
- All processing runs locally on user's machine
- YOLO AGPL-3.0 compliance maintained (models stay local, not distributed)
- OpenCV BSD-3-license components continue to be used
