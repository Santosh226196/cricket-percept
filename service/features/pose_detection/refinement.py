"""Quality-aware crop refinement for small or distant pose detections."""

import math


POSE_MODEL_SIZE = 640
POSE_CROP_MAX_H = 220
POSE_CROP_TARGET_H = 320
MIN_CONFIDENT_KEYPOINTS = 8
MAX_POSE_REFINEMENTS_PER_FRAME = 3


def effective_person_height(frame, box):
    """Estimate person height after the full frame is scaled for pose inference."""
    frame_height, frame_width = frame.shape[:2]
    downscale = min(1.0, POSE_MODEL_SIZE / max(frame_height, frame_width))
    return max(0.0, float(box[3]) - float(box[1])) * downscale


def pose_quality(keypoints, threshold=0.25):
    """Rank landmarks by visible-joint count, then their summed confidence."""
    confidences = []
    for point in keypoints or []:
        try:
            confidence = float(point[2])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(confidence):
            confidences.append(confidence)
    visible = sum(confidence >= threshold for confidence in confidences)
    return visible, sum(confidences)


def should_refine_pose(frame, box, keypoints):
    """Refine only small-in-model-space people with incomplete landmark evidence."""
    height = effective_person_height(frame, box)
    return 0 < height <= POSE_CROP_MAX_H and pose_quality(keypoints)[0] < MIN_CONFIDENT_KEYPOINTS