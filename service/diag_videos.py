"""Diagnostic harness: sample frames from test videos and report person/batter detection.

Run: python3 diag_videos.py [sample_count]
"""
import glob
import os
import sys

import cv2

import players

WORK_W = 640
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 8
VIDEOS = sorted(glob.glob('/Users/mac/Desktop/test-video/*.MOV'))


def main():
    print(f"person model: {players._yolo_person() is not None}, err={players._yolo_error[:80]}")
    for path in VIDEOS:
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        idxs = [int(i * (n - 1) / max(1, SAMPLES - 1)) for i in range(SAMPLES)]
        rows = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (WORK_W, int(round(h * WORK_W / w))), interpolation=cv2.INTER_AREA)
            boxes, kind = players.detect_people(small)
            boxes = [b for b in boxes if float(b[4]) >= 0.25]
            rows.append((fi / fps, kind, len(boxes),
                         [[round(v) for v in b[:4]] for b in boxes[:5]]))
        cap.release()
        name = os.path.basename(path)
        counts = [r[2] for r in rows]
        print(f"\n{name:14s} dur={n/fps:5.1f}s people/frame={counts} kinds={sorted(set(r[1] for r in rows))}")
        for t, kind, c, boxes in rows:
            print(f"   t={t:5.2f} n={c} {kind} {boxes}")


if __name__ == '__main__':
    main()
