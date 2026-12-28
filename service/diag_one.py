"""Deep diagnostic for a single video: panels over the ball-track window."""
import glob
import os
import sys

import cv2

import clip as clipmod
from yolo import make_detector, make_assist
import players

name = sys.argv[1] if len(sys.argv) > 1 else 'IMG_3339'
path = [p for p in glob.glob('/Users/mac/Desktop/test-video/*.MOV') if name in os.path.basename(p)][0]
detector, assist = make_detector(), make_assist()
clip = clipmod.read_clip(path, max_seconds=6)
print('clip frames', len(clip['times']), 'window', clip['times'][0], clip['times'][-1], 'scale', clip['scale'])
# Run the model ball pass to get the same tracks analyse_clip uses.
from clip import analyse_clip
r = analyse_clip(path, detector, assist, camera_end='bowler')
pts = r.get('points') or []
print('points', len(pts), 't span', (pts[0]['t'], pts[-1]['t']) if pts else None)
print('players batter', (r.get('players') or {}).get('batter'))
print('candidates', [(c['box'], c['score'], c.get('freq'), c.get('proximity'), c.get('static')) for c in ((r.get('players') or {}).get('batterPick') or {}).get('candidates', [])])

# Directly detect people in every frame of the clip window and count sizes.
colors = clip['colors']
times = clip['times']
h, w = colors[0].shape[:2]
t0 = pts[0]['t'] - 0.3 if pts else times[0]
t1 = pts[-1]['t'] + 0.3 if pts else times[-1]
idx = [i for i, t in enumerate(times) if t0 <= t <= t1]
step = max(1, len(idx) // 40)
sample = idx[::step]
print('analysis idx', len(idx), 'sample', len(sample))
tall = small = 0
for i in sample:
    boxes, kind = players.detect_people(colors[i])
    for b in boxes:
        bh = b[3] - b[1]
        if bh >= h * 0.28:
            tall += 1
        else:
            small += 1
print('detections over window: tall', tall, 'small/far', small, 'kind', kind)
