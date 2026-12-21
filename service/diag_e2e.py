"""Dump the real service outputs for one video so the web pipeline can replay it."""
import glob
import json
import os
import sys

from clip import analyse_clip
from shot_model import predict_video
from yolo import make_assist, make_detector

name = sys.argv[1] if len(sys.argv) > 1 else 'IMG_3339'
out = sys.argv[2] if len(sys.argv) > 2 else '/private/var/folders/r5/9fhh38ld1zx8_8vxyn1bgvl40000gn/T/e2e.json'
path = [p for p in glob.glob('/Users/mac/Desktop/test-video/*.MOV') if name in os.path.basename(p)][0]
clip = analyse_clip(path, make_detector(), make_assist(), camera_end='bowler')
shot = predict_video(path)
payload = {'video': os.path.basename(path), 'analyse': clip, 'shot': shot}
with open(out, 'w') as f:
    json.dump(payload, f, default=str)
print(out)
print('analyse keys:', sorted(clip.keys()))
print('size:', clip.get('width'), clip.get('height'), 'points:', len(clip.get('points') or []))
print('shot:', shot.get('ok'), shot.get('label'), shot.get('confidence'))
