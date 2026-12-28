"""Run the real analyse_clip pipeline on test videos and report detection results."""
import glob
import json
import os
import sys
import time

from yolo import make_detector, make_assist
from clip import analyse_clip

WORK = '/Users/mac/Desktop/test-video'
ONLY = sys.argv[1:] if len(sys.argv) > 1 else None
detector = make_detector()
assist = make_assist()
print('detector:', getattr(detector, 'kind', None), getattr(detector, 'path', None), 'assist:', getattr(assist, 'kind', None))

paths = sorted(glob.glob(WORK + '/*.MOV'))
if ONLY:
    paths = [p for p in paths if any(o in os.path.basename(p) for o in ONLY)]

for path in paths:
    name = os.path.basename(path)
    t0 = time.time()
    try:
        r = analyse_clip(path, detector, assist, camera_end='bowler')
    except Exception as e:
        print(f'{name}: EXCEPTION {type(e).__name__}: {e}')
        continue
    dt = time.time() - t0
    p = r.get('players') or {}
    pick = p.get('batterPick') or {}
    chosen = pick.get('chosen') or {}
    cands = pick.get('candidates') or []
    bout = p.get('batter')
    pts = r.get('points') or []
    print(f"\n{name}: ok={r.get('ok')} reason={r.get('reason')} det={r.get('detector')} "
          f"fps={r.get('sampleFps')} pts={len(pts)} dt={dt:.1f}s")
    print(f"  batter={bout} conf={p.get('batterConfidence')} reliable={pick.get('reliable')} "
          f"contact={p.get('contact')} reached={p.get('ballReachedBatter')} swingT={p.get('swingT')} swingCentre={p.get('swingCentre')}")
    print(f"  chosen={chosen.get('box')} score={chosen.get('score')} reason={chosen.get('reason')}")
    for c in sorted(cands, key=lambda c: -c.get('score', 0))[:6]:
        print(f"    cand score={c.get('score'):7.1f} box={c.get('box')} freq={c.get('freq')} "
              f"act={c.get('activity')} static={c.get('static')} {c.get('reason')[:80]}")
