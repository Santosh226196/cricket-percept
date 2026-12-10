"""Real labelled clips for BallNet: the step that makes it FullTrack-grade.

Synthetic balls teach the basics. Your own footage (your nets, your phone, your
light, real blur) is what makes it accurate where you play. Each clip is a
folder:

    ballnet/data/labels/<name>/clip.mp4
    ballnet/data/labels/<name>/labels.json   {"frames": {"57": {"u": 812.5, "v": 430.0, "d": 9.0},
                                                         "58": null, ...}}

u, v, d are the ball centre and diameter in the clip's own pixels; null means
"no ball visible in this frame" (also worth labelling). Frames not listed are
not used.

Fastest way to label: let the engine draft labels, then fix them.

    .venv/bin/python -m ballnet.labels draft VIDEO --name nets-01   # engine's track -> labels.json
    .venv/bin/python -m ballnet.labels sheet nets-01                # contact sheet to check by eye

then edit labels.json where the sheet shows a cross off the ball.
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), 'data', 'labels')


def _read(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def real_examples(root=ROOT):
    """[(9xHxW input, label or None)] from every labelled clip, at training size."""
    from ballnet.synth import H, W, to_input
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        lp, vp = os.path.join(d, 'labels.json'), os.path.join(d, 'clip.mp4')
        if not (os.path.exists(lp) and os.path.exists(vp)):
            continue
        with open(lp) as f:
            labels = {int(k): v for k, v in json.load(f).get('frames', {}).items()}
        frames = _read(vp)
        if not frames:
            continue
        sh, sw = frames[0].shape[:2]
        sx, sy = W / sw, H / sh
        small = [cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in frames]
        for i, lab in labels.items():
            if not (1 <= i < len(small) - 1):
                continue
            x = to_input(small[i - 1:i + 2])
            out.append((x, None if lab is None else {'u': lab['u'] * sx, 'v': lab['v'] * sy, 'd': max(1.2, lab['d'] * (sx + sy) / 2)}))
    return out


def draft(video, name):
    """Run the engine on the clip and write its ball track as draft labels."""
    from clip import analyse_clip, read_clip
    d = os.path.join(ROOT, name)
    os.makedirs(d, exist_ok=True)
    shutil.copy(video, os.path.join(d, 'clip.mp4'))
    res = analyse_clip(os.path.join(d, 'clip.mp4'))
    clip = read_clip(os.path.join(d, 'clip.mp4'))
    times = clip['times'] if clip else []
    frames = {}
    for p in (res.get('points') or []) if res.get('ok') else []:
        i = min(range(len(times)), key=lambda k: abs(times[k] - p['t']))
        frames[str(i)] = {'u': round(p['u'], 1), 'v': round(p['v'], 1), 'd': round(p['d'], 1)}
    with open(os.path.join(d, 'labels.json'), 'w') as f:
        json.dump({'source': os.path.basename(video), 'draft': True, 'frames': frames}, f, indent=1)
    print(f'{name}: {len(frames)} draft ball positions from the engine ({res.get("detector")}). Check them with: sheet {name}')


def sheet(name, out=None, cols=6):
    """Crops around every labelled ball with a cross on it, numbered by frame."""
    d = os.path.join(ROOT, name)
    with open(os.path.join(d, 'labels.json')) as f:
        labels = json.load(f)['frames']
    frames = _read(os.path.join(d, 'clip.mp4'))
    tiles = []
    for k, lab in sorted(labels.items(), key=lambda kv: int(kv[0])):
        f = frames[int(k)]
        if lab is None:
            t = cv2.resize(f, (160, 160))
        else:
            u, v = int(lab['u']), int(lab['v'])
            pad = 60
            crop = cv2.copyMakeBorder(f, pad, pad, pad, pad, cv2.BORDER_CONSTANT)[v:v + 2 * pad, u:u + 2 * pad]
            t = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_NEAREST)
            cv2.drawMarker(t, (80, 80), (0, 255, 255), cv2.MARKER_CROSS, 18, 1)
        cv2.putText(t, k, (4, 16), 0, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    if not tiles:
        print('no labels')
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = out or os.path.join(d, 'sheet.jpg')
    cv2.imwrite(out, img)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('draft')
    a1.add_argument('video')
    a1.add_argument('--name', required=True)
    a2 = sub.add_parser('sheet')
    a2.add_argument('name')
    a = ap.parse_args()
    draft(a.video, a.name) if a.cmd == 'draft' else sheet(a.name)


if __name__ == '__main__':
    main()
