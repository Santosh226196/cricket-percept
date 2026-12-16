"""Training data for BallNet: real cricket footage with a ball drawn in.

Backgrounds are real frames (grounds, players, nets, shadows, camera noise),
taken as windows of 5 consecutive frames. A ball is drawn into 3 of them along
a moving path: red, white, tennis or pink; 1.5-20 px; still to very fast with
motion blur; sometimes hidden in the middle frame; sometimes absent. The label
is exact, so thousands of examples cost nothing. Real labelled clips
(labels.py) are mixed in once they exist.

    python -m ballnet.synth extract VIDEO... --out ballnet/data/bg
"""
import argparse
import os
import random

import cv2
import numpy as np

W, H = 512, 288                      # training input size (16:9)
WIN = 5                              # frames per background window

COLOURS = {                          # BGR centre, jitter
    'red': ((40, 35, 165), 30),
    'white': ((235, 235, 235), 20),
    'tennis': ((60, 225, 205), 30),
    'pink': ((170, 110, 235), 25),
}


def extract(videos, out, per_clip=120, seed=0):
    """Save `per_clip` windows of WIN consecutive frames from each video."""
    rng = random.Random(seed)
    for path in videos:
        name = os.path.splitext(os.path.basename(path))[0]
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
        cap.release()
        # Skip fades at the start and end.
        frames = [f for f in frames if f.mean() > 25]
        if len(frames) < WIN + 1:
            continue
        starts = sorted(rng.sample(range(len(frames) - WIN), min(per_clip, len(frames) - WIN)))
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        for k, s in enumerate(starts):
            for j in range(WIN):
                cv2.imwrite(os.path.join(d, f'{k:04d}_{j}.jpg'), frames[s + j], [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(name, len(frames), 'frames ->', len(starts), 'windows')


def windows(root, clips=None):
    """[(clip, [5 paths])] for the clips named (all when None)."""
    out = []
    for c in sorted(os.listdir(root)):
        if clips is not None and c not in clips:
            continue
        d = os.path.join(root, c)
        ks = sorted({f.split('_')[0] for f in os.listdir(d) if f.endswith('.jpg')})
        out += [(c, [os.path.join(d, f'{k}_{j}.jpg') for j in range(WIN)]) for k in ks]
    return out


def draw_ball(img, c0, c1, d, colour, rng):
    """Draw a ball moving from c0 to c1 during the exposure (motion blur), with
    shading, anti-aliased at 4x. Light spreads over the streak: a long streak
    is fainter, as on a real sensor."""
    ss = 4
    r = d / 2
    pad = int(r + 3)
    x0 = int(min(c0[0], c1[0]) - pad)
    y0 = int(min(c0[1], c1[1]) - pad)
    x1 = int(max(c0[0], c1[0]) + pad + 1)
    y1 = int(max(c0[1], c1[1]) + pad + 1)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    if X1 <= X0 or Y1 <= Y0:
        return
    hh, ww = (Y1 - Y0) * ss, (X1 - X0) * ss
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    xx = (xx + 0.5) / ss + X0
    yy = (yy + 0.5) / ss + Y0
    # Distance from each pixel to the streak segment.
    ax, ay = c0
    bx, by = c1
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    tt = np.clip(((xx - ax) * vx + (yy - ay) * vy) / L2, 0, 1) if L2 > 1e-6 else np.zeros_like(xx)
    px, py = ax + tt * vx, ay + tt * vy
    dist = np.hypot(xx - px, yy - py)
    inside = (dist <= r).astype(np.float32)
    alpha = cv2.resize(inside, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
    streak = np.sqrt(L2)
    alpha *= min(1.0, (d + 0.5) / (d + streak)) ** 0.7
    alpha *= rng.uniform(0.75, 1.0)
    # Shading: lit from above, darker underneath.
    base, jit = COLOURS[colour]
    col = np.array([np.clip(b + rng.uniform(-jit, jit), 0, 255) for b in base], np.float32)
    shade = 1.0 + 0.25 * (-(yy[::ss, ::ss] - (ay + by) / 2) / max(r, 1))
    shade = np.clip(shade, 0.7, 1.25)[:alpha.shape[0], :alpha.shape[1], None]
    patch = img[Y0:Y1, X0:X1].astype(np.float32)
    a = alpha[..., None]
    img[Y0:Y1, X0:X1] = np.clip(patch * (1 - a) + np.clip(col * shade, 0, 255) * a, 0, 255).astype(np.uint8)


def sample(paths, rng, p_empty=0.2, p_hidden=0.07, crop=None):
    """One training example: (9xHxW float32 input, label dict or None, frames).
    crop=(w, h): a window of that size, holding the ball 85% of the time."""
    stride = rng.choice([1, 1, 2])                    # 2 = a clip at half the frame rate
    idx = [0, stride, 2 * stride]
    frames = [cv2.imread(paths[i]) for i in idx]
    if rng.random() < 0.5:
        frames = [f[:, ::-1].copy() for f in frames]
    label = None
    if rng.random() >= p_empty:
        d = float(np.exp(rng.uniform(np.log(1.5), np.log(20))))
        speed = rng.choice([rng.uniform(0, 4), rng.uniform(3, 20), rng.uniform(15, 45)]) * stride
        ang = rng.uniform(0, 2 * np.pi)
        v = np.array([np.cos(ang), np.sin(ang) * 0.6]) * speed
        g = np.array([0.0, rng.uniform(-1.5, 1.5)])            # curve: gravity, bounce
        c = np.array([rng.uniform(8, W - 8), rng.uniform(8, H - 8)])
        exposure = rng.uniform(0.0, 0.8)
        colour = rng.choice(['red', 'red', 'white', 'white', 'tennis', 'pink'])
        grow = rng.uniform(0.85, 1.15)
        hidden = rng.random() < p_hidden
        for j, k in enumerate((-1, 0, 1)):
            pos = c + v * k + g * k * k
            dj = max(1.2, d * grow ** k)
            if k == 0 and hidden:
                continue
            half = v * exposure / 2
            draw_ball(frames[j], pos - half, pos + half, dj, colour, rng)
        if not hidden:
            label = {'u': float(c[0]), 'v': float(c[1]), 'd': d}
    if crop:
        cw, ch = crop
        if label and rng.random() < 0.85:
            x0 = int(np.clip(label['u'] - rng.uniform(8, cw - 8), 0, W - cw))
            y0 = int(np.clip(label['v'] - rng.uniform(8, ch - 8), 0, H - ch))
        else:
            x0, y0 = rng.randint(0, W - cw), rng.randint(0, H - ch)
        frames = [f[y0:y0 + ch, x0:x0 + cw] for f in frames]
        if label:
            u, v = label['u'] - x0, label['v'] - y0
            label = {**label, 'u': u, 'v': v} if (0 <= u < cw and 0 <= v < ch) else None
    # Camera: noise, softness, compression.
    out = []
    q = rng.randint(45, 95)
    blur = rng.random() < 0.3
    noise = rng.uniform(0, 6)
    gain = rng.uniform(0.8, 1.2)
    for f in frames:
        f = f.astype(np.float32) * gain
        if noise:
            f += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, noise, f.shape)
        f = np.clip(f, 0, 255).astype(np.uint8)
        if blur:
            f = cv2.GaussianBlur(f, (3, 3), 0.6)
        ok, enc = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, q])
        out.append(cv2.imdecode(enc, cv2.IMREAD_COLOR))
    return to_input(out), label, out


def to_input(frames):
    """3 BGR frames (same size) -> (9, H, W) float32 in 0-1, RGB order."""
    return np.concatenate([f[..., ::-1].transpose(2, 0, 1) for f in frames], 0).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('videos', nargs='+')
    e.add_argument('--out', required=True)
    e.add_argument('--per-clip', type=int, default=120)
    s = sub.add_parser('preview')
    s.add_argument('--bg', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'extract':
        extract(a.videos, a.out, a.per_clip)
    else:
        rng = random.Random(1)
        ws = windows(a.bg)
        tiles = []
        for _ in range(12):
            _, lab, frames = sample(rng.choice(ws)[1], rng, p_empty=0)
            f = frames[1].copy()
            if lab:
                cv2.circle(f, (int(lab['u']), int(lab['v'])), int(lab['d'] + 8), (0, 255, 255), 1)
                x0, y0 = int(max(0, lab['u'] - 32)), int(max(0, lab['v'] - 32))
                crop = cv2.resize(frames[1][y0:y0 + 64, x0:x0 + 64], (128, 128), interpolation=cv2.INTER_NEAREST)
                f[0:crop.shape[0], 0:crop.shape[1]] = crop
            tiles.append(cv2.resize(f, (384, 216)))
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, 12, 3)]
        cv2.imwrite(a.out, np.vstack(rows))


if __name__ == '__main__':
    main()
