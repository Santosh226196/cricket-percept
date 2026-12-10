"""Train BallNet, compare it with the current colour/motion detector, export ONNX.

    .venv-train/bin/python -m ballnet.train --bg ballnet/data/bg --out ballnet/models/ballnet.onnx

Validation uses grounds the model never trains on (--val clips), so the score
says how it does on a new ground, not how well it remembers these ones.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from ballnet.model import STRIDE, BallNet
from ballnet.synth import H, W, sample, to_input, windows
from ballnet.labels import real_examples

VAL_CLIPS = ('ef053', 'nm092', 'bh095')
HIT_PX = 4.0          # a detection within 4 input px of the ball counts


CROP = (256, 144)


def target(label, h=CROP[1] // STRIDE, w=CROP[0] // STRIDE):
    """Gaussian heatmap at the ball (output pixels) + log-size target."""
    hm = np.zeros((h, w), np.float32)
    sz = np.zeros((h, w), np.float32)
    if label is None:
        return hm, sz
    cu, cv = label['u'] / STRIDE, label['v'] / STRIDE
    sig = max(0.8, label['d'] / STRIDE / 3)
    x0, x1 = max(0, int(cu - 4 * sig)), min(w, int(cu + 4 * sig) + 2)
    y0, y1 = max(0, int(cv - 4 * sig)), min(h, int(cv + 4 * sig) + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    hm[y0:y1, x0:x1] = np.exp(-((xx + 0.5 - cu) ** 2 + (yy + 0.5 - cv) ** 2) / (2 * sig * sig))
    sz[y0:y1, x0:x1] = math.log(label['d'])
    return hm, sz


class Synth(IterableDataset):
    def __init__(self, wins, real=None, seed=0):
        self.wins, self.real, self.seed = wins, real or [], seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 7919 + int(time.time()))
        while True:
            if self.real and rng.random() < 0.3:
                x, lab = rng.choice(self.real)
                x, lab = crop_real(x, lab, rng)
            else:
                x, lab, _ = sample(rng.choice(self.wins)[1], rng, crop=CROP)
            hm, sz = target(lab)
            yield torch.from_numpy(x), torch.from_numpy(hm), torch.from_numpy(sz)


def crop_real(x, lab, rng):
    """A training crop of a real labelled frame (ball inside when there is one)."""
    cw, ch = CROP
    _, h, w = x.shape
    if lab:
        x0 = int(np.clip(lab['u'] - rng.uniform(8, cw - 8), 0, w - cw))
        y0 = int(np.clip(lab['v'] - rng.uniform(8, ch - 8), 0, h - ch))
    else:
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    lab = {**lab, 'u': lab['u'] - x0, 'v': lab['v'] - y0} if lab else None
    return np.ascontiguousarray(x[:, y0:y0 + ch, x0:x0 + cw]), lab


def focal(logit, hm, alpha=2, beta=4):
    """CenterNet focal loss: the ball pixel is rare; most pixels are easy 'no'."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = hm.ge(0.99).float()
    neg = 1 - pos
    pl = -torch.log(p) * (1 - p) ** alpha * pos
    nl = -torch.log(1 - p) * p ** alpha * (1 - hm) ** beta * neg
    n = pos.sum().clamp(min=1)
    return (pl.sum() + nl.sum()) / n


def peaks(prob, thr=0.3, k=3):
    """Local maxima above thr -> [(u, v, score)] in INPUT pixels, sub-pixel."""
    out = []
    h, w = prob.shape
    p = prob.copy()
    for _ in range(k):
        i = int(p.argmax())
        y, x = divmod(i, w)
        s = float(p[y, x])
        if s < thr:
            break
        y0, y1, x0, x1 = max(0, y - 1), min(h, y + 2), max(0, x - 1), min(w, x + 2)
        patch = prob[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cu = float((patch * (xx + 0.5)).sum() / patch.sum())
        cv = float((patch * (yy + 0.5)).sum() / patch.sum())
        out.append((cu * STRIDE, cv * STRIDE, s))
        p[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = 0
    return out


def make_val(wins, n, seed=123):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        _, lab, frames = sample(rng.choice(wins)[1], rng)
        out.append((None, lab, frames))          # frames only (uint8): 600 float inputs would be 3 GB
    return out


def score(found, val):
    """found[i] = [(u, v, score)]. Recall on balls, false alarms per frame."""
    hits = balls = fa = 0
    by_size = {}
    for f, (_, lab, _) in zip(found, val):
        near = [q for q in f if lab and math.hypot(q[0] - lab['u'], q[1] - lab['v']) <= max(HIT_PX, lab['d'])]
        fa += len(f) - (1 if near else 0)
        if lab:
            balls += 1
            hits += bool(near)
            b = 'tiny <3px' if lab['d'] < 3 else 'small 3-6px' if lab['d'] < 6 else 'large 6px+'
            t = by_size.setdefault(b, [0, 0])
            t[0] += bool(near)
            t[1] += 1
    return {'recall': hits / max(1, balls), 'falsePerFrame': fa / len(val),
            'bySize': {k: round(v[0] / v[1], 3) for k, v in sorted(by_size.items())}}


def baseline(val):
    """The engine's current detectors on the same frames: colour blobs, else
    motion blobs (as clip.py does). Every candidate counts as a detection."""
    import cv2
    from detect import candidates, colour_candidates
    found = []
    for _, _, fr in val:
        g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fr]
        c = colour_candidates(g[0], fr[1], g[1], g[2])
        if not c:
            c = candidates(g[0], g[1], g[2])
        found.append([(q['u'], q['v'], 1.0) for q in c])
    return score(found, val)


@torch.no_grad()
def evaluate(model, val, dev, thr=0.3):
    model.eval()
    found, size_err = [], []
    for i in range(0, len(val), 16):
        xb = torch.from_numpy(np.stack([to_input(v[2]) for v in val[i:i + 16]])).to(dev)
        out = model(xb).cpu().numpy()
        for o, (_, lab, _) in zip(out, val[i:i + 16]):
            prob = 1 / (1 + np.exp(-o[0]))
            pk = peaks(prob, thr)
            found.append(pk)
            if lab and pk and math.hypot(pk[0][0] - lab['u'], pk[0][1] - lab['v']) <= max(HIT_PX, lab['d']):
                y, x = int(pk[0][1] / STRIDE), int(pk[0][0] / STRIDE)
                size_err.append(abs(math.exp(o[1][min(y, o.shape[1] - 1), min(x, o.shape[2] - 1)]) - lab['d']) / lab['d'])
    model.train()
    s = score(found, val)
    s['sizeErrMedian'] = float(np.median(size_err)) if size_err else None
    return s


def export(model, path):
    model = model.cpu().eval()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    x = torch.zeros(1, 9, H, W)
    torch.onnx.export(model, x, path, input_names=['frames'], output_names=['heat'], opset_version=13,
                      dynamic_axes={'frames': {2: 'h', 3: 'w'}, 'heat': {2: 'h2', 3: 'w2'}}, dynamo=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bg', required=True)
    ap.add_argument('--labels', default='ballnet/data/labels', help='real labelled clips (labels.py)')
    ap.add_argument('--out', default='ballnet/models/ballnet.onnx')
    ap.add_argument('--minutes', type=float, default=20)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--val', default=','.join(VAL_CLIPS))
    ap.add_argument('--resume', default='')
    ap.add_argument('--eval-every', type=int, default=250)
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    val_clips = set(a.val.split(','))
    all_w = windows(a.bg)
    train_w = [w for w in all_w if w[0] not in val_clips]
    val_w = [w for w in all_w if w[0] in val_clips]
    real = real_examples(a.labels)
    print(f'train windows {len(train_w)}, val windows {len(val_w)}, real labelled frames {len(real)}, device {dev}')
    val = make_val(val_w, 600)
    base = baseline(val)
    print('current detector:', json.dumps(base))

    model = BallNet().to(dev)
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    dl = DataLoader(Synth(train_w, real), batch_size=a.batch, num_workers=5, persistent_workers=True)
    t0, step, best = time.time(), 0, None
    ckpt = os.path.splitext(a.out)[0] + '.pt'
    total = a.minutes * 60
    for x, hm, sz in dl:
        frac = (time.time() - t0) / total
        if frac >= 1:
            break
        for g in opt.param_groups:
            g['lr'] = 2e-3 * 0.5 * (1 + math.cos(math.pi * min(1, frac)))
        x, hm, sz = x.to(dev), hm.to(dev), sz.to(dev)
        out = model(x)
        lh = focal(out[:, 0], hm)
        m = hm.gt(0.5).float()
        ls = (torch.abs(out[:, 1] - sz) * m).sum() / m.sum().clamp(min=1)
        loss = lh + 0.5 * ls
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % a.eval_every == 0:
            s = evaluate(model, val, dev)
            print(f'{(time.time() - t0) / 60:5.1f} min step {step} loss {loss.item():.3f} '
                  f'recall {s["recall"]:.3f} false/frame {s["falsePerFrame"]:.3f} {s["bySize"]} size err {s["sizeErrMedian"]}', flush=True)
            key = s['recall'] - 0.5 * s['falsePerFrame']
            if best is None or key > best[0]:
                best = (key, s)
                os.makedirs(os.path.dirname(ckpt) or '.', exist_ok=True)
                torch.save(model.state_dict(), ckpt)
    if best is None:
        torch.save(model.state_dict(), ckpt)
    print(f'{step} steps, {step / max(1e-6, time.time() - t0):.1f} steps/s')
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    final = evaluate(model, val, dev)
    export(model, a.out)
    report = {'current': base, 'ballnet': final, 'steps': step, 'minutes': round((time.time() - t0) / 60, 1),
              'valClips': sorted(val_clips), 'realFrames': len(real)}
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
