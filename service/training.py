"""Train the shot classifier on the user's own labelled clips. Local only.

How it works
------------
* A labelled clip window is turned into frozen EfficientNet-B0 features
  (shot_model.extract_features) and stored under training_data/samples/.
  No video is kept, no file is downloaded.
* Training fine-tunes only the BiGRU + attention head, starting from the
  shipped head, on CPU. The shipped checkpoint is never changed: the result is
  a separate file (models/shot-classifier-custom.pth) that the user can switch
  on or off.
* A held-out split scores the shipped head and the new head on the same clips,
  so the comparison shown to the user is measured, not claimed. With too few
  clips there is no held-out score, and the status says so.
"""
from __future__ import annotations

import json
import random
import threading
import time
import uuid
from pathlib import Path

import numpy as np

import shot_model
from shot_model import CLASSES, DISPLAY, CUSTOM_PATH, TRAINING_DIR

SAMPLES_DIR = TRAINING_DIR / "samples"
INDEX_FILE = TRAINING_DIR / "index.json"
MIN_SAMPLES = 6           # below this a run would only memorise
MIN_CLASSES = 2

_lock = threading.Lock()
_job = {"state": "idle"}


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _read_index():
    try:
        return json.loads(INDEX_FILE.read_text())
    except Exception:  # noqa: BLE001
        return []


def _write_index(items):
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    tmp = INDEX_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1))
    tmp.replace(INDEX_FILE)


def label_key(label):
    """Accept a class key ('cover') or its display name ('Cover drive')."""
    if label in CLASSES:
        return label
    for k, v in DISPLAY.items():
        if str(label).strip().lower() == v.lower():
            return k
    return None


def classes():
    return [{"key": k, "label": DISPLAY[k]} for k in CLASSES]


def list_samples():
    return _read_index()


def add_sample(video_path, label, start_seconds=0.0, end_seconds=None, name=None, source=None):
    key = label_key(label)
    if key is None:
        return {"ok": False, "reason": f"Unknown shot label: {label}. Use one of: {', '.join(DISPLAY.values())}."}
    try:
        feats, frames = shot_model.extract_features(video_path, start_seconds, end_seconds)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"Could not read the clip: {exc}"}
    if frames < 8:
        return {"ok": False, "reason": f"Only {frames} frames in that window; pick a longer section around the shot."}
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    sid = uuid.uuid4().hex[:12]
    np.save(SAMPLES_DIR / f"{sid}.npy", feats)
    item = {
        "id": sid, "label": key, "display": DISPLAY[key],
        "start": round(float(start_seconds or 0.0), 3),
        "end": None if end_seconds is None else round(float(end_seconds), 3),
        "frames": int(frames), "name": (name or "clip")[:120], "source": (source or "upload")[:40],
        "createdAt": _now(),
    }
    with _lock:
        items = _read_index()
        items.append(item)
        _write_index(items)
    return {"ok": True, "sample": item}


def delete_sample(sid):
    with _lock:
        items = _read_index()
        keep = [i for i in items if i.get("id") != sid]
        if len(keep) == len(items):
            return {"ok": False, "reason": "No such sample."}
        _write_index(keep)
    try:
        (SAMPLES_DIR / f"{sid}.npy").unlink()
    except OSError:
        pass
    return {"ok": True}


def _last_run():
    try:
        import torch
        ckpt = torch.load(CUSTOM_PATH, map_location="cpu", weights_only=True)
        return ckpt.get("meta")
    except Exception:  # noqa: BLE001
        return None


def status():
    items = _read_index()
    counts = {k: 0 for k in CLASSES}
    for i in items:
        if i.get("label") in counts:
            counts[i["label"]] += 1
    used = [k for k, n in counts.items() if n]
    ready = len(items) >= MIN_SAMPLES and len(used) >= MIN_CLASSES
    why = None
    if not ready:
        why = (f"Add at least {MIN_SAMPLES} labelled clips covering {MIN_CLASSES}+ shot types "
               f"(now {len(items)} clips, {len(used)} type{'s' if len(used) != 1 else ''}).")
    meta = _last_run() if CUSTOM_PATH.exists() else None
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:  # noqa: BLE001
            meta = None
    return {
        "ok": True,
        "samples": len(items),
        "counts": [{"key": k, "label": DISPLAY[k], "n": counts[k]} for k in CLASSES],
        "ready": ready, "notReadyReason": why,
        "job": dict(_job),
        "model": shot_model.info(),
        "lastRun": meta,
        "minSamples": MIN_SAMPLES,
    }


def _split(items, val_frac=0.2, seed=7):
    """Stratified hold-out: classes with 3+ clips give at least one to validation."""
    rnd = random.Random(seed)
    by = {}
    for i in items:
        by.setdefault(i["label"], []).append(i)
    train, val = [], []
    for lab, group in by.items():
        group = group[:]
        rnd.shuffle(group)
        k = int(round(len(group) * val_frac)) if len(group) >= 3 else 0
        k = max(1, k) if len(group) >= 3 else 0
        val += group[:k]
        train += group[k:]
    return train, val


def _load_x(items):
    return [np.load(SAMPLES_DIR / f"{i['id']}.npy").astype(np.float32) for i in items]


def _augment(x, rnd):
    """Temporal jitter + light feature noise: same shot, slightly different timing."""
    n = x.shape[0]
    keep = rnd.randint(int(n * 0.75), n)
    start = rnd.randint(0, n - keep)
    idx = np.linspace(start, start + keep - 1, n).round().astype(int)
    y = x[idx]
    return y + np.random.default_rng(rnd.randint(0, 1 << 30)).normal(0, 0.02 * (y.std() + 1e-6), y.shape).astype(np.float32)


def _accuracy(head, xs, ys):
    import torch
    if not xs:
        return None
    with torch.inference_mode():
        logits = head(torch.from_numpy(np.stack(xs)))
        pred = logits.argmax(1).numpy()
    return round(float((pred == np.array(ys)).mean()) * 100, 1)


def _run(epochs, lr):
    import copy
    import torch
    import torch.nn as nn
    try:
        items = _read_index()
        _job.update(state="running", phase="loading", epoch=0, epochs=epochs, startedAt=_now(), error=None)
        base = shot_model._load()
        if base is None:
            raise RuntimeError(shot_model.info().get("error") or "shot model unavailable")
        base_state = shot_model.base_head_state()
        head = copy.deepcopy(base.bigru).cpu()
        head.load_state_dict({k: v.cpu() for k, v in base_state.items()})
        base_head = copy.deepcopy(head).eval()

        train, val = _split(items)
        xtr, xva = _load_x(train), _load_x(val)
        ytr = [CLASSES.index(i["label"]) for i in train]
        yva = [CLASSES.index(i["label"]) for i in val]
        counts = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
        weights = np.where(counts > 0, counts.sum() / (len(np.nonzero(counts)[0]) * np.maximum(counts, 1)), 0.0)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        # Only the head trains; a small learning rate keeps what it already knew.
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
        rnd = random.Random(11)
        best = (-1.0, None, 0)
        history = []
        base_val = _accuracy(base_head, xva, yva)
        base_train = _accuracy(base_head, xtr, ytr)
        _job.update(phase="training")
        for ep in range(1, epochs + 1):
            head.train()
            order = list(range(len(xtr)))
            rnd.shuffle(order)
            total = 0.0
            for s in range(0, len(order), 8):
                b = order[s:s + 8]
                xb = torch.from_numpy(np.stack([_augment(xtr[i], rnd) for i in b]))
                yb = torch.tensor([ytr[i] for i in b])
                opt.zero_grad()
                loss = loss_fn(head(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(b)
            head.eval()
            tr_acc = _accuracy(head, xtr, ytr)
            va_acc = _accuracy(head, xva, yva)
            history.append({"epoch": ep, "loss": round(total / max(1, len(xtr)), 4), "trainAcc": tr_acc, "valAcc": va_acc})
            _job.update(epoch=ep, loss=history[-1]["loss"], trainAcc=tr_acc, valAcc=va_acc)
            score = va_acc if va_acc is not None else tr_acc
            if score is not None and score >= best[0]:
                best = (score, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep)
        head.load_state_dict(best[1])
        head.eval()
        meta = {
            "trainedAt": _now(), "epochs": epochs, "bestEpoch": best[2], "lr": lr,
            "trainClips": len(train), "valClips": len(val),
            "classes": sorted({DISPLAY[i["label"]] for i in items}),
            "baseValAcc": base_val, "customValAcc": _accuracy(head, xva, yva),
            "baseTrainAcc": base_train, "customTrainAcc": _accuracy(head, xtr, ytr),
            "history": history[-60:],
            "note": None if val else "Too few clips per shot type for a held-out score; accuracy shown is on the training clips only.",
        }
        CUSTOM_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CUSTOM_PATH.with_suffix(".tmp")
        torch.save({"bigru_state_dict": head.state_dict(), "meta": json.dumps(meta)}, tmp)
        tmp.replace(CUSTOM_PATH)
        if shot_model.active_head() == "custom":
            shot_model.set_head("custom")           # reload the new weights into the live model
        _job.update(state="done", phase="done", finishedAt=_now(), result=meta)
    except Exception as exc:  # noqa: BLE001
        _job.update(state="error", phase="error", error=str(exc), finishedAt=_now())


def start_training(epochs=25, lr=3e-4):
    st = status()
    if not st["ready"]:
        return {"ok": False, "reason": st["notReadyReason"]}
    with _lock:
        if _job.get("state") == "running":
            return {"ok": False, "reason": "A training run is already going."}
        _job.clear()
        _job.update(state="running", phase="queued", epoch=0, epochs=int(epochs))
    threading.Thread(target=_run, args=(int(epochs), float(lr)), daemon=True).start()
    return {"ok": True, "job": dict(_job)}


def job():
    return dict(_job)
