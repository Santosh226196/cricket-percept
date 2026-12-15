#!/usr/bin/env python3
"""Sweep a folder of reference videos through the clip engine.

For every video the script analyses a few short windows (the engine is built
for one delivery at a time) and prints what it could actually establish:
track length, batter pick, contact, held reason and warnings. It never invents
numbers; a held result is reported as held.

Usage:
  service/.venv/bin/python tests/video_sweep.py \
    --dir ~/Downloads/test-video --json /tmp/video_sweep.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "service"))

from clip import analyse_clip  # noqa: E402
from yolo import make_assist, make_detector  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def duration(path: Path) -> float:
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return float((p.stdout or "0").strip() or 0)
    except Exception:
        return 0.0


def windows_for(dur: float, win: float):
    if dur <= 0:
        return [(0.0, win)]
    if dur <= win + 1.0:
        return [(0.0, max(0.3, dur - 0.05))]
    if dur > 600:                     # very long file: do not seek far
        picks = [min(5.0, dur * 0.05), min(60.0, dur * 0.2)]
    else:
        picks = [max(0.0, dur * f) for f in (0.2, 0.5, 0.8)]
    out = []
    for s in picks:
        e = min(dur - 0.05, s + win)
        if e - s >= 1.0:
            out.append((round(s, 2), round(e, 2)))
    return out


def summarise(res):
    players = res.get("players") or {}
    bp = players.get("batterPick") or {}
    chosen = (bp.get("chosen") or {}).get("box")
    pts = res.get("points") or []
    track_s = (pts[-1]["t"] - pts[0]["t"]) if len(pts) > 1 else 0.0
    warn = [w.get("id") for w in (res.get("warnings") or [])]
    if res.get("ok"):
        state = "analysed"
    elif res.get("held") or (res.get("partialSwingOnly") and players.get("swingT") is not None):
        state = "held-swing-only" if players.get("swingT") is not None else "held"
    else:
        state = "held"
    return {
        "state": state, "ok": res.get("ok"), "held": res.get("held"),
        "reason": res.get("reason"),
        "points": len(pts), "trackSeconds": round(track_s, 2),
        "detector": res.get("detector"),
        "batter": players.get("batter"), "batterPick": chosen,
        "contact": players.get("contact"), "ballReachedBatter": players.get("ballReachedBatter"),
        "swingT": players.get("swingT"),
        "warnings": warn,
        "speedKmh": res.get("speedKmh"), "carryM": res.get("carryM"),
        "alternatives": [len(a) for a in (res.get("alternatives") or [])],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/Downloads/test-video"))
    ap.add_argument("--window", type=float, default=3.2)
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--match", default="", help="only files whose name contains this text")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    folder = Path(os.path.expanduser(args.dir))
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if args.match:
        videos = [p for p in videos if args.match.lower() in p.name.lower()]
    if args.max_videos:
        videos = videos[: args.max_videos]
    det, assist = make_detector(), make_assist()
    report = {}
    for path in videos:
        dur = duration(path)
        entry = {"duration": round(dur, 2), "windows": []}
        print(f"\n=== {path.name} ({dur:.1f}s) ===", flush=True)
        for s, e in windows_for(dur, args.window):
            t0 = time.perf_counter()
            try:
                res = analyse_clip(str(path), start_seconds=s, end_seconds=e,
                                   detector=det, assist=assist)
                row = summarise(res or {})
            except Exception as exc:  # noqa: BLE001 - a crash is a result too
                row = {"state": "crashed", "error": f"{type(exc).__name__}: {exc}"}
            row["window"] = [s, e]
            row["seconds"] = round(time.perf_counter() - t0, 2)
            entry["windows"].append(row)
            print(f"  {s:6.2f}-{e:6.2f}  {row.get('state'):<16} pts={row.get('points')} "
                  f"dur={row.get('trackSeconds')} batter={row.get('batterPick')} "
                  f"contact={bool((row.get('contact') or {}).get('t'))} took={row.get('seconds')}s "
                  f"reason={str(row.get('reason'))[:110]}", flush=True)
        report[path.name] = entry
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str))
        print(f"\nwrote {args.json}")
    states = {}
    for entry in report.values():
        for row in entry["windows"]:
            states[row.get("state")] = states.get(row.get("state"), 0) + 1
    print("\nSummary by window state:", states)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
