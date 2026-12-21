"""Run the real-clip corpus and assert the no-fabrication contract.

This is the release gate for video analysis. It does not claim accuracy: there
are no ground-truth labels for uploaded clips. It proves the invariants that
make the result trustworthy — evidence is labelled, weak evidence is held, a
genuine engine diagnosis is never replaced by a browser fallback, and the
camera end chosen by the operator is never silently flipped.

Usage (from service/):
    python3 validate_corpus.py --out ../corpus_report.json
    python3 validate_corpus.py IMG_3339 IMG_3353 --replay-web
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from clip import analyse_clip
from config import vision_config
from shot_model import predict_video
from yolo import make_assist, make_detector

DEFAULT_VIDEO_DIR = os.path.expanduser('~/Desktop/test-video')
FORBIDDEN_TEXT = (
    'Python engine failed, browser scan used',
    'Browser tracking samples fewer frames.',
)
REFUSAL_PREFIX = 'Batter detection unreliable'


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float('inf')


def _text(value) -> str:
    return str(value or '')


def _warnings_text(result: dict) -> str:
    return ' '.join(
        _text((w or {}).get('label')) + ' ' + _text((w or {}).get('detail'))
        for w in (result.get('warnings') or [])
    )


def check_service(payload: dict) -> list:
    """Return invariant failures for one real service payload."""
    result = payload.get('analyse') or {}
    players = result.get('players') or {}
    q = result.get('quality') or {}
    pick = players.get('batterPick') or {}
    failures = []

    if not q:
        failures.append('service result has no quality contract')
    else:
        if q.get('accuracyClaim') is not False:
            failures.append('quality block makes an accuracy claim')
        if q.get('status') not in {'measured', 'held', 'unavailable', 'failed'}:
            failures.append(f"unknown quality status: {q.get('status')}")

    blob = _text(result.get('reason')) + ' ' + _warnings_text(result)
    for bad in FORBIDDEN_TEXT:
        if bad in blob:
            failures.append(f'fallback text leaked into a real service result: {bad}')

    if pick.get('cameraEnd') not in (None, 'bowler'):
        failures.append(f"camera end silently changed to {pick.get('cameraEnd')}")

    if result.get('ok'):
        if not players.get('batter'):
            failures.append('ok result has no verified batter')
        if players.get('ballReachedBatter') is False and not _finite((players.get('contact') or {}).get('t')):
            failures.append('ok result says the ball never reached the batter but still reports a delivery')
        if result.get('held'):
            failures.append('result is both ok and held')
        if len(result.get('points') or []) < 4:
            failures.append('ok result has fewer than four ball points')
        if 'Range too long' in blob:
            failures.append('a long range was logged as one delivery')
    elif _text(result.get('reason')).startswith(REFUSAL_PREFIX):
        if players.get('batter'):
            failures.append('refused result still names a batter')

    plaus = result.get('plausibility') or {}
    if plaus.get('speedCarryUnavailable') and (_finite(result.get('carry')) or _finite(result.get('exitSpeed'))):
        failures.append('speed/carry marked unavailable but a numeric value is still present')

    model = payload.get('shot') or {}
    if model.get('ok') and not model.get('verifiedOnThisCamera'):
        # This is expected: the shipped model is unverified on phone clips. It is
        # only a failure if the payload hides that fact from downstream callers.
        if 'unverified' not in json.dumps(model).lower() and 'estimate' not in json.dumps(model).lower():
            failures.append('model-only output is not marked unverified')
    return failures


def check_web(payload: dict, node: str, harness: str, timeout: int) -> tuple:
    """Replay the payload through the browser pipeline and check its contract."""
    tmp = tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False, encoding='utf-8')
    try:
        with tmp as fh:
            json.dump(payload, fh, default=str)
        proc = subprocess.run(
            [node, harness, tmp.name], capture_output=True, text=True, timeout=timeout,
        )
        out = (proc.stdout or '') + (proc.stderr or '')
        failures = []
        for bad in FORBIDDEN_TEXT:
            if bad in out:
                failures.append(f'web replay used forbidden fallback text: {bad}')
        m = re.search(r'^web ok: (true|false)', out, re.MULTILINE)
        web_ok = bool(m and m.group(1) == 'true')
        service_ok = bool(payload.get('analyse', {}).get('ok'))
        reason = _text(payload.get('analyse', {}).get('reason'))
        if service_ok is False and reason and web_ok:
            failures.append('web promoted a refused service result to a delivery')
        if proc.returncode not in (0, 1):
            failures.append(f'web replay exited {proc.returncode}')
        return {'ok': web_ok, 'failures': failures, 'output': out[-4000:]}
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('videos', nargs='*', help='basename filter, e.g. IMG_3353')
    parser.add_argument('--dir', default=DEFAULT_VIDEO_DIR, help='folder containing source clips')
    parser.add_argument('--out', default='../corpus_report.json', help='JSON report path')
    parser.add_argument('--skip-model', action='store_true', help='skip the shot classifier for a faster pass')
    parser.add_argument('--replay-web', action='store_true', help='also replay each payload through the web pipeline')
    parser.add_argument('--node', default='node', help='node executable for web replay')
    parser.add_argument('--timeout', type=int, default=180, help='seconds allowed per web replay')
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dir, '*.MOV')))
    if args.videos:
        paths = [p for p in paths if any(name in os.path.basename(p) for name in args.videos)]
    if not paths:
        parser.error(f'no .MOV clips matched in {args.dir}')

    harness = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'web', 'tests', 'diag_e2e.mjs'))
    detector, assist = make_detector(), make_assist()
    rows = []
    all_failures = []
    for path in paths:
        analyse = analyse_clip(path, detector, assist, camera_end='bowler')
        shot = {'ok': False, 'reason': 'shot model skipped'} if args.skip_model else predict_video(path)
        item = {'video': os.path.basename(path), 'analyse': analyse, 'shot': shot}
        failures = check_service(item)
        web = None
        if args.replay_web:
            web = check_web(item, args.node, harness, args.timeout)
            failures.extend(web['failures'])
        status = (analyse.get('quality') or {}).get('status')
        rows.append({
            'video': item['video'],
            'serviceOk': bool(analyse.get('ok')),
            'webOk': web['ok'] if web else None,
            'points': len(analyse.get('points') or []),
            'quality': status,
            'confidence': (analyse.get('quality') or {}).get('confidence'),
            'modelLabel': shot.get('label'),
            'modelConfidence': shot.get('confidence'),
            'failures': failures,
            'limitations': (analyse.get('quality') or {}).get('limitations') or [],
        })
        for failure in failures:
            all_failures.append(f"{item['video']}: {failure}")
        print(f"{item['video']} ok={analyse.get('ok')} quality={status} failures={len(failures)}", flush=True)

    report = {
        'generatedAt': datetime.now(timezone.utc).isoformat(),
        'config': vars(vision_config()),
        'summary': {
            'clips': len(rows),
            'serviceOk': sum(1 for r in rows if r['serviceOk']),
            'webOk': sum(1 for r in rows if r['webOk']),
            'failures': len(all_failures),
            'passed': not all_failures,
        },
        'clips': rows,
        'failures': all_failures,
        'note': 'This checks evidence contracts, not prediction accuracy; no ground-truth labels are available.',
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f'report: {out}')
    print(f"clips: {len(rows)} · failures: {len(all_failures)}")
    for failure in all_failures:
        print(f'FAIL {failure}')
    return 0 if not all_failures else 1


if __name__ == '__main__':
    sys.exit(main())
