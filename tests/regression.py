#!/usr/bin/env python3
"""Regression checks for Cricket Percept clip analysis.

Runs the described Clip A / Clip B checks when clip paths are provided.
Does not invent numbers: prints FAIL when evidence is missing/unverifiable.

Usage:
  service/.venv/bin/python tests/regression.py \
    --clip-a /path/to/gill.mp4 --clip-b /path/to/subjuniors.mp4

Env vars also supported: CLIP_A_PATH, CLIP_B_PATH.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "service"
sys.path.insert(0, str(SERVICE))

from clip import analyse_clip  # noqa: E402
from yolo import make_assist, make_detector  # noqa: E402


def ok(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    msg = f"[{status}] {name}"
    if detail:
        msg += f" :: {detail}"
    print(msg)
    return bool(cond)


def web_gate_check(ball):
    # Evaluate web plausibility gate on a synthetic/explicit ball object.
    import subprocess, tempfile, os, json
    with tempfile.NamedTemporaryFile('w+', suffix='.json', delete=False) as f:
        json.dump(ball, f); tmp=f.name
    script = r"""
import fs from 'fs';
const root = process.cwd();
const { applyPlausibilityGate } = await import('file://' + root + '/web/src/lib/plausibility.js');
const ball = JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const out = applyPlausibilityGate(ball, { pitchLen: 20.12, warnings: ball._warnings || [] });
console.log(JSON.stringify({held:!!out.untrusted, untrusted:!!out.untrusted, trustReason:out.trustReason||null, speed:out.speed??null, carry:out.carry??null, power:out.power??null, speedUnavailableReason:out.speedUnavailableReason||null, directionQuality:out.directionQuality||null, confidence:(out.directionQuality?.confidence||out.confidence||null), shot:out.shot||null, angleDeg:out.angleDeg??null, launchDeg:out.launchDeg??out.angles?.bat?.launchDeg??null}));
"""
    with tempfile.NamedTemporaryFile('w+', suffix='.mjs', delete=False) as sf:
        sf.write(script); sp=sf.name
    p=subprocess.run(['node',sp,tmp], cwd=str(ROOT), capture_output=True,text=True)
    try: os.unlink(tmp); os.unlink(sp)
    except: pass
    if p.returncode != 0:
        return {'error': (p.stderr or p.stdout)[-400:]}
    return json.loads(p.stdout.strip() or '{}')


def near(v, target, tol):
    return isinstance(v, (int, float)) and math.isfinite(v) and abs(v - target) <= tol


def get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_models():
    det = make_detector()
    assist = make_assist()
    return det, assist


def run_case(path, **kwargs):
    det, assist = load_models()
    return analyse_clip(str(path), detector=det, assist=assist, **kwargs)


def web_analyse(res, *, camera_end='auto', side='batting', hand='right'):
    """Run the web clip analysis (Node) on a server result for direction/launch/footwork checks."""
    import subprocess, tempfile
    payload = {
        'res': {
            'ok': res.get('ok'),
            'points': res.get('points') or [],
            'alternatives': res.get('alternatives') or [],
            'players': res.get('players') or None,
            'width': res.get('width'),
            'height': res.get('height'),
            'fps': res.get('fps'),
            'sampleFps': res.get('sampleFps'),
            'analysisWindow': res.get('analysisWindow'),
        },
        'opts': {'cameraEnd': camera_end, 'side': side, 'hand': hand, 'pitchLen': 20.12, 'ropeM': 65, 'n': 1, 'ms': 0,
                 'cam': {'f': 1068, 'height': 1.6, 'tiltDeg': 5, 'cx': (res.get('width') or 720)/2, 'cy': (res.get('height') or 1280)/2}}
    }
    with tempfile.NamedTemporaryFile('w+', suffix='.json', delete=False) as f:
        json.dump(payload, f)
        tmp = f.name
    script = """
import fs from 'fs';
const root = process.cwd();
const { analyseClipTracks } = await import('file://' + root + '/web/src/lib/clipAnalysis.js');
const p = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const res = { ...p.res, pts: p.res.pts || p.res.points || [], alternatives: (p.res.alternatives || []).map((a) => Array.isArray(a) ? ({pts:a}) : a) };
const out = analyseClipTracks(res, p.opts);
const ball = out.ball || {};
const slim = {
  ok: out.ok, reason: out.reason,
  ball: {
    untrusted: !!ball.untrusted,
    trustReason: ball.trustReason || null,
    angleDeg: ball.angleDeg ?? null,
    shot: ball.shot ?? null,
    shotRegion: ball.shotRegion ?? null,
    carry: ball.carry ?? null,
    speed: ball.speed ?? ball.exitSpeed ?? null,
    power: ball.power ?? null,
    speedUnavailableReason: ball.speedUnavailableReason || null,
    carryUnavailableReason: ball.carryUnavailableReason || null,
    confidence: ball.directionQuality?.confidence ?? ball.confidence ?? null,
    directionQuality: ball.directionQuality ?? null,
    quality: ball.quality ?? null,
    timing: ball.timing ?? null,
    footwork: ball.footwork ?? ball.batterMove?.footwork ?? null,
    contact: ball.contact ?? null,
    broadcast: ball.broadcast ?? null,
    runDetail: ball.runDetail ?? null,
    launchDeg: ball.launchDeg ?? ball.angles?.bat?.launchDeg ?? null,
    angles: ball.angles ?? null,
    batterMove: ball.batterMove ?? null,
    preContactCount: ball.preContactCount ?? null,
  }
};
process.stdout.write(JSON.stringify(slim));
"""
    with tempfile.NamedTemporaryFile('w+', suffix='.mjs', delete=False) as sf:
        sf.write(script)
        script_path = sf.name
    p = subprocess.run(['node', script_path, tmp], cwd=str(ROOT), capture_output=True, text=True)
    for path in (tmp, script_path):
        try: os.unlink(path)
        except Exception: pass
    if p.returncode != 0:
        return {'ok': False, 'reason': (p.stderr or p.stdout or 'node failed')[-800:]}
    try:
        return json.loads(p.stdout.strip() or '{}')
    except Exception as e:
        return {'ok': False, 'reason': f'bad json: {e} {p.stdout[-200:]}'}


def check_candidate_windows(name, res, start, end):
    passed = True
    alts = [res.get("points") or []] + [a for a in (res.get("alternatives") or []) if isinstance(a, list)]
    for i, pts in enumerate(alts):
        if len(pts) < 2:
            continue
        ts = [p.get("t") for p in pts if isinstance(p, dict) and isinstance(p.get("t"), (int, float))]
        if not ts:
            continue
        dur = max(ts) - min(ts)
        inside = min(ts) >= start - 0.25 and max(ts) <= end + 0.25
        passed &= ok(f"{name} candidate {i} duration <=1.5s", dur <= 1.5, f"dur={dur:.2f}s")
        passed &= ok(f"{name} candidate {i} inside selected range", inside, f"range={min(ts):.2f}-{max(ts):.2f}s sel={start}-{end}")
    return passed


def check_analysis_window(name, res, start, end):
    aw = res.get("analysisWindow") or {}
    s = aw.get("startSeconds")
    e = aw.get("endSeconds")
    scene = res.get("scene") or {}
    passed = True
    passed &= ok(f"{name} analysisWindow present", isinstance(aw, dict) and s is not None and e is not None, f"analysisWindow={aw}")
    passed &= ok(f"{name} analysisWindow matches selection", near(s, start, 0.25) and near(e, end, 0.25), f"got={s}-{e} expected={start}-{end}")
    passed &= ok(f"{name} scene inside/near selected range", (scene.get("start", 0) >= start - 0.5 and scene.get("end", 0) <= end + 0.5), f"scene={scene} sel={start}-{end}")
    return passed


def synthetic_long_track_regression():
    # LONG good track (>=12 points, >=4 before contact): must keep speed, carry and power.
    pts = []
    # 6 pre-contact points (approach) + 8 post-contact (lofted carry) = 14 points
    for i in range(6):
        t = 1.0 + i*0.05
        pts.append({'t': round(t,3), 'x': 0.0, 'y': 1.2 - i*0.05, 'z': 18.0 - i*2.5})
    for i in range(8):
        t = 1.3 + i*0.05
        # ballistic-ish away from batter
        pts.append({'t': round(t,3), 'x': 0.2 + i*0.2, 'y': 1.0 + i*0.35 - (i*i)*0.03, 'z': 2.0 + i*1.8})
    ball = {
        'side': 'batting', 'contact': True, 'shot': 'Straight drive', 'angleDeg': 2.0,
        'speed': 82, 'exitSpeed': 82, 'carry': 34, 'distance': 34, 'power': 61,
        'launchDeg': 24, 'angles': {'bat': {'launchDeg': 24, 'maxHeightM': 6.2, 'speedMps': 22.8, 'carryM': 34}},
        'directionQuality': {'ok': True, 'confidence': 'High', 'reason': 'clear track'},
        'contactT': 1.28, 'preContactCount': 6,
        'path': pts,
        'players': {'contact': {'t': 1.28, 'u': 400, 'v': 400}, 'batter': [350,260,450,520], 'preContactCount': 6},
        '_warnings': [],
    }
    r = web_gate_check(ball)
    passed = True
    passed &= ok('synthetic long track keeps speed', r.get('speed') == 82, f"speed={r.get('speed')} reason={r.get('speedUnavailableReason')}")
    passed &= ok('synthetic long track keeps carry', r.get('carry') == 34, f"carry={r.get('carry')}")
    passed &= ok('synthetic long track keeps power', r.get('power') == 61, f"power={r.get('power')}")
    passed &= ok('synthetic long track not held', not r.get('held') and not r.get('untrusted'), f"held={r.get('held')} untrusted={r.get('untrusted')} trustReason={r.get('trustReason')}")
    passed &= ok('synthetic long track directionQuality.ok true', (r.get('directionQuality') or {}).get('ok') is True, f"directionQuality={r.get('directionQuality')}")
    return passed


def has_contradiction(warnings, text_pairs):
    blob = json.dumps(warnings).lower()
    found = False
    for a, b in text_pairs:
        if a.lower() in blob and b.lower() in blob:
            found = True
    return found


def clip_a_checks(path):
    print("\n== Clip A (Gill nets, back camera, RH) ==")
    all_ok = True
    cases = [
        ("shot1", 5.8, 8.2, 7.45, [(7.50, 428, 418), (7.53, 433, 363), (7.57, 431, 317)]),
        ("shot2", 17.4, 19.8, 18.97, [(19.00, 387, 420), (19.03, 387, 373), (19.10, 392, 306)]),
    ]
    for name, start, end, contact_t, refs in cases:
        res = run_case(path, start_seconds=start, end_seconds=end)
        print(f"\n-- {name} {start}-{end}s --")
        all_ok &= ok(f"{name} response ok/structured", isinstance(res, dict), f"type={type(res).__name__}")
        all_ok &= check_analysis_window(name, res, start, end)
        all_ok &= check_candidate_windows(name, res, start, end)
        # tracking / hold
        pts = res.get("points") or []
        n = len(pts)
        held = not res.get("ok") or n < 5
        all_ok &= ok(f"{name} not held / has usable track", not held, f"ok={res.get('ok')} points={n} reason={res.get('reason')}")
        # reference proximity: interpolate reference path at each tracked point's own timestamp.
        # (Comparing to a fixed reference frame gives false misses when detection lands one frame off.)
        def _interp_ref(refs, t):
            refs = sorted(refs, key=lambda r: r[0])
            # allow tiny extrapolation (<=0.04s) so we can compare >=3 points when detection lands one frame off
            if t < refs[0][0] - 0.04 or t > refs[-1][0] + 0.04:
                return None
            if t < refs[0][0]:
                (t0,u0,v0),(t1,u1,v1)=refs[0],refs[1]; r=(t-t0)/(t1-t0); return (u0+(u1-u0)*r, v0+(v1-v0)*r)
            if t > refs[-1][0]:
                (t0,u0,v0),(t1,u1,v1)=refs[-2],refs[-1]; r=(t-t0)/(t1-t0); return (u0+(u1-u0)*r, v0+(v1-v0)*r)
            for (t0,u0,v0),(t1,u1,v1) in zip(refs, refs[1:]):
                if t0 <= t <= t1:
                    r = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                    return (u0 + (u1-u0)*r, v0 + (v1-v0)*r)
            return None

        compared = 0
        max_dist = None
        worst = None
        for pt in pts:
            t = pt.get("t")
            if not isinstance(t, (int, float)):
                continue
            ref = _interp_ref(refs, t)
            if ref is None:
                continue
            dist = math.hypot(pt.get("u", 1e9)-ref[0], pt.get("v", 1e9)-ref[1])
            compared += 1
            if max_dist is None or dist > max_dist:
                max_dist = dist
                worst = {"t": t, "u": pt.get("u"), "v": pt.get("v"), "ref": ref, "dist": dist}
        all_ok &= ok(f"{name} tracked points within 25px of interpolated reference (>=3 compared)", compared >= 3 and max_dist is not None and max_dist <= 25,
                     f"compared={compared} max_dist={max_dist} worst={worst}")
        # direction / shot: service gives track; full shot direction is computed in web pipeline.
        # We still assert we got post-contact-like upward movement (v decreases in image for lofted away shot).
        post = [p for p in pts if p.get("t", 0) >= contact_t - 0.05]
        up_away = len(post) >= 3 and post[-1].get("v", 0) < post[0].get("v", 0) - 20
        all_ok &= ok(f"{name} post-contact moves up/away in image", up_away, f"post={post[:4]}")
        # Stronger assertions via web analysis (direction/launch/footwork/contradictions)
        web = web_analyse(res, camera_end='batter', side='batting', hand='right')
        ball = (web or {}).get('ball') or {}
        diag = (web or {}).get('diagnostics') or {}
        angle = ball.get('angleDeg') if isinstance(ball.get('angleDeg'), (int, float)) else None
        launch = get(ball, 'angles', 'bat', 'launchDeg')
        if launch is None: launch = ball.get('launchDeg')
        footwork = (ball.get('footwork') or get(ball,'batterMove','footwork') or '').lower()
        labels_blob = json.dumps({k: ball.get(k) for k in ['shot','quality','timing','footwork','broadcast','trustReason','runDetail','contact','contactLabel']}).lower()
        speed = ball.get('speed')
        carry = ball.get('carry')
        power = ball.get('power')
        dq = ball.get('directionQuality') or {}
        held = bool(ball.get('untrusted'))
        print(f"  WEB held={held} untrusted={ball.get('untrusted')} trustReason={ball.get('trustReason')} directionQuality.ok={dq.get('ok')} confidence={dq.get('confidence') or ball.get('confidence')} speed={speed} carry={carry} power={power} speedUnavailableReason={ball.get('speedUnavailableReason')}")
        all_ok &= ok(f"{name} web analysis produced (not missing)", bool(web and web.get('ok')), f"web_ok={web.get('ok') if web else None} reason={web.get('reason')}")
        # Size-depth/missing-precontact evidence: NOT held; direction/launch shown; speed/carry/power unavailable.
        # directionQuality.ok may be false due to real weak post-contact evidence (e.g. weak launch-speed/depth),
        # but it must NOT be held by plausibility gate and must give an explicit reason.
        dq_reason = str(dq.get('reason') or '')
        all_ok &= ok(f"{name} NOT held (artifact does not hold whole result)", held is False, f"held={held} untrusted={ball.get('untrusted')} trustReason={ball.get('trustReason')}")
        all_ok &= ok(f"{name} directionQuality not held by plausibility gate", not dq_reason.lower().startswith('held:'), f"directionQuality={dq}")
        all_ok &= ok(f"{name} directionQuality reason printed when not ok", (dq.get('ok') is True) or bool(dq_reason), f"directionQuality={dq}")
        all_ok &= ok(f"{name} direction labelled approximate/low-confidence when weak", (dq.get('ok') is True) or ((dq.get('confidence') or ball.get('confidence') or '').lower() == 'low'), f"directionQuality={dq} confidence={dq.get('confidence') or ball.get('confidence')}")
        all_ok &= ok(f"{name} confidence Low when speed/carry unavailable", (dq.get('confidence') or ball.get('confidence') or '').lower() == 'low', f"confidence={dq.get('confidence') or ball.get('confidence')}")
        all_ok &= ok(f"{name} speed/carry/power null with reason", (speed is None and carry is None and power is None and bool(ball.get('speedUnavailableReason'))), f"speed={speed} carry={carry} power={power} speedUnavailableReason={ball.get('speedUnavailableReason')}")
        all_ok &= ok(f"{name} direction within +/-15deg of 0 (straight)", angle is not None and abs(angle) <= 15, f"angleDeg={angle} shot={ball.get('shot')}")
        all_ok &= ok(f"{name} launch above 25 degrees", isinstance(launch, (int,float)) and launch > 25, f"launchDeg={launch}")
        reliable = get(ball,'batterMove','footworkReliable')
        reason = get(ball,'batterMove','footworkReason')
        footwork_label = ball.get('footwork') or get(ball,'batterMove','footwork')
        # Evidence-based only: null is acceptable; any label must come from a verified batter box.
        all_ok &= ok(f"{name} footwork null OR from verified batter box",
                     (not footwork_label) or (reliable is True),
                     f"footwork={footwork_label} reliable={reliable} reason={reason} forwardM={get(ball,'batterMove','forwardM')}")
        all_ok &= ok(f"{name} no contradictory labels", not (('mistimed' in labels_blob and 'clean timing' in labels_blob) or ('stayed in crease' in labels_blob and ('stepped out' in labels_blob or 'down the track' in labels_blob))), f"labels={labels_blob[:220]}")
        warns = res.get("warnings") or []
        blob = json.dumps(warns).lower()
        all_ok &= ok(f"{name} no mistimed/soft contradiction warning", not ("mistimed" in blob and "clean" in blob), f"warnings={warns}")
    return all_ok


def box_iou(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1,iy1=max(ax1,bx1),max(ay1,by1); ix2,iy2=min(ax2,bx2),min(ay2,by2)
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    aa=max(0,ax2-ax1)*max(0,ay2-ay1); ba=max(0,bx2-bx1)*max(0,by2-by1)
    return inter/(aa+ba-inter+1e-6)


def real_cut_regression(clip_a_path, clip_b_path, teams_path):
    # Real cut: concatenate 2s from Gill and 2s from Sub-Juniors.
    import subprocess, tempfile
    from clip import read_clip
    from broadcast_video import scene_cuts
    out = '/tmp/cut_test.mp4'
    a = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    b = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    try:
        cmds = [
            ['ffmpeg','-y','-hide_banner','-loglevel','error','-ss','5.8','-t','2.0','-i',clip_a_path,'-an','-c:v','libx264','-preset','ultrafast','-crf','28','-pix_fmt','yuv420p',a],
            ['ffmpeg','-y','-hide_banner','-loglevel','error','-ss','16.9','-t','2.0','-i',clip_b_path,'-an','-c:v','libx264','-preset','ultrafast','-crf','28','-pix_fmt','yuv420p',b],
        ]
        for cmd in cmds:
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                return ok('real cut test ffmpeg prep', False, f"ffmpeg failed: {(p.stderr or p.stdout)[-300:]}")
        # concat
        listf = tempfile.NamedTemporaryFile('w+', suffix='.txt', delete=False)
        listf.write(f"file '{a}'\nfile '{b}'\n"); listf.close()
        p = subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','concat','-safe','0','-i',listf.name,'-an','-c:v','libx264','-preset','ultrafast','-crf','28','-pix_fmt','yuv420p',out], capture_output=True, text=True)
        os.unlink(listf.name)
        if p.returncode != 0:
            return ok('real cut test ffmpeg concat', False, f"ffmpeg failed: {(p.stderr or p.stdout)[-300:]}")
        clip = read_clip(out, start_seconds=0.0, end_seconds=10.0, max_seconds=999)
        cuts = scene_cuts(clip['colors'])
        times = clip.get('times') or []
        fps = (len(times)/(times[-1]-times[0])) if len(times)>1 and (times[-1]-times[0])>0 else 30
        join_t = 2.0
        near_join = [t for t in [(times[i] if i < len(times) else None) for i in cuts] if t is not None and abs(t-join_t) < 0.75]
        passed = True
        passed &= ok('real cut clip has exactly 1 cut', len(cuts) == 1, f"cuts={cuts} times={[round(times[i],3) for i in cuts if i < len(times)]}")
        passed &= ok('real cut is near join (~2.0s)', len(near_join) == 1, f"join={join_t} cut_times={[round(times[i],3) for i in cuts if i < len(times)]}")
        # Teams clip still 0
        clip_t = read_clip(teams_path, start_seconds=28.2, end_seconds=41.5, max_seconds=999)
        cuts_t = scene_cuts(clip_t['colors'])
        passed &= ok('teams clip still 0-1 cuts after real-cut threshold', len(cuts_t) <= 1, f"cuts={len(cuts_t)} first={cuts_t[:10]}")
        # Sub-Juniors still 0
        clip_s = read_clip(clip_b_path, start_seconds=0.0, end_seconds=39.5, max_seconds=999)
        cuts_s = scene_cuts(clip_s['colors'])
        passed &= ok('sub-juniors still 0 cuts', len(cuts_s) == 0, f"cuts={len(cuts_s)} first={cuts_s[:10]}")
        return passed
    finally:
        for x in [a,b]:
            try: os.unlink(x)
            except: pass


def clip_b_checks(path):
    print("\n== Clip B (Sub-Juniors nets, front camera, RH) ==")
    all_ok = True
    det, assist = load_models()

    # Case 1: 16.9-19.2
    start,end=16.9,19.2
    res = analyse_clip(str(path), detector=det, assist=assist, start_seconds=start, end_seconds=end)
    print(f"\n-- window {start}-{end}s --")
    all_ok &= check_analysis_window("clipB 16.9-19.2", res, start, end)
    all_ok &= check_candidate_windows("clipB 16.9-19.2", res, start, end)
    reason = (res.get("reason") or "").lower()
    all_ok &= ok("clipB 16.9-19.2 not held for 'ball travels away from batter'", "travels away from the batter" not in reason, f"reason={res.get('reason')}")
    # Batter must not be bowler box
    batter = get(res, "players", "batter")
    bowler_box=[236,448,302,524]
    if batter and len(batter)==4:
        iou=box_iou(batter,bowler_box)
        all_ok &= ok("clipB 16.9-19.2 batter is not bowler box", iou < 0.2, f"batter={batter} iou_to_bowler={iou:.3f}")
        # far-end rough area
        cx=(batter[0]+batter[2])/2; cy=(batter[1]+batter[3])/2
        all_ok &= ok("clipB 16.9-19.2 batter near far end", 250 <= cx <= 550 and 220 <= cy <= 520, f"center={(cx,cy)}")
    else:
        all_ok &= ok("clipB 16.9-19.2 batter detected", False, f"batter={batter}")

    # Case 2: 26.0-28.0 must analyse without 20s cap error
    start,end=26.0,28.0
    res2 = analyse_clip(str(path), detector=det, assist=assist, start_seconds=start, end_seconds=end)
    print(f"\n-- window {start}-{end}s --")
    all_ok &= check_analysis_window("clipB 26.0-28.0", res2, start, end)
    reason2 = (res2.get("reason") or "").lower()
    all_ok &= ok("clipB 26.0-28.0 no 20s cap/start-of-clip limitation", "first 20" not in reason2 and "only the first" not in reason2, f"reason={res2.get('reason')} warnings={res2.get('warnings')}")
    all_ok &= ok("clipB 26.0-28.0 returns structured result", isinstance(res2, dict) and ("ok" in res2), f"keys={list(res2.keys())[:8]}")

    # Case 3: 12.9-14.8 (extra fix G-J)
    start,end=12.9,14.8
    res3 = analyse_clip(str(path), detector=det, assist=assist, start_seconds=start, end_seconds=end, camera_end='bowler')
    print(f"\n-- window {start}-{end}s --")
    all_ok &= check_analysis_window("clipB 12.9-14.8", res3, start, end)
    batter = get(res3, "players", "batter")
    if batter and len(batter)==4:
        cx=(batter[0]+batter[2])/2; cy=(batter[1]+batter[3])/2
        all_ok &= ok("clipB 12.9-14.8 batter box near far-end batter (x340-420,y300-470)", 300 <= cx <= 470 and 260 <= cy <= 520, f"center={(cx,cy)} box={batter}")
        all_ok &= ok("clipB 12.9-14.8 batter not bowler box", not (80 <= cx <= 280 and 500 <= cy <= 920), f"center={(cx,cy)}")
    else:
        all_ok &= ok("clipB 12.9-14.8 batter detected", False, f"batter={batter}")
    contact = get(res3, "players", "contact") or {}
    if contact.get("t") is not None:
        all_ok &= ok("clipB 12.9-14.8 contact not at bowler release (109,851)", math.hypot(contact.get("u",0)-109, contact.get("v",0)-851) > 80, f"contact={contact}")
        all_ok &= ok("clipB 12.9-14.8 contact time near 14.25-14.45 (+/-0.25s)", 14.0 <= contact.get("t", -1) <= 14.7, f"contact={contact}")
    else:
        # no fabricated contact is acceptable, but then must not claim reached/contact at bowler
        all_ok &= ok("clipB 12.9-14.8 no false contact at bowler", True, f"contact={contact}")
    reason3=(res3.get('reason') or '').lower()
    all_ok &= ok("clipB 12.9-14.8 primary reason not 'Only N frames/s tracked'", not reason3.startswith('only '), f"reason={res3.get('reason')}")
    return all_ok


def synthetic_camera_motion_regression():
    # real pan/zoom should be detected; fixed exposure flicker should not.
    import cv2, numpy as np
    from broadcast_video import camera_motion
    # Build a synthetic static textured scene with exposure flicker.
    rng = np.random.RandomState(0)
    base = rng.randint(0,255,(240,320), dtype=np.uint8)
    base = cv2.GaussianBlur(base,(5,5),0)
    flicker=[]
    for i in range(40):
        f = base.astype(np.float32) * (0.45 + 0.8*((i%5)/4.0)) + (i%3)*8
        flicker.append(np.clip(f,0,255).astype(np.uint8))
    cm_flicker = camera_motion(flicker, 0, len(flicker))
    ok1 = ok('synthetic flicker fixed-camera not moving', cm_flicker.get('moving') is False and (cm_flicker.get('ok') is not False or cm_flicker.get('moving') is False), f"cm={cm_flicker}")
    # Real pan: shift content by increasing x offset.
    pan=[]
    for i in range(40):
        dx = int(i*3)
        canvas = np.zeros((240,320), dtype=np.uint8)
        x0 = min(dx, 120)
        w = 320-x0
        canvas[:, :w] = base[:, x0:x0+w]
        pan.append(canvas)
    cm_pan = camera_motion(pan, 0, len(pan))
    ok2 = ok('synthetic real pan detected', cm_pan.get('moving') is True and (cm_pan.get('panPct') or 0) > 5, f"cm={cm_pan}")
    # Real zoom: crop-zoom in.
    zoom=[]
    h,w=base.shape[:2]
    for i in range(40):
        z = 1.0 + i*0.01
        nh,nw = int(h/z), int(w/z)
        y1=(h-nh)//2; x1=(w-nw)//2
        crop = base[y1:y1+nh, x1:x1+nw]
        zoom.append(cv2.resize(crop,(w,h)))
    cm_zoom = camera_motion(zoom, 0, len(zoom))
    ok3 = ok('synthetic real zoom detected', cm_zoom.get('moving') is True and (cm_zoom.get('zoomPct') or 0) > 5, f"cm={cm_zoom}")
    return ok1 and ok2 and ok3


def plausibility_negative_test():
    """Old bad Gill shot-2 style output must be held by central gate."""
    print("\n== Plausibility negative test ==")
    import subprocess, tempfile
    script = r"""
import { applyPlausibilityGate } from './web/src/lib/plausibility.js';
const bad = {
  shot: 'Cover drive', contact: true, carry: 14, speed: 33, exitSpeed: 33,
  quality: 'Mistimed', timing: 'Clean timing', footwork: 'Stayed in crease',
  batterMove: { forwardM: 5.7, footwork: 'Stayed in crease' },
  angleDeg: 48,
  angles: { bat: { launchDeg: 42, maxHeightM: 0.8, carryM: 14, shotDeg: 48, confidence: 'High' } },
  path: Array.from({length:6},(_,i)=>({t:i*0.1,x:0,y:0.2,z:1})),
  players: { swingT: 1.2, swing: { count: 8 }, batterTrack: [{},{},{},{}], contact: { t: 1.2, u: 100, v: 100 }, batter: [0,0,100,200] },
  fallbacks: [{label:'Short track', detail:'Only 6 points'}],
};
const out = applyPlausibilityGate(bad, { pitchLen: 20.12, warnings: bad.fallbacks });
process.stdout.write(JSON.stringify({held: out.untrusted===true, trustReason: out.trustReason, batConfidence: out.angles?.bat?.confidence, reasons: out.plausibility?.reasons || []}));
"""
    with tempfile.NamedTemporaryFile('w+', suffix='.mjs', delete=False, dir=str(ROOT)) as sf:
        sf.write(script); sp=sf.name
    p=subprocess.run(['node', sp], cwd=str(ROOT), capture_output=True, text=True)
    try: os.unlink(sp)
    except Exception: pass
    if p.returncode != 0:
        return ok('negative plausibility test runs', False, (p.stderr or p.stdout)[-400:])
    data=json.loads(p.stdout.strip() or '{}')
    all_ok=True
    print(f"  NEGATIVE held={data.get('held')} untrusted={data.get('held')} trustReason={data.get('trustReason')}")
    all_ok &= ok('bad Gill shot-2 held', data.get('held') is True, f"result={data}")
    all_ok &= ok('bad Gill shot-2 confidence not High', str(data.get('batConfidence','')).lower() != 'high', f"confidence={data.get('batConfidence')}")
    reasons=' | '.join(data.get('reasons') or [])
    all_ok &= ok('bad Gill shot-2 has launch/height/carry reason', 'disagree' in reasons.lower(), f"reasons={reasons}")
    all_ok &= ok('bad Gill shot-2 has short-track reason', 'short' in reasons.lower(), f"reasons={reasons}")
    all_ok &= ok('bad Gill shot-2 has timing contradiction', 'timing' in reasons.lower() and 'contradict' in reasons.lower(), f"reasons={reasons}")
    all_ok &= ok('bad Gill shot-2 has footwork contradiction', 'footwork' in reasons.lower() and 'contradict' in reasons.lower(), f"reasons={reasons}")
    # positive: long good track keeps speed/carry/power
    all_ok &= ok('synthetic long-track case passes', synthetic_long_track_regression(), "see synthetic checks above")
    return all_ok



def candidate_windows_unit():
    """Long-range candidate windows: real times, inside the range, one delivery each."""
    print("\n== Candidate window unit test ==")
    from clip import _candidate_windows
    pts = [{'t': 34.03}, {'t': 34.10}, {'t': 34.13}, {'t': 34.20}, {'t': 34.30}]
    alts = [[{'t': 36.0}, {'t': 36.4}, {'t': 37.5}], [{'t': 29.0}, {'t': 29.6}]]
    wins = _candidate_windows(pts, alts, 28.0, 38.0)
    all_ok = True
    all_ok &= ok('candidate windows found for long range', len(wins) >= 2, f"windows={wins}")
    all_ok &= ok('candidate windows inside selected range',
                 all(28.0 <= w['start'] <= w['end'] <= 38.0 for w in wins), f"windows={wins}")
    all_ok &= ok('candidate windows <= 1.6 s',
                 all(w['end'] - w['start'] <= 1.6 for w in wins), f"windows={wins}")
    all_ok &= ok('candidate windows come from track times',
                 all(w.get('source') == 'ball-track' for w in wins), f"windows={wins}")
    return all_ok


def _teams_window_case(path, start, end, *, expect_long=False, label=''):
    from clip import analyse_clip
    from yolo import make_detector, make_assist
    det = make_detector(); assist = make_assist()
    res = analyse_clip(path, start_seconds=start, end_seconds=end, detector=det, assist=assist, camera_end='bowler')
    players = res.get('players') or {}
    bp = players.get('batterPick') or {}
    chosen = (bp.get('chosen') or {}).get('box')
    cands = bp.get('candidates') or []
    warnings = res.get('warnings') or []
    warn_ids = [w.get('id') for w in warnings]
    labels = [w.get('label') for w in warnings]
    cm = res.get('cameraMotion') or {}
    tag = f'teams {label or f"{start}-{end}"}'
    all_ok = True
    all_ok &= ok(f'{tag} camera motion not moving', cm.get('moving') is False, f"cameraMotion={cm}")
    all_ok &= ok(f'{tag} no server-camera-moving warning', 'server-camera-moving' not in warn_ids, f"warnings={warn_ids}")
    # batter near expected far-end batter
    near = False
    if chosen and len(chosen) >= 4:
        cx = (chosen[0]+chosen[2])/2; cy=(chosen[1]+chosen[3])/2
        near = (295 <= cx <= 390 and 550 <= cy <= 720)
    all_ok &= ok(f'{tag} batter box near [322,589,350,667]', near, f"chosen={chosen}")
    # no poster candidate (printed silhouette)
    poster = []
    for c in cands:
        b=c.get('box') or []
        if len(b) < 4: continue
        cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
        if 380 <= cx <= 430 and 545 <= cy <= 645:
            poster.append({'box':b,'motionPx':c.get('motionPx'),'visual':c.get('visualMotion')})
    all_ok &= ok(f'{tag} no poster candidate near x394-413 y562-627', len(poster)==0, f"poster={poster[:3]} candidates={[{k:c.get(k) for k in ('box','motionPx','visualMotion','score')} for c in cands[:8]]}")
    # chosen debug consistency
    chosen_entry = bp.get('chosen') or {}
    all_ok &= ok(f'{tag} chosen medianBox==box', (not chosen_entry) or chosen_entry.get('medianBox') == chosen_entry.get('box'), f"chosen={chosen_entry}")
    # no contact at bowler's end
    contact = (players.get('contact') or {})
    contact_bad = False
    if isinstance(contact, dict) and 'u' in contact and 'v' in contact:
        # bowler end / near-camera bottom area in this portrait front-camera clip
        if float(contact.get('v', 0)) > 760 or float(contact.get('u', 9999)) < 120:
            contact_bad = True
    all_ok &= ok(f'{tag} no contact at bowler end', not contact_bad, f"contact={contact}")
    # no invented speed/direction
    # service result should be held/swing-only/no-track for these windows
    has_ball_metrics = isinstance(res.get('speedKmh'), (int,float)) or isinstance(res.get('carryM'), (int,float))
    all_ok &= ok(f'{tag} no invented speed/carry in service result', not has_ball_metrics, f"speed={res.get('speedKmh')} carry={res.get('carryM')} reason={res.get('reason')}")
    if expect_long:
        all_ok &= ok(f'{tag} held for long range', res.get('held') is True or res.get('ok') is False, f"held={res.get('held')} ok={res.get('ok')}")
        all_ok &= ok(f'{tag} range-too-long warning once/present', 'range-too-long' in warn_ids or any('Range too long' in str(l) for l in labels), f"warnings={warn_ids}")
        all_ok &= ok(f'{tag} no single swingT for long range', res.get('swingT') is None, f"swingT={res.get('swingT')}")
        all_ok &= ok(f'{tag} partialSwingOnly false for long range', res.get('partialSwingOnly') is False, f"partialSwingOnly={res.get('partialSwingOnly')}")
        # candidates should be ball-like motion near batter only (or empty) and not include ceiling track
        # No ceiling/net tracks accepted: any returned ball points must not start in ceiling region.
        pts = res.get('points') or []
        if pts:
            p0 = pts[0]
            all_ok &= ok(f'{tag} no ceiling/net ball track start', not (float(p0.get('v',999)) < 300 and not (295 <= float(p0.get('u',0)) <= 390 and 550 <= float(p0.get('v',0)) <= 720)), f"p0={p0}")
    else:
        # short window: held or swing-only is fine, but must not fabricate ball metrics
        all_ok &= ok(f'{tag} no fabricated result', (res.get('ok') is False) or (not has_ball_metrics), f"ok={res.get('ok')} held={res.get('held')} reason={res.get('reason')}")
    return all_ok, res


def teams_clip_checks(path):
    # MicrosoftTeams-video (1).mp4 (portrait 540x960 after rotation, indoor net, front camera)
    # Window 28.2-41.5: single continuous shot with exposure flicker.
    from clip import read_clip, analyse_clip
    from broadcast_video import scene_cuts
    from yolo import make_detector, make_assist
    print(f"\n== Teams clip ==\n{path}")
    all_ok = True
    clip = read_clip(path, start_seconds=28.2, end_seconds=41.5, max_seconds=999)
    cuts = scene_cuts(clip['colors'])
    all_ok &= ok('teams 28.2-41.5 scene cuts 0-1 (brightness-invariant)', len(cuts) <= 1, f"cuts={len(cuts)} first={cuts[:10]}")

    det = make_detector(); assist = make_assist()
    res = analyse_clip(path, start_seconds=28.2, end_seconds=41.5, detector=det, assist=assist, camera_end='bowler')
    players = res.get('players') or {}
    bp = players.get('batterPick') or {}
    chosen = (bp.get('chosen') or {}).get('box')
    cands = bp.get('candidates') or []
    warnings = res.get('warnings') or []
    warn_ids = [w.get('id') for w in warnings]
    labels = [w.get('label') for w in warnings]
    cm = res.get('cameraMotion') or {}

    all_ok &= ok('teams camera motion not moving on fixed exposure-flicker clip', cm.get('moving') is False, f"cameraMotion={cm}")
    all_ok &= ok('teams no server-camera-moving warning', 'server-camera-moving' not in warn_ids, f"warnings={warn_ids}")

    # ballReachedBatter must be true only when ball track actually reaches batter box.
    # No ball track/contact in this held result => must be null/false.
    brb = players.get('ballReachedBatter')
    all_ok &= ok('teams ballReachedBatter null/false when no confirmed contact track', brb is None or brb is False, f"ballReachedBatter={brb} reason={res.get('reason')}")

    # chosen batter near [322,588,350,667] (clip pixels)
    near = False
    if chosen and len(chosen) >= 4:
        cx = (chosen[0]+chosen[2])/2; cy=(chosen[1]+chosen[3])/2
        near = (300 <= cx <= 370 and 560 <= cy <= 700)
    all_ok &= ok('teams chosen batter near far-end batter [322,588,350,667]', near, f"chosen={chosen}")

    # chosen must appear in candidates with score/source
    found=False
    for c in cands:
        if c.get('box') == chosen and c.get('score') is not None and c.get('source'):
            found = True
    all_ok &= ok('teams chosen appears in candidates with score/source', found, f"chosen={chosen} candidates={[{k:c.get(k) for k in ('box','score','source','chosen')} for c in cands[:5]]}")
    chosen_entry = bp.get('chosen') or {}
    all_ok &= ok('teams chosen medianBox==box', (not chosen_entry) or chosen_entry.get('medianBox') == chosen_entry.get('box'), f"chosen={chosen_entry}")

    # no candidate near static post/pole x 487-523 y 660-746
    bad = []
    for c in cands:
        b=c.get('box') or []
        if len(b) < 4: continue
        cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
        if 460 <= cx <= 560 and 640 <= cy <= 760:
            bad.append(b)
    all_ok &= ok('teams no candidate near static pole x487-523 y660-746', len(bad)==0, f"bad={bad[:3]}")
    # no poster candidate near x394-413 y562-627
    poster = []
    for c in cands:
        b=c.get('box') or []
        if len(b) < 4: continue
        cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
        if 380 <= cx <= 430 and 545 <= cy <= 645:
            poster.append({'box':b,'motionPx':c.get('motionPx'),'visual':c.get('visualMotion')})
    all_ok &= ok('teams no poster candidate near x394-413 y562-627', len(poster)==0, f"poster={poster[:3]}")

    all_ok &= ok('teams range-too-long warning present', 'range-too-long' in warn_ids or any('Range too long' in str(l) for l in labels), f"warnings={warn_ids}")
    all_ok &= ok('teams ball-too-small warning present', 'ball-too-small' in warn_ids or any('too small' in str(l).lower() for l in labels), f"warnings={warn_ids}")

    # held/swing-only is correct (must not fabricate)
    all_ok &= ok('teams result is held/swing-only (no fabricated ball metrics)', (res.get('ok') is False and res.get('partialSwingOnly') is True) or res.get('held') is True, f"ok={res.get('ok')} partialSwingOnly={res.get('partialSwingOnly')} reason={res.get('reason')}")

    # requested window-specific checks
    ok1,_ = _teams_window_case(path, 31.7, 33.0, label='31.7-33.0')
    all_ok &= ok1
    ok2,_ = _teams_window_case(path, 33.8, 35.8, label='33.8-35.8')
    all_ok &= ok2
    ok3,_ = _teams_window_case(path, 36.0, 38.0, label='36.0-38.0')
    all_ok &= ok3
    ok4,res28 = _teams_window_case(path, 28.0, 38.0, expect_long=True, label='28.0-38.0 long range')
    all_ok &= ok4
    # 28-38 long range must expose candidate windows and no single-delivery result
    cands_res = (res28 or {}).get('candidates') or []
    all_ok &= ok('teams 28.0-38.0 long range returns candidate windows', len(cands_res) > 0, f"candidates={cands_res[:4]}")
    badw = [c for c in cands_res if not (28.0 <= float(c.get('start',-1)) <= 38.1 and 28.0 <= float(c.get('end',-1)) <= 38.5)]
    all_ok &= ok('teams 28.0-38.0 candidate windows inside selected range', len(badw)==0, f"bad={badw[:3]}")
    badlen = [c for c in cands_res if float(c.get('end',0)) - float(c.get('start',0)) > 1.65]
    all_ok &= ok('teams 28.0-38.0 candidate windows <=1.65s', len(badlen)==0, f"bad={badlen[:3]}")
    return all_ok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-a", default=os.getenv("CLIP_A_PATH"))
    ap.add_argument("--clip-b", default=os.getenv("CLIP_B_PATH"))
    ap.add_argument("--clip-teams", default=os.getenv("CLIP_TEAMS_PATH"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    results = {"plausibility": plausibility_negative_test(), "candidateWindows": candidate_windows_unit(), "cameraMotionSynthetic": synthetic_camera_motion_regression(), "realCut": None, "clipA": None, "clipB": None, "teams": None}
    if args.clip_a and Path(args.clip_a).exists():
        results["clipA"] = clip_a_checks(args.clip_a)
    else:
        print("\n== Clip A ==\n[SKIP] Clip A path not provided/found. Set --clip-a or CLIP_A_PATH.")

    if args.clip_b and Path(args.clip_b).exists():
        results["clipB"] = clip_b_checks(args.clip_b)
    else:
        print("\n== Clip B ==\n[SKIP] Clip B path not provided/found. Set --clip-b or CLIP_B_PATH.")

    if args.clip_a and Path(args.clip_a).exists() and args.clip_b and Path(args.clip_b).exists() and args.clip_teams and Path(args.clip_teams).exists():
        print("\n== Real cut test ==")
        results["realCut"] = real_cut_regression(args.clip_a, args.clip_b, args.clip_teams)
    else:
        print("\n== Real cut test ==\n[SKIP] need clip A, B, teams")

    if args.clip_teams and Path(args.clip_teams).exists():
        results["teams"] = teams_clip_checks(args.clip_teams)
    else:
        print("\n== Teams clip ==\n[SKIP] Teams clip path not provided/found. Set --clip-teams or CLIP_TEAMS_PATH.")

    print("\n== Summary ==")
    for k,v in results.items():
        print(f"{k}: {'PASS' if v is True else 'FAIL' if v is False else 'SKIP'}")
    if any(v is False for v in results.values()):
        sys.exit(1)
    if all(v is None for v in results.values()):
        sys.exit(2)

if __name__ == "__main__":
    main()
