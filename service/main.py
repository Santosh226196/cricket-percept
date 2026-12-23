"""Percept-style live service: FastAPI + WebSocket.  Commands: bowl | auto | stop | discard."""
import asyncio
import hashlib
import math
import os
import shutil
import socket
import subprocess
import time

import tempfile
from collections import OrderedDict

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware

from call import build_call
from features.ball_detection import analyse_clip, make_assist, make_detector
from features.pose_detection.api import analyze_video as analyze_vision_video, info as vision_model_info
from features.shot_detection import info as shot_model_info, model as shot_model, predict_video as predict_shot_video, training
from lens import lens_tags
from machines import make_machine
from live_analysis import analyse_live_frames
from remote import RemoteHub, normalize_code, normalize_role
from source import make_source

SOURCE = os.getenv('SOURCE', 'sample.mp4')
AUTO_GAP = float(os.getenv('AUTO_GAP', '8'))
AUTO_MAX = int(os.getenv('AUTO_MAX', '12'))

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
source = make_source(SOURCE)
machine = make_machine()
detector = make_detector()
assist = make_assist()
clients = set()
lock = asyncio.Lock()
state = {'count': 0, 'auto': None, 'last': None}
remote_hub = RemoteHub()


def lan_ip():
    """Best-effort LAN address for the phone remote link (no cloud lookup)."""
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.settimeout(.2)
        probe.connect(('8.8.8.8', 80))
        ip = probe.getsockname()[0]
        probe.close()
        if ip and not ip.startswith('127.'):
            return ip
    except Exception:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return '127.0.0.1'


async def publish(msg):
    for c in list(clients):
        try:
            await c.send_json(msg)
        except Exception:
            clients.discard(c)


def process():
    grays, times, colors = source.grab(color=True)
    return analyse_live_frames(grays, times, colors, detector=detector,
                               camera_end=getattr(source, 'camera_end', None))


async def run_ball():
    async with lock:
        await publish({'type': 'status', 'state': 'armed'})
        machine.fire()
        result = await asyncio.to_thread(process)
        track = result.get('track') if result else None
        state['count'] += 1
        ball = {'type': 'ball', 'id': state['count'], 'time': time.time(),
                'pace_kmh': None, 'length': None, 'line': None, 'shot': None, 'track': [],
                'wicket': result.get('wicket') if result else None,
                'players': result.get('players') if result else None,
                'cameraMotion': result.get('cameraMotion') if result else None}
        if track:
            p = result.get('pace')
            if p:
                ball['pace_kmh'] = p['kmh']
                ball['quality'] = p
            shot = result.get('shot')
            if shot:
                ball['shot'] = shot
                ball['runs'] = shot['runs']
            ball['track'] = [{'u': q['u'], 'v': q['v'], 't': q['t']} for q in track['pts']]
            ball['detector'] = track.get('detector', 'motion')
        call = build_call(ball)
        if result is None and getattr(source, 'error', ''):
            ball['error'] = source.error
            call = f"Camera unavailable: {source.error}."
        if ball['wicket']:
            call = f"Possible bowled wicket detected; confirm. {call}"
        ball['call'] = call
        state['last'] = ball
        await publish(ball)
        await publish({'type': 'status', 'state': 'idle'})


async def auto_loop():
    n = 0
    try:
        while n < AUTO_MAX:
            if not machine.ready():
                await asyncio.sleep(1); continue
            await run_ball(); n += 1
            await asyncio.sleep(AUTO_GAP)
    except asyncio.CancelledError:
        pass
    finally:
        state['auto'] = None
        await publish({'type': 'status', 'state': 'idle', 'auto': False})


@app.get('/health')
def health():
    return {
        'ok': True, 'source': SOURCE, 'machine': type(machine).__name__,
        'balls': state['count'],
        'detector': detector.kind,
        'model': detector.path or None,
        'modelError': detector.error or None,
        'ballAssist': getattr(assist, 'path', None),
        'sourceError': getattr(source, 'error', '') or None,
        'localIp': lan_ip(),
        'clipEngine': True,
        'shotModel': shot_model_info(),
        'visionModel': vision_model_info(),
    }


MAX_CLIP_BYTES = 250 * 1024 * 1024
CLIP_EXT = {'video/mp4': '.mp4', 'video/quicktime': '.mov', 'video/webm': '.webm', 'video/x-matroska': '.mkv',
            'video/3gpp': '.3gp', 'application/octet-stream': '.mp4'}

FFMPEG = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'


def _run_ffmpeg_mp4(src: str, dst: str) -> tuple[bool, str]:
    """Transcode any clip to a browser-friendly MP4 (H.264/AAC, faststart)."""
    if not os.path.exists(FFMPEG):
        return False, 'ffmpeg is not installed on the service machine.'
    cmd = [
        FFMPEG, '-y', '-i', src,
        '-map', '0:v:0', '-map', '0:a?',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
        '-pix_fmt', 'yuv420p',
        # Keep the phone's lens tags: they set the camera distance (lens.py).
        *[x for k, v in lens_tags(src).items() for x in ('-metadata', f'{k}={v}')],
        '-movflags', '+faststart+use_metadata_tags',
        '-c:a', 'aac', '-b:a', '128k',
        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
        dst,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    if proc.returncode != 0 or not os.path.exists(dst) or os.path.getsize(dst) == 0:
        err = (proc.stderr or '').strip()
        low = err.lower()
        if 'moov atom not found' in low or ('invalid data found when processing input' in low and 'moov' in low):
            return False, (
                'The video file looks incomplete/corrupted (missing MP4/MOV "moov" header). '
                'This usually happens when recording/export was interrupted or the file did not copy fully. '
                'Re-export the original video as MP4 (H.264) and try again.'
            )
        if 'invalid data found when processing input' in low or 'error opening input' in low:
            return False, (
                'The file could not be read as a valid video (it may be corrupted or incomplete). '
                'Re-export it as MP4 (H.264/AAC) and try again.'
            )
        tail = err.splitlines()[-6:]
        return False, 'ffmpeg could not convert this video. ' + (' | '.join(tail) if tail else '')
    return True, ''

# Same bytes in → same track out. The track is a few KB, so caching it is cheap
# and makes re-uploading a clip instant *and* byte-for-byte identical. The key
# includes the detector setup; bump CACHE_VERSION when the engine maths changes.
CACHE_VERSION = 'clip-v16-bat-reach'
CLIP_CACHE = OrderedDict()
CLIP_CACHE_MAX = 16


def clip_cache_key(body, start_seconds=0.0, end_seconds=None, camera_end=None, hand=None, side=None):
    digest = hashlib.sha256(body).hexdigest()
    end_part = '' if end_seconds is None else f'{float(end_seconds):.3f}'
    setup = '|'.join([
        CACHE_VERSION,
        f'{start_seconds:.3f}',
        end_part,
        str(camera_end or ''),
        str(hand or ''),
        str(side or ''),
        str(getattr(detector, 'kind', '')),
        str(getattr(detector, 'path', '') or ''),
        os.getenv('BALL_MODEL', ''),
        os.getenv('PERSON_MODEL', ''),
        str(getattr(assist, 'path', '') or ''),
    ])
    return digest + ':' + hashlib.sha256(setup.encode()).hexdigest()[:16]


@app.post('/analyse-clip')
async def analyse_clip_endpoint(request: Request, start_seconds: float = 0.0, end_seconds: float = None, nocache: bool = False, camera_end: str = None, hand: str = None, side: str = None):
    """Raw video bytes in, ball pixel track out (same shape as the browser scan)."""
    if not math.isfinite(start_seconds) or start_seconds < 0 or start_seconds > 3600:
        return JSONResponse({'ok': False, 'reason': 'Invalid analysis section start time.'}, status_code=400)
    if end_seconds is not None and (not math.isfinite(end_seconds) or end_seconds < 0 or end_seconds > 3600):
        return JSONResponse({'ok': False, 'reason': 'Invalid analysis section end time.'}, status_code=400)
    body = await request.body()
    if not body:
        return JSONResponse({'ok': False, 'reason': 'Empty upload.'}, status_code=400)
    if len(body) > MAX_CLIP_BYTES:
        return JSONResponse({'ok': False, 'reason': 'Clip is larger than 250 MB.'}, status_code=413)
    ctype = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
    if ctype and not (ctype.startswith('video/') or ctype == 'application/octet-stream'):
        return JSONResponse({'ok': False, 'reason': 'Not a video upload.'}, status_code=415)
    key = clip_cache_key(body, start_seconds, end_seconds, camera_end, hand, side)
    if not nocache:
        cached = CLIP_CACHE.get(key)
        if cached is not None:
            CLIP_CACHE.move_to_end(key)
            # Mark the hit so the app can say the report was reused, not recomputed.
            return JSONResponse({**cached, 'cached': True})
    tmp = tempfile.NamedTemporaryFile(suffix=CLIP_EXT.get(ctype, '.mp4'), delete=False)
    try:
        tmp.write(body)
        tmp.close()
        result = await asyncio.to_thread(analyse_clip, tmp.name, detector, assist, start_seconds, end_seconds, camera_end)
    except Exception as exc:  # noqa: BLE001 - always answer with JSON the app understands
        return JSONResponse({'ok': False, 'reason': f'Engine error: {exc}'}, status_code=500)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    if isinstance(result, dict):
        result = {
            **result,
            'analysisWindow': {
                'startSeconds': float(start_seconds),
                'endSeconds': None if end_seconds is None else float(end_seconds),
            },
        }
        if result.get('ok'):
            CLIP_CACHE[key] = result
            CLIP_CACHE.move_to_end(key)
            while len(CLIP_CACHE) > CLIP_CACHE_MAX:
                CLIP_CACHE.popitem(last=False)
    return result


@app.post('/predict-shot')
async def predict_shot_endpoint(request: Request, start_seconds: float = 0.0, end_seconds: float = None):
    """Classify batting shot from uploaded video clip/window. Optional ML feature."""
    if not math.isfinite(start_seconds) or start_seconds < 0 or start_seconds > 3600:
        return JSONResponse({'ok': False, 'reason': 'Invalid analysis section start time.'}, status_code=400)
    if end_seconds is not None and (not math.isfinite(end_seconds) or end_seconds < 0 or end_seconds > 3600):
        return JSONResponse({'ok': False, 'reason': 'Invalid analysis section end time.'}, status_code=400)
    body = await request.body()
    if not body:
        return JSONResponse({'ok': False, 'reason': 'Empty upload.'}, status_code=400)
    if len(body) > MAX_CLIP_BYTES:
        return JSONResponse({'ok': False, 'reason': 'Clip is larger than 250 MB.'}, status_code=413)
    ctype = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
    if ctype and not (ctype.startswith('video/') or ctype == 'application/octet-stream'):
        return JSONResponse({'ok': False, 'reason': 'Not a video upload.'}, status_code=415)
    tmp = tempfile.NamedTemporaryFile(suffix=CLIP_EXT.get(ctype, '.mp4'), delete=False)
    try:
        tmp.write(body)
        tmp.close()
        result = await asyncio.to_thread(predict_shot_video, tmp.name, start_seconds, end_seconds)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({'ok': False, 'reason': f'Shot model error: {exc}'}, status_code=500)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    return result


# ── Train the shot model on your own clips (local only) ─────────────────────
@app.get('/training/status')
def training_status():
    return {**training.status(), 'classes': training.classes()}


@app.post('/training/samples')
async def training_add_sample(request: Request, label: str, start_seconds: float = 0.0, end_seconds: float = None, name: str = None, source: str = None):
    """Labelled clip window in → frozen features stored for training (no video kept)."""
    if not math.isfinite(start_seconds) or start_seconds < 0 or start_seconds > 3600:
        return JSONResponse({'ok': False, 'reason': 'Invalid start time.'}, status_code=400)
    if end_seconds is not None and (not math.isfinite(end_seconds) or end_seconds <= start_seconds or end_seconds > 3600):
        return JSONResponse({'ok': False, 'reason': 'Invalid end time.'}, status_code=400)
    body = await request.body()
    if not body:
        return JSONResponse({'ok': False, 'reason': 'Empty upload.'}, status_code=400)
    if len(body) > MAX_CLIP_BYTES:
        return JSONResponse({'ok': False, 'reason': 'Clip is larger than 250 MB.'}, status_code=413)
    ctype = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
    if ctype and not (ctype.startswith('video/') or ctype == 'application/octet-stream'):
        return JSONResponse({'ok': False, 'reason': 'Not a video upload.'}, status_code=415)
    tmp = tempfile.NamedTemporaryFile(suffix=CLIP_EXT.get(ctype, '.mp4'), delete=False)
    try:
        tmp.write(body)
        tmp.close()
        result = await asyncio.to_thread(training.add_sample, tmp.name, label, start_seconds, end_seconds, name, source)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    return JSONResponse(result, status_code=200 if result.get('ok') else 400)


@app.get('/training/samples')
def training_samples():
    return {'ok': True, 'samples': training.list_samples()}


@app.delete('/training/samples/{sid}')
def training_delete_sample(sid: str):
    return training.delete_sample(sid)


@app.post('/training/train')
def training_train(epochs: int = 25, lr: float = 3e-4):
    epochs = max(3, min(200, int(epochs)))
    lr = float(lr) if math.isfinite(lr) and 1e-6 <= lr <= 1e-2 else 3e-4
    result = training.start_training(epochs, lr)
    return JSONResponse(result, status_code=200 if result.get('ok') else 400)


@app.get('/training/job')
def training_job():
    return {'ok': True, 'job': training.job()}


@app.post('/training/use')
def training_use(head: str = 'base'):
    if head == 'custom' and not shot_model.CUSTOM_PATH.exists():
        return JSONResponse({'ok': False, 'reason': 'No trained model yet.'}, status_code=400)
    return {'ok': True, 'head': shot_model.set_head(head)}


@app.post('/detect-pose')
async def detect_pose_endpoint(request: Request, start_seconds: float = 0.0, end_seconds: float = None, max_frames: int = 120, striker_end: str = None, debug: bool = False):
    """Player boxes, ball candidates and pose bones for the selected window."""
    if not math.isfinite(start_seconds) or start_seconds < 0 or start_seconds > 3600:
        return JSONResponse({'ok': False, 'reason': 'Invalid analysis section start time.'}, status_code=400)
    if end_seconds is not None and (not math.isfinite(end_seconds) or end_seconds < 0 or end_seconds > 3600):
        return JSONResponse({'ok': False, 'reason': 'Invalid analysis section end time.'}, status_code=400)
    max_frames = max(1, min(int(max_frames), 240))
    body = await request.body()
    if not body:
        return JSONResponse({'ok': False, 'reason': 'Empty upload.'}, status_code=400)
    if len(body) > MAX_CLIP_BYTES:
        return JSONResponse({'ok': False, 'reason': 'Clip is larger than 250 MB.'}, status_code=413)
    ctype = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
    if ctype and not (ctype.startswith('video/') or ctype == 'application/octet-stream'):
        return JSONResponse({'ok': False, 'reason': 'Not a video upload.'}, status_code=415)
    tmp = tempfile.NamedTemporaryFile(suffix=CLIP_EXT.get(ctype, '.mp4'), delete=False)
    try:
        tmp.write(body)
        tmp.close()
        result = await asyncio.to_thread(
            analyze_vision_video, tmp.name, start_seconds, end_seconds, max_frames, detector,
            striker_end, debug,
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({'ok': False, 'reason': f'Vision engine error: {exc}'}, status_code=500)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    return result


@app.post('/convert-video')
async def convert_video_endpoint(request: Request):
    """Convert an uploaded video (e.g. MOV/HEVC/ProRes) to browser-playable MP4."""
    body = await request.body()
    if not body:
        return JSONResponse({'ok': False, 'reason': 'Empty upload.'}, status_code=400)
    if len(body) > MAX_CLIP_BYTES:
        return JSONResponse({'ok': False, 'reason': 'Clip is larger than 250 MB.'}, status_code=413)
    ctype = (request.headers.get('content-type') or '').split(';')[0].strip().lower()
    src = tempfile.NamedTemporaryFile(suffix=CLIP_EXT.get(ctype, '.mp4'), delete=False)
    dst = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    dst.close()
    try:
        src.write(body)
        src.close()
        ok, reason = await asyncio.to_thread(_run_ffmpeg_mp4, src.name, dst.name)
        if not ok:
            return JSONResponse({'ok': False, 'reason': reason}, status_code=422)
        with open(dst.name, 'rb') as fh:
            data = fh.read()
        return Response(content=data, media_type='video/mp4', headers={'X-Video-Converted': '1'})
    except subprocess.TimeoutExpired:
        return JSONResponse({'ok': False, 'reason': 'Video conversion timed out.'}, status_code=504)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({'ok': False, 'reason': f'Video conversion error: {exc}'}, status_code=500)
    finally:
        for p in (src.name, dst.name):
            try:
                os.unlink(p)
            except OSError:
                pass


@app.get('/local-ip')
def local_ip():
    return {'ip': lan_ip()}


@app.websocket('/ws')
async def ws(sock: WebSocket):
    await sock.accept()
    clients.add(sock)
    await sock.send_json({'type': 'hello', 'source': SOURCE, 'machine': type(machine).__name__})
    try:
        while True:
            msg = await sock.receive_json()
            cmd = msg.get('cmd')
            if cmd == 'bowl':
                asyncio.create_task(run_ball())
            elif cmd == 'auto' and not state['auto']:
                state['auto'] = asyncio.create_task(auto_loop())
                await publish({'type': 'status', 'state': 'idle', 'auto': True})
            elif cmd == 'stop':
                machine.stop()
                if state['auto']:
                    state['auto'].cancel()
            elif cmd == 'discard':
                await publish({'type': 'discard', 'id': msg.get('id')})
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(sock)


@app.websocket('/remote-ws')
async def remote(sock: WebSocket):
    """Pair a phone camera with the laptop over the local network.

    Message flow:
      phone  -> {type:"join", role:"mobile", code:"AB12"}
      laptop -> {type:"join", role:"laptop", code:"AB12"}
      phone  -> {type:"video", mime, name, data:<base64>, secs, meta}
      laptop -> {type:"status", state:"analysing"|"done", text}
    Video is forwarded only to laptop peers; status/control messages go to the
    other side so both screens can show the production state.
    """
    code = None
    role = None
    await sock.accept()
    try:
        first = await sock.receive_json()
        if first.get('type') != 'join':
            await sock.send_json({'type': 'error', 'message': 'Join with a room code first.'})
            await sock.close(code=1008)
            return
        code = normalize_code(first.get('code'))
        role = normalize_role(first.get('role'))
        remote_hub.join(code, role, sock)
        await sock.send_json({
            'type': 'joined', 'code': code, 'role': role,
            'peers': remote_hub.counts(code),
        })
        await remote_hub.broadcast(code, {
            'type': 'peers', 'code': code, **remote_hub.counts(code),
        })
        while True:
            msg = await sock.receive_json()
            if not isinstance(msg, dict):
                continue
            kind = msg.get('type')
            if kind in ('video', 'status', 'analysis', 'command', 'ping'):
                payload = {**msg, 'code': code, 'from': role}
                if kind == 'video':
                    await remote_hub.broadcast(code, payload, roles={'laptop'})
                    await remote_hub.broadcast(code, {
                        'type': 'status', 'state': 'received',
                        'text': f"Phone sent {msg.get('name') or 'a clip'} · {round((msg.get('secs') or 0), 1)} s",
                    }, roles={'mobile'})
                elif kind == 'ping':
                    await sock.send_json({'type': 'pong', 't': msg.get('t')})
                else:
                    await remote_hub.broadcast(code, payload, exclude=sock)
    except WebSocketDisconnect:
        pass
    except Exception:
        # A dropped phone must never take down the service.
        pass
    finally:
        if code and role:
            remote_hub.leave(code, sock)
            try:
                await remote_hub.broadcast(code, {
                    'type': 'peers', 'code': code, **remote_hub.counts(code),
                })
            except Exception:
                pass

