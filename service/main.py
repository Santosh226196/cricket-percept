"""Percept-style live service: FastAPI + WebSocket.  Commands: bowl | auto | stop | discard."""
import asyncio
import os
import socket
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from call import build_call
from machines import make_machine
from metrics import pace, shot_from_track
from remote import RemoteHub, normalize_code, normalize_role
from source import make_source
from track import analyze
from yolo import make_detector

SOURCE = os.getenv('SOURCE', 'sample.mp4')
AUTO_GAP = float(os.getenv('AUTO_GAP', '8'))
AUTO_MAX = int(os.getenv('AUTO_MAX', '12'))

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
source = make_source(SOURCE)
machine = make_machine()
detector = make_detector()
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
    if detector.available:
        grays, times, colors = source.grab(color=True)
    else:
        grays, times = source.grab()
        colors = None
    if len(grays) < 5:
        return None
    return analyze(grays, times, grays[0].shape[1], colors=colors, detector=detector)


async def run_ball():
    async with lock:
        await publish({'type': 'status', 'state': 'armed'})
        machine.fire()
        track = await asyncio.to_thread(process)
        state['count'] += 1
        ball = {'type': 'ball', 'id': state['count'], 'time': time.time(),
                'pace_kmh': None, 'length': None, 'line': None, 'shot': None, 'track': []}
        if track:
            p = pace(track)
            if p:
                ball['pace_kmh'] = p['kmh']
                ball['quality'] = p
            shot = shot_from_track(track, pace_kmh=ball['pace_kmh'])
            if shot:
                ball['shot'] = shot
                ball['runs'] = shot['runs']
            ball['track'] = [{'u': q['u'], 'v': q['v'], 't': q['t']} for q in track['pts']]
            ball['detector'] = track.get('detector', 'motion')
        ball['call'] = build_call(ball)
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
        'localIp': lan_ip(),
    }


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

