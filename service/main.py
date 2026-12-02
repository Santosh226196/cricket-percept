"""Percept-style live service: FastAPI + WebSocket.  Commands: bowl | auto | stop | discard."""
import asyncio
import os
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from call import build_call
from machines import make_machine
from metrics import pace, shot_from_track
from source import make_source
from track import analyze

SOURCE = os.getenv('SOURCE', 'sample.mp4')
AUTO_GAP = float(os.getenv('AUTO_GAP', '8'))
AUTO_MAX = int(os.getenv('AUTO_MAX', '12'))

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
source = make_source(SOURCE)
machine = make_machine()
clients = set()
lock = asyncio.Lock()
state = {'count': 0, 'auto': None, 'last': None}


async def publish(msg):
    for c in list(clients):
        try:
            await c.send_json(msg)
        except Exception:
            clients.discard(c)


def process():
    grays, times = source.grab()
    if len(grays) < 5:
        return None
    return analyze(grays, times, grays[0].shape[1])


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
    return {'ok': True, 'source': SOURCE, 'machine': type(machine).__name__, 'balls': state['count']}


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
