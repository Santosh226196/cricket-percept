"""Local phone-to-laptop video relay rooms.

No database, no cloud: a laptop joins a short code, a phone joins the same
code, and video/status messages are forwarded in memory over the local service.
"""
from collections import defaultdict


def normalize_code(value):
    raw = "".join(ch for ch in str(value or "").upper() if ch.isalnum())
    return (raw or "LIVE")[:8]


def normalize_role(value):
    return "mobile" if str(value or "").lower() == "mobile" else "laptop"


class RemoteHub:
    def __init__(self):
        # code -> {websocket: role}
        self.rooms = defaultdict(dict)

    def join(self, code, role, sock):
        code = normalize_code(code)
        self.rooms[code][sock] = normalize_role(role)
        return code

    def leave(self, code, sock):
        code = normalize_code(code)
        room = self.rooms.get(code)
        if room:
            room.pop(sock, None)
            if not room:
                self.rooms.pop(code, None)

    def count(self, code, role=None):
        room = self.rooms.get(normalize_code(code), {})
        if role is None:
            return len(room)
        role = normalize_role(role)
        return sum(1 for r in room.values() if r == role)

    def counts(self, code):
        return {"laptop": self.count(code, "laptop"), "mobile": self.count(code, "mobile")}

    async def broadcast(self, code, message, *, roles=None, exclude=None):
        code = normalize_code(code)
        allowed = None if roles is None else {normalize_role(r) for r in roles}
        dead = []
        for sock, role in list(self.rooms.get(code, {}).items()):
            if sock is exclude:
                continue
            if allowed is not None and role not in allowed:
                continue
            try:
                await sock.send_json(message)
            except Exception:
                dead.append(sock)
        for sock in dead:
            self.leave(code, sock)
        return len(dead)
