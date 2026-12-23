"""Clips the browser has already sent, so the same video is uploaded once.

One ball used to cross the network four times (analysis, player marks, shot
model, playback copy): slow on a laptop, very slow from a phone. A clip is named
by its content, kept in the temp folder and dropped oldest first.
"""
import hashlib
import os
import re
import secrets
import shutil
import tempfile
import threading
from collections import OrderedDict

MAX_FILES = 80                             # an over is one long video and a short clip for each ball
MAX_BYTES = 4 * 1024 ** 3


PREFIX = 'cricket-clips-'


def _own_folder():
    """A new folder named after this process. Folders of engines that were killed
    and could not tidy up are removed: a filmed over can be more than a gigabyte."""
    root = tempfile.gettempdir()
    for name in os.listdir(root):
        pid = name[len(PREFIX):].split('-')[0]
        if name.startswith(PREFIX) and '-' in name[len(PREFIX):] and pid.isdigit() and int(pid) != os.getpid():
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                shutil.rmtree(os.path.join(root, name), ignore_errors=True)
            except OSError:
                pass                               # someone else's, still running
    return tempfile.mkdtemp(prefix=f'{PREFIX}{os.getpid()}-')


class ClipStore:
    def __init__(self, max_files=MAX_FILES, max_bytes=MAX_BYTES):
        self.max_files, self.max_bytes = max_files, max_bytes
        self.items, self.lock = OrderedDict(), threading.Lock()       # id -> [path, size, type, users]
        self.folder = None

    def put(self, body, ext='.mp4', ctype='video/mp4'):
        cid = hashlib.sha256(body).hexdigest()
        with self.lock:
            if cid in self.items and os.path.exists(self.items[cid][0]):
                self.items.move_to_end(cid)
                return cid
            if self.folder is None or not os.path.isdir(self.folder):
                self.folder = _own_folder()
            path = os.path.join(self.folder, cid + ext)
            with open(path, 'wb') as fh:
                fh.write(body)
            self.items[cid] = [path, len(body), ctype, 0]
            self._trim(cid)
        return cid

    def new_path(self, ext='.mp4'):
        """A free file name in the store's folder, for a video written piece by piece."""
        with self.lock:
            if self.folder is None or not os.path.isdir(self.folder):
                self.folder = _own_folder()
            return os.path.join(self.folder, 'new-' + secrets.token_hex(8) + ext)

    def adopt(self, path, cid=None, ctype='video/mp4'):
        """Take over a finished file from new_path(). Without an id it is named by its content."""
        if cid is None:
            h = hashlib.sha256()
            with open(path, 'rb') as fh:
                for part in iter(lambda: fh.read(1 << 20), b''):
                    h.update(part)
            cid = h.hexdigest()
        with self.lock:
            if cid in self.items and os.path.exists(self.items[cid][0]):
                self.items.move_to_end(cid)
                if self.items[cid][0] != path:
                    os.unlink(path)
                return cid
            self.items[cid] = [path, os.path.getsize(path), ctype, 0]
            self._trim(cid)
        return cid

    def resize(self, cid):
        """Note the size of a file that has grown since it was adopted."""
        with self.lock:
            if cid in self.items:
                self.items[cid][1] = os.path.getsize(self.items[cid][0])

    def _trim(self, keep=None):
        for cid in list(self.items):
            if len(self.items) <= self.max_files and sum(i[1] for i in self.items.values()) <= self.max_bytes:
                return
            if cid != keep and not self.items[cid][3]:                # never a file being read
                self._drop(cid)

    def _drop(self, cid):
        try:
            os.unlink(self.items.pop(cid)[0])
        except OSError:
            pass

    def has(self, cid):
        return bool(re.fullmatch(r'[0-9a-f]{64}', cid or '')) and cid in self.items and os.path.exists(self.items[cid][0])

    def use(self, cid):
        """with store.use(id) as path: the file stays until the block ends."""
        return _Use(self, cid)

    def type(self, cid):
        return self.items[cid][2]

    def clear(self):
        with self.lock:
            self.items.clear()
            if self.folder:
                shutil.rmtree(self.folder, ignore_errors=True)
                self.folder = None


class _Use:
    def __init__(self, store, cid):
        self.store, self.cid = store, cid

    def __enter__(self):
        with self.store.lock:
            self.item = self.store.items[self.cid]
            self.item[3] += 1
            self.store.items.move_to_end(self.cid)
        return self.item[0]

    def __exit__(self, *_):
        with self.store.lock:
            self.item[3] -= 1
            self.store._trim(self.cid)
