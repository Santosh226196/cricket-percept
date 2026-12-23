"""Focal length of a phone clip, read from the QuickTime tags the phone wrote.

Distance along the pitch comes from size in pixels times the focal length. With
an assumed camera distance instead, a phone standing 10 m from the batter is
read as standing 24 m away and every speed comes out more than twice too high.
"""
import os
import struct

EQUIV = 'com.apple.quicktime.camera.focal_length.35mm_equivalent'
MODEL = 'com.apple.quicktime.camera.lens_model'
FILM_DIAGONAL_MM = 43.27
PHOTO_DIAGONAL = 1.25              # diagonal of the 4:3 sensor, in units of its long side
MAX_MOOV = 64 * 1024 * 1024


def _atoms(b, o, end):
    while o + 8 <= end:
        n, kind = struct.unpack('>I4s', b[o:o + 8])
        head = 8
        if n == 1 and o + 16 <= end:
            n, head = struct.unpack('>Q', b[o + 8:o + 16])[0], 16
        elif n == 0:
            n = end - o
        if n < head or o + n > end:
            return
        yield kind, o + head, o + n
        o += n


def _moov(path):
    end, o = os.path.getsize(path), 0
    with open(path, 'rb') as f:
        while o + 8 <= end:
            f.seek(o)
            head = f.read(16)
            n, kind = struct.unpack('>I4s', head[:8])
            if n == 1 and len(head) == 16:
                n = struct.unpack('>Q', head[8:])[0]
            elif n == 0:
                n = end - o
            if n < 8 or o + n > end:
                return b''
            if kind == b'moov':
                if n > MAX_MOOV:
                    return b''
                f.seek(o)
                return f.read(n)
            o += n
    return b''


def _keys(b, o, end):
    keys, o = [], o + 8
    while o + 8 <= end:
        n = struct.unpack('>I', b[o:o + 4])[0]
        if n < 8 or o + n > end:
            break
        keys.append(b[o + 8:o + n].decode('latin1'))
        o += n
    return keys


def _tags(b, o, end, out):
    for kind, s, e in _atoms(b, o, end):
        if kind in (b'moov', b'trak', b'mdia', b'udta'):
            _tags(b, s, e, out)
        elif kind == b'meta':
            keys = []
            start = s if b[s + 4:s + 8] in (b'hdlr', b'keys') else s + 4
            for sub, s1, e1 in _atoms(b, start, e):
                if sub == b'keys':
                    keys = _keys(b, s1, e1)
                elif sub == b'ilst':
                    for index, s2, e2 in _atoms(b, s1, e1):
                        i = struct.unpack('>I', index)[0] - 1
                        for data, s3, e3 in _atoms(b, s2, e2):
                            if data == b'data' and 0 <= i < len(keys):
                                out[keys[i]] = b[s3 + 8:e3]


def lens_tags(path):
    """The lens tags of a clip, for writing into a converted copy of it."""
    try:
        b, tags = _moov(path), {}
        _tags(b, 0, len(b), tags)
        return {k: tags[k].decode('latin1').strip('\0 ') for k in (EQUIV, MODEL) if k in tags}
    except (OSError, ValueError, struct.error):
        return {}


def read_lens(path, width, height):
    """{'equivMm', 'focalPx', 'model'} for a width x height picture, or None.

    focalPx is good to about 10 %: video stabilisation crops a little more.
    """
    try:
        b, tags = _moov(path), {}
        _tags(b, 0, len(b), tags)
        mm = float(tags[EQUIV].decode('latin1').strip('\0 '))
    except (OSError, KeyError, ValueError, struct.error):
        return None
    if not 10 <= mm <= 400:
        return None
    focal = mm / FILM_DIAGONAL_MM * PHOTO_DIAGONAL * max(width, height)
    return {'equivMm': mm, 'focalPx': round(focal, 1), 'model': tags.get(MODEL, b'').decode('latin1') or None}
