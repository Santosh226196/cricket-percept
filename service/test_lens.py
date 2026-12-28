"""Lens tags in a QuickTime header."""
import os
import struct
import tempfile
import unittest

from lens import EQUIV, MODEL, read_lens


def atom(kind, body):
    return struct.pack('>I4s', len(body) + 8, kind) + body


def movie(tags):
    keys = b''.join(struct.pack('>I4s', len(k) + 8, b'mdta') + k.encode() for k in tags)
    ilst = b''.join(atom(struct.pack('>I', i + 1), atom(b'data', struct.pack('>II', 1, 0) + v.encode()))
                    for i, v in enumerate(tags.values()))
    meta = atom(b'hdlr', b'\0' * 24) + atom(b'keys', struct.pack('>II', 0, len(tags)) + keys) + atom(b'ilst', ilst)
    return atom(b'ftyp', b'qt  ') + atom(b'mdat', b'x' * 50) + atom(b'moov', atom(b'trak', atom(b'meta', meta)))


class Lens(unittest.TestCase):
    def read(self, data):
        with tempfile.NamedTemporaryFile(suffix='.mov', delete=False) as f:
            f.write(data)
        try:
            return read_lens(f.name, 2160, 3840)
        finally:
            os.unlink(f.name)

    def test_focal_length_in_pixels(self):
        lens = self.read(movie({MODEL: 'Phone back camera', EQUIV: '27'}))
        self.assertEqual(lens['model'], 'Phone back camera')
        self.assertAlmostEqual(lens['focalPx'], 2995, delta=2)

    def test_no_tag_or_broken_file_is_none(self):
        self.assertIsNone(self.read(movie({MODEL: 'Phone back camera'})))
        self.assertIsNone(self.read(movie({EQUIV: 'abc'})))
        self.assertIsNone(self.read(movie({EQUIV: '27'})[:-30]))
        self.assertIsNone(self.read(b'not a movie at all, just text'))


if __name__ == '__main__':
    unittest.main()
