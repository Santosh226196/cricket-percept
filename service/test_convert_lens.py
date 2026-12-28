"""The playback copy must keep the lens tags the camera distance is read from."""
import os
import subprocess
import tempfile
import unittest

import main
from lens import EQUIV, lens_tags, read_lens


@unittest.skipUnless(os.path.exists(main.FFMPEG), 'ffmpeg not installed')
class ConvertKeepsLens(unittest.TestCase):
    def test_lens_tag_survives_conversion(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, 'a.mov'), os.path.join(d, 'b.mp4')
            subprocess.run([main.FFMPEG, '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc=size=320x240:rate=30:duration=0.3',
                            '-metadata', f'{EQUIV}=27', '-movflags', 'use_metadata_tags', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', src], check=True)
            self.assertEqual(read_lens(src, 320, 240)['equivMm'], 27)
            self.assertEqual(lens_tags(src)[EQUIV], '27')
            ok, reason = main._run_ffmpeg_mp4(src, dst)
            self.assertTrue(ok, reason)
            self.assertEqual(read_lens(dst, 320, 240)['equivMm'], 27)


if __name__ == '__main__':
    unittest.main()
