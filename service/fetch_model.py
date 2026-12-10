"""Fetch the free local cricket-ball detector on first service startup."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path


MODEL_URL = ('https://huggingface.co/ashishgimekar/cricket-ball-yolo/resolve/'
             '12e7dedd04cca59ee252540fa5cb26886f226362/best.pt')
MODEL_SHA256 = '2ce15e3ef8dd81f55de08dc0497fdd2d9cad4eb85d00d7d608095aaad6bee18e'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'cricket-ball-yolov8.pt'


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model():
    """Download and verify the model unless a custom model or `off` is set."""
    if os.getenv('BALL_MODEL', '').strip():
        return True
    temp_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + '.part')
    try:
        if MODEL_PATH.exists():
            if _sha256(MODEL_PATH) != MODEL_SHA256:
                raise ValueError(f'checksum mismatch for {MODEL_PATH}; keeping the existing file untouched')
            return True
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, temp_path.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError('downloaded cricket-ball model failed SHA-256 verification')
        temp_path.replace(MODEL_PATH)
        return True
    except Exception as exc:  # noqa: BLE001 - motion fallback remains available offline
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        print(f'Cricket-ball model unavailable: {exc}', file=sys.stderr)
        return False


if __name__ == '__main__':
    sys.exit(0 if ensure_model() else 1)