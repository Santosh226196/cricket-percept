# ---------------------------------------------------------------------------
# CricketVision AI — backend and GPU worker (spec section 47, Phase 13)
#
# One image serves both the API and the Celery worker; they run the same code
# and differ only in their command, so building them separately would just mean
# two copies of a multi-gigabyte CUDA layer.
#
# Base is the CUDA *runtime* image rather than `devel`: nothing is compiled at
# runtime, and devel is roughly three times the size for no benefit here.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Ultralytics writes settings and downloads weights; without these it
    # tries to use a home directory that does not exist in the container.
    YOLO_CONFIG_DIR=/app/.config/ultralytics \
    MPLCONFIGDIR=/app/.config/matplotlib \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# libgl1 + libglib2.0 are OpenCV's runtime dependencies; ffmpeg is what
# actually decodes and encodes the video.
#
# Python 3.12 comes from deadsnakes rather than jammy's own 3.10/3.11, and the
# version is not incidental. Every number in docs/experiments.md was measured
# on 3.12.10, and requirements.txt is pinned to exactly what that environment
# holds — including `scipy==1.18.1`, which declares `Requires-Python >=3.12`.
# Built on 3.11 this image cannot resolve its own pins: the build fails on
# scipy with "No matching distribution found", which is how the mismatch was
# found. The alternative — loosening the pin so 3.11 can satisfy it — would
# ship an image running different library versions from the ones the published
# results came from, which is the exact drift the pinning exists to prevent.
RUN apt-get update && apt-get install --no-install-recommends -y \
        software-properties-common \
        gpg-agent \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install --no-install-recommends -y \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        curl \
    && apt-get purge -y software-properties-common gpg-agent \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# ensurepip rather than the distro's python3-pip, which is bound to the distro
# interpreter (3.10 here) and would install every dependency for the wrong one.
RUN ln -sf /usr/bin/python3.12 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3 \
    && python -m ensurepip --upgrade

# --- dependencies ----------------------------------------------------------
# Copied and installed before the source so that editing a Python file does not
# invalidate the (very large) torch layer.
COPY requirements.txt ./

# torch is pinned here rather than in requirements.txt because it comes from
# the CUDA 12.1 index, not PyPI. Unpinned, this line installed whatever was
# newest at build time, which is how an image came to hold a different
# Ultralytics — and so a different set of numbers — from the one every result
# in docs/experiments.md was measured against.
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu121 \
    && python -m pip install -r requirements.txt

# Fail the build rather than ship an image whose libraries do not match the
# ones the published measurements were made with.
COPY scripts/check_pins.py ./scripts/check_pins.py
RUN python scripts/check_pins.py

# --- application -----------------------------------------------------------
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY api/ ./api/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

RUN python -m pip install --no-deps -e .

# Written to at runtime; created here so a bind mount is not required for the
# container to start.
RUN mkdir -p data/uploads outputs models datasets \
             "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$HF_HOME"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
