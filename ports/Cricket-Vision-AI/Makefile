# CricketVision AI — common tasks.
# On Windows use `make` from Git Bash, or run the underlying commands directly.

PY ?= .venv/Scripts/python.exe

.PHONY: help env verify info data shots-data detect-train detect-eval shots-train \
        calibrate pipeline notebooks notebooks-check assets screenshots remeasure \
        api worker frontend \
        frontend-build frontend-test test test-fast typecheck lint fmt docker \
        docker-celery clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

env:              ## Create venv + install all dependencies (CUDA 12.1 torch)
	python -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

verify:           ## Verify GPU / CUDA / package versions
	$(PY) scripts/verify_env.py

check-pins:       ## Fail if installed versions differ from requirements.txt
	$(PY) scripts/check_pins.py

info:             ## Show which models are installed and what this build can do
	$(PY) -m cricketvision.cli info

data:             ## Download + build the unified detection dataset
	$(PY) scripts/download_datasets.py --all
	$(PY) scripts/prepare_detection_dataset.py

shots-data:       ## Extract + index the cricket shot video dataset
	$(PY) scripts/prepare_shot_dataset.py

detect-train:     ## Train the cricket object detector
	$(PY) scripts/train_detector.py --config configs/training.yaml

detect-eval:      ## Evaluate the detector on the held-out test split
	$(PY) -m cricketvision.detection.evaluate --split test --errors --benchmark

shots-train:      ## Train the cricket shot classifier
	$(PY) scripts/train_shots.py --config configs/shots.yaml

calibrate:        ## Build a pitch homography: make calibrate VIDEO=path.mp4
	$(PY) scripts/calibrate_pitch.py --video $(VIDEO) --output models/calibration.json

OUT ?= outputs

pipeline:         ## Run the full pipeline on a video: make pipeline VIDEO=path.mp4
	$(PY) scripts/run_pipeline.py --video $(VIDEO) --output $(OUT)

notebooks:        ## Execute the analysis notebooks in place (nbclient, not nbconvert)
	$(PY) scripts/run_notebooks.py

notebooks-check:  ## Fail if any notebook has unexecuted cells
	$(PY) scripts/run_notebooks.py --check

assets:           ## Rebuild the README figures from runs/ and outputs/
	$(PY) scripts/build_docs_assets.py

screenshots:      ## Check the dashboard's layout in a real browser and shoot it
	$(PY) scripts/screenshot_dashboard.py

REEL ?= data/samples/demo_reel.mp4

remeasure:        ## Re-run the reel end to end and refresh everything derived from it
	$(PY) scripts/run_pipeline.py --video $(REEL) --output outputs
	$(PY) scripts/score_reel.py --labels data/samples/demo_reel.labels.json --analysis outputs/demo_reel/analysis.json --output outputs/demo_reel/reel_score.json
	$(PY) scripts/run_notebooks.py
	$(PY) scripts/build_docs_assets.py

api:              ## Run the FastAPI backend (dev, autoreload)
	$(PY) -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

worker:           ## Run the Celery GPU worker (requires Redis)
	$(PY) -m celery -A api.worker.celery_app worker --loglevel=info --pool=solo

frontend:         ## Run the Next.js dashboard (dev)
	cd frontend && npm run dev

frontend-build:   ## Production build of the dashboard
	cd frontend && npm run build

test:             ## Run the whole test suite (Python + frontend)
	$(PY) -m pytest
	cd frontend && npm test

test-fast:        ## Skip tests that need real weights or a GPU
	$(PY) -m pytest -m "not slow"

typecheck:        ## Type-check the frontend
	cd frontend && npx tsc --noEmit

frontend-test:    ## Run the dashboard's component tests
	cd frontend && npm test

lint:             ## Lint with ruff
	$(PY) -m ruff check src api scripts tests

fmt:              ## Auto-format
	$(PY) -m ruff check --fix src api scripts tests
	$(PY) -m black src api scripts tests

docker:           ## Build and start the whole stack
	docker compose up --build

docker-celery:    ## Same, plus Redis and a separate GPU worker
	docker compose --profile celery up --build

clean:            ## Remove caches and generated artefacts
	rm -rf .pytest_cache .ruff_cache outputs/tmp
	find . -name __pycache__ -type d -not -path './.venv/*' \
	       -not -path './frontend/node_modules/*' -prune -exec rm -rf {} +
