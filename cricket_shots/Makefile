.PHONY: install test smoke labels annotate extract detect train clean

PY ?= python3

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m unittest discover -s tests -v

smoke:
	$(PY) -m cricket_shots.detect --smoke
	$(PY) -m cricket_shots.train --smoke

labels:
	$(PY) tools/report_label_merges.py --labels configs/labels.yaml

annotate:
	$(PY) tools/annotate.py --labels configs/labels.yaml

extract:
	$(PY) tools/extract_clips.py --help

detect:
	$(PY) -m cricket_shots.detect --help

train:
	$(PY) -m cricket_shots.train --help

clean:
	rm -rf runs data/cache __pycache__ cricket_shots.egg-info
