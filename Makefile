PYTHON ?= python
CONFIG ?= configs/lcc_fasd.yaml
export PYTHONPATH := src

.PHONY: help setup data sample-data train evaluate compare results smoke test lint format export-onnx clean

help:  ## Show available targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Install dependencies (training + dev tools)
	$(PYTHON) -m pip install -r requirements-dev.txt

data:  ## Unpack LCC-FASD: make data ZIP=/path/LCC_FASD.zip  (or URL=...)
	$(PYTHON) scripts/download_data.py $(if $(ZIP),--zip $(ZIP)) $(if $(URL),--url $(URL))

sample-data:  ## Create the tiny synthetic dataset in data/sample_lcc_fasd
	$(PYTHON) scripts/make_sample_data.py

train:  ## Train + evaluate all five models (resumes unfinished runs)
	$(PYTHON) -m lcc_fas train --config $(CONFIG)

evaluate:  ## Re-evaluate saved checkpoints on the test split
	$(PYTHON) -m lcc_fas evaluate --config $(CONFIG)

compare:  ## Rebuild results/lcc_fasd tables and plots from finished runs
	$(PYTHON) -m lcc_fas compare --config $(CONFIG)

results:  ## Rebuild the released-model metrics table (no data or GPU needed)
	$(PYTHON) scripts/collect_released_results.py

smoke: sample-data  ## Run the whole pipeline on synthetic data (CPU, ~1 min)
	$(PYTHON) -m lcc_fas train --config configs/smoke.yaml --out runs/smoke/results

test:  ## Run unit tests
	$(PYTHON) -m pytest

lint:  ## Check code style
	$(PYTHON) -m ruff check
	$(PYTHON) -m ruff format --check

format:  ## Auto-format code
	$(PYTHON) -m ruff check --fix
	$(PYTHON) -m ruff format

export-onnx:  ## Export trained checkpoints to ONNX (needs requirements-export)
	$(PYTHON) website/export_onnx_lcc.py --runs runs/lcc_fasd --images data/LCC_FASD/LCC_FASD_development --out website/models

clean:  ## Remove smoke-test outputs and caches
	rm -rf runs/smoke data/sample_lcc_fasd .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
