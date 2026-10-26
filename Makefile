.PHONY: help install install-dev test lint format baseline benchmark analysis clean mock-run

help:
	@echo "Available commands for Group 2 Spot the Glitch project:"
	@echo "  make install       - Install core dependencies in editable mode"
	@echo "  make install-dev   - Install development & VLM dependencies"
	@echo "  make test          - Run unit & integration tests"
	@echo "  make lint          - Run linter (ruff)"
	@echo "  make format        - Auto-format code"
	@echo "  make baseline      - Run CLIP linear probe baseline (on sample/dataset)"
	@echo "  make benchmark     - Run VLM benchmark evaluation"
	@echo "  make analysis      - Run failure taxonomy error analysis"
	@echo "  make mock-run      - Run end-to-end dry run with synthetic data"
	@echo "  make clean         - Remove temporary files and caches"

install:
	pip install -e .

install-dev:
	pip install -e ".[vlm,dev]"

test:
	pytest tests/ -v --tb=short

lint:
	ruff check .

format:
	ruff format .

baseline:
	python3 scripts/run_clip_baseline.py --dataset sample --model vit_b32

benchmark:
	python3 scripts/run_vlm_benchmark.py --dataset sample --model gemini-2.5-flash

analysis:
	python3 scripts/run_failure_analysis.py --results outputs/vlm_benchmark_latest.json

mock-run:
	python3 scripts/run_clip_baseline.py --mock --split 0.2
	python3 scripts/run_vlm_benchmark.py --mock --model mock-vlm
	python3 scripts/run_failure_analysis.py --mock

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf build/ dist/ *.egg-info
