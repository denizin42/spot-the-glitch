.PHONY: help install install-dev setup hooks test fsm-test mutation-test lint format baseline benchmark analysis mlflow-sync mlflow-trace mlflow-ui clean mock-run smoke-test

help:
	@echo "Available commands for Group 2 Spot the Glitch project:"
	@echo "  make install       - Install core dependencies in editable mode"
	@echo "  make install-dev   - Install development, VLM, and MLflow dependencies"
	@echo "  make setup         - Run initial environment setup script"
	@echo "  make hooks         - Configure Git pre-commit linter & test hooks"
	@echo "  make test          - Run all unit, FSM, and mutation tests"
	@echo "  make fsm-test      - Run Finite State Machine (FSM) oracle tests"
	@echo "  make mutation-test - Run fault-injection mutation testing suite"
	@echo "  make lint          - Run static code checker & Ruff linter"
	@echo "  make format        - Auto-format code with Ruff"
	@echo "  make baseline      - Run CLIP linear probe baseline (on sample/dataset)"
	@echo "  make benchmark     - Run VLM benchmark evaluation (gemini-3.8-flash)"
	@echo "  make analysis      - Run failure taxonomy error analysis"
	@echo "  make mlflow-sync   - Sync saved outputs/eval_*.json runs into local MLflow"
	@echo "  make mlflow-trace  - Run traced VisualQAOracleFSM sample into MLflow GenAI Traces"
	@echo "  make mlflow-ui     - Launch local MLflow tracking UI on http://127.0.0.1:5000"
	@echo "  make mock-run      - Run end-to-end dry run with synthetic data"
	@echo "  make smoke-test    - Alias for make mock-run (offline end-to-end smoke test)"
	@echo "  make clean         - Remove temporary files and caches"

install:
	pip install -e .

install-dev:
	pip install -e ".[vlm,dev,tracking]"

setup:
	./scripts/setup.sh

hooks:
	git config core.hooksPath .githooks
	chmod +x .githooks/pre-commit
	@echo "Configured Git pre-commit hook (.githooks/pre-commit)"

test:
	PYTHONPATH=src pytest tests/ -v --tb=short

fsm-test:
	PYTHONPATH=src pytest tests/test_fsm.py -v --tb=short

mutation-test:
	PYTHONPATH=src python3 scripts/run_mutation_tests.py
	PYTHONPATH=src pytest tests/test_mutation.py -v --tb=short

lint:
	PYTHONPATH=src python3 scripts/lint_and_check.py

format:
	ruff format src/ tests/ scripts/

baseline:
	PYTHONPATH=src python3 scripts/run_clip_baseline.py --dataset sample --model-name openai/clip-vit-base-patch32

benchmark:
	PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --dataset sample --model gemini-3.8-flash

analysis:
	PYTHONPATH=src python3 scripts/run_failure_analysis.py

mlflow-sync:
	PYTHONPATH=src python3 scripts/sync_mlflow.py

mlflow-trace:
	PYTHONPATH=src python3 scripts/run_traced_oracle.py

mlflow-ui:
	mkdir -p mlruns && python3 -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000

mock-run:
	PYTHONPATH=src python3 scripts/run_clip_baseline.py --mock --split 0.2
	PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --mock --model mock-vlm
	PYTHONPATH=src python3 scripts/run_failure_analysis.py --mock

smoke-test: mock-run

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf build/ dist/ *.egg-info
