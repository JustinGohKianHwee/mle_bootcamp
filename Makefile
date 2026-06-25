# ml-recsys-bootcamp — common tasks
# On Windows, run these with `make` (Git Bash / WSL) or just copy the command.

.PHONY: help install install-dev env gpu test fmt lint bench clean

help:
	@echo "Targets:"
	@echo "  install      pip install -r requirements.txt + editable package"
	@echo "  install-dev  install + dev extras (pytest, ruff)"
	@echo "  env          run environment check (no GPU required)"
	@echo "  gpu          run GPU sanity check"
	@echo "  test         run pytest"
	@echo "  fmt          ruff format"
	@echo "  lint         ruff check"
	@echo "  bench        run matmul benchmark"
	@echo "  clean        remove caches"

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

env:
	python scripts/check_env.py

gpu:
	python scripts/check_gpu.py

test:
	pytest

fmt:
	ruff format .

lint:
	ruff check .

bench:
	python scripts/benchmark_matmul.py

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ __pycache__
