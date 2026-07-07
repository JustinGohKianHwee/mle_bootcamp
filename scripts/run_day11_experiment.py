"""Day 11 — run one experiment from a JSON config, writing a run folder.

Usage:
    python scripts/run_day11_experiment.py --config configs/day11_random.json
    python scripts/run_day11_experiment.py --config configs/day11_impression.json
"""

from __future__ import annotations

import argparse

from bootcamp.experiment.config import load_config
from bootcamp.experiment.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one experiment from a JSON config.")
    parser.add_argument("--config", required=True, help="Path to a JSON experiment config.")
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"run_id={config.run_id} device={config.device} seed={config.seed}")

    run_dir = run_experiment(config)
    print(f"\nWrote run folder: {run_dir}")


if __name__ == "__main__":
    main()
