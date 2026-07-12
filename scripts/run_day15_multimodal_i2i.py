"""Run Day 15 multimodal + I2I cold-start experiment."""

from __future__ import annotations

import argparse
import json

from bootcamp.experiment.day15_multimodal_i2i import run_day15_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    results = run_day15_experiment(
        seed=args.seed,
        epochs=args.epochs,
        device=args.device,
    )

    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()