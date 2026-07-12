"""Day 15 multi-seed summary.

Runs the multimodal + I2I cold-start experiment across several seeds and prints
mean metrics per model plus the lift of each model over the `id_only` baseline.

This is deterministic given the seed list and epochs.

Run:
    python scripts/run_day15_multiseed.py
    python scripts/run_day15_multiseed.py --seeds 15 16 17 18 19 --epochs 3
"""

from __future__ import annotations

import argparse

from bootcamp.experiment.day15_multimodal_i2i import run_day15_experiment


MODELS = ("id_only", "multimodal", "multimodal_i2i")
METRICS = ("auc_all", "auc_item_age_new", "auc_item_age_warm", "final_train_loss")
BASELINE = "id_only"


def _mean(values: list[float]) -> float | None:
    finite = [v for v in values if v is not None]
    if not finite:
        return None
    return sum(finite) / len(finite)


def _fmt(value: float | None) -> str:
    return "  n/a  " if value is None else f"{value:.4f}"


def _fmt_delta(value: float | None) -> str:
    return "  n/a  " if value is None else f"{value:+.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[15, 16, 17, 18, 19])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # per_model[model][metric] = list of per-seed values
    per_model: dict[str, dict[str, list[float]]] = {
        model: {metric: [] for metric in METRICS} for model in MODELS
    }

    for seed in args.seeds:
        results = run_day15_experiment(seed=seed, epochs=args.epochs, device=args.device)
        for model in MODELS:
            for metric in METRICS:
                per_model[model][metric].append(results[model][metric])

    means: dict[str, dict[str, float | None]] = {
        model: {metric: _mean(per_model[model][metric]) for metric in METRICS}
        for model in MODELS
    }

    print(f"Day 15 multi-seed summary  (seeds={args.seeds}, epochs={args.epochs})")
    print("=" * 78)
    header = f"{'model':<16}" + "".join(f"{m:>20}" for m in METRICS)
    print(header)
    print("-" * len(header))
    for model in MODELS:
        row = f"{model:<16}" + "".join(f"{_fmt(means[model][m]):>20}" for m in METRICS)
        print(row)

    print()
    print(f"Lift over `{BASELINE}` (mean AUC delta; loss shown as delta too)")
    print("-" * len(header))
    for model in MODELS:
        if model == BASELINE:
            continue
        deltas = []
        for metric in METRICS:
            base = means[BASELINE][metric]
            val = means[model][metric]
            deltas.append(None if (base is None or val is None) else val - base)
        row = f"{model:<16}" + "".join(f"{_fmt_delta(d):>20}" for d in deltas)
        print(row)

    print()
    print("Note: final_train_loss 'lift' is a raw delta (lower is better), not an improvement sign.")


if __name__ == "__main__":
    main()
