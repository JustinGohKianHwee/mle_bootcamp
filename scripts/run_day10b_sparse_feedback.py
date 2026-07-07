"""Day 10B — sparse-feedback integration + GPU-aware training run (thin wrapper).

Trains RankerMLP twice (random vs impression negatives) and writes a random-vs-impression
comparison report. The reusable pipeline logic was promoted to
`bootcamp.experiment.pipeline` on Day 11; this script is now a thin driver that keeps the
original Day-10B behavior. For the config-driven run-folder workflow, use
`scripts/run_day11_experiment.py`.

Synthetic data only. No AMP/BF16. Evaluation is in-sample (see Day-10B doc limitation).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.debugging.backtest_report import (
    compare_slice_metrics,
    compute_slice_metrics,
    diagnose_auc_regressions,
    render_backtest_report,
)
from bootcamp.experiment.pipeline import (
    TrainEvalResult,
    group_rows_all_slices,
    resolve_device,
    train_and_evaluate,
)


@dataclass(frozen=True)
class Day10BConfig:
    seed: int = 42
    n_users: int = 512
    n_items: int = 1_000
    n_categories: int = 20
    n_brands: int = 50
    n_price_buckets: int = 10
    avg_events_per_user: int = 30
    embedding_dim: int = 32
    hidden_dim: int = 64
    dropout: float = 0.0
    batch_size: int = 512
    epochs: int = 3
    lr: float = 1e-3
    num_negatives_per_positive: int = 3
    output_dir: Path = Path("outputs/day10b_sparse_feedback")


def _run(config: Day10BConfig, data, negative_source, device) -> TrainEvalResult:
    print(f"\n=== Training with {negative_source} negatives ===")
    return train_and_evaluate(
        data,
        negative_source=negative_source,
        num_negatives_per_positive=config.num_negatives_per_positive,
        n_users=config.n_users,
        n_items=config.n_items,
        n_categories=config.n_categories,
        n_brands=config.n_brands,
        n_price_buckets=config.n_price_buckets,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        device=device,
        seed=config.seed,
    )


def write_summary_report(
    random_result: TrainEvalResult,
    impression_result: TrainEvalResult,
    config: Day10BConfig,
) -> None:
    """Write the Day-10B random-vs-impression markdown report."""
    config.output_dir.mkdir(parents=True, exist_ok=True)

    random_slice_metrics = compute_slice_metrics(
        group_rows_all_slices(random_result.prediction_rows)
    )
    impression_slice_metrics = compute_slice_metrics(
        group_rows_all_slices(impression_result.prediction_rows)
    )

    comparison = compare_slice_metrics(
        baseline_metrics=random_slice_metrics,
        candidate_metrics=impression_slice_metrics,
    )
    diagnoses = diagnose_auc_regressions(comparison)
    slice_report = render_backtest_report(
        comparison,
        diagnoses,
        title="Day 10B — random vs impression negatives (candidate = impression)",
        top_k=10,
    )

    report = f"""# Day 10B Sparse Feedback Report

## Global metrics

| Run | AUC | GAUC | Wall clock sec | CUDA allocated MB | CUDA reserved MB |
|---|---:|---:|---:|---:|---:|
| random negatives | {random_result.auc:.6f} | {random_result.gauc} | {random_result.wall_clock_sec:.2f} | {random_result.cuda_allocated_mb} | {random_result.cuda_reserved_mb} |
| impression negatives | {impression_result.auc:.6f} | {impression_result.gauc} | {impression_result.wall_clock_sec:.2f} | {impression_result.cuda_allocated_mb} | {impression_result.cuda_reserved_mb} |

## Slice comparison

{slice_report}
"""

    out_path = config.output_dir / "eval_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"\nWrote report to: {out_path}")


def main() -> None:
    config = Day10BConfig()
    device = resolve_device("auto")
    print(f"device={device}")

    torch.manual_seed(config.seed)

    data = generate(
        EcommerceConfig(
            n_users=config.n_users,
            n_items=config.n_items,
            n_categories=config.n_categories,
            n_brands=config.n_brands,
            n_price_buckets=config.n_price_buckets,
            avg_events_per_user=config.avg_events_per_user,
            seed=config.seed,
        )
    )

    random_result = _run(config, data, "random", device)
    impression_result = _run(config, data, "impression", device)
    write_summary_report(random_result, impression_result, config)


if __name__ == "__main__":
    main()
