"""Experiment runner: config -> train/eval -> write run folder.

Reuses the Day-10B pipeline (pipeline.py), Day-8 metrics, and Day-10A slicing. Evaluation
is in-sample (per-run); a shared held-out eval set is a deferred manual-first fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.debugging.backtest_report import SliceMetrics, compute_slice_metrics
from bootcamp.experiment import pipeline
from bootcamp.experiment.config import ExperimentConfig
from bootcamp.experiment.run_folder import write_run_folder


def _fmt_auc(value: float | None) -> str:
    return "NA" if value is None else f"{value:.4f}"


def build_metrics(
    config: ExperimentConfig,
    result: pipeline.TrainEvalResult,
    resolved_device: str,
) -> dict[str, Any]:
    """Global metrics dict written to metrics.json."""
    return {
        "run_id": config.run_id,
        "negative_source": result.negative_source,
        "num_examples": result.num_examples,
        "num_pos": result.num_pos,
        "num_neg": result.num_neg,
        "epoch_losses": result.epoch_losses,
        "auc": result.auc,
        "gauc": result.gauc,
        "wall_clock_sec": result.wall_clock_sec,
        "cuda_allocated_mb": result.cuda_allocated_mb,
        "cuda_reserved_mb": result.cuda_reserved_mb,
        "device": resolved_device,
        "seed": config.seed,
    }


def render_run_report(
    config: ExperimentConfig,
    result: pipeline.TrainEvalResult,
    slice_metrics: dict[str, SliceMetrics],
) -> str:
    """Deterministic per-run markdown: global metrics + per-slice AUC table."""
    lines = [
        f"# Run report — {config.run_id}",
        "",
        "## Global metrics",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| negative_source | {result.negative_source} |",
        f"| num_examples | {result.num_examples} |",
        f"| num_pos | {result.num_pos} |",
        f"| num_neg | {result.num_neg} |",
        f"| AUC | {_fmt_auc(result.auc)} |",
        f"| GAUC | {_fmt_auc(result.gauc)} |",
        f"| wall_clock_sec | {result.wall_clock_sec:.2f} |",
        f"| cuda_allocated_mb | {result.cuda_allocated_mb} |",
        f"| cuda_reserved_mb | {result.cuda_reserved_mb} |",
        "",
        "## Slice metrics",
        "",
        "| slice | n | pos | neg | AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in sorted(slice_metrics):
        sm = slice_metrics[key]
        lines.append(
            f"| {sm.slice_key} | {sm.num_examples} | {sm.num_positive} | "
            f"{sm.num_negative} | {_fmt_auc(sm.auc)} |"
        )
    lines.append("")
    lines.append(
        "_Note: evaluation is in-sample (scores the training rows). A shared held-out eval "
        "set is deferred (manual-first)._"
    )
    lines.append("")
    return "\n".join(lines)


def run_experiment(config: ExperimentConfig) -> Path:
    """Run one experiment end to end and write its run folder. Returns the run_dir."""
    device = pipeline.resolve_device(config.device)
    torch.manual_seed(config.seed)

    data = generate(
        EcommerceConfig(
            n_users=config.data.n_users,
            n_items=config.data.n_items,
            n_categories=config.data.n_categories,
            n_brands=config.data.n_brands,
            n_price_buckets=config.data.n_price_buckets,
            avg_events_per_user=config.data.avg_events_per_user,
            seed=config.seed,
        )
    )

    result = pipeline.train_and_evaluate(
        data,
        negative_source=config.sampler.negative_source,
        num_negatives_per_positive=config.sampler.num_negatives_per_positive,
        n_users=config.data.n_users,
        n_items=config.data.n_items,
        n_categories=config.data.n_categories,
        n_brands=config.data.n_brands,
        n_price_buckets=config.data.n_price_buckets,
        embedding_dim=config.model.embedding_dim,
        hidden_dim=config.model.hidden_dim,
        dropout=config.model.dropout,
        epochs=config.train.epochs,
        batch_size=config.train.batch_size,
        lr=config.train.lr,
        device=device,
        seed=config.seed,
    )

    grouped = pipeline.group_rows_all_slices(result.prediction_rows, config.eval.slices)
    slice_metrics = compute_slice_metrics(grouped)

    metrics = build_metrics(config, result, resolved_device=device.type)
    report = render_run_report(config, result, slice_metrics)

    snapshot = config.to_dict()
    snapshot["resolved_device"] = device.type

    run_dir = Path(config.output.dir) / config.run_id
    predictions = result.prediction_rows if config.eval.write_predictions else None

    write_run_folder(
        run_dir,
        config_snapshot=snapshot,
        metrics=metrics,
        slice_metrics=slice_metrics,
        eval_report_md=report,
        predictions=predictions,
    )
    return run_dir
