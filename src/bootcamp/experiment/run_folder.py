"""Run-folder IO: write/read the reproducible artifacts of one experiment run.

Contract (Day 11):
    outputs/<run_id>/
        config.json         # fully-resolved config snapshot
        metrics.json        # global metrics
        slice_metrics.json  # per-slice metrics
        eval_report.md      # human-readable per-run report
        predictions.jsonl   # optional (one PredictionRow per line)

Reserved for the future platform (NOT written here): checkpoints/, loss_curve.csv,
gpu_profile.json.

Stdlib JSON only. Torch-free.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bootcamp.debugging.experiment_slices import PredictionRow
from bootcamp.debugging.backtest_report import SliceMetrics

CONFIG_FILE = "config.json"
METRICS_FILE = "metrics.json"
SLICE_METRICS_FILE = "slice_metrics.json"
EVAL_REPORT_FILE = "eval_report.md"
PREDICTIONS_FILE = "predictions.jsonl"


@dataclass(frozen=True)
class RunFolder:
    """Parsed contents of a run folder (what compare_runs needs)."""

    path: Path
    config: dict[str, Any]
    metrics: dict[str, Any]
    slice_metrics: dict[str, SliceMetrics]


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def serialize_slice_metrics(slice_metrics: dict[str, SliceMetrics]) -> list[dict]:
    """SliceMetrics dict -> list of records, sorted by slice_key for deterministic files."""
    return [asdict(slice_metrics[key]) for key in sorted(slice_metrics)]


def deserialize_slice_metrics(records: list[dict]) -> dict[str, SliceMetrics]:
    """Inverse of serialize_slice_metrics."""
    out: dict[str, SliceMetrics] = {}
    for rec in records:
        sm = SliceMetrics(
            slice_key=rec["slice_key"],
            num_examples=rec["num_examples"],
            num_positive=rec["num_positive"],
            num_negative=rec["num_negative"],
            auc=rec["auc"],
        )
        out[sm.slice_key] = sm
    return out


def _prediction_row_to_dict(row: PredictionRow) -> dict:
    return asdict(row)


def write_run_folder(
    run_dir: str | Path,
    *,
    config_snapshot: dict[str, Any],
    metrics: dict[str, Any],
    slice_metrics: dict[str, SliceMetrics],
    eval_report_md: str,
    predictions: list[PredictionRow] | None = None,
) -> Path:
    """Write all run artifacts to run_dir (created if needed). Returns the run_dir Path."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(run_dir / CONFIG_FILE, config_snapshot)
    _write_json(run_dir / METRICS_FILE, metrics)
    _write_json(run_dir / SLICE_METRICS_FILE, serialize_slice_metrics(slice_metrics))
    (run_dir / EVAL_REPORT_FILE).write_text(eval_report_md, encoding="utf-8")

    if predictions is not None:
        lines = [json.dumps(_prediction_row_to_dict(r), sort_keys=True) for r in predictions]
        (run_dir / PREDICTIONS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")

    return run_dir


def read_run_folder(run_dir: str | Path) -> RunFolder:
    """Read config.json, metrics.json, slice_metrics.json from a run folder."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run folder not found: {run_dir}")

    return RunFolder(
        path=run_dir,
        config=_read_json(run_dir / CONFIG_FILE),
        metrics=_read_json(run_dir / METRICS_FILE),
        slice_metrics=deserialize_slice_metrics(_read_json(run_dir / SLICE_METRICS_FILE)),
    )
