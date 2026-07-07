"""Compare two run folders: global metric deltas + worst slice regressions.

candidate - baseline throughout. Reuses the Day-10A comparison/diagnosis/report (whose tie
ordering is already deterministic). Read-only: never mutates the run folders' metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bootcamp.debugging.backtest_report import (
    SliceComparison,
    SliceDiagnosis,
    compare_slice_metrics,
    diagnose_auc_regressions,
    render_backtest_report,
)
from bootcamp.experiment.run_folder import read_run_folder

_GLOBAL_METRICS = ("auc", "gauc")


@dataclass(frozen=True)
class ComparisonResult:
    baseline_run_id: str
    candidate_run_id: str
    global_deltas: dict[str, float | None]  # e.g. {"auc": +0.03, "gauc": +0.02}
    baseline_global: dict[str, Any]
    candidate_global: dict[str, Any]
    slice_comparisons: dict[str, SliceComparison]
    diagnoses: list[SliceDiagnosis]


def _delta(candidate: Any, baseline: Any) -> float | None:
    """candidate - baseline, None-safe."""
    if isinstance(candidate, (int, float)) and isinstance(baseline, (int, float)):
        return float(candidate) - float(baseline)
    return None


def compare_run_folders(
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    *,
    regression_top_k: int = 10,
) -> ComparisonResult:
    """Compare candidate vs baseline run folders (read-only)."""
    baseline = read_run_folder(baseline_dir)
    candidate = read_run_folder(candidate_dir)

    global_deltas = {
        name: _delta(candidate.metrics.get(name), baseline.metrics.get(name))
        for name in _GLOBAL_METRICS
    }

    # Day-10A slice comparison (candidate - baseline); does not mutate inputs.
    slice_comparisons = compare_slice_metrics(
        baseline_metrics=baseline.slice_metrics,
        candidate_metrics=candidate.slice_metrics,
    )
    diagnoses = diagnose_auc_regressions(slice_comparisons)

    return ComparisonResult(
        baseline_run_id=str(baseline.metrics.get("run_id", baseline.path.name)),
        candidate_run_id=str(candidate.metrics.get("run_id", candidate.path.name)),
        global_deltas=global_deltas,
        baseline_global={k: baseline.metrics.get(k) for k in _GLOBAL_METRICS},
        candidate_global={k: candidate.metrics.get(k) for k in _GLOBAL_METRICS},
        slice_comparisons=slice_comparisons,
        diagnoses=diagnoses,
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (int, float)):
        return f"{value:.4f}"
    return str(value)


def render_compare_report(result: ComparisonResult, *, top_k: int = 10) -> str:
    """Deterministic markdown: global-delta table + Day-10A slice regression report."""
    lines = [
        f"# Compare report — candidate `{result.candidate_run_id}` vs baseline "
        f"`{result.baseline_run_id}`",
        "",
        "## Global metric deltas (candidate - baseline)",
        "",
        "| metric | baseline | candidate | delta |",
        "|---|---:|---:|---:|",
    ]
    for name in _GLOBAL_METRICS:
        lines.append(
            f"| {name} | {_fmt(result.baseline_global.get(name))} | "
            f"{_fmt(result.candidate_global.get(name))} | "
            f"{_fmt(result.global_deltas.get(name))} |"
        )
    lines.extend(["", "## Slice comparison", ""])

    slice_report = render_backtest_report(
        result.slice_comparisons,
        result.diagnoses,
        title=f"{result.candidate_run_id} vs {result.baseline_run_id} (candidate - baseline)",
        top_k=top_k,
    )
    lines.append(slice_report)
    lines.append("")
    return "\n".join(lines)
