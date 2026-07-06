"""Per-slice metric utilities for offline recommender backtests.

Day 10: backtest debugging harness.

This module turns grouped PredictionRows into slice-level metrics.
The first metric is AUC, with explicit handling for undefined slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable

from bootcamp.debugging.experiment_slices import PredictionRow
from bootcamp.metrics.auc import binary_auc


@dataclass(frozen=True)
class SliceMetrics:
    """Metrics for one evaluation slice."""

    slice_key: str
    num_examples: int
    num_positive: int
    num_negative: int
    auc: float | None



def safe_binary_auc(rows: Iterable[PredictionRow]) -> float | None:
    """Compute AUC if the slice has at least one positive and one negative.

    Return None when AUC is undefined.
    """
    row_list = list(rows)

    labels = [row.label for row in row_list]
    scores = [row.score for row in row_list]

    num_positive = sum(1 for label in labels if label == 1)
    num_negative = sum(1 for label in labels if label == 0)

    if num_positive == 0 or num_negative == 0:
        return None

    return binary_auc(labels=labels, scores=scores)

def compute_slice_metrics(
    grouped_rows: dict[str, list[PredictionRow]],
) -> dict[str, SliceMetrics]:
    """Compute metrics for each slice.

    Args:
        grouped_rows:
            Output of group_by_slice(...).

    Returns:
        Mapping from slice key to SliceMetrics.
    """
    metrics_by_slice: dict[str, SliceMetrics] = {}

    for slice_key, rows in grouped_rows.items():
        num_examples = len(rows)
        num_positive = sum(1 for row in rows if row.label == 1)
        num_negative = sum(1 for row in rows if row.label == 0)
        auc = safe_binary_auc(rows)

        metrics_by_slice[slice_key] = SliceMetrics(
            slice_key=slice_key,
            num_examples=num_examples,
            num_positive=num_positive,
            num_negative=num_negative,
            auc=auc,
        )

    return metrics_by_slice

@dataclass(frozen=True)
class SliceComparison:
    """Baseline-vs-candidate comparison for one evaluation slice."""

    slice_key: str
    baseline: SliceMetrics | None
    candidate: SliceMetrics | None
    auc_delta: float | None


def compare_slice_metrics(
    baseline_metrics: dict[str, SliceMetrics],
    candidate_metrics: dict[str, SliceMetrics],
) -> dict[str, SliceComparison]:
    """Compare baseline and candidate metrics for every slice key.

    Uses candidate - baseline for deltas.

    If either side is missing, the comparison is still returned but auc_delta is None.
    If either AUC is undefined, auc_delta is None.
    """
    # Sort the union so the comparisons dict is built in deterministic slice-key order
    # (set iteration order varies across processes under PYTHONHASHSEED).
    all_keys: list[str] = sorted(set(baseline_metrics.keys()) | set(candidate_metrics.keys()))
    comparisons: dict[str, SliceComparison] = {}

    for slice_key in all_keys:
        baseline = baseline_metrics.get(slice_key)
        candidate = candidate_metrics.get(slice_key)

        auc_delta = None
        if (
            baseline is not None
            and candidate is not None
            and baseline.auc is not None
            and candidate.auc is not None
        ):
            auc_delta = candidate.auc - baseline.auc

        comparisons[slice_key] = SliceComparison(
            slice_key=slice_key,
            baseline=baseline,
            candidate=candidate,
            auc_delta=auc_delta,
        )

    return comparisons


def largest_auc_regressions(
    comparisons: dict[str, SliceComparison],
    *,
    top_k: int = 5,
) -> list[SliceComparison]:
    """Return slices with the most negative AUC deltas first.

    Comparisons with auc_delta=None are skipped.
    """
    valid_comparisons = [
        comparison
        for comparison in comparisons.values()
        if comparison.auc_delta is not None
    ]

    # Worse (more negative) delta first; break ties by slice_key for deterministic order.
    valid_comparisons.sort(key=lambda comparison: (comparison.auc_delta, comparison.slice_key))
    return valid_comparisons[:top_k]

@dataclass(frozen=True)
class SliceDiagnosis:
    """Human-readable diagnosis for a regressed slice."""

    slice_key: str
    auc_delta: float
    failure_mode: str
    recommended_check: str


def _diagnose_slice_key(slice_key: str) -> tuple[str, str]:
    """Map a slice key to a deterministic debugging hypothesis."""

    if slice_key == "history=sparse":
        return (
            "sparse-user regression",
            "Check fallback features, popularity/category priors, and cold-start user handling.",
        )

    if slice_key == "history=heavy":
        return (
            "heavy-user / sequence-history regression",
            "Check sequence truncation, padding masks, recency weighting, and long-history features.",
        )

    if slice_key == "item_age=new":
        return (
            "cold-start item regression",
            "Check item metadata, category/brand/price features, multimodal/content features, and new-item fallback logic.",
        )

    if slice_key == "negative_source=impression":
        return (
            "hard-negative regression",
            "Check negative sampling mismatch and whether training negatives match the serving-time candidate distribution.",
        )

    if slice_key == "exploration=exploration":
        return (
            "exploration / discovery regression",
            "Check whether the model suppresses long-tail, uncertain, or exploration candidates too aggressively.",
        )

    if slice_key == "price_bucket=high":
        return (
            "high-value item regression",
            "Check calibration, CVR/GMV objective tradeoffs, seller trust features, refund risk, and high-price conversion behavior.",
        )

    return (
        "generic slice regression",
        "Inspect feature distribution, label balance, sample size, and segment-specific data quality.",
    )


def diagnose_auc_regressions(
    comparisons: dict[str, SliceComparison],
    *,
    min_regression: float = -0.01,
) -> list[SliceDiagnosis]:
    """Generate deterministic diagnosis hints for AUC regressions.

    Args:
        comparisons:
            Output of compare_slice_metrics(...).
        min_regression:
            Only diagnose slices with auc_delta <= min_regression.
            Example: -0.01 means candidate is at least 1 AUC point worse.

    Returns:
        Diagnoses sorted by most negative AUC delta first.
    """
    diagnoses: list[SliceDiagnosis] = []

    for comparison in comparisons.values():
        if comparison.auc_delta is None:
            continue

        if comparison.auc_delta > min_regression:
            continue

        failure_mode, recommended_check = _diagnose_slice_key(comparison.slice_key)

        diagnoses.append(
            SliceDiagnosis(
                slice_key=comparison.slice_key,
                auc_delta=comparison.auc_delta,
                failure_mode=failure_mode,
                recommended_check=recommended_check,
            )
        )

    # Worse delta first; break ties by slice_key for deterministic order.
    diagnoses.sort(key=lambda diagnosis: (diagnosis.auc_delta, diagnosis.slice_key))
    return diagnoses

def _format_optional_float(value: float | None, *, digits: int = 4) -> str:
    """Format optional float values for markdown reports."""
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def render_backtest_report(
    comparisons: dict[str, SliceComparison],
    diagnoses: list[SliceDiagnosis],
    *,
    title: str = "Backtest Debug Report",
    top_k: int = 10,
) -> str:
    """Render a deterministic markdown report for baseline-vs-candidate debugging."""

    lines: list[str] = [
        f"# {title}",
        "",
        "## Largest AUC regressions",
        "",
    ]

    regressions = largest_auc_regressions(comparisons, top_k=top_k)

    if not regressions:
        lines.append("No comparable AUC regressions found.")
    else:
        lines.extend(
            [
                "| Slice | Baseline AUC | Candidate AUC | Delta | Baseline n | Candidate n |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )

        for comparison in regressions:
            baseline_auc = (
                comparison.baseline.auc
                if comparison.baseline is not None
                else None
            )
            candidate_auc = (
                comparison.candidate.auc
                if comparison.candidate is not None
                else None
            )
            baseline_n = (
                comparison.baseline.num_examples
                if comparison.baseline is not None
                else 0
            )
            candidate_n = (
                comparison.candidate.num_examples
                if comparison.candidate is not None
                else 0
            )

            lines.append(
                "| "
                f"{comparison.slice_key} | "
                f"{_format_optional_float(baseline_auc)} | "
                f"{_format_optional_float(candidate_auc)} | "
                f"{_format_optional_float(comparison.auc_delta)} | "
                f"{baseline_n} | "
                f"{candidate_n} |"
            )

    lines.extend(
        [
            "",
            "## Diagnosis hints",
            "",
        ]
    )

    top_diagnoses = sorted(
        diagnoses,
        key=lambda diagnosis: (diagnosis.auc_delta, diagnosis.slice_key),
    )[:top_k]

    if not top_diagnoses:
        lines.append("No AUC regressions crossed the diagnosis threshold.")
    else:
        lines.extend(
            [
                "| Slice | AUC delta | Failure mode | Recommended check |",
                "|---|---:|---|---|",
            ]
        )

        for diagnosis in top_diagnoses:
            lines.append(
                "| "
                f"{diagnosis.slice_key} | "
                f"{_format_optional_float(diagnosis.auc_delta)} | "
                f"{diagnosis.failure_mode} | "
                f"{diagnosis.recommended_check} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation reminder",
            "",
            (
                "A slice regression is a hypothesis generator, not proof. "
                "Use it to decide the next ablation: data distribution checks, "
                "negative-sampling checks, sequence/history checks, calibration checks, "
                "or train/serve mismatch checks."
            ),
            "",
        ]
    )

    return "\n".join(lines)