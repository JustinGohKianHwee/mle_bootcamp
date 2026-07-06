from __future__ import annotations

import pytest

from bootcamp.debugging.backtest_report import (
    SliceComparison,
    SliceDiagnosis,
    SliceMetrics,
    compare_slice_metrics,
    compute_slice_metrics,
    diagnose_auc_regressions,
    largest_auc_regressions,
    render_backtest_report,
    safe_binary_auc,
)
from bootcamp.debugging.experiment_slices import PredictionRow


def make_row(
    *,
    user_id: int = 1,
    item_id: int = 10,
    label: int = 1,
    score: float = 0.8,
    user_history_length: int = 5,
    item_age_days: int = 10,
    category: str = "beauty",
    price_bucket: str = "low",
    negative_source: str | None = None,
    is_exploration: bool = False,
) -> PredictionRow:
    return PredictionRow(
        user_id=user_id,
        item_id=item_id,
        label=label,
        score=score,
        user_history_length=user_history_length,
        item_age_days=item_age_days,
        category=category,
        price_bucket=price_bucket,
        negative_source=negative_source,
        is_exploration=is_exploration,
    )


def test_safe_binary_auc_returns_none_for_all_positive_slice() -> None:
    rows = [
        make_row(label=1, score=0.9),
        make_row(label=1, score=0.8),
        make_row(label=1, score=0.7),
    ]

    assert safe_binary_auc(rows) is None


def test_safe_binary_auc_returns_none_for_all_negative_slice() -> None:
    rows = [
        make_row(label=0, score=0.3),
        make_row(label=0, score=0.2),
        make_row(label=0, score=0.1),
    ]

    assert safe_binary_auc(rows) is None


def test_safe_binary_auc_returns_one_for_perfect_ordering() -> None:
    rows = [
        make_row(label=1, score=0.9),
        make_row(label=0, score=0.1),
    ]

    assert safe_binary_auc(rows) == 1.0


def test_safe_binary_auc_returns_zero_for_reversed_ordering() -> None:
    rows = [
        make_row(label=1, score=0.1),
        make_row(label=0, score=0.9),
    ]

    assert safe_binary_auc(rows) == 0.0


def test_safe_binary_auc_handles_ties() -> None:
    rows = [
        make_row(label=1, score=0.5),
        make_row(label=0, score=0.5),
    ]

    assert safe_binary_auc(rows) == 0.5


def test_safe_binary_auc_does_not_hide_invalid_labels() -> None:
    rows = [
        make_row(label=1, score=0.9),
        make_row(label=0, score=0.2),
        make_row(label=2, score=0.8),
    ]

    with pytest.raises(ValueError):
        safe_binary_auc(rows)


def test_compute_slice_metrics_returns_slice_metrics_objects() -> None:
    grouped_rows = {
        "history=sparse": [
            make_row(label=1, score=0.9),
            make_row(label=0, score=0.1),
        ]
    }

    metrics = compute_slice_metrics(grouped_rows)

    assert isinstance(metrics["history=sparse"], SliceMetrics)


def test_compute_slice_metrics_counts_examples_positives_and_negatives() -> None:
    grouped_rows = {
        "history=sparse": [
            make_row(label=1, score=0.9),
            make_row(label=1, score=0.8),
            make_row(label=0, score=0.2),
        ]
    }

    metrics = compute_slice_metrics(grouped_rows)
    sparse_metrics = metrics["history=sparse"]

    assert sparse_metrics.num_examples == 3
    assert sparse_metrics.num_positive == 2
    assert sparse_metrics.num_negative == 1


def test_compute_slice_metrics_preserves_slice_key() -> None:
    grouped_rows = {
        "item_age=new": [
            make_row(label=1, score=0.9),
            make_row(label=0, score=0.1),
        ]
    }

    metrics = compute_slice_metrics(grouped_rows)

    assert metrics["item_age=new"].slice_key == "item_age=new"


def test_compute_slice_metrics_computes_auc_for_each_slice() -> None:
    grouped_rows = {
        "history=sparse": [
            make_row(label=1, score=0.9),
            make_row(label=0, score=0.1),
        ],
        "history=heavy": [
            make_row(label=1, score=0.1),
            make_row(label=0, score=0.9),
        ],
    }

    metrics = compute_slice_metrics(grouped_rows)

    assert metrics["history=sparse"].auc == 1.0
    assert metrics["history=heavy"].auc == 0.0


def test_compute_slice_metrics_returns_none_auc_for_undefined_slice() -> None:
    grouped_rows = {
        "category=beauty": [
            make_row(label=1, score=0.9),
            make_row(label=1, score=0.8),
        ]
    }

    metrics = compute_slice_metrics(grouped_rows)

    assert metrics["category=beauty"].auc is None


def test_compute_slice_metrics_handles_multiple_slices() -> None:
    grouped_rows = {
        "history=sparse": [
            make_row(label=1, score=0.9),
            make_row(label=0, score=0.1),
        ],
        "item_age=new": [
            make_row(label=1, score=0.5),
            make_row(label=0, score=0.5),
        ],
        "negative_source=impression": [
            make_row(label=1, score=0.1),
            make_row(label=0, score=0.9),
        ],
    }

    metrics = compute_slice_metrics(grouped_rows)

    assert set(metrics) == {
        "history=sparse",
        "item_age=new",
        "negative_source=impression",
    }
    assert metrics["history=sparse"].auc == 1.0
    assert metrics["item_age=new"].auc == 0.5
    assert metrics["negative_source=impression"].auc == 0.0

def make_metrics(
    *,
    slice_key: str,
    auc: float | None,
    num_examples: int = 10,
    num_positive: int = 5,
    num_negative: int = 5,
) -> SliceMetrics:
    return SliceMetrics(
        slice_key=slice_key,
        num_examples=num_examples,
        num_positive=num_positive,
        num_negative=num_negative,
        auc=auc,
    )


def test_compare_slice_metrics_computes_candidate_minus_baseline_auc_delta() -> None:
    baseline = {
        "history=sparse": make_metrics(slice_key="history=sparse", auc=0.70),
    }
    candidate = {
        "history=sparse": make_metrics(slice_key="history=sparse", auc=0.65),
    }

    comparisons = compare_slice_metrics(baseline, candidate)

    assert comparisons["history=sparse"].auc_delta == pytest.approx(-0.05)


def test_compare_slice_metrics_positive_delta_means_candidate_improved() -> None:
    baseline = {
        "history=heavy": make_metrics(slice_key="history=heavy", auc=0.72),
    }
    candidate = {
        "history=heavy": make_metrics(slice_key="history=heavy", auc=0.80),
    }

    comparisons = compare_slice_metrics(baseline, candidate)

    assert comparisons["history=heavy"].auc_delta == pytest.approx(0.08)


def test_compare_slice_metrics_uses_union_of_slice_keys() -> None:
    baseline = {
        "history=sparse": make_metrics(slice_key="history=sparse", auc=0.70),
        "history=heavy": make_metrics(slice_key="history=heavy", auc=0.75),
    }
    candidate = {
        "history=sparse": make_metrics(slice_key="history=sparse", auc=0.72),
        "item_age=new": make_metrics(slice_key="item_age=new", auc=0.60),
    }

    comparisons = compare_slice_metrics(baseline, candidate)

    assert set(comparisons) == {
        "history=sparse",
        "history=heavy",
        "item_age=new",
    }


def test_compare_slice_metrics_missing_candidate_has_none_delta() -> None:
    baseline = {
        "history=heavy": make_metrics(slice_key="history=heavy", auc=0.75),
    }
    candidate: dict[str, SliceMetrics] = {}

    comparisons = compare_slice_metrics(baseline, candidate)
    comparison = comparisons["history=heavy"]

    assert comparison.baseline is baseline["history=heavy"]
    assert comparison.candidate is None
    assert comparison.auc_delta is None


def test_compare_slice_metrics_missing_baseline_has_none_delta() -> None:
    baseline: dict[str, SliceMetrics] = {}
    candidate = {
        "item_age=new": make_metrics(slice_key="item_age=new", auc=0.60),
    }

    comparisons = compare_slice_metrics(baseline, candidate)
    comparison = comparisons["item_age=new"]

    assert comparison.baseline is None
    assert comparison.candidate is candidate["item_age=new"]
    assert comparison.auc_delta is None


def test_compare_slice_metrics_undefined_baseline_auc_has_none_delta() -> None:
    baseline = {
        "category=beauty": make_metrics(slice_key="category=beauty", auc=None),
    }
    candidate = {
        "category=beauty": make_metrics(slice_key="category=beauty", auc=0.70),
    }

    comparisons = compare_slice_metrics(baseline, candidate)

    assert comparisons["category=beauty"].auc_delta is None


def test_compare_slice_metrics_undefined_candidate_auc_has_none_delta() -> None:
    baseline = {
        "category=beauty": make_metrics(slice_key="category=beauty", auc=0.70),
    }
    candidate = {
        "category=beauty": make_metrics(slice_key="category=beauty", auc=None),
    }

    comparisons = compare_slice_metrics(baseline, candidate)

    assert comparisons["category=beauty"].auc_delta is None


def test_largest_auc_regressions_returns_most_negative_deltas_first() -> None:
    comparisons = {
        "history=sparse": SliceComparison(
            slice_key="history=sparse",
            baseline=make_metrics(slice_key="history=sparse", auc=0.70),
            candidate=make_metrics(slice_key="history=sparse", auc=0.62),
            auc_delta=-0.08,
        ),
        "item_age=new": SliceComparison(
            slice_key="item_age=new",
            baseline=make_metrics(slice_key="item_age=new", auc=0.70),
            candidate=make_metrics(slice_key="item_age=new", auc=0.65),
            auc_delta=-0.05,
        ),
        "history=heavy": SliceComparison(
            slice_key="history=heavy",
            baseline=make_metrics(slice_key="history=heavy", auc=0.70),
            candidate=make_metrics(slice_key="history=heavy", auc=0.74),
            auc_delta=0.04,
        ),
    }

    regressions = largest_auc_regressions(comparisons, top_k=2)

    assert [comparison.slice_key for comparison in regressions] == [
        "history=sparse",
        "item_age=new",
    ]


def test_largest_auc_regressions_skips_none_deltas() -> None:
    comparisons = {
        "history=sparse": SliceComparison(
            slice_key="history=sparse",
            baseline=make_metrics(slice_key="history=sparse", auc=0.70),
            candidate=make_metrics(slice_key="history=sparse", auc=0.62),
            auc_delta=-0.08,
        ),
        "category=beauty": SliceComparison(
            slice_key="category=beauty",
            baseline=make_metrics(slice_key="category=beauty", auc=None),
            candidate=make_metrics(slice_key="category=beauty", auc=0.70),
            auc_delta=None,
        ),
    }

    regressions = largest_auc_regressions(comparisons, top_k=5)

    assert [comparison.slice_key for comparison in regressions] == ["history=sparse"]


def test_largest_auc_regressions_breaks_equal_deltas_by_slice_key() -> None:
    # All three deltas are identical -> ordering must fall back to slice_key,
    # and must not depend on input dict / set-union iteration order.
    forward = {
        "history=sparse": make_comparison(slice_key="history=sparse", auc_delta=-0.05),
        "item_age=new": make_comparison(slice_key="item_age=new", auc_delta=-0.05),
        "price_bucket=high": make_comparison(slice_key="price_bucket=high", auc_delta=-0.05),
    }
    reversed_order = {key: forward[key] for key in reversed(list(forward))}

    keys_forward = [c.slice_key for c in largest_auc_regressions(forward, top_k=3)]
    keys_reversed = [c.slice_key for c in largest_auc_regressions(reversed_order, top_k=3)]

    assert keys_forward == ["history=sparse", "item_age=new", "price_bucket=high"]
    assert keys_forward == keys_reversed  # deterministic regardless of input order


def test_diagnose_auc_regressions_breaks_equal_deltas_by_slice_key() -> None:
    forward = {
        "price_bucket=high": make_comparison(slice_key="price_bucket=high", auc_delta=-0.05),
        "history=sparse": make_comparison(slice_key="history=sparse", auc_delta=-0.05),
        "item_age=new": make_comparison(slice_key="item_age=new", auc_delta=-0.05),
    }
    keys = [d.slice_key for d in diagnose_auc_regressions(forward)]
    assert keys == ["history=sparse", "item_age=new", "price_bucket=high"]


def test_largest_auc_regressions_respects_top_k() -> None:
    comparisons = {
        "slice=a": SliceComparison(
            slice_key="slice=a",
            baseline=make_metrics(slice_key="slice=a", auc=0.80),
            candidate=make_metrics(slice_key="slice=a", auc=0.70),
            auc_delta=-0.10,
        ),
        "slice=b": SliceComparison(
            slice_key="slice=b",
            baseline=make_metrics(slice_key="slice=b", auc=0.80),
            candidate=make_metrics(slice_key="slice=b", auc=0.75),
            auc_delta=-0.05,
        ),
        "slice=c": SliceComparison(
            slice_key="slice=c",
            baseline=make_metrics(slice_key="slice=c", auc=0.80),
            candidate=make_metrics(slice_key="slice=c", auc=0.79),
            auc_delta=-0.01,
        ),
    }

    regressions = largest_auc_regressions(comparisons, top_k=1)

    assert len(regressions) == 1
    assert regressions[0].slice_key == "slice=a"

def make_comparison(
    *,
    slice_key: str,
    auc_delta: float | None,
    baseline_auc: float | None = 0.80,
    candidate_auc: float | None = 0.70,
) -> SliceComparison:
    baseline = make_metrics(slice_key=slice_key, auc=baseline_auc)
    candidate = make_metrics(slice_key=slice_key, auc=candidate_auc)

    return SliceComparison(
        slice_key=slice_key,
        baseline=baseline,
        candidate=candidate,
        auc_delta=auc_delta,
    )


def test_diagnose_auc_regressions_returns_diagnosis_objects() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=-0.05,
        )
    }

    diagnoses = diagnose_auc_regressions(comparisons)

    assert len(diagnoses) == 1
    assert isinstance(diagnoses[0], SliceDiagnosis)


def test_diagnose_auc_regressions_skips_none_deltas() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=None,
        )
    }

    diagnoses = diagnose_auc_regressions(comparisons)

    assert diagnoses == []


def test_diagnose_auc_regressions_respects_min_regression_threshold() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=-0.005,
        ),
        "item_age=new": make_comparison(
            slice_key="item_age=new",
            auc_delta=-0.02,
        ),
    }

    diagnoses = diagnose_auc_regressions(comparisons, min_regression=-0.01)

    assert [diagnosis.slice_key for diagnosis in diagnoses] == ["item_age=new"]


def test_diagnose_auc_regressions_sorts_most_negative_first() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=-0.03,
        ),
        "item_age=new": make_comparison(
            slice_key="item_age=new",
            auc_delta=-0.08,
        ),
        "price_bucket=high": make_comparison(
            slice_key="price_bucket=high",
            auc_delta=-0.05,
        ),
    }

    diagnoses = diagnose_auc_regressions(comparisons)

    assert [diagnosis.slice_key for diagnosis in diagnoses] == [
        "item_age=new",
        "price_bucket=high",
        "history=sparse",
    ]


def test_diagnose_auc_regressions_history_sparse_mapping() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.slice_key == "history=sparse"
    assert diagnosis.auc_delta == -0.05
    assert diagnosis.failure_mode == "sparse-user regression"
    assert "fallback features" in diagnosis.recommended_check
    assert "cold-start user" in diagnosis.recommended_check


def test_diagnose_auc_regressions_history_heavy_mapping() -> None:
    comparisons = {
        "history=heavy": make_comparison(
            slice_key="history=heavy",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.failure_mode == "heavy-user / sequence-history regression"
    assert "sequence truncation" in diagnosis.recommended_check
    assert "padding masks" in diagnosis.recommended_check


def test_diagnose_auc_regressions_item_age_new_mapping() -> None:
    comparisons = {
        "item_age=new": make_comparison(
            slice_key="item_age=new",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.failure_mode == "cold-start item regression"
    assert "item metadata" in diagnosis.recommended_check
    assert "multimodal" in diagnosis.recommended_check


def test_diagnose_auc_regressions_impression_negative_mapping() -> None:
    comparisons = {
        "negative_source=impression": make_comparison(
            slice_key="negative_source=impression",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.failure_mode == "hard-negative regression"
    assert "negative sampling mismatch" in diagnosis.recommended_check
    assert "serving-time candidate distribution" in diagnosis.recommended_check


def test_diagnose_auc_regressions_exploration_mapping() -> None:
    comparisons = {
        "exploration=exploration": make_comparison(
            slice_key="exploration=exploration",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.failure_mode == "exploration / discovery regression"
    assert "long-tail" in diagnosis.recommended_check
    assert "exploration candidates" in diagnosis.recommended_check


def test_diagnose_auc_regressions_high_price_mapping() -> None:
    comparisons = {
        "price_bucket=high": make_comparison(
            slice_key="price_bucket=high",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.failure_mode == "high-value item regression"
    assert "calibration" in diagnosis.recommended_check
    assert "CVR/GMV" in diagnosis.recommended_check


def test_diagnose_auc_regressions_generic_mapping_for_unknown_slice() -> None:
    comparisons = {
        "category=beauty": make_comparison(
            slice_key="category=beauty",
            auc_delta=-0.05,
        )
    }

    diagnosis = diagnose_auc_regressions(comparisons)[0]

    assert diagnosis.failure_mode == "generic slice regression"
    assert "feature distribution" in diagnosis.recommended_check
    assert "label balance" in diagnosis.recommended_check
    assert "segment-specific data quality" in diagnosis.recommended_check


def test_diagnose_auc_regressions_ignores_improvements() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=0.03,
        ),
        "item_age=new": make_comparison(
            slice_key="item_age=new",
            auc_delta=-0.04,
        ),
    }

    diagnoses = diagnose_auc_regressions(comparisons)

    assert [diagnosis.slice_key for diagnosis in diagnoses] == ["item_age=new"]

def test_render_backtest_report_includes_title_and_sections() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=-0.05,
            baseline_auc=0.70,
            candidate_auc=0.65,
        )
    }
    diagnoses = diagnose_auc_regressions(comparisons)

    report = render_backtest_report(
        comparisons,
        diagnoses,
        title="Candidate Model Debug Report",
    )

    assert "# Candidate Model Debug Report" in report
    assert "## Largest AUC regressions" in report
    assert "## Diagnosis hints" in report
    assert "## Interpretation reminder" in report


def test_render_backtest_report_includes_regression_table_values() -> None:
    comparisons = {
        "history=sparse": make_comparison(
            slice_key="history=sparse",
            auc_delta=-0.05,
            baseline_auc=0.70,
            candidate_auc=0.65,
        )
    }
    diagnoses = diagnose_auc_regressions(comparisons)

    report = render_backtest_report(comparisons, diagnoses)

    assert "history=sparse" in report
    assert "0.7000" in report
    assert "0.6500" in report
    assert "-0.0500" in report


def test_render_backtest_report_includes_diagnosis_hints() -> None:
    comparisons = {
        "item_age=new": make_comparison(
            slice_key="item_age=new",
            auc_delta=-0.08,
            baseline_auc=0.70,
            candidate_auc=0.62,
        )
    }
    diagnoses = diagnose_auc_regressions(comparisons)

    report = render_backtest_report(comparisons, diagnoses)

    assert "cold-start item regression" in report
    assert "item metadata" in report
    assert "multimodal" in report


def test_render_backtest_report_handles_no_regressions() -> None:
    comparisons = {
        "history=heavy": make_comparison(
            slice_key="history=heavy",
            auc_delta=0.03,
            baseline_auc=0.70,
            candidate_auc=0.73,
        )
    }
    diagnoses = diagnose_auc_regressions(comparisons)

    report = render_backtest_report(comparisons, diagnoses)

    assert "No AUC regressions crossed the diagnosis threshold." in report


def test_render_backtest_report_respects_top_k() -> None:
    comparisons = {
        "slice=a": make_comparison(slice_key="slice=a", auc_delta=-0.10),
        "slice=b": make_comparison(slice_key="slice=b", auc_delta=-0.05),
        "slice=c": make_comparison(slice_key="slice=c", auc_delta=-0.01),
    }
    diagnoses = diagnose_auc_regressions(comparisons)

    report = render_backtest_report(comparisons, diagnoses, top_k=1)

    assert "slice=a" in report
    assert "slice=b" not in report
    assert "slice=c" not in report