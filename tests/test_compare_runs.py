"""Tests for run-vs-run comparison (torch-free)."""

from __future__ import annotations

import copy

from bootcamp.debugging.backtest_report import SliceMetrics, compare_slice_metrics
from bootcamp.experiment.compare import compare_run_folders, render_compare_report
from bootcamp.experiment.run_folder import write_run_folder


def _make_run(tmp_path, run_id, *, auc, gauc, slice_metrics):
    run_dir = tmp_path / run_id
    write_run_folder(
        run_dir,
        config_snapshot={"run_id": run_id},
        metrics={"run_id": run_id, "auc": auc, "gauc": gauc},
        slice_metrics=slice_metrics,
        eval_report_md="# r\n",
    )
    return run_dir


def _sm(key, auc):
    return SliceMetrics(key, 10, 5, 5, auc)


def test_global_deltas_are_candidate_minus_baseline(tmp_path) -> None:
    base = _make_run(tmp_path, "base", auc=0.80, gauc=0.78,
                     slice_metrics={"history=sparse": _sm("history=sparse", 0.80)})
    cand = _make_run(tmp_path, "cand", auc=0.86, gauc=0.83,
                     slice_metrics={"history=sparse": _sm("history=sparse", 0.70)})

    result = compare_run_folders(base, cand)
    assert result.global_deltas["auc"] == round(0.86 - 0.80, 6) or abs(
        result.global_deltas["auc"] - 0.06
    ) < 1e-9
    assert abs(result.global_deltas["gauc"] - (0.83 - 0.78)) < 1e-9


def test_slice_regression_tie_order_is_deterministic(tmp_path) -> None:
    # Two slices regress by the same -0.05 delta -> order must fall back to slice_key.
    base = _make_run(
        tmp_path, "base2", auc=0.8, gauc=0.8,
        slice_metrics={
            "item_age=new": _sm("item_age=new", 0.80),
            "history=sparse": _sm("history=sparse", 0.80),
        },
    )
    cand = _make_run(
        tmp_path, "cand2", auc=0.8, gauc=0.8,
        slice_metrics={
            "item_age=new": _sm("item_age=new", 0.75),
            "history=sparse": _sm("history=sparse", 0.75),
        },
    )
    result = compare_run_folders(base, cand)
    keys = [d.slice_key for d in result.diagnoses]
    assert keys == ["history=sparse", "item_age=new"]


def test_render_compare_report_has_sections(tmp_path) -> None:
    base = _make_run(tmp_path, "b", auc=0.8, gauc=0.8,
                     slice_metrics={"history=sparse": _sm("history=sparse", 0.8)})
    cand = _make_run(tmp_path, "c", auc=0.7, gauc=0.7,
                     slice_metrics={"history=sparse": _sm("history=sparse", 0.7)})
    report = render_compare_report(compare_run_folders(base, cand))
    assert "## Global metric deltas (candidate - baseline)" in report
    assert "## Slice comparison" in report
    assert "history=sparse" in report


def test_compare_does_not_mutate_inputs() -> None:
    baseline = {"history=sparse": _sm("history=sparse", 0.80)}
    candidate = {"history=sparse": _sm("history=sparse", 0.70)}
    baseline_copy = copy.deepcopy(baseline)
    candidate_copy = copy.deepcopy(candidate)

    compare_slice_metrics(baseline_metrics=baseline, candidate_metrics=candidate)

    assert baseline == baseline_copy
    assert candidate == candidate_copy
