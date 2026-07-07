"""Tests for run-folder IO (torch-free)."""

from __future__ import annotations

from bootcamp.debugging.backtest_report import SliceMetrics
from bootcamp.debugging.experiment_slices import PredictionRow
from bootcamp.experiment.run_folder import (
    PREDICTIONS_FILE,
    deserialize_slice_metrics,
    read_run_folder,
    serialize_slice_metrics,
    write_run_folder,
)


def _slice_metrics() -> dict[str, SliceMetrics]:
    return {
        "history=sparse": SliceMetrics("history=sparse", 10, 4, 6, 0.75),
        "category=beauty": SliceMetrics("category=beauty", 3, 3, 0, None),  # undefined AUC
    }


def test_write_then_read_round_trips(tmp_path) -> None:
    run_dir = tmp_path / "run_a"
    write_run_folder(
        run_dir,
        config_snapshot={"run_id": "run_a", "seed": 42},
        metrics={"auc": 0.8, "gauc": 0.79, "run_id": "run_a"},
        slice_metrics=_slice_metrics(),
        eval_report_md="# report\n",
    )

    loaded = read_run_folder(run_dir)
    assert loaded.config["run_id"] == "run_a"
    assert loaded.metrics["auc"] == 0.8
    assert loaded.slice_metrics["history=sparse"].auc == 0.75
    assert loaded.slice_metrics["category=beauty"].auc is None  # None survives round-trip


def test_slice_metrics_serialization_is_sorted() -> None:
    records = serialize_slice_metrics(_slice_metrics())
    keys = [r["slice_key"] for r in records]
    assert keys == sorted(keys)
    assert deserialize_slice_metrics(records) == _slice_metrics()


def test_predictions_written_only_when_provided(tmp_path) -> None:
    rows = [PredictionRow(1, 10, 1, 0.9, 5, 3, "beauty", "low")]

    no_pred = tmp_path / "no_pred"
    write_run_folder(no_pred, config_snapshot={}, metrics={}, slice_metrics={},
                     eval_report_md="x", predictions=None)
    assert not (no_pred / PREDICTIONS_FILE).exists()

    with_pred = tmp_path / "with_pred"
    write_run_folder(with_pred, config_snapshot={}, metrics={}, slice_metrics={},
                     eval_report_md="x", predictions=rows)
    lines = (with_pred / PREDICTIONS_FILE).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert '"item_id": 10' in lines[0]


def test_expected_files_exist(tmp_path) -> None:
    run_dir = write_run_folder(
        tmp_path / "run_b",
        config_snapshot={"run_id": "run_b"},
        metrics={"auc": 0.5},
        slice_metrics=_slice_metrics(),
        eval_report_md="# r\n",
    )
    for name in ("config.json", "metrics.json", "slice_metrics.json", "eval_report.md"):
        assert (run_dir / name).exists()
