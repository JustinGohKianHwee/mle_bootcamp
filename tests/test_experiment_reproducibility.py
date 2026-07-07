"""Fixed-seed reproducibility + run-folder production (tiny CPU config)."""

from __future__ import annotations

import json

from bootcamp.experiment.config import parse_config
from bootcamp.experiment.runner import run_experiment


def _tiny_raw(run_id: str, out_dir: str) -> dict:
    return {
        "run_id": run_id,
        "seed": 123,
        "device": "cpu",  # force CPU for deterministic reproducibility
        "data": {"n_users": 24, "n_items": 40, "n_categories": 4, "n_brands": 5,
                 "n_price_buckets": 4, "avg_events_per_user": 8},
        "model": {"type": "ranker_mlp", "embedding_dim": 8, "hidden_dim": 16, "dropout": 0.0},
        "sampler": {"negative_source": "random", "num_negatives_per_positive": 2},
        "train": {"epochs": 2, "batch_size": 64, "lr": 0.01},
        "eval": {"slices": ["history", "category"], "regression_top_k": 5,
                 "write_predictions": False},
        "output": {"dir": out_dir},
    }


def _metrics(run_dir) -> dict:
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def test_same_seed_gives_identical_metrics(tmp_path) -> None:
    out = str(tmp_path)
    dir_a = run_experiment(parse_config(_tiny_raw("repro_a", out)))
    dir_b = run_experiment(parse_config(_tiny_raw("repro_b", out)))

    ma, mb = _metrics(dir_a), _metrics(dir_b)
    assert ma["auc"] == mb["auc"]
    assert ma["gauc"] == mb["gauc"]
    assert ma["epoch_losses"] == mb["epoch_losses"]
    assert ma["num_examples"] == mb["num_examples"]


def test_run_folder_files_are_written(tmp_path) -> None:
    run_dir = run_experiment(parse_config(_tiny_raw("files", str(tmp_path))))
    for name in ("config.json", "metrics.json", "slice_metrics.json", "eval_report.md"):
        assert (run_dir / name).exists()
    # write_predictions=False -> no predictions.jsonl
    assert not (run_dir / "predictions.jsonl").exists()
    # resolved device recorded in the snapshot
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["resolved_device"] == "cpu"
