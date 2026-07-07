"""Tests for experiment config loading + validation (torch-free)."""

from __future__ import annotations

import json

import pytest

from bootcamp.experiment.config import ExperimentConfig, load_config, parse_config


def _valid_raw() -> dict:
    return {
        "run_id": "unit_test",
        "seed": 7,
        "device": "cpu",
        "data": {"n_users": 8, "n_items": 20, "n_categories": 4, "n_brands": 3,
                 "n_price_buckets": 5, "avg_events_per_user": 6},
        "model": {"type": "ranker_mlp", "embedding_dim": 8, "hidden_dim": 16, "dropout": 0.1},
        "sampler": {"negative_source": "impression", "num_negatives_per_positive": 2},
        "train": {"epochs": 2, "batch_size": 64, "lr": 0.01},
        "eval": {"slices": ["history", "category"], "regression_top_k": 5,
                 "write_predictions": False},
        "output": {"dir": "outputs"},
    }


def test_parse_valid_config() -> None:
    cfg = parse_config(_valid_raw())
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.run_id == "unit_test"
    assert cfg.sampler.negative_source == "impression"
    assert cfg.eval.slices == ("history", "category")


def test_defaults_fill_when_sections_absent() -> None:
    cfg = parse_config({"run_id": "minimal"})
    assert cfg.seed == 42
    assert cfg.device == "auto"
    assert cfg.model.type == "ranker_mlp"
    assert cfg.sampler.negative_source == "random"
    assert cfg.eval.write_predictions is True


def test_to_dict_round_trips() -> None:
    cfg = parse_config(_valid_raw())
    again = parse_config(cfg.to_dict())
    assert again == cfg


def test_load_config_from_file(tmp_path) -> None:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(_valid_raw()), encoding="utf-8")
    cfg = load_config(path)
    assert cfg.run_id == "unit_test"


def test_missing_run_id_rejected() -> None:
    raw = _valid_raw()
    del raw["run_id"]
    with pytest.raises(ValueError, match="run_id"):
        parse_config(raw)


def test_invalid_negative_source_rejected() -> None:
    raw = _valid_raw()
    raw["sampler"]["negative_source"] = "in_batch"
    with pytest.raises(ValueError, match="negative_source"):
        parse_config(raw)


def test_negative_int_rejected() -> None:
    raw = _valid_raw()
    raw["data"]["n_users"] = -1
    with pytest.raises(ValueError, match="n_users"):
        parse_config(raw)


def test_unknown_top_level_key_rejected() -> None:
    raw = _valid_raw()
    raw["mystery"] = 1
    with pytest.raises(ValueError, match="unknown key"):
        parse_config(raw)


def test_unknown_sub_key_rejected() -> None:
    raw = _valid_raw()
    raw["train"]["momentum"] = 0.9
    with pytest.raises(ValueError, match="train"):
        parse_config(raw)


def test_unknown_slice_rejected() -> None:
    raw = _valid_raw()
    raw["eval"]["slices"] = ["history", "not_a_slice"]
    with pytest.raises(ValueError, match="unknown slice"):
        parse_config(raw)


def test_invalid_device_rejected() -> None:
    raw = _valid_raw()
    raw["device"] = "tpu"
    with pytest.raises(ValueError, match="device"):
        parse_config(raw)


def test_dropout_out_of_range_rejected() -> None:
    raw = _valid_raw()
    raw["model"]["dropout"] = 1.0
    with pytest.raises(ValueError, match="dropout"):
        parse_config(raw)
