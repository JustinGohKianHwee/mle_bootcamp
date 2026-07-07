"""Experiment configuration: strict JSON (stdlib) -> validated dataclasses.

No new dependencies (JSON only). Torch-free so config tests stay light. The config is
small and explicit today but leaves named seams for the future platform (data.path,
model.checkpoint_path, eval.holdout_frac) — those keys are NOT accepted yet and will be
rejected as unknown until implemented.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bootcamp.debugging.experiment_slices import KNOWN_SLICES

VALID_DEVICES = ("auto", "cpu", "cuda")
VALID_MODEL_TYPES = ("ranker_mlp",)
VALID_NEGATIVE_SOURCES = ("random", "impression")


@dataclass(frozen=True)
class DataConfig:
    n_users: int = 512
    n_items: int = 1_000
    n_categories: int = 20
    n_brands: int = 50
    n_price_buckets: int = 10
    avg_events_per_user: int = 30


@dataclass(frozen=True)
class ModelConfig:
    type: str = "ranker_mlp"
    embedding_dim: int = 32
    hidden_dim: int = 64
    dropout: float = 0.0


@dataclass(frozen=True)
class SamplerConfig:
    negative_source: str = "random"
    num_negatives_per_positive: int = 3


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 3
    batch_size: int = 512
    lr: float = 1e-3


@dataclass(frozen=True)
class EvalConfig:
    slices: tuple[str, ...] = KNOWN_SLICES
    regression_top_k: int = 10
    write_predictions: bool = True


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "outputs"


@dataclass(frozen=True)
class ExperimentConfig:
    run_id: str
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable snapshot (tuples become lists)."""
        return asdict(self)


# --------------------------------------------------------------------------- validation


def _require_positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _reject_unknown(section: str, provided: dict, allowed: set[str]) -> None:
    unknown = set(provided) - allowed
    if unknown:
        raise ValueError(f"unknown key(s) in '{section}': {sorted(unknown)}")


def _parse_data(raw: dict) -> DataConfig:
    _reject_unknown("data", raw, set(DataConfig.__dataclass_fields__))
    cfg = DataConfig(**raw)
    for name in ("n_users", "n_items", "n_categories", "n_brands", "n_price_buckets",
                 "avg_events_per_user"):
        _require_positive_int(getattr(cfg, name), f"data.{name}")
    if cfg.n_categories > cfg.n_items:
        raise ValueError("data.n_categories cannot exceed data.n_items")
    return cfg


def _parse_model(raw: dict) -> ModelConfig:
    _reject_unknown("model", raw, set(ModelConfig.__dataclass_fields__))
    cfg = ModelConfig(**raw)
    if cfg.type not in VALID_MODEL_TYPES:
        raise ValueError(f"model.type must be one of {VALID_MODEL_TYPES}, got {cfg.type!r}")
    _require_positive_int(cfg.embedding_dim, "model.embedding_dim")
    _require_positive_int(cfg.hidden_dim, "model.hidden_dim")
    if not (isinstance(cfg.dropout, (int, float)) and 0.0 <= cfg.dropout < 1.0):
        raise ValueError(f"model.dropout must be in [0, 1), got {cfg.dropout!r}")
    return cfg


def _parse_sampler(raw: dict) -> SamplerConfig:
    _reject_unknown("sampler", raw, set(SamplerConfig.__dataclass_fields__))
    cfg = SamplerConfig(**raw)
    if cfg.negative_source not in VALID_NEGATIVE_SOURCES:
        raise ValueError(
            f"sampler.negative_source must be one of {VALID_NEGATIVE_SOURCES}, "
            f"got {cfg.negative_source!r}"
        )
    _require_positive_int(cfg.num_negatives_per_positive, "sampler.num_negatives_per_positive")
    return cfg


def _parse_train(raw: dict) -> TrainConfig:
    _reject_unknown("train", raw, set(TrainConfig.__dataclass_fields__))
    cfg = TrainConfig(**raw)
    _require_positive_int(cfg.epochs, "train.epochs")
    _require_positive_int(cfg.batch_size, "train.batch_size")
    if not (isinstance(cfg.lr, (int, float)) and cfg.lr > 0):
        raise ValueError(f"train.lr must be > 0, got {cfg.lr!r}")
    return cfg


def _parse_eval(raw: dict) -> EvalConfig:
    _reject_unknown("eval", raw, set(EvalConfig.__dataclass_fields__))
    slices = tuple(raw.get("slices", KNOWN_SLICES))
    unknown_slices = set(slices) - set(KNOWN_SLICES)
    if unknown_slices:
        raise ValueError(
            f"eval.slices has unknown slice(s): {sorted(unknown_slices)}; "
            f"known: {list(KNOWN_SLICES)}"
        )
    cfg = EvalConfig(
        slices=slices,
        regression_top_k=raw.get("regression_top_k", 10),
        write_predictions=raw.get("write_predictions", True),
    )
    _require_positive_int(cfg.regression_top_k, "eval.regression_top_k")
    if not isinstance(cfg.write_predictions, bool):
        raise ValueError("eval.write_predictions must be a bool")
    return cfg


def _parse_output(raw: dict) -> OutputConfig:
    _reject_unknown("output", raw, set(OutputConfig.__dataclass_fields__))
    cfg = OutputConfig(**raw)
    if not isinstance(cfg.dir, str) or not cfg.dir:
        raise ValueError("output.dir must be a non-empty string")
    return cfg


def parse_config(raw: dict) -> ExperimentConfig:
    """Validate a raw dict into an ExperimentConfig (raises ValueError on any problem)."""
    allowed_top = {"run_id", "data", "model", "sampler", "train", "eval", "output",
                   "seed", "device"}
    _reject_unknown("<top-level>", raw, allowed_top)

    if "run_id" not in raw:
        raise ValueError("missing required key: run_id")
    run_id = raw["run_id"]
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")

    device = raw.get("device", "auto")
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")

    seed = raw.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an int, got {seed!r}")

    return ExperimentConfig(
        run_id=run_id,
        data=_parse_data(raw.get("data", {})),
        model=_parse_model(raw.get("model", {})),
        sampler=_parse_sampler(raw.get("sampler", {})),
        train=_parse_train(raw.get("train", {})),
        eval=_parse_eval(raw.get("eval", {})),
        output=_parse_output(raw.get("output", {})),
        seed=seed,
        device=device,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment config from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config file must contain a JSON object")
    return parse_config(raw)
