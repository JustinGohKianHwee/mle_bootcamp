"""Training + evaluation pipeline for CTR ranking experiments.

Promoted from scripts/run_day10b_sparse_feedback.py (Day 11) so both the Day-10B script
and the Day-11 experiment runner share one implementation. The core sampling / featurization
/ training behavior is the Day-10B manual-first logic, unchanged — only the signatures were
generalized (config -> explicit primitives) and small cleanups applied (POSITIVE_ACTIONS is
now a module constant).

Synthetic data only. Single 16 GB GPU.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bootcamp.data.synthetic_ecommerce import EcommerceData
from bootcamp.models.ranker import RankerMLP
from bootcamp.metrics.auc import binary_auc, grouped_auc
from bootcamp.sampling.negative_sampling import (
    sample_random_negatives,
    sample_impression_negatives,
)
from bootcamp.debugging.experiment_slices import (
    PredictionRow,
    SLICE_KEY_FNS,
    KNOWN_SLICES,
    group_by_slice,
)


NegativeSource = Literal["random", "impression"]

# Actions that count as a positive (click/cart/purchase) in the synthetic CTR label.
POSITIVE_ACTIONS = frozenset({"click", "add_to_cart", "purchase"})


@dataclass(frozen=True)
class TrainEvalResult:
    """Everything one training run produces (model + metrics + rows + cost)."""

    negative_source: str
    num_examples: int
    num_pos: int
    num_neg: int
    epoch_losses: list[float]
    auc: float
    gauc: float | None
    prediction_rows: list[PredictionRow]
    wall_clock_sec: float
    cuda_allocated_mb: float | None
    cuda_reserved_mb: float | None


# --------------------------------------------------------------------------- device utils


def resolve_device(name: str = "auto") -> torch.device:
    """Resolve a device name. "auto" -> cuda if available else cpu."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name in ("cpu", "cuda"):
        return torch.device(name)
    raise ValueError(f"device must be 'auto'|'cpu'|'cuda', got {name!r}")


def reset_cuda_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def read_cuda_stats(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    torch.cuda.synchronize()
    return (
        torch.cuda.max_memory_allocated() / 1e6,
        torch.cuda.max_memory_reserved() / 1e6,
    )


# ------------------------------------------------------------------- example construction


def build_examples_for_negative_source(
    data: EcommerceData,
    *,
    negative_source: NegativeSource,
    num_negatives_per_positive: int,
    seed: int,
) -> list[dict]:
    """Build pointwise CTR example dicts (positives + sampled negatives).

    Behavior preserved from Day-10B: positives = click/cart/purchase; random negatives
    exclude the user's positives; impression negatives are drawn from impressed-but-not-
    positive items (shortage -> skip). Metadata fields are for slicing only, not features.
    """
    rng = random.Random(seed)
    examples: list[dict] = []

    item_by_id = {item.item_id: item for item in data.items}
    all_item_ids = list(item_by_id.keys())

    impressed_items_by_user: dict[int, set[int]] = defaultdict(set)
    positive_items_by_user: dict[int, set[int]] = defaultdict(set)
    history_length_by_user: dict[int, int] = defaultdict(int)

    latest_timestamp = max(interaction.timestamp for interaction in data.interactions)
    first_seen_timestamp_by_item: dict[int, int] = {}

    for interaction in data.interactions:
        history_length_by_user[interaction.user_id] += 1
        item_id = interaction.item_id
        ts = interaction.timestamp

        if item_id not in first_seen_timestamp_by_item:
            first_seen_timestamp_by_item[item_id] = ts
        else:
            first_seen_timestamp_by_item[item_id] = min(first_seen_timestamp_by_item[item_id], ts)

        if interaction.action == "impression":
            impressed_items_by_user[interaction.user_id].add(item_id)

        if interaction.action in POSITIVE_ACTIONS:
            # A positive implies exposure even if there is no separate impression event.
            impressed_items_by_user[interaction.user_id].add(item_id)
            positive_items_by_user[interaction.user_id].add(item_id)

    def item_age_days(item_id: int) -> int:
        first_seen = first_seen_timestamp_by_item.get(item_id)
        if first_seen is None:
            return 0
        return int(max(0, latest_timestamp - first_seen))

    for interaction in data.interactions:
        if interaction.action not in POSITIVE_ACTIONS:
            continue

        user_id = interaction.user_id
        pos_item_id = interaction.item_id
        pos_item = item_by_id[pos_item_id]

        examples.append(
            {
                "user_id": user_id,
                "item_id": pos_item_id,
                "label": 1,
                "action": interaction.action,
                "category_id": pos_item.category_id,
                "brand_id": pos_item.brand_id,
                "price_bucket": pos_item.price_bucket,
                "user_history_length": history_length_by_user[user_id],
                "item_age_days": item_age_days(pos_item_id),
                "is_exploration": False,
                "negative_source": None,
            }
        )

        if negative_source == "random":
            neg_item_ids = sample_random_negatives(
                positive_item_id=pos_item_id,
                all_item_ids=all_item_ids,
                exclude_item_ids=positive_items_by_user[user_id],
                num_negatives=num_negatives_per_positive,
                rng=rng,
            )
        else:
            try:
                neg_item_ids = sample_impression_negatives(
                    positive_item_id=pos_item_id,
                    impressed_item_ids=impressed_items_by_user[user_id],
                    clicked_or_positive_item_ids=positive_items_by_user[user_id],
                    num_negatives=num_negatives_per_positive,
                    rng=rng,
                )
            except ValueError:
                # Not enough impression negatives for this anchor — skip rather than crash.
                neg_item_ids = []

        for neg_item_id in neg_item_ids:
            neg_item = item_by_id[neg_item_id]
            examples.append(
                {
                    "user_id": user_id,
                    "item_id": neg_item_id,
                    "label": 0,
                    "action": f"{negative_source}_negative",
                    "category_id": neg_item.category_id,
                    "brand_id": neg_item.brand_id,
                    "price_bucket": neg_item.price_bucket,
                    "user_history_length": history_length_by_user[user_id],
                    "item_age_days": item_age_days(neg_item_id),
                    "is_exploration": False,
                    "negative_source": negative_source,
                }
            )

    return examples


def featurize_examples(
    examples: list[dict],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, list[dict]]:
    """Pack example dicts into the 5 id LongTensors + float labels + slice metadata."""
    if not examples:
        raise ValueError("cannot featurize an empty examples list")

    feats = {
        "user_ids": torch.tensor([e["user_id"] for e in examples], dtype=torch.long),
        "item_ids": torch.tensor([e["item_id"] for e in examples], dtype=torch.long),
        "category_ids": torch.tensor([e["category_id"] for e in examples], dtype=torch.long),
        "brand_ids": torch.tensor([e["brand_id"] for e in examples], dtype=torch.long),
        "price_bucket_ids": torch.tensor([e["price_bucket"] for e in examples], dtype=torch.long),
    }
    y = torch.tensor([e["label"] for e in examples], dtype=torch.float32)

    metadata = [
        {
            "user_id": e["user_id"],
            "item_id": e["item_id"],
            "user_history_length": e.get("user_history_length", 0),
            "item_age_days": e.get("item_age_days", 0),
            "category": str(e["category_id"]),
            "price_bucket": str(e["price_bucket"]),
            "is_exploration": e.get("is_exploration", False),
            "negative_source": e.get("negative_source", None),
        }
        for e in examples
    ]
    return feats, y, metadata


# ----------------------------------------------------------------------------- model + fit


def build_ranker(
    *,
    n_users: int,
    n_items: int,
    n_categories: int,
    n_brands: int,
    n_price_buckets: int,
    embedding_dim: int,
    hidden_dim: int,
    dropout: float,
) -> RankerMLP:
    """Build a RankerMLP. num_items = n_items + 1 because item ids are 1-based (0 = PAD)."""
    return RankerMLP(
        num_users=n_users,
        num_items=n_items + 1,
        num_categories=n_categories,
        num_brands=n_brands,
        num_price_buckets=n_price_buckets,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )


def train_ranker(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    lr: float,
) -> list[float]:
    """Tiny BCE loop; returns per-epoch average losses (RankerMLP takes 5 id tensors)."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    epoch_losses: list[float] = []
    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0
        for batch in loader:
            user_ids, item_ids, category_ids, brand_ids, price_bucket_ids, y = (
                t.to(device) for t in batch
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(user_ids, item_ids, category_ids, brand_ids, price_bucket_ids)
            loss = loss_fn(logits, y.float())
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            num_batches += 1
        avg_loss = total_loss / max(num_batches, 1)
        epoch_losses.append(avg_loss)
        print(f"epoch={epoch} loss={avg_loss:.4f}")
    return epoch_losses


@torch.no_grad()
def predict_scores(
    model: nn.Module,
    feats: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> list[float]:
    """Return sigmoid scores for the featurized rows."""
    model.eval()
    num_rows = feats["user_ids"].shape[0]
    scores: list[float] = []
    for start in range(0, num_rows, batch_size):
        sl = slice(start, start + batch_size)
        logits = model(
            feats["user_ids"][sl].to(device),
            feats["item_ids"][sl].to(device),
            feats["category_ids"][sl].to(device),
            feats["brand_ids"][sl].to(device),
            feats["price_bucket_ids"][sl].to(device),
        )
        scores.extend(torch.sigmoid(logits).detach().cpu().tolist())
    return scores


def make_prediction_rows(
    scores: list[float],
    labels: list[int],
    metadata: list[dict],
    negative_source: NegativeSource,
) -> list[PredictionRow]:
    """Convert predictions into Day-10A PredictionRow objects (positives keep source=None)."""
    rows: list[PredictionRow] = []
    for score, label, meta in zip(scores, labels, metadata, strict=True):
        rows.append(
            PredictionRow(
                user_id=int(meta["user_id"]),
                item_id=int(meta["item_id"]),
                label=int(label),
                score=float(score),
                user_history_length=int(meta.get("user_history_length", 0)),
                item_age_days=int(meta.get("item_age_days", 0)),
                category=str(meta.get("category", "unknown")),
                price_bucket=str(meta.get("price_bucket", "unknown")),
                negative_source=meta.get("negative_source", negative_source),
                is_exploration=bool(meta.get("is_exploration", False)),
            )
        )
    return rows


def group_rows_all_slices(
    rows: list[PredictionRow],
    slice_names: tuple[str, ...] | list[str] = KNOWN_SLICES,
) -> dict[str, list[PredictionRow]]:
    """Group rows across several slice dimensions into one keyed dict (keys are prefixed)."""
    grouped: dict[str, list[PredictionRow]] = {}
    for name in slice_names:
        grouped.update(group_by_slice(rows, name, SLICE_KEY_FNS[name]))
    return grouped


# ------------------------------------------------------------------- one end-to-end run


def train_and_evaluate(
    data: EcommerceData,
    *,
    negative_source: NegativeSource,
    num_negatives_per_positive: int,
    n_users: int,
    n_items: int,
    n_categories: int,
    n_brands: int,
    n_price_buckets: int,
    embedding_dim: int,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> TrainEvalResult:
    """Build examples -> train RankerMLP -> predict -> AUC/GAUC -> PredictionRows.

    NOTE: evaluation is in-sample (scores the training rows). A shared held-out eval set
    is a deferred, manual-first modeling fix (see STATE / Day-10B doc).
    """
    reset_cuda_stats(device)
    started = time.perf_counter()

    examples = build_examples_for_negative_source(
        data,
        negative_source=negative_source,
        num_negatives_per_positive=num_negatives_per_positive,
        seed=seed,
    )
    num_pos = sum(1 for e in examples if e["label"] == 1)
    num_neg = sum(1 for e in examples if e["label"] == 0)
    print(
        f"negative_source={negative_source} num_examples={len(examples)} "
        f"num_pos={num_pos} num_neg={num_neg}"
    )

    feats, y, metadata = featurize_examples(examples)

    dataset = TensorDataset(
        feats["user_ids"],
        feats["item_ids"],
        feats["category_ids"],
        feats["brand_ids"],
        feats["price_bucket_ids"],
        y,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model = build_ranker(
        n_users=n_users,
        n_items=n_items,
        n_categories=n_categories,
        n_brands=n_brands,
        n_price_buckets=n_price_buckets,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    epoch_losses = train_ranker(model, loader, device, epochs=epochs, lr=lr)

    scores = predict_scores(model, feats, device, batch_size)
    labels = [int(v) for v in y.detach().cpu().tolist()]

    auc = binary_auc(labels=labels, scores=scores)
    user_ids = [m["user_id"] for m in metadata]
    try:
        gauc: float | None = grouped_auc(
            group_ids=user_ids, labels=labels, scores=scores, weighted=True
        )
    except ValueError:
        gauc = None

    prediction_rows = make_prediction_rows(scores, labels, metadata, negative_source)

    wall_clock_sec = time.perf_counter() - started
    cuda_allocated_mb, cuda_reserved_mb = read_cuda_stats(device)

    return TrainEvalResult(
        negative_source=negative_source,
        num_examples=len(examples),
        num_pos=num_pos,
        num_neg=num_neg,
        epoch_losses=epoch_losses,
        auc=auc,
        gauc=gauc,
        prediction_rows=prediction_rows,
        wall_clock_sec=wall_clock_sec,
        cuda_allocated_mb=cuda_allocated_mb,
        cuda_reserved_mb=cuda_reserved_mb,
    )
