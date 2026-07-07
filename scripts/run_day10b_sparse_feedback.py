"""Day 10B — sparse-feedback integration + GPU-aware training run.

Goal:
Train one tiny CTR scorer twice:
1. with random negatives
2. with impression negatives

Then compare:
- global AUC / grouped AUC
- slice AUC via the Day-10A debugging harness
- basic CUDA memory + wall-clock stats

This is intentionally small and explicit.
No AMP/BF16 yet.
No full run-folder framework yet.

MANUAL-FIRST (Day 10B): the two functions that raise NotImplementedError below
(`build_examples_for_negative_source`, `featurize_examples`) are yours to write — they wire
the Day-9 samplers and the featurization. Everything else here is already matched to your
current signatures, so once you fill those two in the script should run end to end.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from collections import defaultdict
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.models.ranker import RankerMLP
from bootcamp.metrics.auc import binary_auc, grouped_auc

# Day-9 samplers you will wire inside build_examples_for_negative_source(...).
from bootcamp.sampling.negative_sampling import (  # noqa: F401  (used when you fill the stub)
    build_pointwise_examples,
    sample_random_negatives,
    sample_impression_negatives,
)

from bootcamp.debugging.experiment_slices import (
    PredictionRow,
    group_by_slice,
    history_bucket,
    item_age_bucket,
    category_bucket,
    price_bucket,
    negative_source_bucket,
)
from bootcamp.debugging.backtest_report import (
    compute_slice_metrics,
    compare_slice_metrics,
    diagnose_auc_regressions,
    render_backtest_report,
)


NegativeSource = Literal["random", "impression"]


@dataclass(frozen=True)
class Day10BConfig:
    seed: int = 42

    # Synthetic e-commerce generator (matches EcommerceConfig fields).
    n_users: int = 512
    n_items: int = 1_000
    n_categories: int = 20
    n_brands: int = 50
    n_price_buckets: int = 10
    avg_events_per_user: int = 30

    # RankerMLP dims.
    embedding_dim: int = 32
    hidden_dim: int = 64
    dropout: float = 0.0

    # Training.
    batch_size: int = 512
    epochs: int = 3
    lr: float = 1e-3

    num_negatives_per_positive: int = 3

    output_dir: Path = Path("outputs/day10b_sparse_feedback")


@dataclass(frozen=True)
class TrainResult:
    negative_source: NegativeSource
    auc: float
    gauc: float | None
    prediction_rows: list[PredictionRow]
    wall_clock_sec: float
    cuda_allocated_mb: float | None
    cuda_reserved_mb: float | None


def get_device() -> torch.device:
    """Return cuda if available, otherwise cpu."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def reset_cuda_stats(device: torch.device) -> None:
    """Reset CUDA peak stats before a run."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def read_cuda_stats(device: torch.device) -> tuple[float | None, float | None]:
    """Return peak allocated/reserved memory in MB."""
    if device.type != "cuda":
        return None, None

    torch.cuda.synchronize()
    allocated = torch.cuda.max_memory_allocated() / 1e6
    reserved = torch.cuda.max_memory_reserved() / 1e6
    return allocated, reserved


def build_examples_for_negative_source(data, negative_source, config):
    rng = random.Random(config.seed)
    examples = []

    item_by_id = {item.item_id: item for item in data.items}
    all_item_ids = list(item_by_id.keys())

    # Precompute per-user metadata first.
    impressed_items_by_user = defaultdict(set)
    positive_items_by_user = defaultdict(set)
    history_length_by_user = defaultdict(int)

    latest_timestamp = max(interaction.timestamp for interaction in data.interactions)
    first_seen_timestamp_by_item = {}

    for interaction in data.interactions:
        history_length_by_user[interaction.user_id] += 1
        item_id = interaction.item_id
        timestamp = interaction.timestamp

        if item_id not in first_seen_timestamp_by_item:
            first_seen_timestamp_by_item[item_id] = timestamp
        else:
            first_seen_timestamp_by_item[item_id] = min(
                first_seen_timestamp_by_item[item_id],
                timestamp,
            )

        POSITIVE_ACTIONS = {"click", "add_to_cart", "purchase"}

        if interaction.action == "impression":
            impressed_items_by_user[interaction.user_id].add(interaction.item_id)

        if interaction.action in POSITIVE_ACTIONS:
            # A click/cart/purchase implies the user must have been exposed to the item,
            # even if the synthetic log does not contain a separate impression event.
            impressed_items_by_user[interaction.user_id].add(interaction.item_id)
            positive_items_by_user[interaction.user_id].add(interaction.item_id)
    def get_item_age_days(item_id: int) -> int:
            """Synthetic item age proxy.

            If item never appeared in interactions, treat it as brand-new.
            """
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

        examples.append({
            "user_id": user_id,
            "item_id": pos_item_id,
            "label": 1,
            "action": interaction.action,
            "category_id": pos_item.category_id,
            "brand_id": pos_item.brand_id,
            "price_bucket": pos_item.price_bucket,
            "user_history_length": history_length_by_user[user_id],
            "item_age_days": get_item_age_days(pos_item_id),
            "is_exploration": False,
            "negative_source": None,
        })
        
        if negative_source == "random":
            neg_item_ids = sample_random_negatives(
                positive_item_id=pos_item_id,
                all_item_ids=all_item_ids,
                exclude_item_ids=positive_items_by_user[user_id],
                num_negatives=config.num_negatives_per_positive,
                rng=rng,
            )

        else:
            try:
                neg_item_ids = sample_impression_negatives(
                    positive_item_id=pos_item_id,
                    impressed_item_ids=impressed_items_by_user[user_id],
                    clicked_or_positive_item_ids=positive_items_by_user[user_id],
                    num_negatives=config.num_negatives_per_positive,
                    rng=rng,
                )
            except ValueError:
                # Not enough valid impression negatives for this positive anchor.
                # Skip negatives for this row rather than crashing the whole run.
                neg_item_ids = []

        for neg_item_id in neg_item_ids:
            neg_item = item_by_id[neg_item_id]

            examples.append({
                "user_id": user_id,
                "item_id": neg_item_id,
                "label": 0,
                "action": f"{negative_source}_negative",
                "category_id": neg_item.category_id,
                "brand_id": neg_item.brand_id,
                "price_bucket": neg_item.price_bucket,
                "user_history_length": history_length_by_user[user_id],
                "item_age_days": get_item_age_days(neg_item_id),
                "is_exploration": False,
                "negative_source": negative_source,
            })

    return examples



def featurize_examples(
    examples: list[dict],
    data,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, list[dict]]:
    """Convert example dicts into RankerMLP inputs (MANUAL-FIRST — fill this in).

    RankerMLP.forward signature is:
        forward(user_ids, item_ids, category_ids, brand_ids, price_bucket_ids) -> (B,)
    with all five inputs 1-D LongTensors of shape (B,).

    Returns:
        feats: dict with five LongTensors, keys:
            "user_ids", "item_ids", "category_ids", "brand_ids", "price_bucket_ids"
        y: FloatTensor (B,) of 0/1 labels
        metadata: list[dict] length B, carrying the slice fields
            (user_id, item_id, user_history_length, item_age_days, category, price_bucket,
             is_exploration, negative_source) so make_prediction_rows can build PredictionRows.
    """
    if not examples:
        raise ValueError("cannot featurize empty examples list")
    user_ids = torch.tensor([ex["user_id"] for ex in examples], dtype=torch.long)
    item_ids = torch.tensor([ex["item_id"] for ex in examples], dtype=torch.long)
    category_ids = torch.tensor([ex["category_id"] for ex in examples], dtype=torch.long)
    brand_ids = torch.tensor([ex["brand_id"] for ex in examples], dtype=torch.long)
    price_bucket_ids = torch.tensor([ex["price_bucket"] for ex in examples], dtype=torch.long)
    y = torch.tensor([ex["label"] for ex in examples], dtype=torch.float32)
    feats = {
        "user_ids": user_ids,
        "item_ids": item_ids,
        "category_ids": category_ids,
        "brand_ids": brand_ids,
        "price_bucket_ids": price_bucket_ids,
    }
    metadata = []
    for ex in examples:
        metadata.append(
            {
                "user_id": ex["user_id"],
                "item_id": ex["item_id"],
                "user_history_length": ex.get("user_history_length", 0),
                "item_age_days": ex.get("item_age_days", 0),

                "category": str(ex["category_id"]),
                "price_bucket": str(ex["price_bucket"]),

                "is_exploration": ex.get("is_exploration", False),
                "negative_source": ex.get("negative_source", None),
                "action": ex.get("action", None),
            }
        )
    return feats, y, metadata



def train_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: Day10BConfig,
) -> None:
    """Tiny BCE training loop (RankerMLP takes 5 id tensors, returns (B,) logits)."""
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(config.epochs):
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
        print(f"epoch={epoch} loss={avg_loss:.4f}")


@torch.no_grad()
def predict(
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
        probs = torch.sigmoid(logits)
        scores.extend(probs.detach().cpu().tolist())

    return scores


def make_prediction_rows(
    scores: list[float],
    labels: list[int],
    metadata: list[dict],
    negative_source: NegativeSource,
) -> list[PredictionRow]:
    """Convert predictions into Day-10A PredictionRow objects.

    PredictionRow fields (current signature):
        user_id, item_id, label, score, user_history_length, item_age_days,
        category, price_bucket, negative_source=None, is_exploration=False
    Positives should carry negative_source=None (metadata may override per row).
    """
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
                # Positives should be None; negatives carry the run's source.
                negative_source=meta.get("negative_source", negative_source),
                is_exploration=bool(meta.get("is_exploration", False)),
            )
        )

    return rows


def run_one_training_comparison(
    data,
    negative_source: NegativeSource,
    config: Day10BConfig,
    device: torch.device,
) -> TrainResult:
    """Train and evaluate one model for one negative source."""
    print(f"\n=== Training with {negative_source} negatives ===")

    reset_cuda_stats(device)
    started = time.perf_counter()

    examples = build_examples_for_negative_source(
        data=data,
        negative_source=negative_source,
        config=config,
    )
    num_pos = sum(ex["label"] == 1 for ex in examples)
    num_neg = sum(ex["label"] == 0 for ex in examples)

    print(
        f"negative_source={negative_source} "
        f"num_examples={len(examples)} "
        f"num_pos={num_pos} "
        f"num_neg={num_neg}"
    )

    feats, y, metadata = featurize_examples(examples, data)

    dataset = TensorDataset(
        feats["user_ids"],
        feats["item_ids"],
        feats["category_ids"],
        feats["brand_ids"],
        feats["price_bucket_ids"],
        y,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = RankerMLP(
        num_users=config.n_users,
        num_items=config.n_items + 1,  # item ids are 1..n_items (0 = PAD)
        num_categories=config.n_categories,
        num_brands=config.n_brands,
        num_price_buckets=config.n_price_buckets,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    ).to(device)

    train_model(model=model, loader=loader, device=device, config=config)

    scores = predict(
        model=model,
        feats=feats,
        device=device,
        batch_size=config.batch_size,
    )

    labels = [int(v) for v in y.detach().cpu().tolist()]

    auc = binary_auc(labels=labels, scores=scores)

    # Group by user_id for GAUC / UAUC-style metric (undefined if no valid groups).
    user_ids = [meta["user_id"] for meta in metadata]
    try:
        gauc: float | None = grouped_auc(
            group_ids=user_ids,
            labels=labels,
            scores=scores,
            weighted=True,
        )
    except ValueError:
        gauc = None

    prediction_rows = make_prediction_rows(
        scores=scores,
        labels=labels,
        metadata=metadata,
        negative_source=negative_source,
    )

    wall_clock_sec = time.perf_counter() - started
    cuda_allocated_mb, cuda_reserved_mb = read_cuda_stats(device)

    return TrainResult(
        negative_source=negative_source,
        auc=auc,
        gauc=gauc,
        prediction_rows=prediction_rows,
        wall_clock_sec=wall_clock_sec,
        cuda_allocated_mb=cuda_allocated_mb,
        cuda_reserved_mb=cuda_reserved_mb,
    )


def group_rows_all_slices(rows: list[PredictionRow]) -> dict[str, list[PredictionRow]]:
    """Group rows across several slice dimensions into one keyed dict.

    Keys are prefixed by slice name (e.g. "history=sparse", "item_age=new"), so the
    dimensions don't collide. Feeds compute_slice_metrics(...).
    """
    grouped: dict[str, list[PredictionRow]] = {}
    grouped.update(group_by_slice(rows, "history", history_bucket))
    grouped.update(group_by_slice(rows, "item_age", item_age_bucket))
    grouped.update(group_by_slice(rows, "negative_source", negative_source_bucket))
    grouped.update(group_by_slice(rows, "category", category_bucket))
    grouped.update(group_by_slice(rows, "price", price_bucket))
    return grouped


def write_summary_report(
    random_result: TrainResult,
    impression_result: TrainResult,
    config: Day10BConfig,
) -> None:
    """Write a simple markdown report (Day 11 will replace this with run folders)."""
    config.output_dir.mkdir(parents=True, exist_ok=True)

    random_slice_metrics = compute_slice_metrics(
        group_rows_all_slices(random_result.prediction_rows)
    )
    impression_slice_metrics = compute_slice_metrics(
        group_rows_all_slices(impression_result.prediction_rows)
    )

    # Baseline = random negatives, candidate = impression negatives (candidate - baseline).
    comparison = compare_slice_metrics(
        baseline_metrics=random_slice_metrics,
        candidate_metrics=impression_slice_metrics,
    )

    diagnoses = diagnose_auc_regressions(comparison)

    slice_report = render_backtest_report(
        comparison,
        diagnoses,
        title="Day 10B — random vs impression negatives (candidate = impression)",
        top_k=10,
    )

    report = f"""# Day 10B Sparse Feedback Report

## Global metrics

| Run | AUC | GAUC | Wall clock sec | CUDA allocated MB | CUDA reserved MB |
|---|---:|---:|---:|---:|---:|
| random negatives | {random_result.auc:.6f} | {random_result.gauc} | {random_result.wall_clock_sec:.2f} | {random_result.cuda_allocated_mb} | {random_result.cuda_reserved_mb} |
| impression negatives | {impression_result.auc:.6f} | {impression_result.gauc} | {impression_result.wall_clock_sec:.2f} | {impression_result.cuda_allocated_mb} | {impression_result.cuda_reserved_mb} |

## Slice comparison

{slice_report}
"""

    out_path = config.output_dir / "eval_report.md"
    out_path.write_text(report, encoding="utf-8")

    # TODO(Day 10B/11): also emit metrics.json + slice_metrics.json here (run-folder work).

    print(f"\nWrote report to: {out_path}")


def main() -> None:
    config = Day10BConfig()
    device = get_device()

    print(f"device={device}")

    torch.manual_seed(config.seed)

    econfig = EcommerceConfig(
        n_users=config.n_users,
        n_items=config.n_items,
        n_categories=config.n_categories,
        n_brands=config.n_brands,
        n_price_buckets=config.n_price_buckets,
        avg_events_per_user=config.avg_events_per_user,
        seed=config.seed,
    )
    data = generate(econfig)

    random_result = run_one_training_comparison(
        data=data,
        negative_source="random",
        config=config,
        device=device,
    )

    impression_result = run_one_training_comparison(
        data=data,
        negative_source="impression",
        config=config,
        device=device,
    )

    write_summary_report(
        random_result=random_result,
        impression_result=impression_result,
        config=config,
    )


if __name__ == "__main__":
    main()
