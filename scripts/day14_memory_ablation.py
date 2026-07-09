"""Day 14 memory ablation experiment.

This is an experiment script, not a unit test.

Goal:
    Train UserMemoryRanker normally, then evaluate it with:
    1. memory ON
    2. memory OFF by zeroing memory inputs

Why:
    Unit tests prove the model runs.
    This script checks whether the memory pathway affects ranking quality.

Run:
    PYTHONPATH=src python scripts/day14_memory_ablation.py
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.data.user_memory_dataset import UserMemoryExample, UserMemorySequenceDataset
from bootcamp.models.user_memory_ranker import UserMemoryRanker


BATCH_KEYS = [
    "recent_item_ids",
    "recent_action_ids",
    "recent_category_ids",
    "recent_brand_ids",
    "recent_price_ids",
    "recent_mask",
    "memory_item_ids",
    "memory_action_ids",
    "memory_category_ids",
    "memory_brand_ids",
    "memory_price_ids",
    "memory_mask",
    "candidate_item_id",
    "candidate_category_id",
    "candidate_brand_id",
    "candidate_price_id",
]

MEMORY_KEYS = [
    "memory_item_ids",
    "memory_action_ids",
    "memory_category_ids",
    "memory_brand_ids",
    "memory_price_ids",
    "memory_mask",
]


@dataclass(frozen=True)
class EvalResult:
    name: str
    num_examples: int
    loss: float
    auc: float | None
    avg_memory_count: float


def stack_examples(examples: list[UserMemoryExample]) -> dict[str, torch.Tensor]:
    batch = {
        key: torch.stack([getattr(example, key) for example in examples], dim=0)
        for key in BATCH_KEYS
    }
    batch["label"] = torch.stack([example.label for example in examples], dim=0)
    return batch


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def zero_memory(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a copy of batch with memory inputs removed.

    This is the core ablation.

    The recent-history branch and candidate branch remain unchanged.
    Only the memory pathway is disabled.
    """
    ablated = {key: value.clone() for key, value in batch.items()}

    for key in MEMORY_KEYS:
        ablated[key] = torch.zeros_like(ablated[key])

    return ablated


def call_model(
    model: UserMemoryRanker,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    return model(
        recent_item_ids=batch["recent_item_ids"],
        recent_action_ids=batch["recent_action_ids"],
        recent_category_ids=batch["recent_category_ids"],
        recent_brand_ids=batch["recent_brand_ids"],
        recent_price_ids=batch["recent_price_ids"],
        recent_mask=batch["recent_mask"],
        memory_item_ids=batch["memory_item_ids"],
        memory_action_ids=batch["memory_action_ids"],
        memory_category_ids=batch["memory_category_ids"],
        memory_brand_ids=batch["memory_brand_ids"],
        memory_price_ids=batch["memory_price_ids"],
        memory_mask=batch["memory_mask"],
        candidate_item_id=batch["candidate_item_id"],
        candidate_category_id=batch["candidate_category_id"],
        candidate_brand_id=batch["candidate_brand_id"],
        candidate_price_id=batch["candidate_price_id"],
    )


def binary_auc(labels: list[float], scores: list[float]) -> float | None:
    """Compute binary ROC-AUC from labels and scores.

    Returns None if labels contain only one class.

    Uses average ranks, so ties are handled correctly.
    """
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    if not labels:
        return None

    pairs = sorted(zip(scores, labels, strict=True), key=lambda pair: pair[0])

    n_pos = sum(1 for _, label in pairs if label == 1.0)
    n_neg = sum(1 for _, label in pairs if label == 0.0)

    if n_pos == 0 or n_neg == 0:
        return None

    rank_sum_pos = 0.0
    rank = 1
    i = 0

    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1

        group_size = j - i
        avg_rank = (rank + rank + group_size - 1) / 2.0

        for k in range(i, j):
            _, label = pairs[k]
            if label == 1.0:
                rank_sum_pos += avg_rank

        rank += group_size
        i = j

    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return auc


def iter_example_batches(
    examples: list[UserMemoryExample],
    batch_size: int,
    *,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> Iterable[list[UserMemoryExample]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if shuffle:
        order = torch.randperm(len(examples), generator=generator).tolist()
    else:
        order = list(range(len(examples)))

    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        yield [examples[idx] for idx in batch_indices]


def split_train_eval_indices(
    dataset: UserMemorySequenceDataset,
    holdout_frac: float,
) -> tuple[list[int], list[int]]:
    """Per-user chronological split.

    For each user:
    - earlier candidate events go to train
    - later candidate events go to eval

    This is better than random splitting because recommender evaluation should avoid
    training on a user's future behavior and evaluating on their past behavior.
    """
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError("holdout_frac must be in (0, 1)")

    by_user: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for dataset_index, (user_id, candidate_index) in enumerate(dataset.examples):
        by_user[user_id].append((candidate_index, dataset_index))

    train_indices: list[int] = []
    eval_indices: list[int] = []

    for rows in by_user.values():
        rows = sorted(rows, key=lambda row: row[0])

        if len(rows) < 2:
            train_indices.extend(dataset_index for _, dataset_index in rows)
            continue

        n_eval = max(1, int(round(len(rows) * holdout_frac)))
        n_eval = min(n_eval, len(rows) - 1)

        train_rows = rows[:-n_eval]
        eval_rows = rows[-n_eval:]

        train_indices.extend(dataset_index for _, dataset_index in train_rows)
        eval_indices.extend(dataset_index for _, dataset_index in eval_rows)

    return train_indices, eval_indices


def train_one_epoch(
    model: UserMemoryRanker,
    examples: list[UserMemoryExample],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> float:
    model.train()

    total_loss = 0.0
    total_count = 0

    for batch_examples in iter_example_batches(
        examples,
        batch_size,
        shuffle=True,
        generator=generator,
    ):
        batch = stack_examples(batch_examples)
        batch = move_batch_to_device(batch, device)

        logits = call_model(model, batch)
        loss = F.binary_cross_entropy_with_logits(logits, batch["label"])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_count = batch["label"].numel()
        total_loss += loss.item() * batch_count
        total_count += batch_count

    return total_loss / max(total_count, 1)


@torch.no_grad()
def evaluate(
    model: UserMemoryRanker,
    examples: list[UserMemoryExample],
    batch_size: int,
    device: torch.device,
    *,
    name: str,
    memory_off: bool,
) -> EvalResult:
    model.eval()

    if not examples:
        return EvalResult(
            name=name,
            num_examples=0,
            loss=math.nan,
            auc=None,
            avg_memory_count=math.nan,
        )

    total_loss = 0.0
    total_count = 0
    all_labels: list[float] = []
    all_scores: list[float] = []
    memory_counts: list[float] = []

    for batch_examples in iter_example_batches(examples, batch_size, shuffle=False):
        batch = stack_examples(batch_examples)
        batch = move_batch_to_device(batch, device)

        if memory_off:
            batch = zero_memory(batch)

        logits = call_model(model, batch)
        loss = F.binary_cross_entropy_with_logits(logits, batch["label"])

        batch_count = batch["label"].numel()
        total_loss += loss.item() * batch_count
        total_count += batch_count

        all_labels.extend(batch["label"].detach().cpu().tolist())
        all_scores.extend(logits.detach().cpu().tolist())

        # Count memory using the original examples, not the ablated batch.
        for example in batch_examples:
            memory_counts.append(float(example.memory_mask.sum().item()))

    auc = binary_auc(all_labels, all_scores)

    return EvalResult(
        name=name,
        num_examples=total_count,
        loss=total_loss / max(total_count, 1),
        auc=auc,
        avg_memory_count=sum(memory_counts) / max(len(memory_counts), 1),
    )


@torch.no_grad()
def mean_abs_logit_delta_from_memory(
    model: UserMemoryRanker,
    examples: list[UserMemoryExample],
    batch_size: int,
    device: torch.device,
) -> float:
    """Measure how much logits change when memory is removed.

    This does not say whether memory helps.
    It only says whether the memory branch affects predictions.
    """
    model.eval()

    if not examples:
        return math.nan

    total_delta = 0.0
    total_count = 0

    for batch_examples in iter_example_batches(examples, batch_size, shuffle=False):
        batch = stack_examples(batch_examples)
        batch = move_batch_to_device(batch, device)

        logits_on = call_model(model, batch)
        logits_off = call_model(model, zero_memory(batch))

        delta = (logits_on - logits_off).abs()

        total_delta += delta.sum().item()
        total_count += delta.numel()

    return total_delta / max(total_count, 1)


def filter_by_memory_count(
    examples: list[UserMemoryExample],
    *,
    min_count: int | None = None,
    max_count: int | None = None,
) -> list[UserMemoryExample]:
    filtered: list[UserMemoryExample] = []

    for example in examples:
        count = int(example.memory_mask.sum().item())

        if min_count is not None and count < min_count:
            continue
        if max_count is not None and count > max_count:
            continue

        filtered.append(example)

    return filtered


def format_auc(auc: float | None) -> str:
    if auc is None:
        return "n/a"
    return f"{auc:.4f}"


def print_result(result: EvalResult) -> None:
    print(f"{result.name}:")
    print(f"  examples:         {result.num_examples}")
    print(f"  loss:             {result.loss:.4f}")
    print(f"  auc:              {format_auc(result.auc)}")
    print(f"  avg_memory_count: {result.avg_memory_count:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n-users", type=int, default=128)
    parser.add_argument("--n-items", type=int, default=500)
    parser.add_argument("--n-categories", type=int, default=20)
    parser.add_argument("--n-brands", type=int, default=50)
    parser.add_argument("--n-price-buckets", type=int, default=5)
    parser.add_argument("--avg-events-per-user", type=int, default=30)
    parser.add_argument("--recent-window", type=int, default=4)
    parser.add_argument("--memory-window", type=int, default=12)
    parser.add_argument("--holdout-frac", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--heavy-memory-threshold", type=int, default=6)
    parser.add_argument("--low-memory-threshold", type=int, default=1)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = EcommerceConfig(
        n_users=args.n_users,
        n_items=args.n_items,
        n_categories=args.n_categories,
        n_brands=args.n_brands,
        n_price_buckets=args.n_price_buckets,
        avg_events_per_user=args.avg_events_per_user,
        seed=args.seed,
    )

    data = generate(config)

    dataset = UserMemorySequenceDataset(
        data=data,
        recent_window=args.recent_window,
        memory_window=args.memory_window,
        min_candidate_index=1,
    )

    train_indices, eval_indices = split_train_eval_indices(
        dataset=dataset,
        holdout_frac=args.holdout_frac,
    )

    train_examples = [dataset[idx] for idx in train_indices]
    eval_examples = [dataset[idx] for idx in eval_indices]

    heavy_memory_eval_examples = filter_by_memory_count(
        eval_examples,
        min_count=args.heavy_memory_threshold,
    )
    low_memory_eval_examples = filter_by_memory_count(
        eval_examples,
        max_count=args.low_memory_threshold,
    )

    model = UserMemoryRanker(
        num_items=args.n_items,
        num_actions=4,
        num_categories=args.n_categories,
        num_brands=args.n_brands,
        num_price_buckets=args.n_price_buckets,
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        dropout=0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    print("Day 14 memory ablation")
    print("----------------------")
    print(f"device:         {device}")
    print(f"train examples: {len(train_examples)}")
    print(f"eval examples:  {len(eval_examples)}")
    print()

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(
            model=model,
            examples=train_examples,
            optimizer=optimizer,
            batch_size=args.batch_size,
            device=device,
            generator=generator,
        )
        print(f"epoch={epoch} train_loss={train_loss:.4f}")

    print()

    overall_on = evaluate(
        model=model,
        examples=eval_examples,
        batch_size=args.batch_size,
        device=device,
        name="overall / memory ON",
        memory_off=False,
    )
    overall_off = evaluate(
        model=model,
        examples=eval_examples,
        batch_size=args.batch_size,
        device=device,
        name="overall / memory OFF",
        memory_off=True,
    )

    heavy_on = evaluate(
        model=model,
        examples=heavy_memory_eval_examples,
        batch_size=args.batch_size,
        device=device,
        name=f"heavy-memory >= {args.heavy_memory_threshold} / memory ON",
        memory_off=False,
    )
    heavy_off = evaluate(
        model=model,
        examples=heavy_memory_eval_examples,
        batch_size=args.batch_size,
        device=device,
        name=f"heavy-memory >= {args.heavy_memory_threshold} / memory OFF",
        memory_off=True,
    )

    low_on = evaluate(
        model=model,
        examples=low_memory_eval_examples,
        batch_size=args.batch_size,
        device=device,
        name=f"low-memory <= {args.low_memory_threshold} / memory ON",
        memory_off=False,
    )
    low_off = evaluate(
        model=model,
        examples=low_memory_eval_examples,
        batch_size=args.batch_size,
        device=device,
        name=f"low-memory <= {args.low_memory_threshold} / memory OFF",
        memory_off=True,
    )

    mean_abs_delta = mean_abs_logit_delta_from_memory(
        model=model,
        examples=eval_examples,
        batch_size=args.batch_size,
        device=device,
    )

    print_result(overall_on)
    print_result(overall_off)
    print()

    print_result(heavy_on)
    print_result(heavy_off)
    print()

    print_result(low_on)
    print_result(low_off)
    print()

    print("delta:")
    print(f"  overall loss OFF - ON: {overall_off.loss - overall_on.loss:.4f}")

    if overall_on.auc is not None and overall_off.auc is not None:
        print(f"  overall auc ON - OFF:  {overall_on.auc - overall_off.auc:.4f}")
    else:
        print("  overall auc ON - OFF:  n/a")

    print(f"  mean_abs_logit_delta_from_memory: {mean_abs_delta:.4f}")


if __name__ == "__main__":
    main()