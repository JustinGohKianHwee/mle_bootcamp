"""Day 13 long-history comparison.

Compares:
    1. recent_only_64
    2. raw_256
    3. compressed_old_plus_recent_64

Goal:
    Test whether one older-history summary token plus recent raw events can recover
    useful long-history signal without paying the full raw long-sequence memory cost.
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from bootcamp.data.long_history_dataset import CompressedLongHistorySequenceDataset
from bootcamp.data.long_history_scenarios import (
    SCENARIOS,
    SyntheticInteraction,
    SyntheticItem,
    expected_winner,
    generate_scenario_interactions,
    make_items_by_id,
)
from bootcamp.data.rich_sequence_dataset import RichBehaviorSequenceDataset
from bootcamp.metrics.auc import binary_auc
from bootcamp.models.bst import RichHistoryRanker


@dataclass(frozen=True)
class RunSpec:
    mode: str
    dataset_kind: str
    max_seq_len: int | None = None
    recent_len: int | None = None


@dataclass(frozen=True)
class ComparisonResult:
    mode: str
    effective_seq_len: int
    train_loss: float
    eval_loss: float
    eval_auc: float | None
    seconds: float
    cuda_peak_alloc_mb: float | None
    cuda_peak_reserved_mb: float | None


def split_indices(
    n: int,
    *,
    eval_frac: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not 0.0 < eval_frac < 1.0:
        raise ValueError("eval_frac must be between 0 and 1.")

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()

    n_eval = max(1, int(round(n * eval_frac)))
    eval_indices = sorted(perm[:n_eval])
    train_indices = sorted(perm[n_eval:])

    if not train_indices:
        raise ValueError("Train split is empty.")

    return train_indices, eval_indices


def make_dataset_for_spec(
    *,
    spec: RunSpec,
    interactions: list[SyntheticInteraction],
    items_by_id: dict[int, SyntheticItem],
) -> Dataset:
    if spec.dataset_kind == "rich":
        if spec.max_seq_len is None:
            raise ValueError("Rich dataset spec requires max_seq_len.")

        return RichBehaviorSequenceDataset(
            interactions=interactions,
            items_by_id=items_by_id,
            max_seq_len=spec.max_seq_len,
            min_history_len=1,
        )

    if spec.dataset_kind == "compressed":
        if spec.recent_len is None:
            raise ValueError("Compressed dataset spec requires recent_len.")

        return CompressedLongHistorySequenceDataset(
            interactions=interactions,
            items_by_id=items_by_id,
            recent_len=spec.recent_len,
            min_history_len=1,
        )

    raise ValueError(f"Unknown dataset_kind: {spec.dataset_kind}")


def model_counts_for_dataset(
    *,
    dataset: Dataset,
    args: argparse.Namespace,
) -> tuple[int, int, int]:
    """Return num_items, num_actions, max_seq_len for model construction."""
    if isinstance(dataset, CompressedLongHistorySequenceDataset):
        return (
            dataset.num_items_for_model,
            dataset.num_actions_for_model,
            dataset.max_seq_len,
        )

    if isinstance(dataset, RichBehaviorSequenceDataset):
        return (
            args.num_items,
            4,
            dataset.max_seq_len,
        )

    raise TypeError(f"Unsupported dataset type: {type(dataset)}")


def make_model(
    *,
    num_items: int,
    num_actions: int,
    num_categories: int,
    num_brands: int,
    num_price_buckets: int,
    max_seq_len: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
    pooling: str,
) -> RichHistoryRanker:
    return RichHistoryRanker(
        num_items=num_items,
        num_actions=num_actions,
        num_categories=num_categories,
        num_brands=num_brands,
        num_price_buckets=num_price_buckets,
        d_model=d_model,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        pooling=pooling,
    )


def move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def forward_from_batch(
    model: RichHistoryRanker,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    return model(
        item_ids=batch["item_ids"],
        action_ids=batch["action_ids"],
        category_ids=batch["category_ids"],
        brand_ids=batch["brand_ids"],
        price_bucket_ids=batch["price_bucket_ids"],
        attention_mask=batch["attention_mask"],
        candidate_item_id=batch["candidate_item_id"],
    )


def train_one_epoch(
    model: RichHistoryRanker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()

    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        batch = move_batch(batch, device)
        labels = batch["label"]

        optimizer.zero_grad(set_to_none=True)

        logits = forward_from_batch(model, batch)
        if logits.shape != labels.shape:
            raise RuntimeError(f"logits shape {logits.shape} != labels shape {labels.shape}")

        loss = loss_fn(logits, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite train loss: {loss.item()}")

        loss.backward()
        optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.detach().item()) * batch_size
        total_examples += batch_size

    return total_loss / total_examples


@torch.no_grad()
def evaluate(
    model: RichHistoryRanker,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float | None]:
    model.eval()

    total_loss = 0.0
    total_examples = 0
    all_labels: list[int] = []
    all_scores: list[float] = []

    for batch in loader:
        batch = move_batch(batch, device)
        labels = batch["label"]

        logits = forward_from_batch(model, batch)
        if logits.shape != labels.shape:
            raise RuntimeError(f"logits shape {logits.shape} != labels shape {labels.shape}")

        loss = loss_fn(logits, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite eval loss: {loss.item()}")

        probs = torch.sigmoid(logits)

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

        all_labels.extend(labels.detach().cpu().long().tolist())
        all_scores.extend(probs.detach().cpu().float().tolist())

    eval_loss = total_loss / total_examples
    eval_auc = safe_binary_auc(all_labels, all_scores)

    return eval_loss, eval_auc


def safe_binary_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None

    try:
        return float(binary_auc(labels, scores))
    except ValueError:
        return None


def reset_cuda_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def cuda_memory_summary_mb(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None

    peak_alloc = torch.cuda.max_memory_allocated(device) / 1e6
    peak_reserved = torch.cuda.max_memory_reserved(device) / 1e6
    return peak_alloc, peak_reserved


def maybe_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def run_one_spec(
    *,
    spec: RunSpec,
    interactions: list[SyntheticInteraction],
    items_by_id: dict[int, SyntheticItem],
    train_indices: list[int],
    eval_indices: list[int],
    args: argparse.Namespace,
    device: torch.device,
) -> ComparisonResult:
    seed_everything(args.seed, device)

    dataset = make_dataset_for_spec(
        spec=spec,
        interactions=interactions,
        items_by_id=items_by_id,
    )

    train_dataset: Dataset = Subset(dataset, train_indices)
    eval_dataset: Dataset = Subset(dataset, eval_indices)

    train_generator = torch.Generator().manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    num_items, num_actions, effective_seq_len = model_counts_for_dataset(
        dataset=dataset,
        args=args,
    )

    model = make_model(
        num_items=num_items,
        num_actions=num_actions,
        num_categories=args.num_categories,
        num_brands=args.num_brands,
        num_price_buckets=args.num_price_buckets,
        max_seq_len=effective_seq_len,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        pooling=args.pooling,
    ).to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    reset_cuda_memory(device)
    maybe_synchronize(device)
    start = time.perf_counter()

    train_loss = float("nan")
    for _ in range(args.epochs):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
        )

    eval_loss, eval_auc = evaluate(
        model=model,
        loader=eval_loader,
        loss_fn=loss_fn,
        device=device,
    )

    maybe_synchronize(device)
    seconds = time.perf_counter() - start

    peak_alloc_mb, peak_reserved_mb = cuda_memory_summary_mb(device)

    return ComparisonResult(
        mode=spec.mode,
        effective_seq_len=effective_seq_len,
        train_loss=train_loss,
        eval_loss=eval_loss,
        eval_auc=eval_auc,
        seconds=seconds,
        cuda_peak_alloc_mb=peak_alloc_mb,
        cuda_peak_reserved_mb=peak_reserved_mb,
    )


def format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def print_results(results: Iterable[ComparisonResult]) -> None:
    print()
    print(
        "mode                           | effective_seq_len | train_loss | eval_loss | "
        "eval_auc | seconds | cuda_peak_alloc_MB | cuda_peak_reserved_MB"
    )
    print("-" * 126)

    for result in results:
        alloc = format_float(result.cuda_peak_alloc_mb, digits=1)
        reserved = format_float(result.cuda_peak_reserved_mb, digits=1)

        print(
            f"{result.mode:30s} | "
            f"{result.effective_seq_len:17d} | "
            f"{result.train_loss:10.4f} | "
            f"{result.eval_loss:9.4f} | "
            f"{format_float(result.eval_auc):8s} | "
            f"{result.seconds:7.2f} | "
            f"{alloc:18s} | "
            f"{reserved:21s}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Day 13 raw-vs-compressed long-history comparison."
    )

    parser.add_argument(
        "--scenario",
        type=str,
        default="durable_preference",
        choices=list(SCENARIOS),
        help="Synthetic data scenario controlling recent-vs-older signal split.",
    )
    parser.add_argument(
        "--recent-phase-len",
        type=int,
        default=None,
        help=(
            "Trailing timesteps forming the recent (R-biased / noisy) region. "
            "Ignored for durable_preference. Defaults to events_per_user // 4."
        ),
    )

    parser.add_argument("--num-users", type=int, default=32)
    parser.add_argument("--events-per-user", type=int, default=700)
    parser.add_argument("--num-items", type=int, default=200)
    parser.add_argument("--num-categories", type=int, default=8)
    parser.add_argument("--num-brands", type=int, default=16)
    parser.add_argument("--num-price-buckets", type=int, default=4)

    parser.add_argument("--recent-seq-len", type=int, default=64)
    parser.add_argument("--raw-long-seq-len", type=int, default=256)
    parser.add_argument("--compressed-recent-len", type=int, default=64)

    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "candidate_attention"],
        help="History pooling: masked mean, or DIN/BST-style candidate cross-attention.",
    )
    parser.add_argument(
        "--min-eval-history",
        type=int,
        default=0,
        help=(
            "Keep only eval candidates whose true history length >= this. Focuses "
            "the metric on long-history candidates (cuts position dilution). Training "
            "set is unaffected."
        ),
    )

    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA, but torch.cuda.is_available() is False.")
    return torch.device(device_arg)


def validate_args(args: argparse.Namespace) -> None:
    if args.num_users <= 0:
        raise ValueError("--num-users must be positive.")
    if args.events_per_user <= 1:
        raise ValueError("--events-per-user must be greater than 1.")
    if args.num_items <= 0:
        raise ValueError("--num-items must be positive.")
    if args.num_categories <= 0:
        raise ValueError("--num-categories must be positive.")
    if args.num_brands <= 0:
        raise ValueError("--num-brands must be positive.")
    if args.num_price_buckets <= 0:
        raise ValueError("--num-price-buckets must be positive.")

    if args.recent_seq_len <= 0:
        raise ValueError("--recent-seq-len must be positive.")
    if args.raw_long_seq_len <= 0:
        raise ValueError("--raw-long-seq-len must be positive.")
    if args.compressed_recent_len < 0:
        raise ValueError("--compressed-recent-len must be >= 0.")

    if args.d_model <= 0:
        raise ValueError("--d-model must be positive.")
    if args.num_layers <= 0:
        raise ValueError("--num-layers must be positive.")
    if args.num_heads <= 0:
        raise ValueError("--num-heads must be positive.")
    if args.d_model % args.num_heads != 0:
        raise ValueError("--d-model must be divisible by --num-heads.")

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.lr <= 0:
        raise ValueError("--lr must be positive.")
    if not 0.0 < args.eval_frac < 1.0:
        raise ValueError("--eval-frac must be between 0 and 1.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    device = resolve_device(args.device)
    print(f"device: {device}")

    seed_everything(args.seed, device)

    items_by_id = make_items_by_id(
        num_items=args.num_items,
        num_categories=args.num_categories,
        num_brands=args.num_brands,
        num_price_buckets=args.num_price_buckets,
    )

    interactions = generate_scenario_interactions(
        scenario=args.scenario,
        num_users=args.num_users,
        events_per_user=args.events_per_user,
        items_by_id=items_by_id,
        num_categories=args.num_categories,
        seed=args.seed,
        recent_phase_len=args.recent_phase_len,
    )

    print(f"scenario: {args.scenario}")
    print(f"expected winner: {expected_winner(args.scenario)}")

    reference_dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=items_by_id,
        max_seq_len=max(args.recent_seq_len, args.raw_long_seq_len),
        min_history_len=1,
    )

    train_indices, eval_indices = split_indices(
        len(reference_dataset),
        eval_frac=args.eval_frac,
        seed=args.seed,
    )

    if args.min_eval_history > 0:
        history_lens = [
            len(ex.history_events) for ex in reference_dataset.examples
        ]
        eval_indices = [
            i for i in eval_indices if history_lens[i] >= args.min_eval_history
        ]
        if not eval_indices:
            raise ValueError(
                "No eval candidates left after --min-eval-history filter; "
                "lower the threshold or generate more events."
            )

    specs = [
        RunSpec(
            mode=f"recent_only_{args.recent_seq_len}",
            dataset_kind="rich",
            max_seq_len=args.recent_seq_len,
        ),
        RunSpec(
            mode=f"raw_{args.raw_long_seq_len}",
            dataset_kind="rich",
            max_seq_len=args.raw_long_seq_len,
        ),
        RunSpec(
            mode=f"compressed_old_plus_recent_{args.compressed_recent_len}",
            dataset_kind="compressed",
            recent_len=args.compressed_recent_len,
        ),
    ]

    print(f"pooling: {args.pooling}")
    print(f"min_eval_history: {args.min_eval_history}")
    print(f"num_interactions: {len(interactions)}")
    print(f"num_examples: {len(reference_dataset)}")
    print(f"train_examples: {len(train_indices)}")
    print(f"eval_examples: {len(eval_indices)}")
    print(f"modes: {[spec.mode for spec in specs]}")

    results: list[ComparisonResult] = []

    for spec in specs:
        print(f"\nRunning mode={spec.mode}...")
        result = run_one_spec(
            spec=spec,
            interactions=interactions,
            items_by_id=items_by_id,
            train_indices=train_indices,
            eval_indices=eval_indices,
            args=args,
            device=device,
        )
        results.append(result)

    print_results(results)


if __name__ == "__main__":
    main()