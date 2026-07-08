"""Day 13 BST recent-window sweep.

Runs a BST-style rich-history ranker over the same synthetic interaction log while
varying max_seq_len.

Goal:
    Test the recent-only long-history baseline before adding compressed older history.

Outputs:
    seq_len | train_loss | eval_loss | eval_auc | seconds | cuda_peak_alloc_MB | cuda_peak_reserved_MB

This is intentionally a standalone benchmark script, not the generic experiment CLI.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from bootcamp.data.rich_sequence_dataset import RichBehaviorSequenceDataset
from bootcamp.metrics.auc import binary_auc
from bootcamp.models.bst import RichHistoryRanker


@dataclass(frozen=True)
class SyntheticItem:
    item_id: int
    category_id: int
    brand_id: int
    price_bucket_id: int


@dataclass(frozen=True)
class SyntheticInteraction:
    user_id: int
    item_id: int
    action: str
    timestamp: int


@dataclass(frozen=True)
class SweepResult:
    seq_len: int
    train_loss: float
    eval_loss: float
    eval_auc: float | None
    seconds: float
    cuda_peak_alloc_mb: float | None
    cuda_peak_reserved_mb: float | None


def make_items_by_id(
    *,
    num_items: int,
    num_categories: int,
    num_brands: int,
    num_price_buckets: int,
) -> dict[int, SyntheticItem]:
    return {
        item_id: SyntheticItem(
            item_id=item_id,
            category_id=((item_id - 1) % num_categories) + 1,
            brand_id=((item_id - 1) % num_brands) + 1,
            price_bucket_id=((item_id - 1) % num_price_buckets) + 1,
        )
        for item_id in range(1, num_items + 1)
    }


def items_in_category(
    items_by_id: dict[int, SyntheticItem],
    category_id: int,
) -> list[int]:
    return [
        item.item_id
        for item in items_by_id.values()
        if item.category_id == category_id
    ]


def generate_interactions(
    *,
    num_users: int,
    events_per_user: int,
    items_by_id: dict[int, SyntheticItem],
    num_categories: int,
    seed: int,
) -> list[SyntheticInteraction]:
    """Generate a deterministic synthetic CTR-style sequence log.

    Each user has one hidden preferred category.

    Candidate event label rule:
        item category == user's preferred category -> usually positive
        otherwise -> usually impression

    The history reveals the user's preferred category because earlier events are biased
    toward that category. This makes sequence history useful.
    """
    rng = random.Random(seed)
    interactions: list[SyntheticInteraction] = []

    all_item_ids = sorted(items_by_id)

    for user_id in range(1, num_users + 1):
        preferred_category = ((user_id - 1) % num_categories) + 1
        preferred_items = items_in_category(items_by_id, preferred_category)

        for t in range(1, events_per_user + 1):
            # Bias history toward preferred-category items, but add noise.
            if rng.random() < 0.65:
                item_id = rng.choice(preferred_items)
            else:
                item_id = rng.choice(all_item_ids)

            item_category = items_by_id[item_id].category_id

            if item_category == preferred_category:
                action = rng.choices(
                    ["click", "add_to_cart", "purchase", "impression"],
                    weights=[0.45, 0.20, 0.15, 0.20],
                    k=1,
                )[0]
            else:
                action = rng.choices(
                    ["impression", "click"],
                    weights=[0.85, 0.15],
                    k=1,
                )[0]

            interactions.append(
                SyntheticInteraction(
                    user_id=user_id,
                    item_id=item_id,
                    action=action,
                    timestamp=t,
                )
            )

    return interactions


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


def make_dataset(
    *,
    interactions: list[SyntheticInteraction],
    items_by_id: dict[int, SyntheticItem],
    max_seq_len: int,
) -> RichBehaviorSequenceDataset:
    return RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=items_by_id,
        max_seq_len=max_seq_len,
        min_history_len=1,
    )


def make_model(
    *,
    num_items: int,
    num_categories: int,
    num_brands: int,
    num_price_buckets: int,
    max_seq_len: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
) -> RichHistoryRanker:
    return RichHistoryRanker(
        num_items=num_items,
        num_actions=4,
        num_categories=num_categories,
        num_brands=num_brands,
        num_price_buckets=num_price_buckets,
        d_model=d_model,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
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
            raise RuntimeError(f"Non-finite loss: {loss.item()}")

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


def run_one_seq_len(
    *,
    seq_len: int,
    interactions: list[SyntheticInteraction],
    items_by_id: dict[int, SyntheticItem],
    train_indices: list[int],
    eval_indices: list[int],
    args: argparse.Namespace,
    device: torch.device,
) -> SweepResult:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    dataset = make_dataset(
        interactions=interactions,
        items_by_id=items_by_id,
        max_seq_len=seq_len,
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

    model = make_model(
        num_items=args.num_items,
        num_categories=args.num_categories,
        num_brands=args.num_brands,
        num_price_buckets=args.num_price_buckets,
        max_seq_len=seq_len,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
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

    return SweepResult(
        seq_len=seq_len,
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


def print_results(results: Iterable[SweepResult]) -> None:
    print()
    print(
        "seq_len | train_loss | eval_loss | eval_auc | seconds | "
        "cuda_peak_alloc_MB | cuda_peak_reserved_MB"
    )
    print("-" * 92)

    for result in results:
        alloc = format_float(result.cuda_peak_alloc_mb, digits=1)
        reserved = format_float(result.cuda_peak_reserved_mb, digits=1)

        print(
            f"{result.seq_len:7d} | "
            f"{result.train_loss:10.4f} | "
            f"{result.eval_loss:9.4f} | "
            f"{format_float(result.eval_auc):8s} | "
            f"{result.seconds:7.2f} | "
            f"{alloc:18s} | "
            f"{reserved:21s}"
        )


def parse_seq_lens(value: str) -> list[int]:
    seq_lens = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not seq_lens:
        raise argparse.ArgumentTypeError("At least one sequence length is required.")
    if any(seq_len <= 0 for seq_len in seq_lens):
        raise argparse.ArgumentTypeError("Sequence lengths must be positive.")
    return seq_lens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Day 13 BST recent-window sequence-length sweep."
    )

    parser.add_argument("--seq-lens", type=parse_seq_lens, default="4,8,16,32,64")
    parser.add_argument("--num-users", type=int, default=128)
    parser.add_argument("--events-per-user", type=int, default=80)
    parser.add_argument("--num-items", type=int, default=200)
    parser.add_argument("--num-categories", type=int, default=8)
    parser.add_argument("--num-brands", type=int, default=16)
    parser.add_argument("--num-price-buckets", type=int, default=4)

    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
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


def main() -> None:
    args = parse_args()

    if args.num_items <= 0:
        raise ValueError("--num-items must be positive.")
    if args.num_categories <= 0:
        raise ValueError("--num-categories must be positive.")
    if args.num_brands <= 0:
        raise ValueError("--num-brands must be positive.")
    if args.num_price_buckets <= 0:
        raise ValueError("--num-price-buckets must be positive.")
    if args.events_per_user <= 1:
        raise ValueError("--events-per-user must be greater than 1.")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    device = resolve_device(args.device)
    print(f"device: {device}")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    items_by_id = make_items_by_id(
        num_items=args.num_items,
        num_categories=args.num_categories,
        num_brands=args.num_brands,
        num_price_buckets=args.num_price_buckets,
    )

    interactions = generate_interactions(
        num_users=args.num_users,
        events_per_user=args.events_per_user,
        items_by_id=items_by_id,
        num_categories=args.num_categories,
        seed=args.seed,
    )

    # Build a reference dataset only to obtain stable split indices.
    # Every seq_len uses the same interaction log and same example order.
    reference_dataset = make_dataset(
        interactions=interactions,
        items_by_id=items_by_id,
        max_seq_len=max(args.seq_lens),
    )
    train_indices, eval_indices = split_indices(
        len(reference_dataset),
        eval_frac=args.eval_frac,
        seed=args.seed,
    )

    print(f"num_interactions: {len(interactions)}")
    print(f"num_examples: {len(reference_dataset)}")
    print(f"train_examples: {len(train_indices)}")
    print(f"eval_examples: {len(eval_indices)}")
    print(f"seq_lens: {args.seq_lens}")

    results: list[SweepResult] = []

    for seq_len in args.seq_lens:
        print(f"\nRunning seq_len={seq_len}...")
        result = run_one_seq_len(
            seq_len=seq_len,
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