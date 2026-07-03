"""Benchmark Day 7 retrieval and ranking modules.

Measures:
1. TwoTowerRetrieval in-batch training step:
   full_logits(user_ids, item_ids) -> (B, B)
   cross_entropy over diagonal labels

2. RankerMLP training step:
   forward(user_id, item_id, category, brand, price) -> (B,)
   BCEWithLogitsLoss

Run:
    python scripts/benchmark_day7_retrieval_ranking.py
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from bootcamp.models.two_tower import TwoTowerRetrieval
from bootcamp.models.ranker import RankerMLP


@dataclass
class BenchResult:
    model_name: str
    batch_size: int
    ms_per_step: float
    examples_per_sec: float
    max_memory_mb: float | None
    status: str


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def max_memory_mb_if_cuda(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated() / 1e6


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def make_two_tower(device: torch.device) -> TwoTowerRetrieval:
    model = TwoTowerRetrieval(
        num_users=100_000,
        num_items=200_000,
        embedding_dim=128,
    )
    return model.to(device)


def make_ranker(device: torch.device) -> RankerMLP:
    model = RankerMLP(
        num_users=100_000,
        num_items=200_000,
        num_categories=500,
        num_brands=5_000,
        num_price_buckets=20,
        embedding_dim=64,
        hidden_dim=256,
        dropout=0.0,
    )
    return model.to(device)


def benchmark_two_tower_train_step(
    batch_size: int,
    device: torch.device,
    warmup_steps: int,
    timed_steps: int,
) -> BenchResult:
    cleanup_cuda()

    try:
        model = make_two_tower(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        user_ids = torch.randint(
            low=0,
            high=model.num_users,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        item_ids = torch.randint(
            low=0,
            high=model.num_items,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        labels = torch.arange(batch_size, dtype=torch.long, device=device)

        def step() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            logits = model.full_logits(user_ids, item_ids)  # (B, B)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            return loss

        for _ in range(warmup_steps):
            loss = step()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite retrieval loss during warmup")

        sync_if_cuda(device)
        reset_peak_memory_if_cuda(device)

        start = time.perf_counter()
        for _ in range(timed_steps):
            loss = step()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite retrieval loss during benchmark")
        sync_if_cuda(device)
        end = time.perf_counter()

        total_seconds = end - start
        ms_per_step = total_seconds * 1000.0 / timed_steps
        examples_per_sec = batch_size * timed_steps / total_seconds
        max_memory_mb = max_memory_mb_if_cuda(device)

        return BenchResult(
            model_name="TwoTower.full_logits_train",
            batch_size=batch_size,
            ms_per_step=ms_per_step,
            examples_per_sec=examples_per_sec,
            max_memory_mb=max_memory_mb,
            status="ok",
        )

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            cleanup_cuda()
            return BenchResult(
                model_name="TwoTower.full_logits_train",
                batch_size=batch_size,
                ms_per_step=float("nan"),
                examples_per_sec=float("nan"),
                max_memory_mb=max_memory_mb_if_cuda(device),
                status="OOM",
            )
        raise


def benchmark_ranker_train_step(
    batch_size: int,
    device: torch.device,
    warmup_steps: int,
    timed_steps: int,
) -> BenchResult:
    cleanup_cuda()

    try:
        model = make_ranker(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        user_ids = torch.randint(
            low=0,
            high=model.num_users,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        item_ids = torch.randint(
            low=0,
            high=model.num_items,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        category_ids = torch.randint(
            low=0,
            high=model.num_categories,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        brand_ids = torch.randint(
            low=0,
            high=model.num_brands,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        price_bucket_ids = torch.randint(
            low=0,
            high=model.num_price_buckets,
            size=(batch_size,),
            dtype=torch.long,
            device=device,
        )
        labels = torch.randint(
            low=0,
            high=2,
            size=(batch_size,),
            dtype=torch.float32,
            device=device,
        )

        def step() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                user_ids,
                item_ids,
                category_ids,
                brand_ids,
                price_bucket_ids,
            )
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()
            return loss

        for _ in range(warmup_steps):
            loss = step()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite ranker loss during warmup")

        sync_if_cuda(device)
        reset_peak_memory_if_cuda(device)

        start = time.perf_counter()
        for _ in range(timed_steps):
            loss = step()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite ranker loss during benchmark")
        sync_if_cuda(device)
        end = time.perf_counter()

        total_seconds = end - start
        ms_per_step = total_seconds * 1000.0 / timed_steps
        examples_per_sec = batch_size * timed_steps / total_seconds
        max_memory_mb = max_memory_mb_if_cuda(device)

        return BenchResult(
            model_name="RankerMLP.train",
            batch_size=batch_size,
            ms_per_step=ms_per_step,
            examples_per_sec=examples_per_sec,
            max_memory_mb=max_memory_mb,
            status="ok",
        )

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            cleanup_cuda()
            return BenchResult(
                model_name="RankerMLP.train",
                batch_size=batch_size,
                ms_per_step=float("nan"),
                examples_per_sec=float("nan"),
                max_memory_mb=max_memory_mb_if_cuda(device),
                status="OOM",
            )
        raise


def print_results(results: list[BenchResult]) -> None:
    print()
    print(
        f"{'model':30s} | {'batch':>8s} | {'ms/step':>10s} | "
        f"{'examples/s':>12s} | {'max_mem_MB':>11s} | {'status':>8s}"
    )
    print("-" * 95)

    for r in results:
        mem = "n/a" if r.max_memory_mb is None else f"{r.max_memory_mb:,.1f}"
        ms = "n/a" if r.ms_per_step != r.ms_per_step else f"{r.ms_per_step:,.3f}"
        ex = "n/a" if r.examples_per_sec != r.examples_per_sec else f"{r.examples_per_sec:,.0f}"

        print(
            f"{r.model_name:30s} | {r.batch_size:8d} | {ms:>10s} | "
            f"{ex:>12s} | {mem:>11s} | {r.status:>8s}"
        )


def main() -> None:
    device = get_device()

    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        print(f"torch: {torch.__version__}")
        print(f"cuda wheel: {torch.version.cuda}")
    else:
        print("CUDA not available; running CPU benchmark.")

    warmup_steps = 5
    timed_steps = 20

    retrieval_batch_sizes = [128, 512, 2048, 4096, 8192]
    ranker_batch_sizes = [128, 512, 2048, 8192, 16384, 32768]

    results: list[BenchResult] = []

    print("\nBenchmarking two-tower retrieval training step...")
    for batch_size in retrieval_batch_sizes:
        result = benchmark_two_tower_train_step(
            batch_size=batch_size,
            device=device,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
        )
        results.append(result)
        print_results([result])

    print("\nBenchmarking ranker training step...")
    for batch_size in ranker_batch_sizes:
        result = benchmark_ranker_train_step(
            batch_size=batch_size,
            device=device,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
        )
        results.append(result)
        print_results([result])

    print("\nFinal results:")
    print_results(results)

    print(
        "\nNote: TwoTower.full_logits_train materializes a (B, B) logits matrix, "
        "so memory grows roughly quadratically with batch size. RankerMLP.train "
        "scores aligned pairs, so memory grows closer to linearly with batch size."
    )


if __name__ == "__main__":
    main()