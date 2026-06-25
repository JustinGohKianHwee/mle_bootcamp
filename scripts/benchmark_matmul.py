"""Matmul benchmark — CPU vs GPU (Day 10).

Demonstrates correct CUDA timing: warmup + torch.cuda.synchronize() (CUDA is async).

Run:  python scripts/benchmark_matmul.py
"""

from __future__ import annotations

import time


def _bench(device: str, n: int, warmup: int, iters: int) -> float:
    import torch

    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    is_cuda = device.startswith("cuda")

    for _ in range(warmup):
        _ = a @ b
    if is_cuda:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return (elapsed / iters) * 1000.0  # ms/iter


def main() -> int:
    try:
        import torch
    except ImportError:
        print("torch not installed — see https://pytorch.org/get-started/locally/")
        return 1

    sizes = [512, 1024, 2048, 4096]
    warmup, iters = 5, 20
    has_cuda = torch.cuda.is_available()

    print(f"{'size':>6} | {'CPU ms':>10} | {'GPU ms':>10} | {'speedup':>8}")
    print("-" * 44)
    for n in sizes:
        cpu_ms = _bench("cpu", n, warmup, iters)
        if has_cuda:
            gpu_ms = _bench("cuda", n, warmup, iters)
            speed = f"{cpu_ms / gpu_ms:6.1f}x"
            gpu_str = f"{gpu_ms:10.3f}"
        else:
            gpu_str, speed = f"{'n/a':>10}", f"{'n/a':>8}"
        print(f"{n:>6} | {cpu_ms:10.3f} | {gpu_str} | {speed:>8}")

    if not has_cuda:
        print("\n(CUDA unavailable — GPU columns skipped. See docs/local_gpu_setup.md.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
