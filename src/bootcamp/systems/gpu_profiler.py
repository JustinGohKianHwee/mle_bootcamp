"""GPU timing/profiling helpers (Days 10–13).

MANUAL-FIRST. Correct CUDA timing requires warmup and synchronization because CUDA kernels
are launched asynchronously. Wrap this pattern once and reuse it in benchmarks.

    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
"""

from __future__ import annotations

from typing import Callable


def time_fn(fn: Callable[[], object], warmup: int = 5, iters: int = 20, device: str = "cuda"):
    """Time a no-arg callable, returning mean ms/iter.

    TODO(Day 10): implement the warmup + synchronize pattern above. Only call
    torch.cuda.synchronize() when device == "cuda". Return milliseconds per iter.
    """
    raise NotImplementedError("TODO(Day 10): implement time_fn (warmup + synchronize)")
