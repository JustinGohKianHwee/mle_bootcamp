"""Inference batching simulator (Day 14).

MANUAL-FIRST. A simple model of the latency/throughput trade-off and the memory ceiling
imposed by 16 GB VRAM as batch size / concurrent sequences grow.

Concepts to capture:
    - prefill (process the prompt) vs decode (one token at a time)
    - throughput rises with batch up to the memory/compute limit, then OOMs
    - per-request latency vs aggregate tokens/sec
"""

from __future__ import annotations


def simulate(
    vram_gb: float = 16.0,
    model_params: int = 0,
    bytes_per_param: int = 2,
    kv_bytes_per_token: int = 0,
    seq_len: int = 0,
    batch_sizes=(1, 2, 4, 8, 16),
):
    """Simulate which batch sizes fit and their rough throughput.

    TODO(Day 14):
      - memory used ≈ model_params*bytes_per_param + batch*seq_len*kv_bytes_per_token
      - mark batch sizes that exceed vram_gb as OOM
      - return a small table (batch, mem_gb, fits, approx_tokens_per_step)
    Pair with kv_cache_calculator for kv_bytes_per_token.
    """
    raise NotImplementedError("TODO(Day 14): implement batching simulate")
