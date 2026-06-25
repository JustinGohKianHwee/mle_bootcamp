"""KV-cache memory calculator (Day 14).

MANUAL-FIRST. The KV cache stores K and V for every past token, per layer, per KV head:

    kv_bytes = 2 (K and V)
             * n_layers
             * n_kv_heads          # MHA: = n_heads; GQA/MQA: fewer → smaller cache
             * head_dim
             * seq_len
             * batch
             * bytes_per_elem      # 2 for fp16/bf16

This is why long context + high concurrency blow up memory, and why GQA/MQA exist.
Use it on Day 14 to find what fits in 16 GB.
"""

from __future__ import annotations


def kv_cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch: int = 1,
    bytes_per_elem: int = 2,
):
    """Bytes of KV cache for the given config.

    TODO(Day 14): implement the formula in the module docstring. Then add helpers to:
      - solve for max seq_len or max batch given a VRAM budget
      - compare MHA vs GQA vs MQA (vary n_kv_heads)
    """
    raise NotImplementedError("TODO(Day 14): implement kv_cache_bytes")
