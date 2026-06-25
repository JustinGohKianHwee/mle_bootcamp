"""Attention benchmark — SKELETON for Day 12 (do NOT solve yet).

Goal (Day 12): compare a naive attention implementation against
torch.nn.functional.scaled_dot_product_attention across sequence lengths, measuring
time and peak memory. Reuse the warmup + synchronize timing pattern from
benchmark_matmul.py / systems/gpu_profiler.py.

Run (once implemented):  python scripts/benchmark_attention.py
"""

from __future__ import annotations


def naive_attention(q, k, v, mask=None):
    """Materializes the full (T, T) scores matrix.

    TODO(Day 12): implement softmax(QKᵀ/√d_k)V explicitly (reuse your Day 1 work).
    This is the baseline we expect SDPA/FlashAttention to beat on memory at long seq.
    """
    raise NotImplementedError("TODO(Day 12)")


def main() -> int:
    # TODO(Day 12):
    #   - for seq_len in [128, 256, 512, 1024, 2048, 4096]:
    #       build q,k,v of shape (B, H, seq_len, d_k) on CUDA
    #       time naive_attention vs F.scaled_dot_product_attention
    #       record torch.cuda.max_memory_allocated() for each
    #       reset peak memory between runs (torch.cuda.reset_peak_memory_stats())
    #   - print a table: seq_len | naive ms | sdpa ms | naive MB | sdpa MB
    #   - observe: naive memory grows ~O(seq^2); SDPA stays ~linear
    print("benchmark_attention.py is a Day 12 skeleton — not implemented yet.")
    print("See docs/transformer_from_scratch.md (Step 7) and docs/20_day_plan.md (Day 12).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
