# GPU Training & Serving Plan (16 GB single card)

How the **RTX 5070 Ti (16 GB)** is used across the bootcamp, and how to stay within the
memory budget. The recurring theme: **scale sequence length and batch size, not parameter
count.** A 16 GB consumer card is plenty for *learning* the dynamics that matter at scale.

---

## Budgeting VRAM (mental model)

Training memory ≈ **parameters + gradients + optimizer state + activations**.

- Adam in FP32: ~**16 bytes/param** (4 weights + 4 grad + 8 optimizer). 1M params ≈ 16 MB.
- **Activations** usually dominate for transformers and grow with `batch × seq` (and with
  `seq²` for naive attention scores). This is the first thing to cut on OOM.
- Inference (no grad/optimizer): params + KV cache + activations. KV cache grows with
  `batch × seq × layers × heads × head_dim`.

Use `src/bootcamp/systems/memory_budget.py` and `kv_cache_calculator.py` to compute these
instead of guessing.

## Levers (cheapest first)

1. ↓ batch size, ↓ sequence length
2. Mixed precision (BF16/AMP) — ~2× activation savings, Tensor Core speedups
3. Gradient accumulation (keep effective batch, lower peak memory)
4. Gradient checkpointing (trade compute for activation memory)
5. Smaller hidden/heads/layers
6. `torch.no_grad()` / `inference_mode()` for eval/serving

---

## Per-phase GPU usage

| Days | Phase | GPU usage |
|-----:|-------|-----------|
| 1–3 | Transformer fundamentals | CPU→CUDA timing comparisons; tiny model training; seq-length memory/speed sweeps for RoPE |
| 4–6 | Sequence recsys (SASRec/BERT4Rec/BST) | Train toy recommenders on synthetic sessions; compare causal vs masked throughput |
| 7 | Retrieval→rank→rerank | Benchmark ranking batch sizes; two-tower embedding throughput |
| 8 | Metrics | CPU only |
| 9 | Negative sampling | Comparison training runs (random vs impression negatives) |
| 10 | GPU/memory hierarchy | `gpu_info`, matmul benchmark; read VRAM/utilization |
| 11 | Mixed precision | FP32 vs AMP/BF16/FP16 memory + throughput table |
| 12 | FlashAttention/SDPA | Naive vs `scaled_dot_product_attention` over seq lengths |
| 13 | FA-3 / kernels | Attention benchmark sweeps; profile fast/slow shapes |
| 14 | KV cache / batching | KV-cache calculator + batching simulator under 16 GB |
| 15–16 | Distributed concepts | **Single-GPU simulation only** — calculators + diagrams |
| 17 | Qwen3 / DeepSeek-V3 | Optional small-model local inference if it fits |
| 18 | DeepSeek-R1 / post-training | Tiny DPO-style preference training toy |
| 19 | Long context | Sequence-length cost benchmarks |
| 20 | Capstone | No new major GPU work |

## Serving / inference experiments

- **KV cache:** size it with the calculator; observe growth with batch × context length.
- **Batching simulator:** explore the latency/throughput trade-off and where 16 GB caps
  concurrent sequences.
- **Quantization (where feasible):** small local quantized inference to see memory drop;
  measure any quality/calibration impact.
- Always benchmark with **warmup + `torch.cuda.synchronize()`**; CUDA is async.

## What we will NOT do on one GPU

- Real multi-node / multi-GPU training (DDP across devices, TP/PP, FSDP sharding across
  ranks, NCCL collectives). These are studied **conceptually** with memory calculators and
  diagrams (Days 15–16). We may run single-process stand-ins to understand the mechanics,
  but not claim true distributed scaling.
