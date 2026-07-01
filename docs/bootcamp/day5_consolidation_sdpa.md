# Day 5 — Consolidation + SDPA benchmark

_Phase 1 (Transformer + PyTorch foundations). Date: 2026-07-01._

Closes out Phase 1. Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)).

---

## 1. Concept notes

- **Consolidation day:** no new model features — add tests that pin down Phase-1 behavior
  and benchmark the manual attention against PyTorch's fused kernel.
- **Naive attention cost:** materializing the score tensor `QKᵀ` of shape `(B, H, T, T)`
  makes memory grow as **O(T²)**. This is the whole motivation for FlashAttention/SDPA.
- **`F.scaled_dot_product_attention` (SDPA):** PyTorch's fused attention. It avoids
  writing the full `(T, T)` score matrix to HBM (tiling + online softmax), so peak memory
  scales far better and it's faster. Numerically it matches the naive version to ~1e-6.
- **Correct GPU timing:** warm up first (CUDA kernels are async and JIT/autotune on first
  use), then `torch.cuda.synchronize()` before and after the timed region. Wall-clock
  without sync measures queue-submission, not compute.
- **Correct peak-memory measurement:** `empty_cache()` + `reset_peak_memory_stats()` before
  the region, then read `max_memory_allocated()` after.

## 2. Paper / report reading notes

**No new paper today.** Day 5 is a consolidation/benchmark day under the canonical
[ROADMAP.md](ROADMAP.md) (Phase 1, Day 5). The relevant background is the Day 1–3 material
(Attention Is All You Need, SASRec) and it looks forward to **FlashAttention (Day 12)**,
which this benchmark motivates empirically. Backlog: Day 1 (Attention Is All You Need) and
Day 2 paper notes are still unwritten.

## 3. Implementation summary

Files: `tests/test_day5_consolidation.py`, `scripts/benchmark_attention_sdpa.py`.

- **Consolidation tests (6):** one-training-step changes params; `eval()` + `no_grad` output
  doesn't require grad and is finite; tiny synthetic loss decreases; manual attention matches
  SDPA (non-causal **and** causal) to `atol=1e-5`; a CUDA training-step smoke test.
- **Benchmark script:** sweeps `seq_len ∈ {64,128,256,512}` × `causal ∈ {False,True}` at
  `B=8, H=4, head_dim=32`. Creates `q,k,v` directly on-device (no transfer in the timed
  loop), warmup + `synchronize` timing, per-function peak-memory reset, and an output
  `max_abs_diff` check. Clean helper decomposition (`synchronize_if_cuda`,
  `reset_peak_memory_if_cuda`, `get_peak_memory_mb`, `time_function`).
- **Return type:** `scaled_dot_product_attention` returns a single `Tensor` (not a tuple),
  so benchmark/tests consume it directly — no unpacking hazard.

## 4. Test / profiling summary

- `pytest tests/test_day5_consolidation.py -q` → **6 passed**.
- `pytest -q` (full) → **64 passed**.
- Verified independently: SDPA return type is a Tensor; benchmark creates tensors on-device
  (no CPU→GPU transfer timed); CUDA sync + peak-reset pattern is correct.

### Benchmark result (canonical run to preserve)

`B=8, H=4, head_dim=32`, torch `2.8.0+cu128`, RTX 5070 Ti:

| seq_len | causal | manual_ms | sdpa_ms | manual_mem_MB | sdpa_mem_MB | max_abs_diff |
|--------:|:------:|----------:|--------:|--------------:|------------:|-------------:|
| 64  | False | 0.0680 | 0.0111 | 10.62 |  9.57 | 1.07e-06 |
| 128 | False | 0.0453 | 0.0153 | 14.81 | 10.62 | 1.07e-06 |
| 256 | False | 0.1021 | 0.0382 | 29.49 | 12.71 | 1.61e-06 |
| 512 | False | 0.2018 | 0.1447 | 84.02 | 16.91 | 9.54e-07 |
| 64  | True  | 0.1221 | 0.0129 | 10.63 |  9.57 | 1.31e-06 |
| 128 | True  | 0.1350 | 0.0166 | 14.88 | 10.62 | 1.25e-06 |
| 256 | True  | 0.1414 | 0.0376 | 29.75 | 12.71 | 1.43e-06 |
| 512 | True  | 0.2823 | 0.1059 | 85.07 | 16.91 | 1.37e-06 |

**Interpretation:**
- Manual and SDPA outputs agree to `max_abs_diff ≈ 1e-6` — the manual implementation is correct.
- SDPA is consistently faster.
- The clearest signal is **memory**: at `T=512`, manual attention peaks at **~84–85 MB**
  vs SDPA's **16.91 MB** — the cost of materializing the `(B,H,T,T)` score tensor (O(T²)).
- Small-size timings are noisy (e.g. manual non-causal `T=128` faster than `T=64`), driven
  by CUDA launch overhead / caching / scheduling. Re-running reproduces the memory numbers
  exactly and timings within noise.
- Manual **causal** is slower than non-causal partly because it rebuilds a full `(1,1,T,T)`
  additive mask each call, whereas SDPA's `is_causal=True` fuses the mask.

## 5. Limitations / deferred topics

- Benchmark measures **forward-only** attention (no backward); fixed `B/H/head_dim`.
- Manual causal timing includes per-call mask construction (fair, but noted).
- `test_day5_tiny_training_step_on_cuda` hardcodes CUDA with **no `skipif`** → would error
  (not skip) on a CPU-only machine. Suggested guard noted; not applied (manual-first).
- Carried-forward backlog (unchanged): **padding attention mask**; sampled softmax /
  negative sampling; ranking metrics (HitRate@K, Recall@K, NDCG@K); `model.eval()` /
  train-eval split; weight tying; AMP / `torch.compile` / larger profiling runs;
  `tests/test_day01.py` empty; Day 1–2 paper notes.

## 6. Explain-back answers (Day 5)

1. **Why is naive attention memory O(T²)?** It materializes the score matrix `QKᵀ` of shape
   `(B, H, T, T)`; doubling `T` quadruples that tensor. Confirmed: `T=512` → ~84 MB vs
   ~16 MB for SDPA.
2. **How does SDPA avoid that?** It fuses `softmax(QKᵀ)V` with tiling + online softmax,
   never writing the full `(T,T)` matrix to global memory — memory scales roughly linearly
   in `T`.
3. **Why warm up before timing CUDA?** First calls pay one-off costs (kernel load, autotune,
   allocator growth); warmup moves those out of the timed region.
4. **Why `torch.cuda.synchronize()` around timing?** CUDA is asynchronous; without sync you
   time kernel *submission*, not execution. Sync forces the queue to drain.
5. **Why create `q,k,v` on-device instead of `.to(device)` in the loop?** Otherwise you'd
   time the CPU→GPU transfer, not the attention compute.
6. **Why is `max_abs_diff ~1e-6` acceptable, not a bug?** It's floating-point reordering
   between two correct implementations; `atol=1e-5` in tests covers it.
7. **Why is manual-causal slower than manual-noncausal?** Extra work: it builds and adds a
   full `(1,1,T,T)` mask each call; SDPA fuses the causal mask instead.

## 7. Commit status

Verified; all tests pass; benchmark reproduces. **Ready to commit** — closes out Phase 1.
Suggested message: `complete day 5 sdpa consolidation benchmark`.
