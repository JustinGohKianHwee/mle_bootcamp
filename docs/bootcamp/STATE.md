# Bootcamp State

_Last updated: 2026-07-01 (Day 5 closeout — Phase 1 complete)._ Keep this short and
current; it's the snapshot both assistants read first.

## Current position
- **Phase:** 1 — Transformer + PyTorch foundations (**COMPLETE**)
- **Day:** 5 — Consolidation + SDPA benchmark (**complete; ready to commit**)
- **Active files:** `tests/test_day5_consolidation.py`, `scripts/benchmark_attention_sdpa.py`
- **Next recommended step (per ROADMAP):** begin **Phase 2 — Recommender-system
  foundations (Days 6–11)**: synthetic e-commerce data model + sequence datasets, retrieval
  (two-tower), ranking (MLP), CTR/CVR, negative sampling, and formal metrics
  (AUC/GAUC/NDCG/Recall@K/calibration). Or clear a top backlog item first (padding attention
  mask, ranking metrics).
- **Env:** torch `2.8.0+cu128`, CUDA verified (RTX 5070 Ti). (Earlier `cu132` DLL failure
  resolved by pinning a `cu128` build — pip wheels bundle their own CUDA runtime; a system
  CUDA toolkit is not required.)

## What's done
- **Day 1 (transformer):** `scaled_dot_product_attention` + `causal_mask` implemented and
  verified correct (match `torch` reference to ~1e-7; causal property holds).
- **Day 1 (recsys warmup):** `src/recsys/{events,baselines,eval}.py` — Event dataclass,
  `sort_events`, `build_user_sequences`, `leave_one_out_split`, `recommend_popular`,
  `recommend_user_recent`, `hit_rate_at_k`. Logic reviewed, looks correct.
- **Day 2 (complete):** `MultiHeadAttention` implemented; self/cross-attention verified
  shape-correct; causal masking blocks future leakage. `causal_mask` now takes
  `device`/`dtype` (GPU + AMP/bf16 verified finite). `tests/test_attention.py` added.
- **Day 3 (complete):** `src/bootcamp/models/transformer.py` — `FeedForward`,
  pre-norm `TransformerEncoderBlock` (causal flag), `SequentialTransformerRecommender`
  (item+pos embeddings → causal blocks → final LN → logits `[B,T,num_items]`). SASRec-style.
  Architecture reviewed correct; full-model causal property verified (0.0 leakage).
  `tests/test_transformer.py` (9 tests) + `scripts/debug_day3_model.py` (device check).
  Day-3 doc: `docs/bootcamp/day3_transformer_sequential_recommender.md`.
- **Day 4 (complete):** end-to-end next-item training loop. `NextItemDataset` (left-pad,
  truncate-to-recent, shift targets, returns `input_ids`/`target_ids`/`attention_mask`),
  `generate_synthetic_sessions` (item IDs `1..n_items`, `0`=PAD, category-biased, seeded),
  `next_item_loss` (CE with `ignore_index=0`), `scripts/train_day4_next_item.py` (trains on
  CUDA). Verified: shift has no target leakage; PAD-target loss-mask works. CUDA run:
  loss 6.36→6.24 (~`ln(501)`; sanity loop, not tuned), ≈22 MB alloc. Tests: 21 Day-4
  (`test_seq_data`, `test_synthetic_sessions`, `test_training_loss`, `test_day4_training`).
  Day-4 doc: `docs/bootcamp/day4_tiny_training_loop.md`.
- **Day 5 (complete):** Phase-1 consolidation. `tests/test_day5_consolidation.py` (6 tests:
  train-step/eval-no-grad/loss-decreases + manual attention == SDPA non-causal & causal) and
  `scripts/benchmark_attention_sdpa.py` (manual vs SDPA across `seq_len 64–512`, causal
  on/off). Verified: outputs match to ~1e-6; SDPA faster; **memory is the headline** —
  `T=512` manual ≈84 MB vs SDPA 16.9 MB (naive `(B,H,T,T)` = O(T²)). Return type is a Tensor
  (no tuple hazard). Day-5 doc: `docs/bootcamp/day5_consolidation_sdpa.md`.
- Environment: `.venv` has torch 2.8.0+cu128, **CUDA available (verified)**; package
  installed editable; `pytest` → **64 passed**.

## ⚠️ Known drift / decisions needed
1. **Two source trees.** `src/bootcamp/` (scaffold/library layout) **and** `src/recsys/`
   (Day-1 recsys warmup). Decide whether to (a) keep both, (b) move `src/recsys/` under
   `src/bootcamp/`, or (c) standardize on one. *No code moved yet.*
2. **Out-of-phase work.** The recsys baselines belong to **Phase 2 (Days 6–11)** but were
   done on Day 1 as a warmup. Acceptable, but the day counter and phase mapping aren't
   1:1 — treat the phase boundaries (not the day number) as canonical.
3. **Superseded plan.** `docs/20_day_plan.md` (original scaffold roadmap) **does not match**
   the synchronized 4-phase roadmap. [ROADMAP.md](ROADMAP.md) is now canonical; decide
   whether to delete or annotate the old file.

## Day-3 review findings
- ✅ Architecture correct: pre-norm blocks, residuals, causal default, no position
   off-by-one; 37 tests pass; full-model causal leakage = 0.0; `padding_idx=0` emb is zero.
- ✅ Dropout now present (FFN + attention output) — closes the Day-2 deferral.
- ✅ `scripts/debug_day3_model.py` confirms params/inputs/outputs on `cuda:0`. Safe to keep.

## Deferred / backlog (carried forward)
- ✅ **Loss masking (`ignore_index=0`)** — done Day 4 (`next_item_loss`).
- ✅ **Real DataLoader + training loop** — done Day 4 (`scripts/train_day4_next_item.py`).
- ⬜ **Padding attention mask** — `NextItemDataset` returns `attention_mask` but the model
   ignores it; real positions still attend to PAD keys. (Top deferred item.)
- ⬜ Sampled softmax / negative sampling for large vocab (currently full-softmax CE).
- ⬜ Ranking metrics: HitRate@K, Recall@K, NDCG@K (don't rely on CE alone).
- ⬜ `model.eval()` path + train/eval split (tests use `dropout=0`, so no mismatch yet).
- ⬜ Weight tying (item embedding as scoring head) — SASRec ties; we don't.
- ⬜ GPU profiling, mixed precision, `torch.compile`, larger SASRec-style run (Phase 4).
- ⬜ `tests/test_day01.py` still **empty** (recsys Day-1 untested).
- ⬜ Paper notes for Day 1 (Attention Is All You Need) & Day 2 not yet written.
- ⬜ `test_day5_tiny_training_step_on_cuda` lacks a `skipif(not cuda)` guard — errors (not
   skips) on CPU-only machines. One-line fix suggested, not yet applied.
