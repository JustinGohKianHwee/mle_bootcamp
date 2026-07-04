# Bootcamp State

_Last updated: 2026-07-05 (Day 9 closeout)._ Keep this short and current; it's the
snapshot both assistants read first.

## Current position
- **Phase:** 2 — Recommender-system foundations (Days 6–11) — **in progress**
- **Day:** 9 — Negative sampling, cold start & exploration (**complete; ready to commit**)
- **Active files:** `src/bootcamp/sampling/negative_sampling.py`,
  `src/bootcamp/cold_start/baselines.py`, `src/bootcamp/reranking/exploration.py`,
  `scripts/compare_negative_sampling.py`,
  `tests/test_{negative_sampling,cold_start_baselines,exploration_reranking}.py`
- **Next recommended step (per ROADMAP):** Days 10–11 — remaining Phase-2 foundations
  (e.g. wire a random-vs-impression training comparison, or GPU/memory topics). *Do not
  start until asked.*
- **Future direction (recorded, not in scope):** evolve into a single-GPU ML/recsys training
  playground platform after Day 9–11 — see ROADMAP "Future direction" + memory
  `platform-after-bootcamp`. Do not build until greenlit.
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
- **Day 6 (complete):** synthetic recsys data foundation in `src/bootcamp/data/`.
  `generate_users/items/interactions` → `generate()` (frozen-dataclass `EcommerceData`),
  `score_user_item`, `sample_action` (monotone funnel), `sample_item_for_user`,
  `build_user_sequences` (timestamp sort + action filter), `leave_one_out_split`
  (train/val/test, no leakage). `NextItemDataset` unchanged (Day 4). Verified: determinism,
  item IDs `1..n` (0=PAD), sorted timestamps, split reconstruction, action monotonicity.
  Tests: `tests/test_synthetic_ecommerce.py` + `tests/test_seq_data.py` (8). No new
  `src/recsys/` drift. Day-6 doc: `docs/bootcamp/day6_synthetic_ecommerce_data.md`.
- **Day 7 (complete):** retrieval → ranking → re-ranking funnel. `TwoTowerRetrieval`
  (matched-pair `(B,)`, in-batch `full_logits` `(B,B)`, `score_all_items` `(B,num_items)`),
  `retrieval/candidate_generation.py` (mask-seen + top-k), `RankerMLP` (5-feature MLP → CTR
  logit), `ranking/score_candidates.py` (score + sort candidates),
  `reranking/rerank.py` (dedup + seen-exclusion + per-category cap + `-1`/`-inf` pad),
  `scripts/benchmark_day7_retrieval_ranking.py`. Verified: in-batch diagonal→argmax 19%→100%
  after training. Benchmark (RTX 5070 Ti): two-tower `(B,B)` memory grows ~quadratically
  (B=8192 → ~1.56 GB peak), ranker ~linear (~413 MB flat). Day-7 doc:
  `docs/bootcamp/day7_retrieval_ranking_reranking.md`.
- **Day 8 (complete):** manual metrics (no numpy/sklearn). `metrics/auc.py`
  (`binary_auc` pairwise ROC-AUC w/ 0.5 ties; `grouped_auc`/GAUC skipping single-class groups,
  weighted-by-count or uniform; `user_auc`/UAUC wrapper), `metrics/ranking.py`
  (`hit_at_k`, `recall_at_k` set-deduped, `dcg_at_k`, `ndcg_at_k` zero-ideal→0),
  `metrics/calibration.py` (`calibration_bins` w/ p=1.0 in last bin, `expected_calibration_error`).
  Reviewed correct — no code fixes. Removed obsolete scaffold (placeholder test + dead
  `ndcg.py`/`recall.py` stubs). Tests: `test_metrics_{auc,ranking,calibration}.py` (47).
  Day-8 doc: `docs/bootcamp/day8_metrics_and_evaluation.md`.
- **Day 9 (complete):** negative sampling, cold start, exploration (pure-Python,
  deterministic, synthetic). `sampling/negative_sampling.py` (random & impression negatives
  w/ exclusion sets + replacement, pointwise/pairwise builders), `cold_start/baselines.py`
  (popularity/category/trending, `item_id`-ascending tie-break), `reranking/exploration.py`
  (quota-based `rerank_with_exploration`: exploration_score picks inclusion, base_score sets
  order, unselected-exploration cannot leak into exploitation slots). Verified all critical
  properties; no positives sampled as negatives. Populated empty `reranking/__init__.py`.
  Tests: `test_{negative_sampling,cold_start_baselines,exploration_reranking}.py` (37).
  Day-9 doc: `docs/bootcamp/day9_negative_sampling_cold_start_exploration.md`.
- Environment: `.venv` has torch 2.8.0+cu128, **CUDA available (verified)**; package
  installed editable; `pytest` → **177 passed**.

## ⚠️ Known drift / decisions needed
1. **Two source trees.** `src/bootcamp/` (canonical) **and** `src/recsys/` (Day-1 warmup).
   Day 6 re-implemented `build_user_sequences` + `leave_one_out_split` under
   `src/bootcamp/data/`, so the `src/recsys/` copies are now **redundant**. Recommend
   deleting/retiring `src/recsys/` (decision still open). *No code moved yet.*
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
- ✅ **Ranking metrics: Hit@K, Recall@K, DCG/NDCG@K + AUC/GAUC/UAUC + calibration/ECE** —
   done Day 8 (`src/bootcamp/metrics/`). Deferred variants: vectorized (numpy/torch) versions,
   query-level & pair-count-weighted GAUC, PR-AUC/AP, MRR/MAP, diversity/novelty/coverage.
- ⬜ `model.eval()` path + train/eval split (tests use `dropout=0`, so no mismatch yet).
- ⬜ Weight tying (item embedding as scoring head) — SASRec ties; we don't.
- ⬜ GPU profiling, mixed precision, `torch.compile`, larger SASRec-style run (Phase 4).
- ⬜ `tests/test_day01.py` still **empty** (recsys Day-1 untested).
- ⬜ Paper notes for Day 1 (Attention Is All You Need) & Day 2 not yet written.
- ⬜ `test_day5_tiny_training_step_on_cuda` lacks a `skipif(not cuda)` guard — errors (not
   skips) on CPU-only machines. One-line fix suggested, not yet applied.
- ⬜ Day-4 test files (`test_seq_data.py`, `test_synthetic_sessions.py`) vs the referenced
   `test_sequence_dataset.py` — naming is inconsistent; consider a rename pass.
- ⬜ `sample_action` uses unnormalized threshold probs; `popularity` weight is weak — fine
   for synthetic signal, revisit if metrics need a sharper funnel.
- ⬜ **Day-7 synthetic-ecommerce funnel test missing.** Only the deterministic hand-written
   `test_day7_funnel.py` exists; no test drives the funnel from `generate()`/`EcommerceConfig`.
- ⬜ Day-7 retrieval is brute-force (`user_emb @ all_item_emb.T`), no ANN; new package
   `__init__.py` files are empty (cosmetic vs other subpackages' docstrings).
