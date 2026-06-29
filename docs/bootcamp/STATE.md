# Bootcamp State

_Last updated: 2026-06-29 (Day 3 closeout)._ Keep this short and current; it's the
snapshot both assistants read first.

## Current position
- **Phase:** 1 — Transformer + PyTorch foundations
- **Day:** 3 — Transformer-based sequential recommender (**complete; ready to commit**)
- **Active file:** `src/bootcamp/models/transformer.py`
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
- Environment: `.venv` has torch 2.8.0+cu128, **CUDA available (verified)**; package
  installed editable; `pytest` → **37 passed**.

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
- ⬜ **Padding attention mask** + **loss masking (`ignore_index=0`)** — padded slots still
   attend and still count in CE. (Day-3 honest limitation; needed before real training.)
- ⬜ Real DataLoader + training loop; sampled softmax / negatives for large vocab.
- ⬜ Ranking metrics: HitRate@K, Recall@K, NDCG@K (don't rely on CE alone).
- ⬜ Weight tying (item embedding as scoring head) — SASRec ties; we don't.
- ⬜ GPU profiling, mixed precision, `torch.compile`, larger SASRec-style run (Phase 4).
- ⬜ `tests/test_day01.py` still **empty** (recsys Day-1 untested).
- ⬜ Paper notes for Day 1 (Attention Is All You Need) & Day 2 not yet written.
