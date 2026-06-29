# Daily Log

Append one entry per working session. Newest at top. Keep entries terse.

---

## Day 3 — Transformer sequential recommender (COMPLETE) — 2026-06-29
- Implemented `src/bootcamp/models/transformer.py`: `FeedForward`, pre-norm
  `TransformerEncoderBlock` (causal flag), `SequentialTransformerRecommender`
  (item+pos embeddings → causal blocks → final LN → logits `[B,T,num_items]`). SASRec-style.
- Reviewed: architecture correct (pre-norm, residuals, causal default). Verified
  full-model causal leakage = 0.0; `padding_idx=0` embedding is zero; padded slots still get
  positional embeddings (→ motivates padding mask).
- Added `tests/test_transformer.py` (9 tests) and `scripts/debug_day3_model.py` (device check).
- Docs: added `day3_transformer_sequential_recommender.md` (concept + SASRec paper notes +
  10 explain-back answers + limitations) and `DAY_TEMPLATE.md`; updated ASSISTANT_PROTOCOL
  with the per-day doc pattern.
- Env: torch 2.8.0+cu128, CUDA verified; `pytest` → **37 passed**.
- Deferred: padding attention mask, loss masking, DataLoader/training loop, ranking metrics,
  sampled softmax, weight tying, GPU profiling / AMP / `torch.compile`.
- **Next:** commit Day 3; continue Phase 1 (Day 4) or start the training/eval plumbing.

## Day 2 — Multi-head attention (COMPLETE) — 2026-06-28
- Implemented `MultiHeadAttention` (q/k/v/out projections, head split/merge) in
  `src/bootcamp/models/attention.py`.
- Verified: self-attention output `(B,T,D)`; causal mask blocks future leakage (0.0);
  cross-attention works with `T_q != T_k`; SDPA matches `torch` reference (~1e-7).
- Fixed `causal_mask` to accept `device`/`dtype`; verified on CUDA and under
  `autocast(bfloat16)` (output bf16, finite).
- Added `tests/test_attention.py` (10 tests): shapes, torch-reference equivalence, mask
  values, device/dtype CPU+CUDA, self/cross-attn, invalid-head assertion, future-leakage.
- Synced roadmap: `docs/bootcamp/{ROADMAP,STATE,DAILY_LOG,ASSISTANT_PROTOCOL}.md`.
- Env: `bootcamp` editable in `.venv`; `pytest` → **28 passed** (CUDA verified).
- **Next:** commit Day 2; begin Day 3 (transformer block: embeddings, residual,
  LayerNorm, FFN; positional encodings/RoPE).

## Day 1 — Attention + recsys warmup — (committed `e7b370f`, `<add date>`)
- `scaled_dot_product_attention` + `causal_mask` implemented and verified.
- Recsys warmup in `src/recsys/`: events, leave-one-out split, popularity/recency
  baselines, hit@k. (Note: `tests/test_day01.py` left empty.)
