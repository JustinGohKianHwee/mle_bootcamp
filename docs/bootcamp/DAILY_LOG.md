# Daily Log

Append one entry per working session. Newest at top. Keep entries terse.

---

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
