# Bootcamp State

_Last updated: 2026-06-28 (Day 2 closeout)._ Keep this short and current; it's the
snapshot both assistants read first.

## Current position
- **Phase:** 1 — Transformer + PyTorch foundations
- **Day:** 2 — Multi-head attention (**complete; ready to commit**)
- **Active file:** `src/bootcamp/models/attention.py`

## What's done
- **Day 1 (transformer):** `scaled_dot_product_attention` + `causal_mask` implemented and
  verified correct (match `torch` reference to ~1e-7; causal property holds).
- **Day 1 (recsys warmup):** `src/recsys/{events,baselines,eval}.py` — Event dataclass,
  `sort_events`, `build_user_sequences`, `leave_one_out_split`, `recommend_popular`,
  `recommend_user_recent`, `hit_rate_at_k`. Logic reviewed, looks correct.
- **Day 2 (complete):** `MultiHeadAttention` implemented; self/cross-attention verified
  shape-correct; causal masking blocks future leakage. `causal_mask` now takes
  `device`/`dtype` (GPU + AMP/bf16 verified finite). `tests/test_attention.py` added.
- Environment: `.venv` has torch 2.11.0+cu128, **CUDA available (verified)**; package
  installed editable; `pytest` → **28 passed**.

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

## Day-2 review findings
- ✅ `causal_mask` device/dtype fixed; verified on CUDA and under `autocast(bfloat16)`.
- ✅ `tests/test_attention.py` added (shape, torch-reference equivalence, causal mask
   values, device/dtype CPU+CUDA, self/cross-attention, invalid-head assertion,
   future-leakage). 28 tests pass.
- ⬜ `tests/test_day01.py` still **empty** (recsys Day-1 code untested) — backlog.
- ⬜ No attention/output dropout yet — deferred to the Day-3 transformer block.
- ⬜ Padding-mask NaN edge (fully `-inf` query row) — not relevant to causal; revisit when
   padding masks are introduced.
