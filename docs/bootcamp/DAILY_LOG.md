# Daily Log

Append one entry per working session. Newest at top. Keep entries terse.

---

## Planning update — future platform direction recorded — 2026-07-04
- Recorded (docs only, no code) the long-term direction: after the learning phase matures
  (~post Day 9–11), evolve the repo into a compact single-GPU ML/recsys training playground
  platform (reproducible experiments: synthetic data, retrieval→ranking→rerank,
  SASRec/BERT4Rec/BST, negative-sampling comparisons, AUC/GAUC/NDCG/Recall@K/calibration/ECE,
  train/eval configs, per-run metrics.json/checkpoints/loss-curves/eval_report.md, GPU
  benchmarks). Reference (not copied): Zerui18/zlab — differentiate by out-discipline /
  out-test / out-evaluate / out-domain (recsys), not out-breadth.
- Recorded Claude-usage principle: manual-first for foundational code during the bootcamp;
  heavy Claude appification (configs, run folders, CLI, reports, dashboards, app layer) later.
- Files: ROADMAP.md (new "Future direction" section, canonical preserved), ASSISTANT_PROTOCOL.md
  (Claude-usage principle), STATE.md (one-line pointer). No competing roadmap created.

## Day 9 — Negative sampling, cold start & exploration (COMPLETE) — 2026-07-05
- Implemented (pure-Python, deterministic, synthetic): `sampling/negative_sampling.py`
  (random & impression negatives w/ exclusion sets, with/without replacement; pointwise &
  pairwise example builders), `cold_start/baselines.py` (popularity/category/trending
  baselines, `item_id`-ascending tie-break), `reranking/exploration.py` (quota-based
  `rerank_with_exploration`). Plus `scripts/compare_negative_sampling.py` demo.
- Reviewed all correctness points — no core-logic fixes needed. Verified: positives never
  sampled as negatives; impression negatives only from impressed-but-not-positive; cold-start
  deterministic; exploration quota respected; high-base-score exploration not demoted;
  unselected exploration cannot leak into exploitation slots; deterministic on ties.
- **Consistency fix:** `reranking/__init__.py` was empty (siblings export) → populated with
  exploration API + Day-7 `final_rerank_with_rules`.
- Tests: `test_{negative_sampling,cold_start_baselines,exploration_reranking}.py` → 37 pass;
  full suite **177 passed**. Compare script runs.
- Docs: added `day9_negative_sampling_cold_start_exploration.md`; updated STATE + DAILY_LOG.
- Deferred: vectorized/batched sampler, content/embedding cold-start fallback, real bandit
  exploration, and a random-vs-impression **training comparison** run.
- **Next:** commit Day 9; Days 10–11 (remaining Phase-2) — not started.

## Day 8 — Metrics & Evaluation (COMPLETE) — 2026-07-04
- Implemented manual metrics (no numpy/sklearn): `metrics/auc.py` (`binary_auc` pairwise
  ROC-AUC w/ tie=0.5; `grouped_auc`/GAUC skipping single-class groups, weighted/uniform;
  `user_auc`/UAUC wrapper), `metrics/ranking.py` (`hit_at_k`, `recall_at_k` set-deduped,
  `dcg_at_k`, `ndcg_at_k` w/ zero-ideal→0), `metrics/calibration.py` (`calibration_bins`
  w/ p=1.0 in last bin, `expected_calibration_error`).
- Reviewed all functions — correct, no code rewrites. Confirmed GAUC serves as UAUC when
  `group_ids=user_ids` (explicit `user_auc` wrapper).
- **Closeout fix:** the obsolete scaffold `tests/test_metrics_placeholders.py` referenced
  removed names (`auc.auc`) and broke collection; removed it plus dead stub modules
  `metrics/ndcg.py` + `metrics/recall.py` (superseded by `ranking.py`, unimported).
- Tests: `test_metrics_{auc,ranking,calibration}.py` → 47 pass; full suite **140 passed**.
- Docs: added `day8_metrics_and_evaluation.md`; updated STATE + DAILY_LOG.
- Deferred: vectorized versions, query-level/pair-count GAUC, PR-AUC/AP, MRR/MAP,
  diversity/novelty/coverage, online A/B metrics.
- **Next:** commit Day 8; Day 9 (negative sampling + cold start) — not started.

## Day 7 — Retrieval → Ranking → Re-ranking (COMPLETE) — 2026-07-03
- Implemented the full funnel: `TwoTowerRetrieval` (matched-pair `(B,)`, in-batch
  `full_logits` `(B,B)`, `score_all_items` `(B,num_items)`); `retrieval/candidate_generation.py`
  (mask-seen + top-k); `RankerMLP` (user/item/category/brand/price → MLP → CTR logit);
  `ranking/score_candidates.py` (score retrieved candidates + sort); `reranking/rerank.py`
  (dedup, exclude seen, `max_per_category`, pad `-1`/`-inf`); benchmark script.
- Reviewed all modules — no code fixes needed. Verified in-batch negatives: diagonal becomes
  argmax 19% → 100% after training; `full_logits` `(B,B)`, `score_all_items` `(B,num_items)`.
- Tests: `test_two_tower`, `test_candidate_generation`, `test_ranker`, `test_score_candidates`,
  `test_rerank`, `test_day7_funnel` → full suite **100 passed**. NOTE: only a deterministic
  hand-written funnel test exists; the described synthetic-ecommerce funnel test was NOT found.
- Benchmark (recorded prior run, RTX 5070 Ti, torch 2.8.0+cu128): two-tower `(B,B)` memory
  grows ~quadratically (B=8192 → ~1.56 GB peak, ~829k ex/s); ranker ~linear (~413 MB flat,
  up to ~4.98M ex/s at B=32768). Script re-verified as importable/compilable (not re-run).
- Docs: added `day7_retrieval_ranking_reranking.md` (incl. YouTube DNN 2016 paper notes +
  mapping); updated STATE + DAILY_LOG.
- **Next:** commit Day 7; Day 8/9 (negative sampling + cold start, formal metrics) — not started.

## Day 6 — Synthetic e-commerce data foundation (COMPLETE, Phase 2 begins) — 2026-07-02
- Implemented the synthetic recsys data foundation in `src/bootcamp/data/`: users, items,
  timestamped interactions (`generate_users/items/interactions` → `generate()`),
  `score_user_item`, `sample_action` (funnel), `sample_item_for_user`,
  `build_user_sequences` (timestamp sort + action filter), `leave_one_out_split`
  (train history / val target / test target), plus the Day-4 `NextItemDataset`.
- Reviewed all 14 checklist items — no code fixes needed. Verified empirically:
  determinism (`generate==generate`), item IDs `1..n` (0=PAD), timestamps sorted+unique,
  split reconstructs the sequence (no leakage), action distribution monotone in score.
- Tests: `tests/test_synthetic_ecommerce.py` (+ `tests/test_seq_data.py`) → 8 pass;
  full suite **70 passed**. No new `src/recsys/` drift (all Day-6 code under `src/bootcamp/`).
- Notes: `src/recsys/` `build_user_sequences`/`leave_one_out_split` now redundant (recommend
  retiring); task referenced `test_sequence_dataset.py` but the file is `test_seq_data.py`.
- Docs: added `day6_synthetic_ecommerce_data.md`; updated STATE + DAILY_LOG.
- **Next:** commit Day 6; Day 7 (two-tower retrieval / MLP ranker) — not started yet.

## Day 5 — Consolidation + SDPA benchmark (COMPLETE, Phase 1 done) — 2026-07-01
- Added `tests/test_day5_consolidation.py` (6 tests) and
  `scripts/benchmark_attention_sdpa.py` (manual attention vs `F.scaled_dot_product_attention`
  across `seq_len 64–512`, causal on/off).
- Reviewed: shapes, CUDA sync, peak-memory reset, no CPU→GPU transfer in the timed loop,
  Tensor (not tuple) return. All correct. One minor issue: the CUDA training-step test lacks
  a `skipif(not cuda)` guard (would error on CPU-only). Flagged, not changed (manual-first).
- Verified: `pytest tests/test_day5_consolidation.py -q` → 6 passed; full suite **64 passed**;
  benchmark reproduced (memory identical, timings within noise).
- Result: manual ≈ SDPA to ~1e-6; SDPA faster; headline is **memory** — `T=512` manual
  ≈84 MB vs SDPA 16.9 MB (naive `(B,H,T,T)` = O(T²) → motivates FlashAttention, Day 12).
- Docs: added `day5_consolidation_sdpa.md`; updated STATE (Phase 1 complete) + DAILY_LOG.
- **Next:** commit Day 5; begin Phase 2 (Recommender-system foundations, Days 6–11).

## Day 4 — Tiny training loop on synthetic sessions (COMPLETE) — 2026-06-30
- Implemented the first end-to-end loop: `NextItemDataset` (left-pad, truncate-to-recent,
  shift targets, returns `input_ids`/`target_ids`/`attention_mask`),
  `generate_synthetic_sessions` (item IDs `1..n_items`, `0`=PAD, category-biased, seeded),
  `next_item_loss` (CE `ignore_index=0`), `scripts/train_day4_next_item.py` (CUDA training).
- Reviewed: shapes, shift alignment (no target leakage — verified), left-pad/truncation
  off-by-one (correct), `0`=PAD consistency, loss masking (PAD targets ignored — verified).
- CUDA run: loss 6.3606 → 6.2364 (~`ln(501)`; sanity loop, not tuned), ≈22.2 MB alloc /
  81.8 MB reserved. Overfit test confirms the loop learns on an easy task.
- Tests: `test_seq_data`, `test_synthetic_sessions`, `test_training_loss`,
  `test_day4_training` → 21 pass; full suite **58 passed**.
- Docs: added `day4_tiny_training_loop.md` (concept, SASRec mapping, 10 explain-back Q&A,
  limitations); updated STATE + DAILY_LOG.
- Honest limitations: `attention_mask` not wired into attention; PAD keys still attended;
  no sampled softmax; no ranking metrics; no AMP/`torch.compile`/profiling.
- **Next:** commit Day 4; Day 5 (Phase 1 consolidation: tests + profiling, SDPA benchmark)
  or wire the padding attention mask.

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
