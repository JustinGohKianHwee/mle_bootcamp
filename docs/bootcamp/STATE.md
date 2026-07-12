# Bootcamp State

_Last updated: 2026-07-09 (Day 13 closeout)._ Keep this short and current;
it's the snapshot both assistants read first.

## ⭐ North-star: OneTrans (added 2026-07-09)
- **OneTrans** ("Unified Feature Interaction and Sequence Modeling with One Transformer in
  Industrial Recommender", ByteDance) is now the **highest-priority personal/team-relevant
  paper/model** (internship + expected FT team). Master note:
  [../papers/onetrans_master_note.md](../papers/onetrans_master_note.md).
- **The next bootcamp step is unchanged** (still Day 14 — LMN) unless [ROADMAP.md](ROADMAP.md) is
  explicitly adjusted. Remaining work should be **interpreted through OneTrans relevance** (each
  day now carries a "OneTrans mapping" — see [DAY_TEMPLATE.md](DAY_TEMPLATE.md)).
- **No major refactor and no full OneTrans implementation are requested yet.** Recommendation on
  record: **light restructuring (Option B)** — preserve the track, re-anchor Days 14/19/21/23 and
  add a sequence-feature cross-interaction through-line (proposal in ROADMAP "OneTrans north-star
  framing"; not yet applied to per-day descriptions).
- OneTrans architecture specifics not publicly confirmed are marked **TODO: verify with
  paper/team** in the note — do not invent internals.

## Current position
- **Phase:** 3 — Sequential / transformer-based + LLM-semantic recommendation (Days 12–18) — **in progress**
- **Day:** 15 — multimodal + item-item (I2I) cold-start features (**complete; ready to commit**)
- **Active files:** `src/bootcamp/features/multimodal_items.py`,
  `src/bootcamp/models/multimodal_projector.py`, `src/bootcamp/features/i2i_graph.py`,
  `src/bootcamp/models/day15_semantic_ranker.py`,
  `src/bootcamp/experiment/day15_multimodal_i2i.py`,
  `scripts/run_day15_multimodal_i2i.py`, `scripts/run_day15_multiseed.py`,
  `tests/test_{multimodal_items,multimodal_projector,i2i_graph,day15_multimodal_i2i_pipeline}.py`,
  `docs/bootcamp/day15_multimodal_i2i.md`
- **Next recommended step (per ROADMAP):** **Day 16 — content-to-commerce intent mining**
  (AIR / RecGPT) — move from *item representation* to *intent representation*. *Do not start until asked.*
- **Roadmap:** **extended 20 → 23 days** (Day-10A coverage review): added Day 16
  (content-to-commerce intent, AIR), Day 17 (generative retrieval + semantic IDs, OneRec/HSTU),
  Day 20 (dedicated mixed-precision GPU); old Days 15/17 were overloaded. Phase *themes*
  unchanged; ranges revised P3→12–18, P4→19–23. Boss-fluency-only topics (Qwen3, long-context,
  vLLM kernels, Gemma3) → reading radar + Day-23 briefing, no impl day. See ROADMAP
  "Coverage decision".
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
- **Day 10A (complete):** `src/bootcamp/debugging/` backtest debugging harness —
  `experiment_slices.py` (`PredictionRow`, slice bucketers, `group_by_slice`) and
  `backtest_report.py` (`safe_binary_auc`, `compute_slice_metrics`, `compare_slice_metrics`
  candidate−baseline, `largest_auc_regressions`, deterministic `diagnose_auc_regressions`,
  `render_backtest_report`). Reviewed correct; global-vs-slice debugging. Tests:
  `test_{experiment_slices,backtest_report}.py` (49). Day-10A doc added.
- **Day 10B (complete):** `scripts/run_day10b_sparse_feedback.py` — trains `RankerMLP` twice
  (random vs impression negatives) via Day-9 samplers, evaluates with Day-8 AUC/GAUC, emits
  Day-10A `PredictionRow` slice report, records CUDA memory + wall-clock. Observed: impression
  negatives beat random globally (AUC 0.833→0.870, GAUC 0.816→0.851) but regress some
  category/price slices; ~20 MB CUDA. Reviewed — no leakage/sampling bugs (metadata is
  slice-only, not model features). **Key limitation: in-sample eval** (each model scored on its
  own train set) → Day-11 needs a shared held-out set. Outputs git-ignored (`outputs/*`).
  Day-10B doc added.
- **Day 10A follow-up (applied):** determinism-on-ties fix in `backtest_report.py`
  (`compare_slice_metrics` builds from a **sorted** key union; `largest_auc_regressions`,
  `diagnose_auc_regressions`, and the report sort by `(auc_delta, slice_key)`) + 2 new
  tie-order tests. The two reference PDFs are now **git-ignored** (local study only, never
  committed/tracked).
- **Day 11 (complete — closes Phase 2):** config-driven experiment workflow under
  `src/bootcamp/experiment/` — `config.py` (stdlib-JSON, strict validation, torch-free),
  `pipeline.py` (Day-10B logic **promoted** from the script; behavior preserved),
  `run_folder.py` (write/read `config/metrics/slice_metrics/eval_report[/predictions.jsonl]`),
  `runner.py` (`run_experiment`), `compare.py` (candidate−baseline, read-only). Scripts
  `run_day11_experiment.py` + `compare_runs.py`; `configs/day11_{random,impression}.json`.
  Day-10B script reduced to a thin wrapper; slice registry added to `debugging/experiment_slices.py`.
  Tests: `test_{experiment_config,run_folder,compare_runs,experiment_reproducibility}.py` (22).
  Day-11 doc added. Outputs git-ignored; `configs/` tracked.
- **Day 12 (complete — starts Phase 3):** BERT4Rec masked-item (Cloze). `MaskedItemDataset`
  (left-pad, deterministic per-index masking, ≥1 masked, MASK=`num_items+1`, labels=−100 else,
  strong invariants), `masked_item_loss` (CE, `ignore_index=−100`, ≥1 supervised),
  `transformer.py` padding attention mask (`padding_attention_mask` blocks PAD keys **only for
  real queries** → left-padded causal is NaN-safe; PAD hidden states zeroed after attn/FFN/norm),
  `BERT4Rec` (`causal=False`, derives attn mask, MASK positions keep `attention_mask=1`).
  Reviewed — **no correctness bugs**; all Day-12 checklist items verified. Known simplifications:
  100% MASK (no 80/10/10), deterministic per-index masking, synthetic smoke test only. Tests:
  52 Day-12. Day-12 doc has lesson-notes/misconceptions (A–G).
- **Day 13 (complete):** BST rich-feature fixed-history ranker + LONGER-style long-history
  compression. `RichHistoryRanker` (`models/bst.py`): sums item/action/category/brand/price/pos
  embeddings per behavior token, `causal=False` encoder **with padding mask passed in**, PAD
  zeroed after emb-sum + final norm, **real-token-relative positions** (`cumsum(mask)-1`), masked
  mean-pool, scores `concat[h, c, h*c]`. `RichBehaviorSequenceDataset` (fixed-history candidate
  scoring, strict no-leakage, 5 aligned feature fields, left-pad PAD 0, label=click/cart/purchase).
  `long_history.py` (split + count-based `compress_older_history`), `CompressedLongHistorySequence
  Dataset` (one summary token + recent raw; special summary item/action ids; `max_seq_len=recent+1`).
  Two standalone GPU benchmark scripts (fair: same log/split, seed-reset, seeded shuffle, CUDA
  sync, peak alloc+reserved, safe AUC). **Reviewed — no correctness bugs**; fixed only plumbing
  (duplicated nested dtype-validation loop + dead locals in `bst.py`). **Key findings:** on
  durable-preference synthetic data `recent_only_64` wins quality/cost (raw 128/256/512 add no AUC,
  raw 512 ~30× memory; compressed keeps memory low but is slower + slightly lower AUC because the
  summary is recomputed in `__getitem__`). Added harder scenarios (`long_history_scenarios.py`,
  `--scenario`): with genuinely divergent older/recent signal (unit-tested), the variants first
  **did not separate** under mean-pool (~0.73 ceiling) → bottleneck diagnosed as **mean-pool
  washout + dominant-only summary + candidate-position dilution**, not the generator.
  **Resolved — LONGER benefit exhibited:** added opt-in **candidate cross-attention pooling**
  (`RichHistoryRanker(pooling="candidate_attention")`, DIN/BST-style; mean-pool still default) +
  `--min-eval-history` eval-filter. On `older_preference_matters` (hard candidates): `recent_only`
  ≈ chance (0.505) both ways; `raw_256` 0.600→**0.620**; **compressed 0.512→0.577** (candidate
  attention rescues the summary token) at ~1/12 the memory of raw_256 (25 vs 300 MB). Residual
  compressed<raw gap = dominant-only summary loss. Tests: 89 Day-13 + 12 scenario + 5
  candidate-attention (`test_bst.py`). Day-13 doc has full tables (§8b).
- **Day 14 (complete):** explicit user memory (LMN-style). `UserMemoryRanker` splits each behavior
  event into 5 summed field embeddings (item/action/category/brand/price, `padding_idx=0`), reads
  **recent history** and **older memory** with two candidate-conditioned dot-product attentions
  (`CandidateMemoryRead` + `candidate_attention_pool`), and scores `concat[cand, recent, memory,
  cand*recent, cand*memory]` → BCEWithLogits. `UserMemorySequenceDataset`: recent = last
  `recent_window` past events, memory = older events (cap `memory_window`), candidate excluded,
  strict-before asserted, category/brand/price shifted +1 (item already 1-based, actions 1..4).
  **Reviewed — no correctness bugs**; empty-memory NaN-safe (`has_memory` gate → zero read), PAD
  content provably ignored, per-user chronological split (no future leakage), AUC on logits +
  BCE-on-logits (no double sigmoid). Ablation (`scripts/day14_memory_ablation.py`): memory ON > OFF
  in **all 14 sweep runs**; lift ↑ with memory_window, ↓ with recent_window; larger data stable.
  **Stronger separately-trained no-memory baseline** (fair): mean AUC lift **+0.014** (positive all
  3 seeds) — smaller than the input-ablation lift (~+0.020–0.032) because a no-memory model
  compensates via recent history. Low-memory slice empty (chronological eval → heavy-history regime
  only). Tests: 51 Day-14. Day-14 doc added (tables, AUC-vs-BCE, misconceptions, OneTrans mapping).
- **Day 15 (complete):** multimodal + I2I cold-start item features. Synthetic **frozen-encoder**
  item vectors (`features/multimodal_items.py`: latent category/brand/price → text/image/metadata/
  fused, item-side only, **no label leakage**); trainable recommender-side `MultimodalItemProjector`;
  deterministic O(N²) `i2i_graph.py` (top-k cosine over `fused`, scalar max-similarity to a user's
  **training-positive** history); `Day15SemanticRanker` with `id_only` / `multimodal` /
  `multimodal_i2i` variants; `experiment/day15_multimodal_i2i.py` (cold items **held out of train**,
  eval `new`=cold vs `warm`). **Reviewed — no correctness/leakage bugs** (cold excluded from train,
  new-eval are cold, I2I histories = train positives only, eval labels only for AUC, device/shapes
  sound, variants genuinely different). Added `scripts/run_day15_multiseed.py`. **Result (seeds
  15–19, 3 ep):** multimodal lifts **new-item AUC 0.4962→0.5125** (+0.0163 over id_only, the
  cold-start headline); `multimodal_i2i` beats id_only but **does not robustly beat multimodal-only**
  (new 0.5095 < 0.5125) — scalar max-I2I is plausible but noisy/redundant. Absolute AUCs ~0.50–0.52
  (weak-signal synthetic → mechanism validation only). Tests: 28 Day-15. Day-15 doc added.
- Environment: `.venv` has torch 2.8.0+cu128, **CUDA available (verified)**; package
  installed editable; `pytest` → **487 passed**. (Dev-only: `pypdf` installed in `.venv` to
  read the two docs PDFs — not a project dependency.)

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
4. **`debugging/` naming (proposal, deferred).** `src/bootcamp/debugging/` reads
   analysis/evaluation-shaped. Proposed post-bootcamp home: `evaluation/` (metrics + slicing +
   reporting) or `analysis/`. **Do not move now** — many imports (`bootcamp.debugging.*`) and
   it's mid-phase. Revisit at Day 11 structure review / post-bootcamp.
5. **Empty `debugging/__init__.py` (deferred).** Siblings export their public API; left empty
   intentionally until the `debugging/`→`evaluation/` naming decision (4) is made, to avoid
   locking exports to a name that may change.
6. **Experiment IO location (proposal).** Day-10B/11 run-folder IO should live in one place —
   proposed `src/bootcamp/experiment/` (run(), config, run-folder writers) with artifacts
   under `outputs/<run_id>/`. Decide at Day 11.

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
- ✅ **Day-10A determinism-on-ties** — fixed (sorted key union + `(auc_delta, slice_key)` sort
   in `largest_auc_regressions`/`diagnose_auc_regressions`/report); 2 tie-order tests added.
- ⬜ **Day-10A report scope:** slice report is **AUC-only**; add uAUC/NDCG/ECE per slice +
   significance/bootstrap in Day 11.
- ✅ **Run-folder workflow + metrics/slice_metrics JSON** — done Day 11
   (`src/bootcamp/experiment/`, config-driven, `compare_runs`).
- ⬜ **Shared held-out eval (deferred, manual-first):** runs still evaluate **in-sample**
   (Day-10B behavior); a fixed shared held-out set to make random-vs-impression apples-to-apples
   is the top deferred modeling fix. The `predictions.jsonl` seam is designed to receive it.
- ⬜ **Config engine:** JSON is the Day-11 schema prototype; Hydra/OmegaConf is a future
   platform decision, not adopted yet.
- ⬜ **Run artifacts:** `checkpoints/`, `loss_curve.csv`, `gpu_profile.json` reserved but not
   written (future platform).
- ⬜ **`debugging/` → `evaluation/` rename** deferred (naming only; not moved).
- ⬜ **Day-10B style nits (flagged, not fixed):** `POSITIVE_ACTIONS` defined inside the first
   loop (hoist to a module constant); `get_item_age_days` nested-fn indentation; missing type
   hints on `build_examples_for_negative_source`.
- ⬜ **Day-7 synthetic-ecommerce funnel test missing.** Only the deterministic hand-written
   `test_day7_funnel.py` exists; no test drives the funnel from `generate()`/`EcommerceConfig`.
- ⬜ Day-7 retrieval is brute-force (`user_emb @ all_item_emb.T`), no ANN; new package
   `__init__.py` files are empty (cosmetic vs other subpackages' docstrings).
- ✅ **Day-13 mean-pool bottleneck** — fixed by adding opt-in **candidate cross-attention**
   pooling (`pooling="candidate_attention"`, DIN/BST-style) + `--min-eval-history` eval-filter;
   exhibits the LONGER benefit (compressed 0.512→0.577; raw_256 beats chance-level recent-only).
   Follow-ups: make it the default? multi-head / local-activation-MLP variant?
- ⬜ **Day-13 compressed summary recomputed in `__getitem__`** (dominates wall-clock). Precompute
   & cache older summaries per (user, cutoff) offline.
- ⬜ **Day-13 dominant-only summary** discards distribution — carry positive_rate / top-k
   categories / time-decayed / diversity stats in the summary token.
- ⬜ **Day-13 scenario flag only on the comparison script.** The window-sweep script still uses
   the durable generator; could take `--scenario` + eval-filtering to long-history candidates.
- ⬜ **Day-13 runs are standalone scripts**, not the Day-11 experiment CLI (intentional for now).
