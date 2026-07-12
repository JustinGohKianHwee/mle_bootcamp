# Daily Log

Append one entry per working session. Newest at top. Keep entries terse.

---

## Day 15 — Multimodal + I2I cold-start features (COMPLETE) — 2026-07-09
- Reviewed (manual-first): `features/multimodal_items.py` (synthetic frozen text/image/metadata/
  fused item vectors from category/brand/price latents), `models/multimodal_projector.py`
  (trainable recommender-side projection), `features/i2i_graph.py` (deterministic O(N²) top-k
  cosine graph + scalar max-similarity to training-positive history), `models/day15_semantic_ranker.py`
  (`id_only`/`multimodal`/`multimodal_i2i`), `experiment/day15_multimodal_i2i.py`.
- Review verdict: **no correctness/leakage bugs.** Verified: features use item-side info only (no
  labels); **cold items held out of training**; new-item eval examples are exactly the cold items;
  **I2I histories = training positives only** (used for train+eval, no eval-label leakage); graph
  from `features.fused`, not projector output or labels; eval labels only feed AUC; device/shape
  handling sound (cpu lookup tables indexed on cpu → `.to(device)`); the three variants are
  genuinely different (distinct input pieces). Framing confirmed: frozen-encoder, not end-to-end.
- Added `scripts/run_day15_multiseed.py` (mean metrics per model + lift over id_only). Reproduced
  the reported numbers exactly.
- Tests: `pytest tests/test_{multimodal_items,multimodal_projector,i2i_graph,day15_multimodal_i2i_pipeline}.py`
  → **28 pass**; full suite **487 passed**.
- Results (seeds 15–19, epochs 3, mean): id_only new 0.4962 / multimodal new **0.5125** (+0.0163) /
  multimodal_i2i new 0.5095. **Multimodal improves cold-start (new-item) AUC over ID-only across
  seeds; I2I does NOT robustly beat multimodal-only** (redundant/noisy scalar). Absolute AUC
  ~0.50–0.52 → mechanism validation, not product evidence.
- Lessons/misconceptions: projector feeds the **ranker**, not the I2I graph (graph uses fixed
  `fused`); synthetic vectors are meaningful only via **shared latent structure** with label
  generation (not real vision); targets from user-item compatibility, not arbitrary IDs; positive
  history (I2I feature) ≠ negative sampling (labels/examples); frozen-encoder ≠ end-to-end.
- **Next:** commit; then **Day 16 — content-to-commerce intent mining** (item repr → intent repr).

## Day 14 — Explicit user memory (LMN-style) (COMPLETE) — 2026-07-09
- Implemented (manual-first, reviewed): `CandidateMemoryRead` (`models/user_memory.py`),
  `UserMemoryRanker` (`models/user_memory_ranker.py`), `UserMemorySequenceDataset`
  (`data/user_memory_dataset.py`). Recent history + older memory read by two candidate-conditioned
  dot-product attentions; scorer over `[cand, recent, memory, cand*recent, cand*memory]`.
- Reviewed against the Day-14 checklist — **no correctness bugs**. Verified: empty-memory NaN-safety
  (`has_memory` gate → zero read), PAD-content irrelevance, ID normalization (item 1-based; cat/
  brand/price +1; actions 1..4; candidate ≥1), candidate excluded from recent/memory, strict-before
  leakage asserts (global-unique timestamps), per-user chronological split, AUC-on-logits +
  BCEWithLogits (no double sigmoid), ablation zeroes only memory fields. Cosmetic nit noted:
  unused `import math` in `user_memory.py` (not changed).
- Tests: `pytest tests/test_user_memory{,_dataset,_ranker,_training_smoke}.py -q` → **51 pass**;
  full suite **459 passed**.
- Experiments (`scripts/day14_memory_ablation.py`, driven via reused functions):
  - Seed stability (rec=4, mem=12, seeds 0–4): memory ON > OFF **every seed**; AUC ON mean 0.7575
    vs OFF 0.7253 (mean Δ +0.032, range +0.005…+0.058); logit_Δ 0.63–0.81 (branch active).
  - Memory-window sweep (rec=4, seeds 0/1): Δ grows with window — mem 4/8/12/24 → ~+0.018/+0.020/
    +0.026/+0.045.
  - Recent-window sweep (mem=12, seed0): Δ shrinks as recent grows — rec 2/4/8 → +0.036/+0.026/+0.020
    (memory is complementary to recent).
  - Larger data (256 users, avg 40): ON 0.7794 / OFF 0.7425 / Δ +0.037, stable.
  - **Task-4 stronger baseline** (separately-trained no-memory model): fair AUC lift **+0.014**
    (positive all 3 seeds) — smaller than input-ablation lift because the no-memory model compensates
    via recent history. Honest memory contribution: real but modest.
- Key lessons/misconceptions: embedding summation is over **learned vectors**, not raw IDs (3+3≠6);
  5 field embeddings → **one D-dim token**; candidate attention = dot product vs each token; **AUC↑
  while BCE mixed** (ranking vs calibration); input ablation proves the pathway is *active*, not that
  it *beats* a trained no-memory model (hence §8e).
- Caveats/deferred: low-memory/cold-start slice empty under chronological eval (heavy-history regime
  only); memory = raw older events, not learned/compressed slots; user-keyed memory caching → Day 21.
- **Next:** commit; then **Day 15 — multimodal + I2I cold-start features** (not started).

## Planning — OneTrans north-star re-anchoring (docs/planning only) — 2026-07-09
- Topic: adopt **OneTrans** (ByteDance unified feature-interaction + sequence-modeling ranker) as
  the personally/team-relevant **north-star** for the rest of the bootcamp.
- **Docs/planning only — no foundational code rewritten, no refactor, no OneTrans implementation.**
- Recommendation (independent, challenged the "A or B" lean → landed on **B**): **light
  restructuring**, not a pure mapping overlay and not a OneTrans-only sprint. Roadmap **preserved**;
  a restructuring **proposal** added (re-anchor Days 14/19/21/23 + a sequence-feature cross-
  interaction through-line). Rationale: roadmap is already OneTrans-shaped; the only gap is that
  OneTrans's thesis is *unification* while the plan keeps sequence vs feature-interaction as
  separate days (the pooled-vector pipeline OneTrans replaces).
- Files: **new** `docs/papers/onetrans_master_note.md` (why-it-matters, architecture + systems +
  eval mental models, debugging checklist, mapping table, team questions, explicit TODOs);
  ROADMAP.md ("OneTrans north-star framing" + proposal); STATE.md (north-star note);
  DAY_TEMPLATE.md ("OneTrans mapping" section); this log.
- Discipline: OneTrans architecture specifics not publicly confirmed are marked **TODO: verify
  with paper/team** — no invented internals, no private internship/team details.
- **Next:** repo owner reviews the recommendation; if Option B approved, apply the 4 day-
  description edits. Otherwise bootcamp continues unchanged at **Day 14 — LMN**.

## Day 13 follow-up — candidate-attention pooling exhibits the LONGER benefit — 2026-07-09
- Motivation: the harder scenarios didn't separate under mean-pool. Hypothesis (from Day-13
  closeout): mean-pool washout + candidate-position dilution, not the generator.
- Model change (authorized): added opt-in **candidate/target cross-attention** pooling to
  `RichHistoryRanker` (`pooling="candidate_attention"`, `candidate_attention_pool`; DIN/BST-style —
  candidate embedding is the attention query over history tokens). Mean-pool stays the default.
  Script change: `--pooling` + `--min-eval-history N` (focus eval on long-history candidates).
- Result (`older_preference_matters`, 48 users × 400 events, recent_phase_len=120, raw=256,
  min_eval_history=320, epochs=6): `recent_only_32` ≈ **chance 0.505** both ways (blind to older L);
  `raw_256` 0.600 (mean) → **0.620** (attn); **compressed_32 0.512 → 0.577** — candidate attention
  rescues the single summary token, capturing most of raw_256's lift at **~1/12 the memory**
  (25 vs 300 MB). Residual compressed<raw = dominant-only summary loss.
- Tests: +5 candidate-attention tests in `test_bst.py` (invalid pooling, forward shape + finite
  grad, convex-over-real-tokens, PAD-content irrelevance, candidate-dependence). Full suite
  **408 passed**.
- Docs: added §8b to `day13_...md` (tables + analysis); updated §10/§11/§13/§14, STATE, this log.
- **Next:** commit; then **Day 14 — user memory / LMN**.

## Day 13 — BST rich features + LONGER-style long history (COMPLETE) — 2026-07-09
- Files: `models/bst.py` (`RichHistoryRanker`), `data/rich_sequence_dataset.py`,
  `data/long_history.py`, `data/long_history_dataset.py` (`CompressedLongHistorySequenceDataset`),
  `data/long_history_scenarios.py` (NEW — harder synthetic scenarios),
  `scripts/run_day13_{bst_window_sweep,long_history_comparison}.py`.
- Reviewed the manual-first modeling code against the full Day-13 checklist — **no correctness
  bugs**. Verified: fixed-history candidate scoring (not next-item), strict no-leakage
  (history ts < candidate ts), 5 aligned feature fields + left-pad PAD 0, label=click/cart/purchase,
  truncate-to-recent; ranker passes `attention_mask` into blocks, zeroes PAD after emb-sum + final
  norm, **real-token-relative positions** (`cumsum(mask)-1`), masked mean-pool, scores
  `concat[h,c,h*c]`, candidate range-checked ≠PAD/≠summary; compressed dataset schema matches,
  summary token is a real token with special item/action ids, `max_seq_len=recent+1`.
- Fixes (plumbing only, not model math): removed a duplicated **nested** dtype-validation loop and
  dead locals in `bst.py`.
- Experiments (RTX 5070 Ti): recent-window sweep + real long-history sweep (E=700) + compressed-vs-raw.
  **recent_only_64 wins quality/cost** on durable data — raw 128/256/512 add ~no AUC (raw 512 worse,
  ~30× memory); compressed keeps memory low but is slower + slightly lower AUC (summary recomputed
  in `__getitem__`). Noted `seq_len > events_per_user` = mostly PAD (memory stress test, not history).
- **Harder generator (item 13):** diagnosed the default generator as too easy (single durable
  preference → recent window already has full signal). Added `long_history_scenarios.py` with
  `--scenario {durable_preference,older_preference_matters,recent_intent_shift,mixed_long_short,
  sparse_recent}`; older region shows durable L, recent tail shows R (R grouped so it can't invert
  to L). Generator invariants unit-tested. **But** under the current **mean-pool** ranker the
  variants don't separate (~0.73 ceiling; widening recent_only to reach the L-phase barely moves it)
  → bottleneck is mean-pool washout + dominant-only summary + candidate-position dilution, **not**
  the generator. Reported honestly rather than tuning to a flip.
- Tests: 89 Day-13 + 12 new `test_long_history_scenarios.py`; full suite **403 passed**.
- Docs: added `day13_bst_rich_features_long_history.md`; updated STATE (Day 13 complete, deferred
  items: candidate cross-attention pooling, cache summaries, richer summary).
- **Next:** commit; then **Day 14 — user memory / Large Memory Network (LMN)** (not started).

## Day 12 — BERT4Rec masked-item (Cloze) sequence model (COMPLETE, Phase 3 begins) — 2026-07-09
- Implemented: `MaskedItemDataset` (left-pad, deterministic per-index masking via
  `random.Random(seed+idx)`, ≥1 masked guaranteed, MASK=`num_items+1`, labels=−100 elsewhere,
  strong `_validate_example` invariants), `masked_item_loss` (CE `ignore_index=−100`, ≥1
  supervised), `transformer.py` padding attention mask (`padding_attention_mask`,
  `TransformerEncoderBlock`/`SequentialTransformerRecommender` accept masks + zero PAD hidden
  states), `BERT4Rec` (bidirectional `causal=False`, derives attn mask, MASK positions keep
  `attention_mask=1`).
- Reviewed against the full Day-12 checklist — **no correctness bugs**. Verified: PAD keys
  blocked only for real queries → **left-padded causal is NaN-safe** (`[0,0,0,1,1]` test finite);
  loss only supervises masked positions; MASK ≠ attention-masked. Files reviewed:
  `sequence_dataset.py`, `losses.py`, `transformer.py`, `bert4rec.py` + 5 test files.
- Tests: `test_{masked_item_dataset,masked_item_loss,bert4rec,transformer_padding_mask,
  bert4rec_training_smoke}.py` → 52 pass; full suite **302 passed**.
- Known simplifications (documented): 100% MASK (no 80/10/10), deterministic per-index masking,
  synthetic smoke test only (no HitRate@K/NDCG@K yet).
- Docs: added `day12_bert4rec_masked_item.md` with lesson-notes/misconceptions (A–G:
  BERT4Rec-vs-SASRec, MASK-vs-attention-mask, additive mask, PAD zeroing, NaN, left-vs-right pad,
  smoke-test meaning). Updated STATE.
- **Next:** commit; then **Day 13 — BST features + LONGER long history** (not started).

## Day 11 — Experiment workflow consolidation + Phase 2 closeout (COMPLETE) — 2026-07-08
- Added `src/bootcamp/experiment/`: `config.py` (stdlib-JSON strict validation, torch-free),
  `pipeline.py` (Day-10B logic **promoted** from the script, behavior preserved),
  `run_folder.py` (write/read `config/metrics/slice_metrics/eval_report[/predictions.jsonl]`),
  `runner.py` (`run_experiment`), `compare.py` (candidate−baseline, read-only). Scripts
  `run_day11_experiment.py` + `compare_runs.py`; `configs/day11_{random,impression}.json`.
  Day-10B script reduced to a thin wrapper; slice registry added to `debugging/experiment_slices.py`.
- Tests: `test_{experiment_config,run_folder,compare_runs,experiment_reproducibility}.py` →
  22 pass; full suite **250 passed**. CLI smoke produced two complete run folders +
  `compare_report.md`. `outputs/` git-ignored; `configs/` tracked.
- Deferred (honest): shared held-out eval (manual-first), Hydra/OmegaConf, checkpoints/loss-curve/
  gpu-profile artifacts, dashboard/server/queue/registry, real dataset ingestion, `debugging/`
  rename. JSON is the schema prototype for the future platform's config engine.
- **This closes Phase 2 (Days 6–11).** Docs: added `day11_experiment_workflow_phase2_closeout.md`;
  updated STATE (Phase 2 complete).
- **Next:** commit; then **Day 12 — BERT4Rec masked-item (Cloze)** begins Phase 3.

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

## Day 10B — Sparse-feedback integration + GPU-aware training run (COMPLETE) — 2026-07-07
- Filled the manual-first cores of `scripts/run_day10b_sparse_feedback.py`
  (`build_examples_for_negative_source`, `featurize_examples`): positives = click/cart/purchase;
  random negatives (exclude user positives) vs impression negatives (impressed-but-not-positive,
  shortage→skip); 5-id-tensor featurization; train RankerMLP; Day-8 AUC/GAUC; Day-10A slice
  report; CUDA memory + wall-clock.
- Reviewed: no leakage/sampling bugs — `user_history_length`/`item_age_days` are slice-only
  metadata, not model features. Smoke-ran the full pipeline (tiny config) + full suite
  **228 passed**. Outputs git-ignored (`outputs/*`) — nothing generated is committed.
- Observed (default cfg, RTX 5070 Ti): impression negatives beat random globally
  (AUC 0.833→0.870, GAUC 0.816→0.851) but regress some category/price slices; ~20 MB CUDA.
- **Key limitation:** in-sample eval (each model scored on its own dataset). Deferred to Day 11:
  shared held-out eval set, metrics.json/slice_metrics.json, run-folder workflow, uAUC-per-slice.
- Minor style nits flagged (not rewritten — manual-first). Docs: added
  `day10b_sparse_feedback_gpu_training.md`; updated STATE.
- **Next:** commit; then **Day 11 — Experiment workflow consolidation + Phase 2 closeout** (not started).

## Day 10A follow-up + roadmap coverage review — 2026-07-06
- **Determinism fix (applied):** `backtest_report.py` now builds `compare_slice_metrics` from
  a **sorted** key union and sorts `largest_auc_regressions`/`diagnose_auc_regressions`/report
  by `(auc_delta, slice_key)`. Added 2 tie-order tests. Day-10A tests 49→**51**; full suite
  226→**228 passed**.
- **PDFs git-ignored:** added both `docs/*.pdf` reference PDFs to `.gitignore` (local study
  only). Confirmed never tracked (no `git rm --cached` needed) and no longer shown by git.
- **Coverage review → roadmap extended 20 → 23 days** (objective, not paper-count): added
  Day 16 (content-to-commerce intent / AIR), Day 17 (generative retrieval + semantic IDs /
  OneRec/HSTU/PinRec — was a mention only), Day 20 (dedicated mixed-precision GPU — split from
  overloaded old Day 17); old Day 15 (multimodal+I2I+AIR) was overloaded → split. Phase themes
  unchanged; ranges revised P3→12–18, P4→19–23. Boss-fluency-only topics (Qwen3, long-context,
  vLLM kernels, Gemma3) → reading radar + Day-23 briefing, no impl day. ROADMAP/STATE updated;
  no competing roadmap created.
- **Next:** commit; then **Day 10B — sparse-feedback + GPU-aware training run** (unchanged).

## Day 10A — Backtest debugging harness (COMPLETE) — 2026-07-06
- Implemented `src/bootcamp/debugging/`: `experiment_slices.py` (`PredictionRow`, slice
  bucketers history/item_age/category/price/negative_source/exploration, `group_by_slice`)
  and `backtest_report.py` (`safe_binary_auc` None-iff-undefined, `compute_slice_metrics`,
  `compare_slice_metrics` candidate−baseline, `largest_auc_regressions`, deterministic
  `diagnose_auc_regressions` heuristics, `render_backtest_report` markdown with top_k on both
  tables). Global-vs-slice debugging (why global AUC hides segment regressions).
- Reviewed all checklist items — correct. One flagged item: determinism-on-ties (set-union
  key order + delta-only sort) — small proposed fix, not applied (manual-first). Report is
  AUC-only for now.
- Tests: `test_{experiment_slices,backtest_report}.py` → 49 pass; full suite **226 passed**.
- Reviewed the two repo PDFs (study guide 37p + research brief 15p) as the depth standard;
  used their paper map (LONGER/RankMixer/UG-Separation/LMN/LEMUR/ItemRAG/AIR/DataComp-LM/
  DPO-DCPO-R1/vLLM-FlashInfer/DeepSeek-V3) to ground the roadmap.
- **Roadmap:** expanded ROADMAP.md with an explicit day-by-day plan for **Days 10B–20**
  (phase boundaries unchanged). STATE updated; structure-review proposals (debugging/→
  evaluation/, experiment IO home) recorded as deferred decisions.
- Docs: added `day10a_backtest_debugging_harness.md`.
- **Next:** commit Day 10A; **Day 10B — sparse-feedback integration + GPU-aware training run**.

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
