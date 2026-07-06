# Day 10A — Backtest Debugging Harness

_Phase 2 (Recommender-system foundations). Date: 2026-07-06._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). Pure-Python,
deterministic, synthetic-only. First half of Day 10 (10B = sparse-feedback + GPU-aware run).

---

## 1. Concept notes

- **Global metrics vs slice metrics vs ablations.** Global AUC/uAUC/GMV summarize the whole
  backtest in one number and can *rise* while an important **segment** regresses. Slice
  metrics recompute the metric within a segment (sparse users, new items, hard negatives…).
  An **ablation** changes one factor and re-measures — slices tell you *where* to ablate.
- **Why global AUC hides regressions.** It's a population average dominated by the biggest,
  easiest slices (heavy users, mature popular items). A fork can trade a small gain there for
  a large loss on sparse users / cold items and still look "green" globally. This is the
  classic *failed model fork* pattern (study guide ch.16).
- **Different failure surfaces** (why each slice matters):
  - **sparse users** → cold-start / fallback quality (few features).
  - **heavy-history users** → sequence truncation, padding masks, recency weighting.
  - **new items** → cold-start item features, multimodal/content signal, fallback.
  - **high-price items** → calibration + CVR/GMV tradeoffs, seller trust, refund risk.
  - **hard (impression) negatives** → train/serve negative-distribution mismatch.
  - **exploration candidates** → over-suppression of long-tail / uncertain items.
- **Mapping to real backtest debugging:** a regression is a *hypothesis generator*. The
  harness turns "candidate is worse" into "candidate is worse **on `history=sparse` by
  −0.08 AUC**, check fallback features" — the exact move used to debug a failed fork.

## 2. Paper / report connections

Grounded in the two repo PDFs (study guide ch.16 "How to debug a failed model fork/backtest";
research brief "industrial papers with strongest relevance"):
- **DataComp-LM** (ch.4) — data mixture / filtering / dedup / leakage: a slice regression can
  be a *data* problem (bad segment data), not a model problem.
- **LONGER / Large Memory Network** (ch.6, ch.9) — long-history & user-memory regressions show
  up on `history=heavy`.
- **RankMixer / DeepSeek-V3** (ch.7, ch.2) — architecture/capacity & feature-interaction
  changes produce *segment-specific* behavior, not uniform gains.
- **UG-Separation / vLLM / FlashInfer** (ch.8, serving) — train/serve mismatch and caching
  staleness surface as `negative_source=impression` or stale-slice regressions.
- **DPO / DCPO / DeepSeek-R1** (ch.3) — objective/reward changes trade calibration; often seen
  on `price_bucket=high` (GMV/CVR).
- **LEMUR / ItemRAG / LLM-I2I / AIR** (ch.10, ch.13, ch.12) — cold-start, multimodal, long-tail,
  content-to-commerce; the `item_age=new` diagnosis points at exactly these.

## 3. Implementation summary

Package `src/bootcamp/debugging/`:
- `experiment_slices.py` — `PredictionRow` (frozen dataclass: label, score, history len, item
  age, category, price bucket, negative_source, is_exploration); bucketers `history_bucket`
  (sparse/medium/heavy), `item_age_bucket` (new/recent/mature), `category_bucket`,
  `price_bucket`, `negative_source_bucket` (None → `positive_or_unspecified`),
  `exploration_bucket`; `group_by_slice(rows, name, key_fn)` → keys like `history=sparse`.
- `backtest_report.py` — `SliceMetrics`; `safe_binary_auc` (None iff a slice lacks positives
  or negatives); `compute_slice_metrics`; `SliceComparison` + `compare_slice_metrics`
  (**candidate − baseline**, None delta if a side/AUC is missing); `largest_auc_regressions`;
  `SliceDiagnosis` + deterministic `_diagnose_slice_key` heuristics (sparse/heavy/new-item/
  impression-neg/exploration/high-price/generic) + `diagnose_auc_regressions`;
  `render_backtest_report` (deterministic markdown; `top_k` limits both the regression table
  and the diagnosis table).

## 4. Test / profiling summary

- `pytest tests/test_experiment_slices.py tests/test_backtest_report.py -q` → **49 passed**.
- `pytest -q` (full) → **226 passed**.
- Verified from the tests: AUC None for all-pos/all-neg slices; invalid labels raise (not
  swallowed) when a slice has both classes; missing baseline/candidate → `auc_delta=None`;
  delta is candidate − baseline; `top_k` limits both report sections; `group_by_slice`
  preserves every row exactly once (id-counter check); `negative_source=None` →
  `positive_or_unspecified`; diagnosis sorted most-negative-first with correct slice→hint map.
- No profiling (pure-CPU; GPU instrumentation is Day 10B).

## 5. Limitations / deferred topics

- **AUC only** in the report — no uAUC/NDCG/ECE per slice yet (Day 10B/11 extend
  `SliceMetrics`).
- **Diagnosis rules are deterministic heuristics**, not proof — hypothesis generators.
- **No statistical significance** — no confidence intervals / bootstrap; a −0.02 slice delta
  on 30 rows is noise, and the harness doesn't flag that yet.
- **No online A/B simulation** — offline backtest only.
- **No GPU profiling** — belongs to Day 10B.
- **Determinism-on-ties gap (flagged):** `compare_slice_metrics` builds `all_keys` from a
  `set` union; stable sorts on `auc_delta` alone don't break ties, so on *equal* deltas the
  row order can vary across processes (PYTHONHASHSEED). Rare with float deltas; fix is a
  secondary `slice_key` sort key. Recorded in STATE as a small proposed fix.
- **`largest_auc_regressions` returns all non-None deltas** (including improvements) sorted
  ascending; if there are no true regressions the "regressions" table can show an improvement
  row. Cosmetic naming nuance.

## 6. Explain-back answers (Day 10A)

1. **Why can global AUC go up while the model got worse?** Global AUC is dominated by large
   easy slices; a fork can gain there and lose on sparse users / cold items and still look
   better on average.
2. **What does a slice regression actually give you?** A *hypothesis* + a concrete next
   ablation (which segment, which feature family), not a verdict.
3. **Why return None instead of 0 for an all-positive slice's AUC?** AUC is undefined without
   both classes; 0 would falsely read as "worst ranking."
4. **Why is `candidate − baseline` the right delta sign?** Negative = candidate worse =
   regression, so "most negative first" surfaces the biggest problems.
5. **Why keep `positive_or_unspecified` explicit instead of dropping None negatives?** Silently
   dropping rows changes the denominator and hides positives from the slice view.
6. **Why is a −0.02 delta on a tiny slice not yet actionable?** No significance test — it can
   be sampling noise; that's a named limitation.

## 7. Commit status

Reviewed, verified, tests green (**226 passed**). No core-logic rewrites. One small
determinism-on-ties fix proposed (not applied — manual-first). **Day 10A complete — ready to
commit; Day 10B is next.** Suggested message: `Day 10A backtest debugging harness`.
