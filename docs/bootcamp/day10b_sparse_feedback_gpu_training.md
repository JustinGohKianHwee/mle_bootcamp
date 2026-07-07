# Day 10B — Sparse-feedback integration + GPU-aware training run

_Phase 2 (Recommender-system foundations). Date: 2026-07-07._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). First end-to-end
run tying Days 6–10A together on CUDA.

---

## 1. Concept notes

- **Sparse feedback is the spine:** implicit CTR data has positives (clicks/carts/purchases)
  but *constructed* negatives. The negative you pick changes what the model learns.
  - **Random negatives** — easy, broad, cheap; often trivially irrelevant.
  - **Impression negatives** — shown-but-not-acted-on; harder, closer to the serving-time
    candidate distribution.
- **GPU/runtime is the instrumentation layer:** record device, wall-clock, and
  `torch.cuda.memory_allocated/reserved` so every experiment carries its cost, not just its
  quality.
- **Global vs slice:** a global AUC gain can hide per-slice regressions (Day-10A), so the run
  emits `PredictionRow`s and a slice report, not just one number.

## 2. Paper / report connections

- **DataComp-LM** (study guide ch.4) — the negative/data *mixture* is a first-class lever;
  this day is a tiny DataComp-style comparison (random vs impression) on synthetic data.
- **Study guide ch.16** ("how to debug a failed fork/backtest") — the slice report is exactly
  the fork-debugging move: don't trust the global delta, read the segments.
- Forward links: hard-negative / train-serve-distribution match (UG-Separation, Day 21);
  calibration of the resulting probabilities (Day 22).

## 3. Implementation summary

`scripts/run_day10b_sparse_feedback.py` (manual-first cores now filled):
- `build_examples_for_negative_source(data, negative_source, config)` — positives =
  click/cart/purchase; per-user precompute of impressed-set, positive-set, history length,
  and item first-seen; then per positive draw `num_negatives_per_positive` negatives via the
  Day-9 sampler (`sample_random_negatives` excluding the user's positives, or
  `sample_impression_negatives` from impressed-but-not-positive, with a `ValueError`→skip
  guard when a slate has too few candidates). Returns per-row example dicts with slice metadata.
- `featurize_examples(...)` — packs the 5 id LongTensors + float label + slice metadata.
- Reused: `RankerMLP` (`num_items = n_items + 1`, since item ids are 1-based), a tiny BCE
  training loop, Day-8 `binary_auc`/`grouped_auc`, Day-10A slicing (`group_by_slice` over
  history/item_age/negative_source/category/price → `compute_slice_metrics` →
  `compare_slice_metrics` → `diagnose_auc_regressions` → `render_backtest_report`).
- Output: `outputs/day10b_sparse_feedback/eval_report.md` (git-ignored via `outputs/*`).

## 4. Test / profiling summary

- `pytest -q` (full) → **228 passed** (script is not imported by tests).
- Independently smoke-ran the full pipeline on a tiny config (both negative sources → train →
  predict → slice report written) to confirm it runs end to end with the filled-in functions.
- **Observed run** (default config: 512 users, 1000 items, RankerMLP 32/64, 3 epochs; RTX
  5070 Ti):

  | Run | num_ex | pos | neg | loss (start→end) | AUC | GAUC | wall s | CUDA alloc MB | CUDA reserved MB |
  |---|---:|---:|---:|---|---:|---:|---:|---:|---:|
  | random negatives | 33,620 | 8,405 | 25,215 | 0.5793→0.4891 | 0.8331 | 0.8164 | 5.64 | 19.82 | 25.17 |
  | impression negatives | 33,101 | 8,405 | 24,696 | 0.5380→0.4091 | 0.8696 | 0.8510 | 4.45 | 19.82 | 25.17 |

- **Read:** impression negatives improve global AUC (+0.037) and GAUC (+0.035) — harder,
  more serving-realistic negatives. Memory is tiny (~20 MB) — far under 16 GB. The slice
  report showed the global win but **regressions in some category/price slices**, i.e. the
  gain isn't uniform (exactly the Day-10A lesson).

## 5. Limitations / deferred topics

- **⚠️ In-sample evaluation (biggest):** each model is scored on its *own training set*, so
  AUC/GAUC are optimistic and random-vs-impression aren't strictly comparable (different
  datasets, both in-sample). **Day-11 must add a shared fixed held-out eval set** and score
  both models on it.
- **No run-folder / JSON artifacts:** only `eval_report.md` is written; `metrics.json` +
  `slice_metrics.json` + a `config.json` run folder are deferred to Day 11.
- **uAUC per slice** not in the report (AUC only); calibration/ECE per slice deferred (Day 22).
- **Metadata, not causal features:** `user_history_length` is the user's *total* event count
  (not the causal prefix before each impression); `item_age_days` is a `latest−first_seen`
  proxy. Both are **slice labels only** — not fed to the model — so no training leakage, but
  they're coarse.
- **Diagnosis specificity:** category/price slice keys are numeric (`category=7`, `price=3`),
  so the Day-10A named heuristics (e.g. `price_bucket=high`) don't fire for them → "generic"
  diagnosis; history/item_age/negative_source slices still map to specific hints.
- **Single seed, single split:** no significance/bootstrap; one run per source.

## 6. Explain-back answers (Day 10B)

1. **Why do impression negatives beat random here?** They're harder and closer to what the
   ranker sees at serving time, so the model learns a sharper decision boundary — reflected in
   both AUC and GAUC.
2. **Are these AUC numbers trustworthy?** As *relative* signal, roughly; as *absolute*
   quality, no — they're in-sample. A shared held-out set is required before believing them.
3. **Why can impression negatives win globally but lose on some slices?** The harder negatives
   help the bulk distribution but can hurt segments where the impression pool is thin or
   skewed — the global number averages that away.
4. **Why isn't the metadata a leakage risk?** `user_history_length`/`item_age_days` are only
   used to *bucket* rows for the slice report; the model's inputs are just id embeddings.
5. **Why record CUDA memory even though it's tiny?** Discipline — every experiment should
   carry its cost so scaling surprises (Day 13 long history, Day 20 precision) are visible.

## 7. Commit status

Reviewed; no correctness/leakage bugs in the sampling; runs end to end; full suite green
(**228 passed**). Outputs are git-ignored. Minor style nits flagged (not rewritten —
manual-first). **Day 10B complete — ready to commit; Day 11 next.** Suggested message:
`Day 10B sparse-feedback integration + GPU-aware training run`.
