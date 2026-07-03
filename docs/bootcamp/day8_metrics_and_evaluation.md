# Day 8 — Metrics & Evaluation

_Phase 2 (Recommender-system foundations). Date: 2026-07-04._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). Pure-Python,
manual implementations — **no numpy / pandas / sklearn**.

---

## 1. What was implemented

- `src/bootcamp/metrics/auc.py` — `binary_auc`, `grouped_auc` (GAUC), `user_auc` (UAUC wrapper).
- `src/bootcamp/metrics/ranking.py` — `hit_at_k`, `recall_at_k`, `dcg_at_k`, `ndcg_at_k`.
- `src/bootcamp/metrics/calibration.py` — `calibration_bins`, `expected_calibration_error`.
- `src/bootcamp/metrics/__init__.py` — clean exports of all metric functions.
- Tests: `tests/test_metrics_auc.py`, `tests/test_metrics_ranking.py`,
  `tests/test_metrics_calibration.py`.
- **Cleanup:** removed obsolete scaffold — `tests/test_metrics_placeholders.py` (superseded
  by the three real test files) and dead stubs `metrics/ndcg.py` + `metrics/recall.py`
  (superseded by `ranking.py`; no longer imported). The metrics package now matches the
  expected Day-8 layout.

## 2. Concept notes

### AUC vs GAUC / UAUC
- **AUC (ROC-AUC)** = probability a random positive scores above a random negative.
  Implemented as the pairwise definition: over all (pos, neg) pairs, `+1` if `pos > neg`,
  `+0.5` on a tie, `+0` otherwise, divided by `n_pos·n_neg`. Threshold-free; measures
  **ranking order only**, not probability quality.
- **GAUC (grouped AUC)** = compute AUC **within each group**, then average. Groups with only
  one class (all-positive or all-negative) have undefined AUC and are **skipped**.
  - `weighted=True` (default): weight each valid group by its **example count**.
  - `weighted=False`: every valid group counts equally.
- **UAUC (user AUC)** = GAUC with `group_ids = user_ids`. `user_auc(...)` is a thin wrapper
  around `grouped_auc(...)`, confirming the same code serves both — GAUC is the general form,
  UAUC is the per-user instance. This matters because a global AUC can look great while
  *within-user* ranking (what recsys actually serves) is poor.

### Hit@K / Recall@K
- **Hit@K** = 1.0 if at least one relevant item is in the top-K, else 0.0.
- **Recall@K** = (unique relevant items in top-K) / (total relevant items). The top-K is
  **deduplicated with a set** before counting, so repeated recommendations of the same item
  cannot inflate recall. Empty relevant set → 0.0 by convention.

### DCG / NDCG
- **DCG@K** = `Σ_{rank=1..K} (2^rel − 1) / log2(rank + 1)`. `rank` is 1-based, so the top
  item's discount is `log2(2) = 1`. Supports binary or graded relevance.
- **NDCG@K** = `DCG@K / IDCG@K`, where IDCG is the DCG of the ideal (relevance-sorted)
  ordering. Normalizes to `[0, 1]`. If **ideal DCG is 0** (no relevant items), returns 0.0.

### Calibration / ECE
- **`calibration_bins`** — validates labels ∈ {0,1} and probs ∈ [0,1], partitions [0,1] into
  `n_bins` equal-width bins, assigns each prob to `min(int(p·n_bins), n_bins−1)` so **p=1.0
  lands in the final bin**, and reports per non-empty bin: `count`, `mean_predicted`,
  `empirical_rate` (plus `bin_lower`/`bin_upper`).
- **ECE** = `Σ_bins (bin_count / total) · |empirical_rate − mean_predicted|` — the
  count-weighted average gap between predicted confidence and observed frequency.

## 3. Key gotchas (record these)

- **AUC is pairwise ordering, not probability quality.** A model can have perfect AUC and
  terrible calibration (e.g. all probs squished near 0.5 but correctly ordered).
- **GAUC/UAUC skip single-class groups.** Users with all clicks or all non-clicks have no
  defined within-group ranking and are dropped; report how many were skipped in real use.
- **Recall@K must not be inflated by duplicate recommendations** — dedupe the top-K first
  (this impl uses a set).
- **NDCG normalizes by ideal DCG** — always compare against the best achievable ordering,
  and define the zero-ideal case as 0.
- **Calibration only makes sense for probability-like scores** — don't feed raw logits or
  arbitrary ranking scores; they must be in [0,1] and mean "probability of positive".
- **ECE depends on binning choices** — number of bins and equal-width vs equal-frequency
  change the value; it's a summary, not an absolute truth.

## 4. Test / profiling summary

- `pytest tests/test_metrics_auc.py tests/test_metrics_ranking.py
  tests/test_metrics_calibration.py -q` → **47 passed**.
- `pytest -q` (full) → **140 passed** (after removing the obsolete placeholder test).
- Coverage confirmed: perfect / worst / mixed AUC; single + multiple ties; empty / length
  mismatch / invalid-label / all-positive / all-negative rejection; GAUC weighted &
  unweighted, invalid-group skipping, no-valid-groups rejection; Hit@K in/out of top-K,
  empty relevant, k > len, non-positive k; Recall@K partial/full/zero, **dedup**, empty
  relevant, k > len; DCG binary/graded, respects k; NDCG perfect / imperfect / zero-ideal /
  respects k; calibration two-bin values, ECE, perfect-calibration zero, **p=1.0 last-bin**,
  and all input-validation rejections. No profiling (pure-CPU, tiny).

## 5. Limitations / future extensions

- **Vectorized NumPy/PyTorch versions** — `binary_auc` is `O(n_pos·n_neg)` (double loop);
  a sort-based `O(n log n)` rank formula would scale. Current metrics take Python lists, not
  arrays/tensors.
- **Query-level GAUC** — group by query/request id instead of user.
- **Pair-count weighted GAUC** — current `weighted=True` weights by **example count**;
  weighting by per-group positive×negative pair counts is a known variant.
- **Average Precision / PR-AUC** — better than ROC-AUC under heavy class imbalance.
- **MRR / MAP** — rank-of-first-relevant and mean average precision.
- **Diversity / novelty / coverage** — list-level quality beyond relevance.
- **Online A/B metrics** — CTR/CVR/GMV/retention; offline metrics are only a proxy.

## 6. Explain-back answers (Day 8)

1. **Why does GAUC exist if we already have AUC?** Global AUC mixes all users; a model can
   rank across users well but within a user (what's actually served) poorly. GAUC measures
   within-group ranking.
2. **Why skip single-class groups in GAUC?** AUC needs at least one positive and one
   negative; an all-click or all-skip user has no defined pairwise ordering.
3. **Is UAUC just GAUC?** Yes — UAUC is GAUC with `group_ids = user_ids`; `user_auc` delegates
   straight to `grouped_auc`.
4. **Why dedupe before Recall@K?** Otherwise recommending the same relevant item three times
   would count it multiple times and overstate recall.
5. **What does NDCG's normalization buy us?** It makes scores comparable across queries with
   different numbers/grades of relevant items by dividing by the best possible DCG.
6. **Can a model have AUC 0.95 and be badly calibrated?** Yes — AUC only cares about order;
   the probabilities themselves can be systematically too high or too low.
7. **Why can ECE change without the model changing?** It depends on the binning scheme
   (number/width of bins), so it's a binning-dependent summary of calibration error.

## 7. Commit status

Reviewed, verified, tests green (**140 passed**). One minimal closeout fix applied (removed
obsolete placeholder test + dead stub modules); no metric code rewritten. **Day 8 complete —
ready to commit.** Suggested message: `Complete Day 8 metrics and evaluation`.
