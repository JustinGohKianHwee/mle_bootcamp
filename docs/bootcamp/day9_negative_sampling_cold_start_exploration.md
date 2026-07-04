# Day 9 — Negative Sampling, Cold Start & Exploration

_Phase 2 (Recommender-system foundations). Date: 2026-07-05._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). Pure-Python,
deterministic, synthetic-only. Closes out the Phase-2 "recsys foundations" trio.

---

## 1. Concept notes

- **Negative sampling** — implicit feedback gives positives (clicks/purchases) but no
  explicit negatives. We *construct* negatives:
  - **Random negatives**: sample from the whole item universe, excluding the positive and
    the user's known positives. Cheap, but easy negatives (often obviously irrelevant).
  - **Impression negatives**: sample from items **shown but not clicked** in the same
    context. Harder and closer to serving-time ranking, since they were actually eligible.
  - *Missing interaction ≠ true negative* — a user may simply not have seen the item.
- **Pointwise vs pairwise examples**:
  - Pointwise → `(user, item, label∈{0,1})` for BCE/logistic CTR objectives.
  - Pairwise → `(user, positive, negative)` for BPR-style ranking (positive should score
    above negative).
- **Cold start** — when personalization is weak/absent (new user, too few interactions,
  new item). Fall back to simple **deterministic** baselines: global popularity, category
  popularity, or trending/fresh items.
- **Exploration** — pure exploitation creates feedback loops (popular items get all the
  exposure; new items never get impressions; the system stops learning). Exploration
  re-ranking reserves a **quota** of slots for exploration candidates so new/uncertain
  items get exposure — a serving-time concern, not a training-time one.

## 2. Paper / report reading notes

**No single mandatory paper today** (Day 9 is a foundations/engineering day under the
canonical [ROADMAP.md](ROADMAP.md) Phase 2). Relevant background:
- **BPR: Bayesian Personalized Ranking** (Rendle et al., 2009) — the pairwise objective the
  `PairwiseExample` structure feeds; pairs a positive against a sampled negative.
- **Sampled softmax / in-batch negatives** (Day 7 two-tower) — the training-time cousin of
  random negatives.
- **Exploration/exploitation & bandits** (e.g. ε-greedy, Thompson sampling) — the quota
  strategy here is a simple, deterministic stand-in for a bandit policy.

## 3. Implementation summary

- `src/bootcamp/sampling/negative_sampling.py` — `sample_random_negatives`,
  `sample_impression_negatives` (with/without replacement, deterministic via injected
  `random.Random`), `build_pointwise_examples`, `build_pairwise_examples`, and
  `PointwiseExample`/`PairwiseExample` dataclasses. Exclusion sets remove the positive,
  the user's known positives, and any extra excludes; candidate pools are
  `sorted(set(...))` for reproducibility.
- `src/bootcamp/cold_start/baselines.py` — `ItemStats`, `popularity_score`
  (`click + 3·purchase`), `recommend_popular_items`, `recommend_category_popular_items`,
  `recommend_trending_items`. All sorts use `item_id` ascending as the final deterministic
  tie-break; trending sorts by `(−recency, −popularity, item_id)`.
- `src/bootcamp/reranking/exploration.py` — `RankedCandidate`, `rerank_with_exploration`
  (quota-based): pick top-`quota` exploration candidates by
  `(−exploration_score, −base_score, item_id)`, fill remaining slots from **non-exploration**
  candidates by `(−base_score, item_id)`, then order the final slate by
  `(−base_score, item_id)`.
- `scripts/compare_negative_sampling.py` — synthetic demo printing random vs impression
  negatives and the pointwise/pairwise examples they produce.
- **Package exports:** `sampling/__init__.py` and `cold_start/__init__.py` already exported
  their public APIs; **`reranking/__init__.py` was empty** and was populated to export the
  Day-9 exploration API plus the Day-7 `final_rerank_with_rules` (consistency fix).

## 4. Key design properties (verified)

- **Never samples a positive as a negative** — positive + user positives are in the
  exclusion set (both random and impression paths).
- **Impression negatives come only from impressed-but-not-positive items**, and the positive
  must be inside the impression slate (else `ValueError`).
- **Cold-start ranking is deterministic** — `item_id` ascending tie-break everywhere.
- **Exploration quota respected** — at most `exploration_quota` exploration items in the
  final slate; `quota == 0` ⇒ pure base-score ranking; `quota > k` ⇒ `ValueError`.
- **High-base-score exploration items are not pushed to the end** — the final slate is
  ordered by `base_score`, so a selected exploration item sorts into its natural position
  (test: `[3, 1, 2]`).
- **Unselected exploration candidates cannot leak into exploitation slots** — the
  exploitation pool contains only `is_exploration_candidate == False` items, so an
  exploration candidate that loses the quota is dropped, not demoted into a normal slot
  (test: `[1, 3]`, item 2 excluded).
- **Deterministic on ties** at every stage.

## 5. Test / profiling summary

- `pytest tests/test_negative_sampling.py tests/test_cold_start_baselines.py
  tests/test_exploration_reranking.py -q` → **37 passed**.
- `pytest -q` (full) → **177 passed**.
- `python scripts/compare_negative_sampling.py` runs; random negatives exclude the positive
  and user positives, impression negatives draw only from `{6,7,8,10}` for the demo case.
- Coverage is strong: positive/known-positive exclusion, determinism, candidate shortage,
  replacement behavior, impression-only sourcing, other-clicked exclusion, positive-not-in-
  impressions rejection, pointwise/pairwise construction + positive-in-negatives rejection;
  cold-start top-k, category filtering, recency preference, tie determinism, negative-k;
  exploration quota respect, exploration-score selection, base-score final order, no-leak,
  exclude, uniqueness, fewer-than-k, tie determinism (base & exploration), duplicate/NaN/
  quota>k/negative-input rejection. No coverage gaps needed adding.

## 6. Limitations / deferred topics

- Sampling is **per-example, Python-list** based — no vectorized/batched (numpy/torch)
  sampler; `O(universe)` exclusion filtering per call.
- Cold-start baselines are **heuristic and non-personalized**; no content/embedding
  fallback, no time-decay beyond a supplied `recency_score`.
- Exploration is a **deterministic quota**, not a real bandit (no ε-greedy/UCB/Thompson,
  no reward feedback loop, no per-category diversity interaction).
- `build_*_examples` validate negatives but trust the caller's positive id type.
- Not yet wired into a training run — Day 9 delivers the building blocks; a random-vs-
  impression **training comparison** (the ROADMAP's "train comparison runs") is deferred.

## 7. Explain-back answers (Day 9)

1. **Why are impression negatives usually better than random negatives?** They were actually
   shown to the user and not acted on, so they resemble the hard, eligible items the ranker
   faces at serving time — random negatives are often trivially irrelevant.
2. **Why exclude the user's known positives when sampling random negatives?** A user may have
   positively interacted with an item elsewhere; labeling it negative would teach the model
   the wrong thing.
3. **Pointwise vs pairwise — when each?** Pointwise (BCE) for calibrated CTR-style probs;
   pairwise (BPR) when you only care about ranking positives above negatives.
4. **Why must cold-start baselines be deterministic?** Reproducibility and testability — and
   stable fallbacks avoid random churn in what new users see.
5. **Why does `popularity_score` weight purchase above click?** Purchase is stronger intent;
   `click + 3·purchase` reflects that.
6. **Why cap exploration with a quota instead of blending scores?** A quota is easy to reason
   about and test, and guarantees a bounded amount of exploration in every slate.
7. **Why order the final slate by base_score after choosing exploration items?** So a
   high-quality exploration item isn't buried at the bottom merely for being exploratory —
   inclusion is decided by exploration_score, display order by base_score.
8. **Why can't an unselected exploration candidate fill an exploitation slot?** The
   exploitation pool is built only from non-exploration candidates, so losing the quota means
   the item is dropped, preserving the quota's meaning.

## 8. Commit status

Reviewed, verified, tests green (**177 passed**). One consistency fix applied
(`reranking/__init__.py` exports); no core logic rewritten. **Day 9 complete — ready to
commit.** Suggested message: `Day 9 negative sampling cold start exploration`.
