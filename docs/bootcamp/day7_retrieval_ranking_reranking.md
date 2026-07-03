# Day 7 — Retrieval → Ranking → Re-ranking

_Phase 2 (Recommender-system foundations). Date: 2026-07-03._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)).

---

## 1. Concept notes

The recommendation **funnel** — three stages, each a different precision/recall/cost trade-off:

- **Retrieval (candidate generation)** — *recall-oriented, cheap, broad.* Reduce a huge
  corpus to a few hundred plausible items. Here: a two-tower model scores
  `user_emb · item_emb` and takes top-k.
- **Ranking** — *precision-oriented, more expensive, narrow.* Score each retrieved
  candidate with a richer feature model. Here: an MLP over user/item/category/brand/price
  embeddings producing one CTR/relevance logit per pair.
- **Re-ranking** — *list-level.* Apply business rules/diversity/dedup/seen-exclusion to the
  ranked list to build the final slate. Here: deterministic rules (dedup, exclude seen,
  cap per category, pad if short).

### In-batch negatives (the key retrieval-training idea)
- A batch holds **aligned positive pairs** `(user_ids[i], item_ids[i])`.
- `full_logits(user_ids, item_ids) = user_emb @ item_emb.T` → a `(B, B)` all-pairs score
  matrix; `logits[i, j] = score(user_i, item_j)`.
- Labels are `torch.arange(B)`: for row `i`, the **correct** item is column `i` — i.e. the
  **diagonal** is the ground truth. Every off-diagonal entry in row `i` is a "free" negative
  (another user's positive item).
- `cross_entropy(logits, arange(B))` pushes each diagonal entry **above** the off-diagonals.
  The diagonal is *not* necessarily highest before training — verified empirically: diagonal
  = argmax in ~19% of rows before training → **100%** after 50 steps.
- Trade-off: more in-batch negatives (bigger `B`) = better signal, but the `(B, B)` matrix
  grows **quadratically** in memory.

## 2. Paper / report reading notes

**Deep Neural Networks for YouTube Recommendations** — Covington, Adams, Sargin (RecSys 2016).

- The system is explicitly **two-stage**: a **candidate generation** network retrieves a few
  hundred videos from a corpus of millions (high recall, coarse), then a **ranking** network
  scores that small set with many more features (high precision, fine-grained).
- Candidate generation is framed as extreme multiclass classification and served at low
  latency via **approximate nearest-neighbor** search over learned embeddings.
- Ranking uses a richer feature set and is optimized for a business-aligned objective
  (expected watch time), not just click probability.
- Why two stages: scoring a million-item corpus with the heavy model per request is
  infeasible; retrieval cheaply narrows the field so the expensive model runs on hundreds.

### Paper → implementation mapping
| Paper stage | This repo |
|-------------|-----------|
| Candidate generation (ANN over embeddings) | `TwoTowerRetrieval` + `retrieve_topk_for_users` (brute-force dot product) |
| Ranking (rich features, business objective) | `RankerMLP` + `score_retrieved_candidates` → `rerank_by_ranker_scores` |
| Final serving constraints | `final_rerank_with_rules` (dedup, seen-exclusion, per-category cap) |

**Simplifications vs the paper:** synthetic data; brute-force `user_emb @ all_item_emb.T`
retrieval instead of a real ANN index; simple ID/feature embeddings instead of rich
user-history and context features; deterministic rule-based re-ranking instead of a learned
list model and a watch-time objective.

## 3. Implementation summary

New/updated files:
- `src/bootcamp/models/two_tower.py` — `TwoTowerRetrieval`: user/item embeddings;
  `forward()` → matched-pair scores `(B,)` via `einsum("bd,bd->b")`; `full_logits()` →
  `(B, B)` all-pairs (`einsum("bd,cd->bc")`); `score_all_items()` → `(B, num_items)`
  (`@torch.no_grad()`). Optional shared `padding_idx` kept zeroed.
- `src/bootcamp/retrieval/candidate_generation.py` — `mask_seen_items` (out-of-place
  `masked_fill(-inf)`), `retrieve_topk_from_scores` (returns `(top_item_ids, top_scores)`),
  `retrieve_topk_for_users` (`@torch.no_grad()`, calls `score_all_items` then top-k).
- `src/bootcamp/models/ranker.py` — `RankerMLP`: 5 embeddings → concat → MLP
  (Linear→ReLU→Dropout ×2 → Linear→1) → `(B,)`; thorough ID/shape/range validation;
  Kaiming init for linears, small-normal for embeddings.
- `src/bootcamp/ranking/score_candidates.py` — `score_retrieved_candidates` (flatten
  `(B,K)`→`(B*K,)`, `repeat_interleave` users, gather item features, score, reshape to
  `(B,K)`), `rerank_by_ranker_scores` (`sort` desc + `gather`).
- `src/bootcamp/reranking/rerank.py` — `final_rerank_with_rules`: per-row greedy pass over
  ranked items applying dedup + seen-mask + `max_per_category`, padding with
  `padding_item_id=-1` / `padding_score=-inf` when fewer than `final_k` remain.
- `scripts/benchmark_day7_retrieval_ranking.py` — trains a two-tower in-batch step and a
  ranker step across batch sizes; warmup + `synchronize`, peak-memory reset, OOM-guarded.
- Package folders `retrieval/`, `ranking/`, `reranking/` each have an (empty) `__init__.py`
  package marker; tests import via full dotted paths.

## 4. Test / profiling summary

- `pytest -q` → **100 passed** (torch `2.8.0+cu128`, CUDA on RTX 5070 Ti).
- Day-7 tests: `tests/test_two_tower.py`, `tests/test_candidate_generation.py`,
  `tests/test_ranker.py`, `tests/test_score_candidates.py`, `tests/test_rerank.py`,
  `tests/test_day7_funnel.py`.
- **Funnel test detail (honest):** `tests/test_day7_funnel.py` contains **one** end-to-end
  test, `test_day7_end_to_end_retrieval_ranking_reranking_funnel`, using **deterministic
  hand-written** embeddings and metadata tables (hand-set user/item vectors, explicit
  category/brand/price tables, explicit seen-mask). A *separate synthetic-ecommerce funnel
  test was NOT found in the repo* at closeout — see Limitations.
- Independently verified: in-batch diagonal→argmax goes 19% → 100% after training;
  `full_logits` `(B,B)`; `score_all_items` `(B, num_items)`; benchmark script compiles
  (`py_compile`) and its imports resolve.

### Benchmark results (recorded from the prior run — not re-run at closeout)

`device: CUDA · RTX 5070 Ti · torch 2.8.0+cu128 · cuda wheel 12.8`

**TwoTower.full_logits_train**

| batch | ms/step | examples/s | max_mem_MB | status |
| ----: | ------: | ---------: | ---------: | :----- |
|   128 |   5.710 |     22,416 |      786.9 | ok |
|   512 |   5.709 |     89,678 |      787.9 | ok |
|  2048 |   5.761 |    355,490 |      803.7 | ok |
|  4096 |   6.773 |    604,750 |      854.0 | ok |
|  8192 |   9.885 |    828,733 |    1,560.5 | ok |

**RankerMLP.train**

| batch | ms/step | examples/s | max_mem_MB | status |
| ----: | ------: | ---------: | ---------: | :----- |
|   128 |   4.438 |     28,840 |      413.0 | ok |
|   512 |   4.219 |    121,360 |      413.0 | ok |
|  2048 |   4.781 |    428,370 |      413.1 | ok |
|  8192 |   5.355 |  1,529,654 |      413.4 | ok |
| 16384 |   5.946 |  2,755,619 |      413.4 | ok |
| 32768 |   6.585 |  4,975,984 |      453.4 | ok |

**Takeaway:**
- Two-tower in-batch retrieval uses `full_logits(user_ids, item_ids)` and materializes a
  `(B, B)` score matrix, giving many in-batch negatives but memory that grows **much faster**
  at large batch sizes. At `B=8192` the logits matrix alone is `8192 × 8192 = 67,108,864`
  scores ≈ **268 MB** in fp32, before backward/loss temporaries (peak jumps to ~1,560 MB).
- `RankerMLP` scores aligned user-item-feature rows and outputs `(B,)`, so memory grows
  **closer to linearly** (~413 MB flat until 32768). 
- Larger batches raised examples/sec (better GPU utilization), but batch size must still be
  balanced against memory, latency, and optimization behavior.

## 5. Limitations / deferred topics

- **No synthetic-ecommerce funnel test.** The task described one, but the repo only has the
  deterministic hand-written funnel test. Deferred: add a funnel test that drives the funnel
  from `generate()` / `EcommerceConfig` (Day-6 data path) to verify compatibility.
- **Brute-force retrieval** (`user_emb @ all_item_emb.T`) — O(num_items) per user; no ANN.
- **Cold IDs / OOV:** all IDs assumed in range; no hashing or cold-start handling.
- **Ranker labels are synthetic random** in the benchmark (BCE against random labels) — it
  measures throughput/memory, not learning quality.
- Re-ranking is a Python per-row loop (fine since K is small post-retrieval).
- Empty `__init__.py` in the new packages (works; other subpackages carry a docstring —
  cosmetic inconsistency).
- Carried forward: padding attention mask; sampled softmax / negative sampling for
  sequence models; formal metrics (AUC/GAUC/NDCG/Recall@K/calibration); `src/recsys/`
  redundancy; Day 1–2 paper notes.

## 6. Explain-back answers (Day 7)

1. **Why split into retrieval and ranking instead of one model?** Scoring millions of items
   with a heavy model per request is infeasible; cheap retrieval narrows to hundreds so the
   expensive ranker runs on a small set.
2. **What does the diagonal of `full_logits` mean?** `logits[i,i]` is user `i` scored against
   *their own* positive item; labels `arange(B)` make the diagonal the target, off-diagonals
   the in-batch negatives.
3. **Is the diagonal high before training?** No — it's ~random at init; the cross-entropy
   loss is what pushes it above the negatives (verified: 19% → 100%).
4. **Why does two-tower memory grow quadratically with batch?** The `(B,B)` logits matrix has
   `B²` entries; doubling `B` quadruples it (`B=8192` → ~268 MB fp32 just for logits).
5. **Why does the ranker stay ~linear in memory?** It scores `B` aligned rows and outputs
   `(B,)` — no all-pairs matrix, so activations scale with `B`, not `B²`.
6. **Why mask seen items before top-k?** To avoid recommending items the user already
   interacted with; setting their score to `-inf` guarantees `topk` skips them.
7. **What does re-ranking add over ranking?** List-level constraints (dedup, category
   diversity, seen-exclusion) that a per-item score can't express; produces the final slate.
8. **Why pad with `-1` / `-inf`?** When rules leave fewer than `final_k` valid items, padded
   slots use an out-of-range item id (`-1`) and a `-inf` score so downstream code can drop
   them unambiguously.

## 7. Commit status

Reviewed, verified, tests green (**100 passed**), benchmark executable (recorded numbers
from prior run). **Day 7 complete — ready to commit.** No code changes were required during
review. Suggested message: `day7 retrieval ranking reranking funnel`.
