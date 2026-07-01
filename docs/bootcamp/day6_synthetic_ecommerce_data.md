# Day 6 — Synthetic e-commerce data foundation

_Phase 2 (Recommender-system foundations). Date: 2026-07-02._

Follows the standard daily doc pattern ([DAY_TEMPLATE.md](DAY_TEMPLATE.md)). First day of
Phase 2.

---

## 1. Concept notes

- **Goal:** a fully synthetic recsys data foundation — users, items, timestamped
  interactions, per-user behavior sequences, a leave-one-out split, and a next-item dataset.
- **Entities:** `User(preferred_category, preferred_brand, price_sensitivity)`,
  `Item(category_id, brand_id, price_bucket, popularity)`,
  `Interaction(user_id, item_id, action, timestamp)`.
- **Learnable signal without real data:** users prefer a category/brand; `sample_item_for_user`
  draws 80% from the preferred category; `score_user_item` turns feature matches into a
  relevance score; `sample_action` maps score → a funnel action
  (impression < click < add_to_cart < purchase).
- **PAD convention:** `item_id = 0` reserved for PAD; real items are `1..n_items` (so the
  embedding table needs `n_items + 1` rows downstream).
- **Leave-one-out split (standard sequential-rec eval):** last item = **test**, second-last
  = **validation**, everything before = **train history**. Chronological, so no future item
  leaks into the training history.
- **Determinism:** each generator seeds an independent RNG (`seed+1/+2/+3/+4`) so the whole
  bundle is reproducible and the streams don't collide.

## 2. Implementation summary

Files: `src/bootcamp/data/synthetic_ecommerce.py`, `src/bootcamp/data/sequence_dataset.py`,
`src/bootcamp/data/__init__.py`; tests `tests/test_synthetic_ecommerce.py`,
`tests/test_seq_data.py`.

- `generate_users / generate_items / generate_interactions` → `generate()` returns an
  `EcommerceData` bundle (frozen dataclasses → cheap deep-equality for determinism tests).
- `score_user_item`: `+2` category match, `+1` brand match, `+0.1·popularity`,
  `−price_sensitivity·price_bucket`.
- `sample_action`: sigmoid thresholds on `score−{1,2,3}` with stronger actions down-weighted
  (`×0.5` cart, `×0.25` purchase); cumulative sampling yields a monotone funnel.
- `build_user_sequences(interactions, action_filter=None)`: sorts by timestamp, optional
  action filter, returns `user_id → [item_ids]`.
- `leave_one_out_split(sequences, min_sequence_length=3)`: `train=seq[:-2]`, `val=seq[-2]`,
  `test=seq[-1]`; users shorter than the minimum are skipped.
- `NextItemDataset` (unchanged from Day 4): SASRec-style shift (`input=session[:-1]`,
  `target=session[1:]`), left-pad + truncate-to-recent to `max_len`, returns
  `input_ids`/`target_ids` (`long`) and `attention_mask` (`bool`).

## 3. Test / profiling summary

- `pytest tests/test_synthetic_ecommerce.py tests/test_seq_data.py -q` → **8 passed**.
- `pytest -q` (full) → **70 passed**.
- Independently verified: `generate(cfg) == generate(cfg)` (determinism); item IDs `1..n`
  (0 reserved); timestamps sorted + unique; `train + [val, test] == full` (split correct, no
  leakage); action distribution is monotone in score (score −2 → 94% impressions; score 5 →
  click 0.30 / cart 0.48 / purchase 0.22, 0% impressions).
- No profiling (pure-CPU data generation).

## 4. Review checklist results

| # | Check | Result |
|--:|-------|--------|
| 1 | `item_id=0` PAD, real IDs from 1 | ✅ `item_id=i+1` |
| 2 | Deterministic given seed | ✅ independent `seed+k` RNGs; deep-eq verified |
| 3 | User/item fields in range | ✅ tested |
| 4 | Valid actions only | ✅ 4-action vocab |
| 5 | Timestamps ordered, no leakage | ✅ global increasing + per-user order |
| 6 | `sample_item_for_user` signal | ✅ 80% preferred category |
| 7 | `score_user_item` reasonable | ✅ category/brand/popularity/price |
| 8 | `sample_action` monotone | ✅ verified empirically |
| 9 | `build_user_sequences` sort + filter | ✅ tested |
| 10 | `leave_one_out_split` no leakage | ✅ reconstruction verified |
| 11 | `NextItemDataset` shift | ✅ SASRec-style |
| 12 | Padding/truncation/dtypes | ✅ long/long/bool, left-pad |
| 13 | Test coverage | ✅ (dataset coverage lives in `test_seq_data.py`) |
| 14 | No new `src/recsys/` drift | ✅ all Day-6 code under `src/bootcamp/data/` |

## 5. Limitations / deferred topics

- `sample_action` probabilities aren't a normalized distribution (thresholds can sum >1 at
  high scores); intentional and monotone, but not a calibrated funnel.
- `popularity` contributes weakly (`0.1·popularity`, popularity ≤ 1) — minor effect on scores.
- Global timestamp counter (not wall-clock); fine for per-user ordering, not for modeling
  concurrent time or session gaps.
- `sample_item_for_user` rebuilds the preferred-item list each call → O(n_items) per event
  (fine at bootcamp scale; precompute a category→items index if scaling up).
- **Duplication with `src/recsys/`:** `build_user_sequences` / `leave_one_out_split` now
  exist in both trees. `src/bootcamp/data/` is canonical; the Day-1 `src/recsys/` versions
  are redundant (see STATE "known drift" — decision still open).
- **Filename mismatch:** the task referenced `tests/test_sequence_dataset.py`; the actual
  dataset tests are in `tests/test_seq_data.py`. Consider renaming for clarity.
- Carried forward: padding attention mask, sampled softmax, ranking metrics, `model.eval()`
  split, weight tying, AMP/`torch.compile`/profiling.

## 6. Explain-back answers (Day 6)

1. **Why reserve `item_id=0` for PAD?** Left-padded sequences need a neutral id; reserving 0
   lets the embedding use `padding_idx=0` (zero vector) and the loss use `ignore_index=0`.
2. **Why seed each generator with a different offset (`seed+1/+2/+3/+4`)?** Reproducibility
   with independence — using the same seed for users, items, and interactions would correlate
   their RNG streams.
3. **What makes the data learnable rather than noise?** Users have a preferred category/brand;
   items in that category are sampled more often and score higher, so there's a real
   structure a model can recover.
4. **Why leave-one-out with last=test, second-last=val?** It mimics "predict the next
   interaction": evaluate on the most recent held-out item, tune on the one before, train on
   the rest — chronological, so no future leakage.
5. **Is it leakage if the val/test item value also appears earlier in train?** No — that's a
   revisit (same item seen again), which is realistic. Leakage would be including the
   held-out *positions* in training history, which the split doesn't do.
6. **Why does `build_user_sequences` sort by timestamp?** Sequence models depend on order;
   interactions must be replayed in the order they happened.
7. **How does `sample_action` encode a funnel?** Higher relevance raises `p(click/cart/purchase)`
   via sigmoids, with cart/purchase down-weighted so stronger actions stay rarer — verified
   monotone in score.
8. **Why does `NextItemDataset` left-pad and truncate-to-recent?** To make a fixed `max_len`
   batch while keeping the most recent (most predictive) items and a real item at the final
   position.

## 7. Commit status

Reviewed, verified, tests green. **Day 6 complete — ready to commit.** No code changes were
needed during review.
