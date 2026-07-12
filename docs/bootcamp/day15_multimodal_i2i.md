# Day 15 — Multimodal + item-item (I2I) cold-start features

_Phase 3 (Sequential / transformer-based + LLM-semantic recommendation). Date: 2026-07-09._

Manual-first, synthetic-only. Follows [DAY_TEMPLATE.md](DAY_TEMPLATE.md). **Mechanism validation,
not product evidence.**

---

## 1. Objective

Test whether **item-side semantic / multimodal representations** improve ranking, especially for
**cold-start (new) items** where the item-ID embedding is untrained and therefore near-useless. We
compare an ID-only ranker against rankers that add (a) a learned projection of synthetic
text/image/metadata vectors and (b) a scalar item-item (I2I) similarity feature.

## 2. Frozen encoder vs end-to-end (the key framing)

This is a **frozen-encoder** setup, **not** true end-to-end multimodal recommendation:

- `multimodal_items.py` produces **fixed** synthetic text/image/metadata/fused vectors that *stand
  in for* offline encoder outputs. They are never updated by the recommendation loss.
- `multimodal_projector.py` **is** trainable, but it is a **recommender-side projection**, not the
  raw-content encoder.
- The recommendation (BCE) loss updates: ranker MLP, user/item ID embeddings, the multimodal
  projector. It does **not** update the synthetic feature generator or the I2I graph.
- So we test whether the recommender can **exploit item-side semantic structure**, not whether a
  model can *learn* visual/text understanding. Real end-to-end would backprop into the encoder.

## 3. Synthetic data generation logic

`generate_day15_dataset` (in `experiment/day15_multimodal_i2i.py`):

1. Each item gets random `category/brand/price` ids.
2. `generate_synthetic_multimodal_item_features` builds a hidden per-item **latent** vector from
   category/brand/price latent tables (+ item noise), then projects it through three random
   matrices into `text/image/metadata`, adds observation noise, L2-normalizes, and averages into
   `fused`. **Only item-side info is used — no labels, clicks, or user prefs.**
3. Labels are generated from **user preference × item semantics**:
   `raw = 2.2·⟨user_semantic_pref, item.fused⟩ + user_cat_pref + user_brand_pref +
   user_price_pref + noise`, then `label ~ Bernoulli(sigmoid(raw))`.
4. **Cold items** (20%) are **held out of training** and appear only in eval, tagged `item_age=new`;
   the rest are `warm`. Eval alternates new/warm so both slices are populated.

## 4. Why synthetic representations are valid *only* under controlled latent structure

Randomly-initialized vectors would be meaningless. These vectors help **only because** the same
hidden latent (category/brand/price → `fused`) that produces the modalities **also drives label
generation** (via `⟨user_semantic_pref, fused⟩`). That shared structure is what lets the recommender
exploit item semantics. This is **not leakage of the label** — the features never see labels; they
share the *item-attribute structure* the label partly depends on, which is exactly the real-world
premise (a good item encoder captures attributes that predict engagement).

## 5. Model variants (`Day15SemanticRanker`)

All are pointwise CTR MLPs over concatenated pieces; they differ only in which pieces are present,
so they are **genuinely different** models:

| variant | pieces fed to the MLP |
|---|---|
| `id_only` | `[user_emb, item_emb]` |
| `multimodal` | `+ [projector(text,image,metadata), user_emb * semantic_item]` |
| `multimodal_i2i` | `+ [i2i_score]` (scalar) |

- **Projector** generalizes across items (trained on warm, applied to cold), so cold items get a
  meaningful representation even though their **ID** embedding is untrained.
- **I2I score** = `max` cosine similarity between the candidate's `fused` vector and the items in
  the user's **training-positive** history, via a top-k I2I graph built from `fused` vectors.
  Answers "is this candidate similar to things the user liked?"

## 6. Leakage discipline (verified)

- Features/graph use **item-side info only** (no labels/prefs/future events).
- **Cold items excluded from training**; new-item eval examples are exactly those cold items (ID
  embeddings untrained → the honest cold-start test).
- I2I **user histories are built from training positives only** (`build_user_positive_histories`),
  used for both train and eval i2i scores — **eval labels never build histories or the graph**.
- Eval labels are used **only** to compute AUC.
- I2I is an **input feature**, distinct from negative sampling (which builds *labels/examples*).

## 7. Multi-seed results

`scripts/run_day15_multiseed.py --seeds 15 16 17 18 19 --epochs 3` (mean over 5 seeds):

| model | auc_all | auc_item_age_new | auc_item_age_warm | final_train_loss |
|---|---:|---:|---:|---:|
| `id_only` | 0.5050 | 0.4962 | 0.5139 | 0.6888 |
| `multimodal` | **0.5150** | **0.5125** | **0.5173** | 0.6850 |
| `multimodal_i2i` | 0.5110 | 0.5095 | 0.5128 | 0.6848 |

Lift over `id_only`:

| model | Δ auc_all | Δ new | Δ warm |
|---|---:|---:|---:|
| `multimodal` | +0.0100 | **+0.0163** | +0.0033 |
| `multimodal_i2i` | +0.0059 | +0.0133 | −0.0011 |

## 8. Interpretation

- **Multimodal semantic item features improve ranking, and the effect concentrates on cold-start
  items:** new-item AUC rises from **~0.4962 (≈ chance, untrained IDs) → ~0.5125**. This is the
  headline — item-side semantics give new items a usable representation.
- **The scalar I2I feature helps over ID-only on average but does *not* robustly beat
  multimodal-only** (new 0.5095 < 0.5125; warm even dips below id_only). It is **plausible but
  noisy/redundant** relative to the full multimodal vectors, which already contain the `fused`
  signal the I2I max-similarity crudely summarizes.
- **Correct conclusion:** *"Semantic/multimodal item features helped cold-start ranking. The current
  scalar max-I2I feature is plausible but noisy/redundant relative to full multimodal vectors."*
  Do **not** overclaim that I2I is best.
- Absolute AUCs are low (~0.50–0.52) **by design** — the label is deliberately weak-signal + noisy,
  so this validates the **mechanism/direction**, not a production effect size.

## 9. Limitations

- **No real image/text/video encoder** — synthetic vectors stand in for offline encoder outputs.
- **No real tags / LLM extraction** — metadata is a synthetic modality, not parsed content.
- **No true end-to-end encoder training** — the synthetic encoder output is frozen; only
  projector/ranker-side parameters train.
- **I2I is only a scalar max-similarity feature** — no learned graph attention, no multi-hop, no
  neighbor aggregation into the item representation.
- **Graph is O(N²)** dense cosine, not ANN/production vector search.
- **Synthetic AUC is mechanism validation only** — near-chance magnitudes; not product evidence.
- Single fixed hyperparameters; `use_basic_features` is off in all variants (isolates the ID-vs-
  semantic contrast).

## 10. Misconceptions corrected / key lessons

- **Projector ≠ I2I source.** The I2I graph is built from fixed `features.fused`; the **projector**
  is used for the ranker-side item representation. (I first thought the projector fed the graph.)
- **Random synthetic vectors are only meaningful under shared latent structure** — they help
  because the label-generation process uses the same latent, not because they encode real vision.
  We test whether the recommender can exploit item-side semantic structure, not real understanding.
- **Targets must come from user-item compatibility / latent item attributes**, not arbitrary IDs.
- **Positive history (I2I) ≠ negative sampling.** Negative sampling makes *labels/examples*;
  positive history makes an *input feature*.
- **This is frozen-encoder, not end-to-end** — the synthetic encoder output is fixed; only
  projector/ranker parameters train.

## 11. Future improvements / deferred

- Real (or distilled) content encoder + true end-to-end backprop into item features.
- Richer I2I: learned edge weights, multi-hop, neighbor aggregation into the item vector (not just a
  scalar), ANN index instead of O(N²).
- LLM/tag-based intent extraction — **Day 16** moves from *item representation* to *intent
  representation* (content-to-commerce intent mining).
- Per-slice calibration/ECE (Day 22); stronger-signal synthetic regime to lift AUC magnitudes.

## OneTrans mapping
> North-star anchor — see [../papers/onetrans_master_note.md](../papers/onetrans_master_note.md).
- **Which part of OneTrans?** **Item-side feature tokens** — rich multimodal/semantic item features
  are exactly the kind of non-sequential feature tokens a unified backbone fuses with the behavior
  sequence. I2I is an offline item-graph feature source.
- **Failure mode it helps diagnose:** *representation* failures (does a change help cold/new items or
  only mature ones?) and **offline/online feature skew** (frozen-encoder features must match serving).
- **Repo modules:** `features/multimodal_items.py`, `models/multimodal_projector.py`,
  `features/i2i_graph.py`, `models/day15_semantic_ranker.py`,
  `experiment/day15_multimodal_i2i.py`.
- **Ask the team:** are multimodal/semantic item features consumed as **frozen** tokens or trained
  end-to-end in the OneTrans-style ranker, and how is cold-start item quality tracked? _(TODO:
  verify with paper/team.)_

## 12. Test / suite summary

- Day-15 tests (28): `test_multimodal_items`, `test_multimodal_projector`, `test_i2i_graph`
  (incl. zero-interaction cold item finds a semantic neighbor), `test_day15_multimodal_i2i_pipeline`
  (cold-item holdout, tensorize shapes, train/eval smoke, three distinct variants).
- **Full suite: 487 passed.** **Reviewed — no correctness/leakage bugs.**

## 13. Commit status

Ready. Suggested message:
`day15: multimodal item features + I2I cold-start ranking experiment`.
