# Synthetic E-commerce Recsys Architecture

A reference for the toy system we build across Days 4–9. Everything uses **synthetic
data** generated in `src/bootcamp/data/`. No real users, products, or logs.

---

## The funnel

```
                   millions of items
                          │
            ┌─────────────▼─────────────┐
            │  RETRIEVAL  (two-tower)    │  cheap, recall-oriented
            │  user tower · item tower   │  ANN over item embeddings
            └─────────────┬─────────────┘
                  ~hundreds–thousands
            ┌─────────────▼─────────────┐
            │  PRE-RANKING (light MLP)   │  fast filter, distills ranker
            └─────────────┬─────────────┘
                     ~hundreds
            ┌─────────────▼─────────────┐
            │  RANKING (heavy model)     │  CTR/CVR/GMV, rich features
            │  MLP / transformer / DIN   │  + behavior sequence encoder
            └─────────────┬─────────────┘
                       ~tens
            ┌─────────────▼─────────────┐
            │  RE-RANKING                │  diversity, business rules,
            │  (list-wise / MMR / rules) │  exploration, de-dup
            └─────────────┬─────────────┘
                          ▼
                    final slate shown
```

Each stage trades **recall vs precision vs cost**. Earlier = cheaper & broader; later =
more expensive & more accurate on a smaller candidate set.

---

## Synthetic data model

Entities (see `data/synthetic_ecommerce.py`):

- **Users:** id, optional coarse features (segment, tenure bucket).
- **Items:** id, **category**, **brand**, **price bucket**.
- **Interactions / events:** `(user, item, action, timestamp)` where
  `action ∈ {impression, click, add_to_cart, purchase}` — gives us CTR/CVR/GMV labels.
- **Sessions / behavior sequences:** per-user time-ordered event lists, the input to
  SASRec/BERT4Rec/BST (`data/sequence_dataset.py`).

Generation should be controllable: popularity skew (long tail), user-level preference
consistency, category/brand affinity, and price sensitivity — so models have *real signal*
to learn and metrics move.

## Models built (Days 4–7)

| Component | Module | Idea |
|-----------|--------|------|
| Two-tower retrieval | `models/two_tower.py` | Separate user/item encoders → dot-product similarity; trained with in-batch / sampled negatives |
| Sequence encoders | `models/sasrec.py`, `models/bert4rec.py` | Encode user behavior sequence → next-item (causal) or masked-item prediction |
| Feature-rich seq model | `models/transformer_block.py` + BST-style embeddings | Combine action/category/brand/price embeddings in a transformer |
| Ranker | `models/ranker.py` | Score (user, item, context) features for CTR/CVR; MLP or transformer head |

## Objectives & labels

- **CTR:** P(click | impression) — binary.
- **CVR:** P(purchase | click) — binary, conditioned on click (selection bias matters).
- **GMV:** value-weighted objective (price × purchase) — connects ranking to revenue.
- Multi-task heads (CTR + CVR) are a natural extension once single-task works.

## Training-time concerns (foreshadowing Day 9)

- **Negative sampling:** random negatives (easy, biased) vs **impression/in-batch
  negatives** (harder, closer to serving distribution).
- **Cold start:** new users/items with no history — fall back to content/category features
  and exploration.
- **Exploration/exploitation:** re-ranking can inject exploration so the logged data
  doesn't collapse to a feedback loop.
- **Leakage:** strictly time-order splits; never let future events inform past predictions.

## Offline evaluation

Retrieval → **Recall@K / NDCG@K**. Ranking → **AUC / GAUC**, calibration, NDCG.
See [metrics_and_evaluation.md](metrics_and_evaluation.md).
