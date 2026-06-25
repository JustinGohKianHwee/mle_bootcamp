# Metrics & Evaluation

Reference for the metrics we implement manually on Day 8 and reuse throughout. Goal:
understand each metric's **definition, what it measures, gotchas, and when it's the wrong
tool** — not just call sklearn.

---

## Classification / scoring metrics (ranking quality of a single scorer)

### AUC (ROC-AUC)
- Probability a random positive scores higher than a random negative.
- Threshold-free; insensitive to calibration and to class imbalance ratio.
- Equivalent to the normalized Mann–Whitney U statistic — a clean way to compute it.
- **Gotcha:** a global AUC can look great while *per-user* ranking is poor → use GAUC.

### GAUC (Grouped AUC)
- Compute AUC **per user** (or per query/session), then average — usually weighted by the
  user's #impressions or #clicks.
- Reflects what recsys actually does: rank items **within** a user's request.
- **Gotchas:** users with all-positive or all-negative labels have undefined AUC — drop or
  define a convention; decide the weighting (by impressions vs uniform) explicitly.

### Calibration
- Do predicted probabilities match observed frequencies? (e.g. items predicted 0.3 should
  convert ~30% of the time.)
- Tools: **reliability diagram** (bin by predicted prob, plot mean pred vs empirical rate),
  **ECE** (expected calibration error), log loss / Brier score.
- **Why it matters:** CTR/CVR feed downstream bidding/ranking math (e.g. GMV = pCTR·pCVR·
  price). Good AUC + bad calibration ⇒ wrong absolute decisions.
- Fixes: Platt scaling, isotonic regression, temperature scaling.

## Ranking metrics (quality of an ordered list per query)

### Recall@K
- Fraction of relevant items captured in the top K. Retrieval's primary metric.
- **Gotcha:** define the relevant set clearly (next purchase? all future clicks?); Recall@K
  ignores order *within* the top K.

### NDCG@K
- Discounted Cumulative Gain normalized by the ideal ordering.
- `DCG@K = Σ_{i=1..K} (2^{rel_i} − 1) / log2(i + 1)`; `NDCG = DCG / IDCG`.
- Rewards placing highly-relevant items near the top; supports graded relevance.
- **Gotchas:** tie-handling; behavior when there are no relevant items (define IDCG=0 ⇒
  NDCG=0 convention); choice of gain function (binary vs graded).

### Others worth knowing
- **MRR** (mean reciprocal rank of first relevant), **MAP**, **Hit@K** — simpler cousins.

---

## Offline vs online

| | Offline | Online |
|--|---------|--------|
| Source | Logged synthetic data, fixed splits | Live A/B test (not in this repo) |
| Metrics | AUC, GAUC, NDCG@K, Recall@K, calibration, log loss | CTR, CVR, GMV, dwell, retention, revenue |
| Risk | Selection/position bias in logs; offline–online gap | Cost, novelty effects, guardrails |

- Offline metrics are a **proxy**. A model can win offline and lose online due to
  position bias, feedback loops, and distribution shift.
- **Position bias:** clicks depend on slot, not just relevance — naive training learns the
  logging policy. Mitigations: position features, IPS weighting, randomization.
- We only do **offline** here (synthetic), but always ask "would this hold online?"

## Implementation plan (Day 8)

Implement in `src/bootcamp/metrics/`:
- `auc.py` — AUC via the rank/U-statistic method; verify against `sklearn.roc_auc_score`.
- `ndcg.py` — DCG/IDCG/NDCG@K with graded relevance.
- `recall.py` — Recall@K and Hit@K.
- `calibration.py` — reliability bins + ECE; optional plotting hook.

Each ships with tests using small hand-computable cases (you compute the expected value by
hand first, then assert).
