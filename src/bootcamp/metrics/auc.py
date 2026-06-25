"""AUC and GAUC (Day 8).

MANUAL-FIRST. Definitions in docs/metrics_and_evaluation.md.
"""

from __future__ import annotations


def auc(y_true, y_score):
    """ROC-AUC = P(score(pos) > score(neg)).

    TODO(Day 8): implement via the rank / Mann-Whitney-U method:
        AUC = (sum_of_ranks_of_positives - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    Handle ties with average ranks. Verify against sklearn.roc_auc_score.
    """
    raise NotImplementedError("TODO(Day 8): implement auc")


def gauc(y_true, y_score, groups, weight_by="impressions"):
    """Grouped AUC: per-group AUC averaged (weighted).

    TODO(Day 8):
      - compute auc() within each group (e.g. per user)
      - skip groups with only one class (undefined AUC) — document the convention
      - weight by #impressions (default) or uniform
    """
    raise NotImplementedError("TODO(Day 8): implement gauc")
