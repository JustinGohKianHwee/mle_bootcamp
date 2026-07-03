"""AUC metrics for binary ranking / scoring tasks.

Day 8 manual implementation.

AUC here means ROC-AUC:
Probability that a random positive example receives a higher score than
a random negative example.

Tie convention:
positive_score == negative_score counts as 0.5.
"""

from __future__ import annotations

from collections.abc import Sequence


def binary_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute binary ROC-AUC manually.

    Args:
        labels: Binary labels, each 0 or 1.
        scores: Model scores, higher means more likely positive.

    Returns:
        ROC-AUC as a float in [0, 1].

    Raises:
        ValueError: If inputs have different lengths, are empty, contain invalid labels,
            or contain only one class.
    """
    if not isinstance(labels, Sequence) or not isinstance(scores, Sequence):
        raise TypeError("Inputs must be a collections.abc.Sequence (e.g., list, tuple)")
        
    if len(labels) != len(scores):
        raise ValueError("labels and scores must be of equal length")
    if len(labels) == 0:
        raise ValueError("labels and scores must be non-empty")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary: 0 or 1")

    pos_scores = [score for label, score in zip(labels, scores) if label == 1]
    neg_scores = [score for label, score in zip(labels, scores) if label == 0]

    n_pos = len(pos_scores)
    n_neg = len(neg_scores)

    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC is undefined when there is only one class present in the dataset.")
    
    total_score = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                total_score += 1.0
            elif p == n:
                total_score += 0.5
    
    return total_score / (n_pos*n_neg)

def grouped_auc(
    group_ids: Sequence[object],
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    weighted: bool = True,
) -> float:
    """Compute grouped AUC / GAUC.

    Computes binary ROC-AUC within each group, then averages across valid groups.

    Invalid groups are skipped:
    - all-positive labels
    - all-negative labels

    Args:
        group_ids: Group key per example, e.g. user_id or request_id.
        labels: Binary labels, 0 or 1.
        scores: Model scores, higher means more likely positive.
        weighted: If True, weight each valid group by number of examples.
            If False, each valid group has equal weight.

    Returns:
        Grouped AUC as a float in [0, 1].

    Raises:
        ValueError: If inputs have different lengths, are empty, contain invalid labels,
            or no valid groups remain after skipping all-positive/all-negative groups.
    """
    if len(group_ids) != len(labels) or len(labels) != len(scores):
        raise ValueError("group_ids, labels, and scores must have the same length")

    if len(labels) == 0:
        raise ValueError("group_ids, labels, and scores must be non-empty")

    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary: 0 or 1")

    groups = {}
    for i in range(len(group_ids)):
        if group_ids[i] not in groups:
            groups[group_ids[i]] = {"labels":[],"scores":[]}
        groups[group_ids[i]]["labels"].append(labels[i])
        groups[group_ids[i]]["scores"].append(scores[i])
    
    valid_aucs = []
    weights = []
     
    for group in groups.values():
        group_labels = group["labels"]
        group_scores = group["scores"]
        try:
            auc = binary_auc(group_labels,group_scores)
        except ValueError:
            continue

        valid_aucs.append(auc)
        weights.append(len(group_labels))
    
    if len(valid_aucs) == 0:
        raise ValueError("GAUC is undefined because no valid groups remain")
    if weighted:
        numerator = sum(auc * weight for auc, weight in zip(valid_aucs, weights))
        denominator = sum(weights)
        return numerator / denominator

    return sum(valid_aucs) / len(valid_aucs)

def user_auc(
    user_ids: Sequence[object],
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    weighted: bool = True,
) -> float:
    """Compute user-level AUC / UAUC."""
    return grouped_auc(user_ids, labels, scores, weighted=weighted)