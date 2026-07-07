"""Losses for sequence recsys and ranking (Days 4–9, 18).

MANUAL-FIRST for the recsys-specific ones. Includes:
- BPR / sampled-softmax for implicit-feedback ranking
- binary cross-entropy for CTR/CVR
- a tiny DPO-style preference loss (Day 18)

Keep reductions in fp32 and watch numerical stability (log-sum-exp, safe log).
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


def bpr_loss(pos_scores, neg_scores):
    """Bayesian Personalized Ranking loss: -log(sigmoid(pos - neg)).

    TODO(Day 4/9): implement; mean over the batch. Watch the sign and stability of
    log-sigmoid (use a stable formulation, not log(sigmoid(x)) directly).
    """
    raise NotImplementedError("TODO(Day 4/9): implement bpr_loss")


def sampled_softmax_loss(target_scores, negative_scores):
    """Sampled-softmax over [target, negatives].

    TODO(Day 7/9): cross-entropy with the target as class 0; consider log-Q correction
    for popularity-biased sampling.
    """
    raise NotImplementedError("TODO(Day 7/9): implement sampled_softmax_loss")


def dpo_preference_loss(chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """Tiny DPO-style preference loss (Day 18).

    TODO(Day 18): implement
        -log sigmoid( beta * ((chosen - ref_chosen) - (rejected - ref_rejected)) ).
    A toy example only — single 16 GB GPU.
    """
    raise NotImplementedError("TODO(Day 18): implement dpo_preference_loss")

def next_item_loss(
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        pad_id: int = 0
) -> torch.Tensor:
    """Cross-entropy loss for next-item prediction.

    Args:
        logits: [B, T, V]
        target_ids: [B, T]
        pad_id: target ID to ignore, usually 0.

    Returns:
        Scalar loss over non-pad targets.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape [B, T, V], got {tuple(logits.shape)}")
    if target_ids.ndim != 2:
        raise ValueError(f"target_ids must have shape [B, T], got {tuple(target_ids.shape)}")

    batch_size, seq_len, vocab_size = logits.shape

    if target_ids.shape != (batch_size, seq_len):
        raise ValueError(
            f"target_ids shape must match logits [B, T], got "
            f"{tuple(target_ids.shape)} vs {(batch_size, seq_len)}"
        )
    
    return F.cross_entropy(
        logits.reshape(batch_size*seq_len,vocab_size),
        target_ids.reshape(batch_size*seq_len),
        ignore_index=pad_id
    )

def masked_item_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Cross-entropy loss for BERT4Rec masked-item prediction.

    Args:
        logits: (B, T, V)
        labels: (B, T), where ignored positions equal ignore_index

    Returns:
        scalar loss
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape (B, T, V), got {tuple(logits.shape)}")
    if labels.ndim != 2:
        raise ValueError(f"labels must have shape (B, T), got {tuple(labels.shape)}")

    batch_size, seq_len, vocab_size = logits.shape

    if labels.shape != (batch_size, seq_len):
        raise ValueError(
            f"labels shape {tuple(labels.shape)} incompatible with logits "
            f"{tuple(logits.shape)}"
        )
    if vocab_size <= 1:
        raise ValueError(f"vocab_size must be > 1, got {vocab_size}")
    if not torch.is_floating_point(logits):
        raise TypeError(f"logits must be floating point, got {logits.dtype}")
    if labels.dtype != torch.long:
        raise TypeError(f"labels must be torch.long, got {labels.dtype}")

    supervised = labels != ignore_index
    if not bool(supervised.any()):
        raise ValueError("at least one label must be supervised")
    
    return F.cross_entropy(
        logits.reshape(batch_size*seq_len,vocab_size),
        labels.reshape(batch_size*seq_len),
        ignore_index=ignore_index
    )