import torch
import pytest

from bootcamp.models.ranker import RankerMLP
from bootcamp.ranking.score_candidates import (
    score_retrieved_candidates,
    rerank_by_ranker_scores,
)


def make_ranker() -> RankerMLP:
    return RankerMLP(
        num_users=10,
        num_items=20,
        num_categories=5,
        num_brands=6,
        num_price_buckets=4,
        embedding_dim=8,
        hidden_dim=16,
        dropout=0.0,
    )


def test_score_retrieved_candidates_shape():
    ranker = make_ranker()

    user_ids = torch.tensor([1, 2], dtype=torch.long)
    candidate_item_ids = torch.tensor([
        [3, 4, 5],
        [6, 7, 8],
    ], dtype=torch.long)

    item_categories = torch.arange(20, dtype=torch.long) % 5
    item_brands = torch.arange(20, dtype=torch.long) % 6
    item_price_buckets = torch.arange(20, dtype=torch.long) % 4

    scores = score_retrieved_candidates(
        ranker,
        user_ids,
        candidate_item_ids,
        item_categories,
        item_brands,
        item_price_buckets,
    )

    assert scores.shape == (2, 3)
    assert torch.is_floating_point(scores)


def test_rerank_by_ranker_scores_sorts_descending():
    candidate_item_ids = torch.tensor([
        [10, 11, 12],
        [20, 21, 22],
    ], dtype=torch.long)

    ranker_scores = torch.tensor([
        [0.2, 0.9, 0.5],
        [1.0, -0.1, 0.3],
    ])

    ranked_item_ids, ranked_scores = rerank_by_ranker_scores(
        candidate_item_ids,
        ranker_scores,
    )

    expected_ids = torch.tensor([
        [11, 12, 10],
        [20, 22, 21],
    ])

    expected_scores = torch.tensor([
        [0.9, 0.5, 0.2],
        [1.0, 0.3, -0.1],
    ])

    assert torch.equal(ranked_item_ids, expected_ids)
    assert torch.allclose(ranked_scores, expected_scores)


def test_score_retrieved_candidates_rejects_mismatched_batch_size():
    ranker = make_ranker()

    user_ids = torch.tensor([1, 2], dtype=torch.long)
    candidate_item_ids = torch.tensor([[3, 4, 5]], dtype=torch.long)

    item_categories = torch.arange(20, dtype=torch.long) % 5
    item_brands = torch.arange(20, dtype=torch.long) % 6
    item_price_buckets = torch.arange(20, dtype=torch.long) % 4

    with pytest.raises(ValueError):
        score_retrieved_candidates(
            ranker,
            user_ids,
            candidate_item_ids,
            item_categories,
            item_brands,
            item_price_buckets,
        )


def test_rerank_by_ranker_scores_rejects_shape_mismatch():
    candidate_item_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    ranker_scores = torch.tensor([[0.1, 0.2]])

    with pytest.raises(ValueError):
        rerank_by_ranker_scores(candidate_item_ids, ranker_scores)