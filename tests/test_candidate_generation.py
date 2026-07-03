import torch
import pytest

from bootcamp.retrieval.candidate_generation import (
    mask_seen_items,
    retrieve_topk_from_scores,
    retrieve_topk_for_users,
)
from bootcamp.models.two_tower import TwoTowerRetrieval


def test_mask_seen_items_does_not_mutate_original_scores():
    scores = torch.tensor([
        [0.1, 0.9, 0.2],
        [0.8, 0.3, 0.4],
    ])

    seen_mask = torch.tensor([
        [False, True, False],
        [True, False, False],
    ])

    original = scores.clone()

    masked = mask_seen_items(scores, seen_mask)

    assert torch.allclose(scores, original)
    assert masked[0, 1] == float("-inf")
    assert masked[1, 0] == float("-inf")


def test_retrieve_topk_from_scores_returns_highest_items():
    scores = torch.tensor([
        [0.1, 0.9, 0.2],
        [0.8, 0.3, 0.4],
    ])

    top_item_ids, top_scores = retrieve_topk_from_scores(scores, k=2)

    expected_ids = torch.tensor([
        [1, 2],
        [0, 2],
    ])

    expected_scores = torch.tensor([
        [0.9, 0.2],
        [0.8, 0.4],
    ])

    assert torch.equal(top_item_ids, expected_ids)
    assert torch.allclose(top_scores, expected_scores)


def test_retrieve_topk_from_scores_excludes_seen_items():
    scores = torch.tensor([
        [0.1, 0.9, 0.2],
        [0.8, 0.3, 0.4],
    ])

    seen_mask = torch.tensor([
        [False, True, False],   # hide item 1
        [True, False, False],   # hide item 0
    ])

    top_item_ids, top_scores = retrieve_topk_from_scores(
        scores,
        k=1,
        seen_mask=seen_mask,
    )

    expected_ids = torch.tensor([
        [2],
        [2],
    ])

    expected_scores = torch.tensor([
        [0.2],
        [0.4],
    ])

    assert torch.equal(top_item_ids, expected_ids)
    assert torch.allclose(top_scores, expected_scores)


def test_retrieve_topk_rejects_invalid_k():
    scores = torch.tensor([[0.1, 0.2, 0.3]])

    with pytest.raises(ValueError):
        retrieve_topk_from_scores(scores, k=0)

    with pytest.raises(ValueError):
        retrieve_topk_from_scores(scores, k=4)


def test_retrieve_topk_rejects_bad_seen_mask_shape():
    scores = torch.tensor([[0.1, 0.2, 0.3]])
    seen_mask = torch.tensor([[False, True]])

    with pytest.raises(ValueError):
        retrieve_topk_from_scores(scores, k=1, seen_mask=seen_mask)


def test_retrieve_topk_for_users_with_two_tower():
    model = TwoTowerRetrieval(num_users=3, num_items=4, embedding_dim=2)

    with torch.no_grad():
        model.user_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ])
        )
        model.item_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],
                [2.0, 0.0],
                [0.0, 3.0],
                [1.0, 1.0],
            ])
        )

    user_ids = torch.tensor([1, 2], dtype=torch.long)

    top_item_ids, top_scores = retrieve_topk_for_users(model, user_ids, k=1)

    expected_ids = torch.tensor([
        [1],  # user [1,0] prefers item [2,0]
        [2],  # user [0,1] prefers item [0,3]
    ])

    assert torch.equal(top_item_ids, expected_ids)
    assert top_scores.shape == (2, 1)