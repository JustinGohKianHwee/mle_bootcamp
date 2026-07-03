import torch
import pytest

from bootcamp.reranking.rerank import final_rerank_with_rules


def test_final_rerank_preserves_order_without_rules():
    ranked_item_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ranked_scores = torch.tensor([[0.9, 0.8, 0.7, 0.6]])
    item_categories = torch.tensor([0, 1, 1, 2, 2], dtype=torch.long)

    final_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids,
        ranked_scores,
        item_categories,
        final_k=3,
    )

    assert torch.equal(final_ids, torch.tensor([[1, 2, 3]]))
    assert torch.allclose(final_scores, torch.tensor([[0.9, 0.8, 0.7]]))


def test_final_rerank_removes_duplicates():
    ranked_item_ids = torch.tensor([[1, 2, 1, 3]], dtype=torch.long)
    ranked_scores = torch.tensor([[0.9, 0.8, 0.7, 0.6]])
    item_categories = torch.tensor([0, 1, 1, 2], dtype=torch.long)

    final_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids,
        ranked_scores,
        item_categories,
        final_k=3,
    )

    assert torch.equal(final_ids, torch.tensor([[1, 2, 3]]))
    assert torch.allclose(final_scores, torch.tensor([[0.9, 0.8, 0.6]]))


def test_final_rerank_removes_seen_items():
    ranked_item_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ranked_scores = torch.tensor([[0.9, 0.8, 0.7, 0.6]])
    item_categories = torch.tensor([0, 1, 1, 2, 2], dtype=torch.long)

    seen_mask = torch.zeros((1, 5), dtype=torch.bool)
    seen_mask[0, 1] = True
    seen_mask[0, 3] = True

    final_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids,
        ranked_scores,
        item_categories,
        final_k=2,
        seen_mask=seen_mask,
    )

    assert torch.equal(final_ids, torch.tensor([[2, 4]]))
    assert torch.allclose(final_scores, torch.tensor([[0.8, 0.6]]))


def test_final_rerank_respects_category_cap():
    ranked_item_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ranked_scores = torch.tensor([[0.9, 0.8, 0.7, 0.6]])

    # items 1,2,3 are category 1; item 4 is category 2
    item_categories = torch.tensor([0, 1, 1, 1, 2], dtype=torch.long)

    final_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids,
        ranked_scores,
        item_categories,
        final_k=2,
        max_per_category=1,
    )

    assert torch.equal(final_ids, torch.tensor([[1, 4]]))
    assert torch.allclose(final_scores, torch.tensor([[0.9, 0.6]]))


def test_final_rerank_pads_when_not_enough_valid_items():
    ranked_item_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    ranked_scores = torch.tensor([[0.9, 0.8, 0.7]])
    item_categories = torch.tensor([0, 1, 1, 1], dtype=torch.long)

    final_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids,
        ranked_scores,
        item_categories,
        final_k=3,
        max_per_category=1,
    )

    assert torch.equal(final_ids, torch.tensor([[1, -1, -1]]))
    assert final_scores[0, 0] == 0.9
    assert final_scores[0, 1] == float("-inf")
    assert final_scores[0, 2] == float("-inf")


def test_final_rerank_rejects_invalid_final_k():
    ranked_item_ids = torch.tensor([[1, 2]], dtype=torch.long)
    ranked_scores = torch.tensor([[0.9, 0.8]])
    item_categories = torch.tensor([0, 1, 1], dtype=torch.long)

    with pytest.raises(ValueError):
        final_rerank_with_rules(
            ranked_item_ids,
            ranked_scores,
            item_categories,
            final_k=0,
        )

    with pytest.raises(ValueError):
        final_rerank_with_rules(
            ranked_item_ids,
            ranked_scores,
            item_categories,
            final_k=3,
        )