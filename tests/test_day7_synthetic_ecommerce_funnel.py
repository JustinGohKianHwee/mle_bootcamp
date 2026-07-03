"""Day 7 synthetic ecommerce funnel integration test.

Verifies that the Day 7 retrieval -> ranking -> re-ranking funnel can run on the
repo's synthetic ecommerce generator, not only deterministic hand-written fixtures.

This is not a model-quality test. Models are randomly initialized.
It checks:
- synthetic data compatibility
- valid feature table construction
- retrieval loss shape
- top-k retrieval
- ranker scoring
- final re-ranking constraints
"""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.models.ranker import RankerMLP
from bootcamp.models.two_tower import TwoTowerRetrieval
from bootcamp.ranking.score_candidates import (
    rerank_by_ranker_scores,
    score_retrieved_candidates,
)
from bootcamp.reranking.rerank import final_rerank_with_rules
from bootcamp.retrieval.candidate_generation import retrieve_topk_for_users


POSITIVE_ACTIONS = {"click", "add_to_cart", "purchase"}


def _build_item_feature_tables(data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build dense feature tables indexed by item_id.

    Important:
        Synthetic item IDs are 1..n_items.
        Row 0 is reserved/dummy so tables have length n_items + 1.
    """
    num_items_with_pad = max(item.item_id for item in data.items) + 1

    item_categories = torch.zeros(num_items_with_pad, dtype=torch.long)
    item_brands = torch.zeros(num_items_with_pad, dtype=torch.long)
    item_price_buckets = torch.zeros(num_items_with_pad, dtype=torch.long)

    for item in data.items:
        item_categories[item.item_id] = item.category_id
        item_brands[item.item_id] = item.brand_id
        item_price_buckets[item.item_id] = item.price_bucket

    return item_categories, item_brands, item_price_buckets


def _build_positive_pairs(data, max_pairs: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Build unique positive user-item pairs from click/cart/purchase interactions."""
    pairs: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for interaction in data.interactions:
        if interaction.action not in POSITIVE_ACTIONS:
            continue

        pair = (interaction.user_id, interaction.item_id)

        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)
        pairs.append(pair)

        if len(pairs) >= max_pairs:
            break

    if not pairs:
        raise AssertionError("Synthetic ecommerce data produced no positive pairs")

    user_ids = torch.tensor([user_id for user_id, _ in pairs], dtype=torch.long)
    item_ids = torch.tensor([item_id for _, item_id in pairs], dtype=torch.long)

    return user_ids, item_ids


def _build_seen_mask(
    data,
    selected_user_ids: torch.Tensor,
    num_items_with_pad: int,
) -> torch.Tensor:
    """Build seen_mask[b, item_id] for selected users.

    Also mask item 0 because real synthetic item IDs start at 1.
    """
    user_to_row = {
        int(user_id): row
        for row, user_id in enumerate(selected_user_ids.tolist())
    }

    seen_mask = torch.zeros(
        (selected_user_ids.shape[0], num_items_with_pad),
        dtype=torch.bool,
    )

    # Never retrieve PAD / dummy item 0.
    seen_mask[:, 0] = True

    for interaction in data.interactions:
        user_id = interaction.user_id

        if user_id not in user_to_row:
            continue

        item_id = interaction.item_id

        if 0 <= item_id < num_items_with_pad:
            seen_mask[user_to_row[user_id], item_id] = True

    return seen_mask


def test_day7_funnel_runs_on_synthetic_ecommerce_data():
    config = EcommerceConfig(
        n_users=50,
        n_items=120,
        n_categories=8,
        n_brands=16,
        n_price_buckets=5,
        avg_events_per_user=20,
        popularity_skew=1.0,
        seed=7,
    )

    data = generate(config)

    item_categories, item_brands, item_price_buckets = _build_item_feature_tables(data)
    positive_user_ids, positive_item_ids = _build_positive_pairs(data, max_pairs=32)

    num_items_with_pad = item_categories.shape[0]

    retrieval_model = TwoTowerRetrieval(
        num_users=config.n_users,
        num_items=num_items_with_pad,
        embedding_dim=16,
    )

    ranker = RankerMLP(
        num_users=config.n_users,
        num_items=num_items_with_pad,
        num_categories=config.n_categories,
        num_brands=config.n_brands,
        num_price_buckets=config.n_price_buckets,
        embedding_dim=8,
        hidden_dim=16,
        dropout=0.0,
    )

    # 1. Retrieval training objective can consume synthetic positive pairs.
    logits = retrieval_model.full_logits(positive_user_ids, positive_item_ids)
    labels = torch.arange(logits.shape[0], dtype=torch.long)

    assert logits.shape == (positive_user_ids.shape[0], positive_user_ids.shape[0])
    assert labels.shape == (positive_user_ids.shape[0],)

    retrieval_loss = F.cross_entropy(logits, labels)
    assert torch.isfinite(retrieval_loss)

    # 2. Build a small request batch from users with positive interactions.
    request_user_ids = torch.unique(positive_user_ids)[:4]
    assert request_user_ids.numel() > 0

    seen_mask = _build_seen_mask(
        data=data,
        selected_user_ids=request_user_ids,
        num_items_with_pad=num_items_with_pad,
    )

    # 3. Retrieval: top-k candidates from full catalog.
    candidate_item_ids, retrieval_scores = retrieve_topk_for_users(
        retrieval_model,
        user_ids=request_user_ids,
        k=10,
        seen_mask=seen_mask,
    )

    assert candidate_item_ids.shape == (request_user_ids.shape[0], 10)
    assert retrieval_scores.shape == (request_user_ids.shape[0], 10)
    assert candidate_item_ids.dtype == torch.long

    # Real item IDs should be 1..n_items. Item 0 is masked.
    assert torch.all(candidate_item_ids > 0)
    assert torch.all(candidate_item_ids < num_items_with_pad)

    # Retrieved items should respect seen_mask.
    for row in range(candidate_item_ids.shape[0]):
        for item_id in candidate_item_ids[row].tolist():
            assert not bool(seen_mask[row, item_id].item())

    # 4. Ranking: score retrieved candidates with item metadata.
    ranker_scores = score_retrieved_candidates(
        ranker=ranker,
        user_ids=request_user_ids,
        candidate_item_ids=candidate_item_ids,
        item_categories=item_categories,
        item_brands=item_brands,
        item_price_buckets=item_price_buckets,
    )

    assert ranker_scores.shape == candidate_item_ids.shape
    assert torch.is_floating_point(ranker_scores)

    # 5. Sort by ranker score.
    ranked_item_ids, ranked_scores = rerank_by_ranker_scores(
        candidate_item_ids=candidate_item_ids,
        ranker_scores=ranker_scores,
    )

    assert ranked_item_ids.shape == candidate_item_ids.shape
    assert ranked_scores.shape == ranker_scores.shape
    assert torch.all(ranked_scores[:, :-1] >= ranked_scores[:, 1:])

    # 6. Final deterministic re-ranking.
    final_item_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids=ranked_item_ids,
        ranked_scores=ranked_scores,
        item_categories=item_categories,
        final_k=5,
        seen_mask=seen_mask,
        max_per_category=2,
    )

    assert final_item_ids.shape == (request_user_ids.shape[0], 5)
    assert final_scores.shape == (request_user_ids.shape[0], 5)

    # Final slate should contain valid real items or padding -1.
    assert torch.all(
        (final_item_ids == -1)
        | ((final_item_ids > 0) & (final_item_ids < num_items_with_pad))
    )

    # Final slate should not contain seen items.
    for row in range(final_item_ids.shape[0]):
        valid_items = [item for item in final_item_ids[row].tolist() if item != -1]

        for item_id in valid_items:
            assert not bool(seen_mask[row, item_id].item())

    # Final slate should respect max_per_category=2.
    for row in range(final_item_ids.shape[0]):
        category_counts: dict[int, int] = defaultdict(int)
        valid_items = [item for item in final_item_ids[row].tolist() if item != -1]

        for item_id in valid_items:
            category = int(item_categories[item_id].item())
            category_counts[category] += 1

        assert all(count <= 2 for count in category_counts.values())