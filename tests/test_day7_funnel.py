import torch

from bootcamp.models.two_tower import TwoTowerRetrieval
from bootcamp.models.ranker import RankerMLP
from bootcamp.retrieval.candidate_generation import retrieve_topk_for_users
from bootcamp.ranking.score_candidates import (
    score_retrieved_candidates,
    rerank_by_ranker_scores,
)
from bootcamp.reranking.rerank import final_rerank_with_rules


def test_day7_end_to_end_retrieval_ranking_reranking_funnel():
    retrieval_model = TwoTowerRetrieval(
        num_users=3,
        num_items=6,
        embedding_dim=2,
    )

    ranker = RankerMLP(
        num_users=3,
        num_items=6,
        num_categories=3,
        num_brands=3,
        num_price_buckets=2,
        embedding_dim=4,
        hidden_dim=8,
        dropout=0.0,
    )

    # Make retrieval deterministic and interpretable.
    with torch.no_grad():
        retrieval_model.user_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],  # user 0
                [1.0, 0.0],  # user 1 prefers x-axis items
                [0.0, 1.0],  # user 2 prefers y-axis items
            ])
        )

        retrieval_model.item_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],  # item 0
                [3.0, 0.0],  # item 1
                [2.0, 0.0],  # item 2
                [0.0, 4.0],  # item 3
                [0.0, 3.0],  # item 4
                [1.0, 1.0],  # item 5
            ])
        )

    user_ids = torch.tensor([1, 2], dtype=torch.long)

    # Item metadata tables.
    item_categories = torch.tensor([0, 1, 1, 2, 2, 1], dtype=torch.long)
    item_brands = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    item_price_buckets = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.long)

    # User 1 has already seen item 1.
    # User 2 has already seen item 3.
    seen_mask = torch.zeros((2, 6), dtype=torch.bool)
    seen_mask[0, 1] = True
    seen_mask[1, 3] = True

    # 1. Retrieval: get top-k candidates.
    candidate_item_ids, retrieval_scores = retrieve_topk_for_users(
        retrieval_model,
        user_ids=user_ids,
        k=3,
        seen_mask=seen_mask,
    )

    assert candidate_item_ids.shape == (2, 3)
    assert retrieval_scores.shape == (2, 3)

    # Since seen items are masked:
    # user 1 should not retrieve item 1
    # user 2 should not retrieve item 3
    assert 1 not in candidate_item_ids[0].tolist()
    assert 3 not in candidate_item_ids[1].tolist()

    # 2. Ranking: score retrieved candidates with richer features.
    ranker_scores = score_retrieved_candidates(
        ranker,
        user_ids=user_ids,
        candidate_item_ids=candidate_item_ids,
        item_categories=item_categories,
        item_brands=item_brands,
        item_price_buckets=item_price_buckets,
    )

    assert ranker_scores.shape == (2, 3)
    assert torch.is_floating_point(ranker_scores)

    # 3. Sort candidates by ranker score.
    ranked_item_ids, ranked_scores = rerank_by_ranker_scores(
        candidate_item_ids,
        ranker_scores,
    )

    assert ranked_item_ids.shape == (2, 3)
    assert ranked_scores.shape == (2, 3)

    # Scores should be descending within each row.
    assert torch.all(ranked_scores[:, :-1] >= ranked_scores[:, 1:])

    # 4. Final rule-based re-ranking.
    final_item_ids, final_scores = final_rerank_with_rules(
        ranked_item_ids=ranked_item_ids,
        ranked_scores=ranked_scores,
        item_categories=item_categories,
        final_k=2,
        seen_mask=seen_mask,
        max_per_category=1,
    )

    assert final_item_ids.shape == (2, 2)
    assert final_scores.shape == (2, 2)

    # Final slate should not contain seen items.
    assert 1 not in final_item_ids[0].tolist()
    assert 3 not in final_item_ids[1].tolist()

    # Category cap should hold per user.
    for row in final_item_ids:
        valid_items = [int(x) for x in row.tolist() if int(x) != -1]
        categories = [int(item_categories[item].item()) for item in valid_items]
        assert len(categories) == len(set(categories))