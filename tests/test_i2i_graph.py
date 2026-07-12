import pytest
import torch

from bootcamp.features.i2i_graph import (
    I2INeighbor,
    batch_i2i_scores,
    build_i2i_graph,
    i2i_score_from_history,
)


def test_build_i2i_graph_excludes_self() -> None:
    item_ids = torch.tensor([1, 2, 3])
    embeddings = torch.eye(3)

    graph = build_i2i_graph(
        item_ids=item_ids,
        item_embeddings=embeddings,
        top_k=2,
    )

    for source_id, neighbors in graph.items():
        assert all(neighbor.item_id != source_id for neighbor in neighbors)


def test_build_i2i_graph_uses_similarity_desc_then_item_id_asc_tiebreak() -> None:
    # Item 10 has equal cosine similarity to item 20 and item 30.
    item_ids = torch.tensor([10, 20, 30])
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.5, 0.8660254],
            [0.5, -0.8660254],
        ]
    )

    graph = build_i2i_graph(
        item_ids=item_ids,
        item_embeddings=embeddings,
        top_k=2,
    )

    neighbors_for_10 = graph[10]

    assert [n.item_id for n in neighbors_for_10] == [20, 30]
    assert neighbors_for_10[0].score == pytest.approx(neighbors_for_10[1].score)


def test_build_i2i_graph_respects_top_k() -> None:
    item_ids = torch.tensor([1, 2, 3, 4])
    embeddings = torch.randn(4, 5)

    graph = build_i2i_graph(
        item_ids=item_ids,
        item_embeddings=embeddings,
        top_k=1,
    )

    assert set(graph.keys()) == {1, 2, 3, 4}
    assert all(len(neighbors) == 1 for neighbors in graph.values())


def test_build_i2i_graph_ignores_pad_item_id() -> None:
    item_ids = torch.tensor([0, 1, 2])
    embeddings = torch.eye(3)

    graph = build_i2i_graph(
        item_ids=item_ids,
        item_embeddings=embeddings,
        top_k=2,
        pad_item_id=0,
    )

    assert 0 not in graph
    assert all(neighbor.item_id != 0 for neighbors in graph.values() for neighbor in neighbors)


def test_i2i_score_from_history_returns_max_direct_neighbor_score() -> None:
    graph = {
        1: (
            I2INeighbor(item_id=2, score=0.7),
            I2INeighbor(item_id=3, score=0.4),
        ),
        4: (
            I2INeighbor(item_id=2, score=0.9),
        ),
    }

    score = i2i_score_from_history(
        candidate_item_id=2,
        history_item_ids=[1, 4],
        graph=graph,
    )

    assert score == pytest.approx(0.9)


def test_i2i_score_from_history_returns_zero_when_no_relation() -> None:
    graph = {
        1: (I2INeighbor(item_id=2, score=0.7),),
    }

    score = i2i_score_from_history(
        candidate_item_id=99,
        history_item_ids=[1],
        graph=graph,
    )

    assert score == pytest.approx(0.0)


def test_i2i_score_from_history_supports_bidirectional_lookup() -> None:
    graph = {
        2: (I2INeighbor(item_id=1, score=0.8),),
    }

    score_without_bidir = i2i_score_from_history(
        candidate_item_id=2,
        history_item_ids=[1],
        graph=graph,
        bidirectional=False,
    )
    score_with_bidir = i2i_score_from_history(
        candidate_item_id=2,
        history_item_ids=[1],
        graph=graph,
        bidirectional=True,
    )

    assert score_without_bidir == pytest.approx(0.0)
    assert score_with_bidir == pytest.approx(0.8)


def test_batch_i2i_scores_1d_candidates() -> None:
    graph = {
        1: (I2INeighbor(item_id=2, score=0.7),),
        3: (I2INeighbor(item_id=4, score=0.9),),
    }

    candidate_item_ids = torch.tensor([2, 4])
    history_item_ids = torch.tensor(
        [
            [0, 1, 0],
            [0, 3, 0],
        ]
    )

    scores = batch_i2i_scores(
        candidate_item_ids=candidate_item_ids,
        history_item_ids=history_item_ids,
        graph=graph,
    )

    assert scores.shape == (2,)
    assert torch.allclose(scores, torch.tensor([0.7, 0.9]))


def test_batch_i2i_scores_2d_candidates() -> None:
    graph = {
        1: (
            I2INeighbor(item_id=2, score=0.7),
            I2INeighbor(item_id=3, score=0.5),
        ),
    }

    candidate_item_ids = torch.tensor([[2, 3, 99]])
    history_item_ids = torch.tensor([[0, 1, 0]])

    scores = batch_i2i_scores(
        candidate_item_ids=candidate_item_ids,
        history_item_ids=history_item_ids,
        graph=graph,
    )

    assert scores.shape == (1, 3)
    assert torch.allclose(scores, torch.tensor([[0.7, 0.5, 0.0]]))


def test_batch_i2i_scores_empty_or_padded_history_returns_zero() -> None:
    graph = {
        1: (I2INeighbor(item_id=2, score=0.7),),
    }

    candidate_item_ids = torch.tensor([2])
    history_item_ids = torch.tensor([[0, 0, 0]])

    scores = batch_i2i_scores(
        candidate_item_ids=candidate_item_ids,
        history_item_ids=history_item_ids,
        graph=graph,
    )

    assert torch.allclose(scores, torch.tensor([0.0]))


def test_build_i2i_graph_finds_semantic_neighbor_for_zero_interaction_item() -> None:
    """The graph only needs item embeddings, not interactions.

    Item 99 can be a zero-interaction cold-start item, but if its semantic
    embedding is close to item 1, it still appears as an I2I neighbor.
    """

    item_ids = torch.tensor([1, 2, 99])
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.95, 0.05],
        ]
    )

    graph = build_i2i_graph(
        item_ids=item_ids,
        item_embeddings=embeddings,
        top_k=1,
    )

    assert graph[1][0].item_id == 99
    assert graph[99][0].item_id == 1