"""Item-to-item graph utilities for Day 15.

The graph is built from item embeddings, usually synthetic multimodal fused
features for this toy day.

Core idea:
    item embedding similarity gives cold-start candidates a path into retrieval
    even when interaction count is low.

This graph is deterministic:
    higher cosine similarity first, then lower item_id first.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from bootcamp.features.multimodal_items import l2_normalize


@dataclass(frozen=True)
class I2INeighbor:
    item_id: int
    score: float


I2IGraph = dict[int, tuple[I2INeighbor, ...]]


def _as_1d_long_tensor(values: Sequence[int] | Tensor, *, name: str) -> Tensor:
    tensor = torch.as_tensor(values, dtype=torch.long)
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {tuple(tensor.shape)}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    return tensor


def build_i2i_graph(
    *,
    item_ids: Sequence[int] | Tensor,
    item_embeddings: Tensor,
    top_k: int,
    min_score: float = -1.0,
    pad_item_id: int = 0,
) -> I2IGraph:
    """Build a deterministic top-k cosine-similarity I2I graph.

    Args:
        item_ids: (N,) item IDs corresponding to rows of item_embeddings.
        item_embeddings: (N, D) item vectors.
        top_k: number of neighbors per item.
        min_score: optional cosine threshold.
        pad_item_id: ignored if present.

    Returns:
        dict[item_id] -> tuple[I2INeighbor, ...]

    Notes:
        This is O(N^2), which is fine for the toy bootcamp.
        Production would use ANN / vector search.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    item_ids_t = _as_1d_long_tensor(item_ids, name="item_ids")

    if item_embeddings.ndim != 2:
        raise ValueError(f"item_embeddings must be 2D, got {tuple(item_embeddings.shape)}")
    if item_embeddings.shape[0] != item_ids_t.numel():
        raise ValueError(
            "item_embeddings first dimension must match item_ids length: "
            f"{item_embeddings.shape[0]} != {item_ids_t.numel()}"
        )

    embeddings = l2_normalize(item_embeddings.float())
    similarity = embeddings @ embeddings.T

    graph: I2IGraph = {}

    for i, source_id_t in enumerate(item_ids_t):
        source_id = int(source_id_t.item())
        if source_id == pad_item_id:
            continue

        neighbors: list[I2INeighbor] = []

        for j, target_id_t in enumerate(item_ids_t):
            target_id = int(target_id_t.item())

            if i == j or target_id == pad_item_id:
                continue

            score = float(similarity[i, j].item())
            if score >= min_score:
                neighbors.append(I2INeighbor(item_id=target_id, score=score))

        neighbors.sort(key=lambda n: (-n.score, n.item_id))
        graph[source_id] = tuple(neighbors[:top_k])

    return graph


def i2i_score_from_history(
    *,
    candidate_item_id: int,
    history_item_ids: Sequence[int],
    graph: Mapping[int, Sequence[I2INeighbor]],
    pad_item_id: int = 0,
    bidirectional: bool = True,
) -> float:
    """Return max I2I similarity between candidate and user's history.

    Args:
        candidate_item_id: candidate item being scored.
        history_item_ids: user's historical item IDs.
        graph: item-to-item graph.
        pad_item_id: ignored in history.
        bidirectional: if True, check both h -> candidate and candidate -> h.
            This helps because top-k I2I graphs are directed after truncation.

    Returns:
        max similarity score, or 0.0 if no relation is found.
    """

    if candidate_item_id == pad_item_id:
        return 0.0

    best = 0.0
    history = [int(x) for x in history_item_ids if int(x) != pad_item_id]

    for history_item_id in history:
        for neighbor in graph.get(history_item_id, ()):
            if neighbor.item_id == candidate_item_id:
                best = max(best, float(neighbor.score))

    if bidirectional:
        for neighbor in graph.get(candidate_item_id, ()):
            if neighbor.item_id in history:
                best = max(best, float(neighbor.score))

    return best


def batch_i2i_scores(
    *,
    candidate_item_ids: Tensor,
    history_item_ids: Tensor,
    graph: Mapping[int, Sequence[I2INeighbor]],
    pad_item_id: int = 0,
    bidirectional: bool = True,
) -> Tensor:
    """Batch version of i2i_score_from_history.

    Supports:
        candidate_item_ids: (B,)
        history_item_ids:   (B, T)
        returns:            (B,)

    Or:
        candidate_item_ids: (B, K)
        history_item_ids:   (B, T)
        returns:            (B, K)
    """

    if history_item_ids.ndim != 2:
        raise ValueError(f"history_item_ids must be 2D, got {tuple(history_item_ids.shape)}")

    if candidate_item_ids.ndim not in (1, 2):
        raise ValueError(
            f"candidate_item_ids must be 1D or 2D, got {tuple(candidate_item_ids.shape)}"
        )

    batch_size = history_item_ids.shape[0]

    if candidate_item_ids.ndim == 1:
        if candidate_item_ids.shape[0] != batch_size:
            raise ValueError("candidate_item_ids and history_item_ids batch size mismatch")

        scores = [
            i2i_score_from_history(
                candidate_item_id=int(candidate_item_ids[b].item()),
                history_item_ids=[int(x) for x in history_item_ids[b].tolist()],
                graph=graph,
                pad_item_id=pad_item_id,
                bidirectional=bidirectional,
            )
            for b in range(batch_size)
        ]
        return torch.tensor(scores, dtype=torch.float32, device=candidate_item_ids.device)

    if candidate_item_ids.shape[0] != batch_size:
        raise ValueError("candidate_item_ids and history_item_ids batch size mismatch")

    all_scores: list[list[float]] = []
    for b in range(batch_size):
        row_scores = []
        history = [int(x) for x in history_item_ids[b].tolist()]
        for k in range(candidate_item_ids.shape[1]):
            row_scores.append(
                i2i_score_from_history(
                    candidate_item_id=int(candidate_item_ids[b, k].item()),
                    history_item_ids=history,
                    graph=graph,
                    pad_item_id=pad_item_id,
                    bidirectional=bidirectional,
                )
            )
        all_scores.append(row_scores)

    return torch.tensor(all_scores, dtype=torch.float32, device=candidate_item_ids.device)