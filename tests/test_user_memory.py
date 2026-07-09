"""Tests for Day 14 user memory modules."""

from __future__ import annotations

import pytest
import torch

from bootcamp.models.user_memory import CandidateMemoryRead


def test_candidate_memory_read_output_shapes() -> None:
    reader = CandidateMemoryRead(dim=8)

    batch_size = 4
    num_slots = 5
    dim = 8

    candidate_emb = torch.randn(batch_size, dim)
    memory_slots = torch.randn(batch_size, num_slots, dim)
    memory_mask = torch.ones(batch_size, num_slots, dtype=torch.bool)

    memory_repr, attn_weights = reader(
        candidate_emb=candidate_emb,
        memory_slots=memory_slots,
        memory_mask=memory_mask,
    )

    assert memory_repr.shape == (batch_size, dim)
    assert attn_weights.shape == (batch_size, num_slots)
    assert torch.isfinite(memory_repr).all()
    assert torch.isfinite(attn_weights).all()


def test_attention_weights_sum_to_one_for_users_with_memory() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(3, 4)
    memory_slots = torch.randn(3, 6, 4)
    memory_mask = torch.tensor(
        [
            [True, True, True, True, True, True],
            [True, False, True, False, True, False],
            [False, False, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    _, attn_weights = reader(candidate_emb, memory_slots, memory_mask)

    row_sums = attn_weights.sum(dim=1)

    assert torch.allclose(row_sums, torch.ones(3), atol=1e-6)


def test_invalid_memory_slots_receive_zero_attention() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 5, 4)
    memory_mask = torch.tensor(
        [
            [True, False, True, False, True],
            [False, True, False, True, False],
        ],
        dtype=torch.bool,
    )

    _, attn_weights = reader(candidate_emb, memory_slots, memory_mask)

    assert torch.all(attn_weights[~memory_mask] == 0.0)


def test_empty_memory_user_has_no_nans_and_zero_outputs() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 3, 4)
    memory_mask = torch.tensor(
        [
            [True, True, False],
            [False, False, False],
        ],
        dtype=torch.bool,
    )

    memory_repr, attn_weights = reader(candidate_emb, memory_slots, memory_mask)

    assert memory_repr.shape == (2, 4)
    assert attn_weights.shape == (2, 3)

    assert torch.isfinite(memory_repr).all()
    assert torch.isfinite(attn_weights).all()

    assert torch.allclose(attn_weights[1], torch.zeros(3))
    assert torch.allclose(memory_repr[1], torch.zeros(4))


def test_candidate_dependent_attention_prefers_matching_slot() -> None:
    reader = CandidateMemoryRead(dim=4)

    memory_slots = torch.tensor(
        [
            [
                [10.0, 0.0, 0.0, 0.0],
                [0.0, 10.0, 0.0, 0.0],
            ],
            [
                [10.0, 0.0, 0.0, 0.0],
                [0.0, 10.0, 0.0, 0.0],
            ],
        ]
    )
    memory_mask = torch.tensor(
        [
            [True, True],
            [True, True],
        ],
        dtype=torch.bool,
    )

    candidate_emb = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )

    _, attn_weights = reader(candidate_emb, memory_slots, memory_mask)

    assert attn_weights[0, 0] > attn_weights[0, 1]
    assert attn_weights[1, 1] > attn_weights[1, 0]


def test_memory_repr_is_weighted_sum_of_slots() -> None:
    reader = CandidateMemoryRead(dim=2)

    candidate_emb = torch.tensor([[1.0, 0.0]])
    memory_slots = torch.tensor(
        [
            [
                [2.0, 0.0],
                [0.0, 2.0],
            ]
        ]
    )
    memory_mask = torch.tensor([[True, True]], dtype=torch.bool)

    memory_repr, attn_weights = reader(candidate_emb, memory_slots, memory_mask)

    expected = torch.sum(attn_weights.unsqueeze(-1) * memory_slots, dim=1)

    assert torch.allclose(memory_repr, expected, atol=1e-6)


def test_constructor_rejects_non_positive_dim() -> None:
    with pytest.raises(ValueError, match="dim must be positive"):
        CandidateMemoryRead(dim=0)

    with pytest.raises(ValueError, match="dim must be positive"):
        CandidateMemoryRead(dim=-4)


def test_constructor_rejects_invalid_dropout() -> None:
    with pytest.raises(ValueError, match="dropout must be in"):
        CandidateMemoryRead(dim=4, dropout=-0.1)

    with pytest.raises(ValueError, match="dropout must be in"):
        CandidateMemoryRead(dim=4, dropout=1.0)


def test_forward_rejects_candidate_with_wrong_rank() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 3, 4)
    memory_slots = torch.randn(2, 5, 4)
    memory_mask = torch.ones(2, 5, dtype=torch.bool)

    with pytest.raises(ValueError, match="candidate_emb must have shape"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_memory_slots_with_wrong_rank() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 4)
    memory_mask = torch.ones(2, 5, dtype=torch.bool)

    with pytest.raises(ValueError, match="memory_slots must have shape"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_memory_mask_with_wrong_rank() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 5, 4)
    memory_mask = torch.ones(2, 5, 1, dtype=torch.bool)

    with pytest.raises(ValueError, match="memory_mask must have shape"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_candidate_dim_mismatch() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 5)
    memory_slots = torch.randn(2, 3, 4)
    memory_mask = torch.ones(2, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="candidate_emb last dim"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_memory_dim_mismatch() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 3, 5)
    memory_mask = torch.ones(2, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="memory_slots last dim"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_memory_batch_mismatch() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(3, 5, 4)
    memory_mask = torch.ones(2, 5, dtype=torch.bool)

    with pytest.raises(ValueError, match="same batch size"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_mask_batch_mismatch() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 5, 4)
    memory_mask = torch.ones(3, 5, dtype=torch.bool)

    with pytest.raises(ValueError, match="same batch size"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_mask_slot_mismatch() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 5, 4)
    memory_mask = torch.ones(2, 4, dtype=torch.bool)

    with pytest.raises(ValueError, match="same number of slots"):
        reader(candidate_emb, memory_slots, memory_mask)


def test_forward_rejects_non_bool_memory_mask() -> None:
    reader = CandidateMemoryRead(dim=4)

    candidate_emb = torch.randn(2, 4)
    memory_slots = torch.randn(2, 5, 4)
    memory_mask = torch.ones(2, 5)

    with pytest.raises(ValueError, match="memory_mask must be bool"):
        reader(candidate_emb, memory_slots, memory_mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_candidate_memory_read_works_on_cuda() -> None:
    reader = CandidateMemoryRead(dim=8).cuda()

    candidate_emb = torch.randn(4, 8, device="cuda")
    memory_slots = torch.randn(4, 6, 8, device="cuda")
    memory_mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, False, True, False, True, False],
            [False, False, False, False, False, False],
            [True, True, True, True, True, True],
        ],
        dtype=torch.bool,
        device="cuda",
    )

    memory_repr, attn_weights = reader(candidate_emb, memory_slots, memory_mask)

    assert memory_repr.device.type == "cuda"
    assert attn_weights.device.type == "cuda"
    assert torch.isfinite(memory_repr).all()
    assert torch.isfinite(attn_weights).all()

    assert torch.allclose(attn_weights[2], torch.zeros(6, device="cuda"))
    assert torch.allclose(memory_repr[2], torch.zeros(8, device="cuda"))