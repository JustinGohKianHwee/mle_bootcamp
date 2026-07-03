import torch
import torch.nn.functional as F
import pytest

from bootcamp.models.two_tower import TwoTowerRetrieval


def test_encode_shapes():
    model = TwoTowerRetrieval(num_users=10, num_items=20, embedding_dim=8)

    user_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    item_ids = torch.tensor([4, 5, 6], dtype=torch.long)

    assert model.encode_users(user_ids).shape == (3, 8)
    assert model.encode_items(item_ids).shape == (3, 8)


def test_forward_shape():
    model = TwoTowerRetrieval(num_users=10, num_items=20, embedding_dim=8)

    user_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    item_ids = torch.tensor([4, 5, 6], dtype=torch.long)

    scores = model(user_ids, item_ids)

    assert scores.shape == (3,)


def test_full_logits_shape():
    model = TwoTowerRetrieval(num_users=10, num_items=20, embedding_dim=8)

    user_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    item_ids = torch.tensor([4, 5, 6], dtype=torch.long)

    logits = model.full_logits(user_ids, item_ids)

    assert logits.shape == (3, 3)


def test_score_all_items_shape():
    model = TwoTowerRetrieval(num_users=10, num_items=20, embedding_dim=8)

    user_ids = torch.tensor([1, 2, 3], dtype=torch.long)

    scores = model.score_all_items(user_ids)

    assert scores.shape == (3, 20)


def test_forward_matches_manual_dot_product():
    model = TwoTowerRetrieval(num_users=3, num_items=4, embedding_dim=2)

    with torch.no_grad():
        model.user_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],
                [1.0, 2.0],
                [3.0, 4.0],
            ])
        )
        model.item_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],
                [5.0, 6.0],
                [7.0, 8.0],
                [9.0, 10.0],
            ])
        )

    user_ids = torch.tensor([1, 2], dtype=torch.long)
    item_ids = torch.tensor([1, 3], dtype=torch.long)

    scores = model(user_ids, item_ids)

    expected = torch.tensor([
        1.0 * 5.0 + 2.0 * 6.0,
        3.0 * 9.0 + 4.0 * 10.0,
    ])

    assert torch.allclose(scores, expected)


def test_full_logits_matches_manual_matrix():
    model = TwoTowerRetrieval(num_users=3, num_items=4, embedding_dim=2)

    with torch.no_grad():
        model.user_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],
                [1.0, 2.0],
                [3.0, 4.0],
            ])
        )
        model.item_embedding.weight.copy_(
            torch.tensor([
                [0.0, 0.0],
                [5.0, 6.0],
                [7.0, 8.0],
                [9.0, 10.0],
            ])
        )

    user_ids = torch.tensor([1, 2], dtype=torch.long)
    item_ids = torch.tensor([1, 3], dtype=torch.long)

    logits = model.full_logits(user_ids, item_ids)

    expected = torch.tensor([
        [1.0 * 5.0 + 2.0 * 6.0, 1.0 * 9.0 + 2.0 * 10.0],
        [3.0 * 5.0 + 4.0 * 6.0, 3.0 * 9.0 + 4.0 * 10.0],
    ])

    assert torch.allclose(logits, expected)


def test_in_batch_loss_is_finite():
    model = TwoTowerRetrieval(num_users=10, num_items=20, embedding_dim=8)

    user_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    item_ids = torch.tensor([5, 6, 7, 8], dtype=torch.long)

    logits = model.full_logits(user_ids, item_ids)
    labels = torch.arange(logits.shape[0], device=logits.device)

    loss = F.cross_entropy(logits, labels)

    assert torch.isfinite(loss)


def test_one_optimizer_step_changes_parameters():
    model = TwoTowerRetrieval(num_users=10, num_items=20, embedding_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    user_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    item_ids = torch.tensor([5, 6, 7, 8], dtype=torch.long)

    before = model.user_embedding.weight.detach().clone()

    logits = model.full_logits(user_ids, item_ids)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = F.cross_entropy(logits, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    after = model.user_embedding.weight.detach()

    assert not torch.allclose(before, after)