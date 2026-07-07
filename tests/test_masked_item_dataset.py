import pytest
import torch

from bootcamp.data.sequence_dataset import MaskedItemDataset


def test_masked_item_dataset_shapes_and_dtypes() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4]],
        num_items=10,
        max_seq_len=6,
        mask_prob=0.5,
        seed=123,
    )

    row = dataset[0]

    assert set(row.keys()) == {"input_ids", "labels", "attention_mask"}

    assert row["input_ids"].shape == (6,)
    assert row["labels"].shape == (6,)
    assert row["attention_mask"].shape == (6,)

    assert row["input_ids"].dtype == torch.long
    assert row["labels"].dtype == torch.long
    assert row["attention_mask"].dtype == torch.long


def test_masked_item_dataset_left_pads_short_sequences() -> None:
    dataset = MaskedItemDataset(
        [[1, 2]],
        num_items=10,
        max_seq_len=5,
        mask_prob=1.0,
        seed=123,
    )

    row = dataset[0]

    mask_token_id = 11

    assert row["attention_mask"].tolist() == [0, 0, 0, 1, 1]
    assert row["input_ids"].tolist() == [0, 0, 0, mask_token_id, mask_token_id]
    assert row["labels"].tolist() == [-100, -100, -100, 1, 2]


def test_masked_item_dataset_truncates_to_most_recent_items() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4, 5, 6]],
        num_items=10,
        max_seq_len=4,
        mask_prob=1.0,
        seed=123,
    )

    row = dataset[0]

    mask_token_id = 11

    assert row["attention_mask"].tolist() == [1, 1, 1, 1]
    assert row["input_ids"].tolist() == [
        mask_token_id,
        mask_token_id,
        mask_token_id,
        mask_token_id,
    ]

    # Most recent 4 items from [1, 2, 3, 4, 5, 6]
    assert row["labels"].tolist() == [3, 4, 5, 6]


def test_masked_item_dataset_never_masks_pad_positions() -> None:
    dataset = MaskedItemDataset(
        [[1, 2]],
        num_items=10,
        max_seq_len=5,
        mask_prob=1.0,
        seed=123,
    )

    row = dataset[0]

    input_ids = row["input_ids"]
    labels = row["labels"]
    attention_mask = row["attention_mask"]

    pad_positions = attention_mask == 0

    assert torch.equal(input_ids[pad_positions], torch.tensor([0, 0, 0]))
    assert torch.equal(labels[pad_positions], torch.tensor([-100, -100, -100]))


def test_all_real_positions_masked_when_mask_prob_one() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3]],
        num_items=10,
        max_seq_len=3,
        mask_prob=1.0,
        seed=123,
    )

    row = dataset[0]

    mask_token_id = 11

    assert row["input_ids"].tolist() == [mask_token_id, mask_token_id, mask_token_id]
    assert row["labels"].tolist() == [1, 2, 3]
    assert row["attention_mask"].tolist() == [1, 1, 1]


def test_dataset_guarantees_at_least_one_masked_position() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4]],
        num_items=10,
        max_seq_len=4,
        mask_prob=0.01,
        seed=999,
    )

    row = dataset[0]

    supervised_positions = row["labels"] != -100

    assert bool(supervised_positions.any())
    assert bool((row["input_ids"][supervised_positions] == 11).all())


def test_masked_positions_have_original_labels() -> None:
    dataset = MaskedItemDataset(
        [[4, 5, 6]],
        num_items=10,
        max_seq_len=3,
        mask_prob=1.0,
        seed=123,
    )

    row = dataset[0]

    assert row["input_ids"].tolist() == [11, 11, 11]
    assert row["labels"].tolist() == [4, 5, 6]


def test_unmasked_positions_have_ignore_index() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4, 5]],
        num_items=10,
        max_seq_len=5,
        mask_prob=0.2,
        seed=123,
    )

    row = dataset[0]

    input_ids = row["input_ids"]
    labels = row["labels"]

    unmasked_positions = input_ids != 11

    assert bool((labels[unmasked_positions] == -100).all())


def test_supervised_positions_are_exactly_mask_tokens() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4, 5]],
        num_items=10,
        max_seq_len=5,
        mask_prob=0.4,
        seed=123,
    )

    row = dataset[0]

    input_ids = row["input_ids"]
    labels = row["labels"]

    supervised_positions = labels != -100

    assert bool(supervised_positions.any())
    assert bool((input_ids[supervised_positions] == 11).all())


def test_dataset_is_deterministic_per_index() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        num_items=10,
        max_seq_len=4,
        mask_prob=0.5,
        seed=999,
    )

    first = dataset[0]
    second = dataset[0]

    assert torch.equal(first["input_ids"], second["input_ids"])
    assert torch.equal(first["labels"], second["labels"])
    assert torch.equal(first["attention_mask"], second["attention_mask"])


def test_different_indices_can_have_different_masks() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3, 4], [1, 2, 3, 4]],
        num_items=10,
        max_seq_len=4,
        mask_prob=0.5,
        seed=123,
    )

    first = dataset[0]
    second = dataset[1]

    # This checks the seed includes idx. It is possible but very unlikely for these to match.
    # If this ever flakes, remove this test rather than changing the dataset semantics.
    assert not torch.equal(first["input_ids"], second["input_ids"])


def test_custom_mask_token_id() -> None:
    dataset = MaskedItemDataset(
        [[1, 2, 3]],
        num_items=10,
        max_seq_len=3,
        mask_prob=1.0,
        mask_token_id=99,
        seed=123,
    )

    row = dataset[0]

    assert row["input_ids"].tolist() == [99, 99, 99]
    assert row["labels"].tolist() == [1, 2, 3]


def test_rejects_empty_sequence() -> None:
    with pytest.raises(ValueError, match="empty"):
        MaskedItemDataset(
            [[]],
            num_items=10,
            max_seq_len=4,
        )


def test_rejects_pad_in_raw_sequence() -> None:
    with pytest.raises(ValueError, match="Do not include PAD"):
        MaskedItemDataset(
            [[1, 0, 2]],
            num_items=10,
            max_seq_len=4,
        )


def test_rejects_item_id_above_num_items() -> None:
    with pytest.raises(ValueError, match="expected IDs"):
        MaskedItemDataset(
            [[1, 2, 11]],
            num_items=10,
            max_seq_len=4,
        )


def test_rejects_invalid_mask_prob_zero() -> None:
    with pytest.raises(ValueError, match="mask_prob"):
        MaskedItemDataset(
            [[1, 2, 3]],
            num_items=10,
            max_seq_len=4,
            mask_prob=0.0,
        )


def test_rejects_mask_token_inside_item_range() -> None:
    with pytest.raises(ValueError, match="mask_token_id"):
        MaskedItemDataset(
            [[1, 2, 3]],
            num_items=10,
            max_seq_len=4,
            mask_token_id=5,
        )


def test_rejects_ignore_index_colliding_with_real_item_id() -> None:
    with pytest.raises(ValueError, match="ignore_index"):
        MaskedItemDataset(
            [[1, 2, 3]],
            num_items=10,
            max_seq_len=4,
            ignore_index=2,
        )