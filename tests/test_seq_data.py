import pytest
from bootcamp.data.sequence_dataset import NextItemDataset

def test_next_item_dataset_left_pads_short_session():
    dataset = NextItemDataset([[10, 20, 30, 40]], max_len=5)

    item = dataset[0]

    assert item["input_ids"].tolist() == [0, 0, 10, 20, 30]
    assert item["target_ids"].tolist() == [0, 0, 20, 30, 40]
    assert item["attention_mask"].tolist() == [False, False, True, True, True]

def test_next_item_dataset_truncates_long_session_to_recent_items():
    dataset = NextItemDataset([[1, 2, 3, 4, 5, 6, 7]], max_len=4)

    item = dataset[0]

    assert item["input_ids"].tolist() == [3, 4, 5, 6]
    assert item["target_ids"].tolist() == [4, 5, 6, 7]
    assert item["attention_mask"].tolist() == [True, True, True, True]