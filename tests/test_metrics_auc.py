import pytest

from bootcamp.metrics.auc import binary_auc


def test_binary_auc_perfect_ranking():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]

    assert binary_auc(labels, scores) == pytest.approx(1.0)


def test_binary_auc_worst_ranking():
    labels = [0, 0, 1, 1]
    scores = [0.8, 0.9, 0.1, 0.2]

    assert binary_auc(labels, scores) == pytest.approx(0.0)


def test_binary_auc_mixed_ranking():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]

    # Positive scores: 0.35, 0.8
    # Negative scores: 0.1, 0.4
    # Pair comparisons:
    # 0.35 > 0.1 yes
    # 0.35 > 0.4 no
    # 0.8  > 0.1 yes
    # 0.8  > 0.4 yes
    # AUC = 3 / 4 = 0.75
    assert binary_auc(labels, scores) == pytest.approx(0.75)


def test_binary_auc_ties_count_as_half():
    labels = [0, 1]
    scores = [0.5, 0.5]

    assert binary_auc(labels, scores) == pytest.approx(0.5)


def test_binary_auc_multiple_ties():
    labels = [0, 0, 1, 1]
    scores = [0.5, 0.5, 0.5, 0.7]

    # Positive 0.5 ties both negatives => 0.5 + 0.5
    # Positive 0.7 beats both negatives => 1 + 1
    # Total = 3 over 4 pairs
    assert binary_auc(labels, scores) == pytest.approx(0.75)


def test_binary_auc_rejects_empty_input():
    with pytest.raises(ValueError):
        binary_auc([], [])


def test_binary_auc_rejects_length_mismatch():
    with pytest.raises(ValueError):
        binary_auc([0, 1], [0.2])


def test_binary_auc_rejects_invalid_labels():
    with pytest.raises(ValueError):
        binary_auc([0, 2, 1], [0.1, 0.2, 0.3])


def test_binary_auc_rejects_all_negative():
    with pytest.raises(ValueError):
        binary_auc([0, 0, 0], [0.1, 0.2, 0.3])


def test_binary_auc_rejects_all_positive():
    with pytest.raises(ValueError):
        binary_auc([1, 1, 1], [0.1, 0.2, 0.3])


def test_grouped_auc_uniform_average():
    from bootcamp.metrics.auc import grouped_auc

    group_ids = ["u1", "u1", "u1", "u2", "u2", "u2"]
    labels = [1, 0, 0, 0, 1, 0]
    scores = [0.9, 0.2, 0.1, 0.8, 0.7, 0.1]

    # u1: positive 0.9 beats negatives 0.2 and 0.1 => AUC 1.0
    # u2: positive 0.7 beats 0.1 but loses to 0.8 => AUC 0.5
    # uniform GAUC = (1.0 + 0.5) / 2 = 0.75
    assert grouped_auc(group_ids, labels, scores, weighted=False) == pytest.approx(0.75)


def test_grouped_auc_weighted_average():
    from bootcamp.metrics.auc import grouped_auc

    group_ids = ["u1", "u1", "u1", "u2", "u2", "u2", "u2", "u2"]
    labels = [1, 0, 0, 0, 1, 0, 0, 0]
    scores = [0.9, 0.2, 0.1, 0.8, 0.7, 0.1, 0.2, 0.3]

    # u1 AUC = 1.0, group size = 3
    # u2 positive 0.7 beats 0.1, 0.2, 0.3 but loses to 0.8 => 3/4 = 0.75, group size = 5
    # weighted GAUC = (1.0 * 3 + 0.75 * 5) / 8 = 0.84375
    assert grouped_auc(group_ids, labels, scores, weighted=True) == pytest.approx(0.84375)


def test_grouped_auc_skips_invalid_groups():
    from bootcamp.metrics.auc import grouped_auc

    group_ids = ["u1", "u1", "u2", "u2", "u3", "u3"]
    labels = [1, 1, 0, 0, 1, 0]
    scores = [0.9, 0.8, 0.2, 0.1, 0.7, 0.3]

    # u1 all-positive => skipped
    # u2 all-negative => skipped
    # u3 valid: positive 0.7 beats negative 0.3 => AUC 1.0
    assert grouped_auc(group_ids, labels, scores) == pytest.approx(1.0)


def test_grouped_auc_rejects_length_mismatch():
    from bootcamp.metrics.auc import grouped_auc

    with pytest.raises(ValueError):
        grouped_auc(["u1", "u1"], [1, 0], [0.9])


def test_grouped_auc_rejects_no_valid_groups():
    from bootcamp.metrics.auc import grouped_auc

    group_ids = ["u1", "u1", "u2", "u2"]
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.8, 0.2, 0.1]

    with pytest.raises(ValueError):
        grouped_auc(group_ids, labels, scores)