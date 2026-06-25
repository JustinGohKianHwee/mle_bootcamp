"""Placeholder metric tests (Day 8).

The metrics are intentionally unimplemented for now; these tests document that fact and
will be REPLACED with real expected-value tests (hand-computed + sklearn cross-checks)
when you implement them on Day 8.
"""

import pytest

from bootcamp.metrics import auc, calibration, ndcg, recall


@pytest.mark.parametrize(
    "fn, args",
    [
        (auc.auc, ([0, 1], [0.1, 0.9])),
        (auc.gauc, ([0, 1], [0.1, 0.9], [0, 0])),
        (ndcg.dcg_at_k, ([1, 0, 1], 3)),
        (ndcg.ndcg_at_k, ([1, 0, 1], 3)),
        (recall.recall_at_k, ([1, 2, 3], {1, 4}, 3)),
        (recall.hit_at_k, ([1, 2, 3], {1, 4}, 3)),
        (calibration.reliability_bins, ([0, 1], [0.2, 0.8])),
        (calibration.expected_calibration_error, ([0, 1], [0.2, 0.8])),
    ],
)
def test_metric_is_placeholder(fn, args):
    # TODO(Day 8): replace each of these with a real correctness test.
    with pytest.raises(NotImplementedError):
        fn(*args)
