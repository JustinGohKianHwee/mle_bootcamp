"""Calibration: reliability bins and Expected Calibration Error (Day 8).

MANUAL-FIRST. Why it matters: CTR/CVR feed GMV = pCTR*pCVR*price, so absolute probability
accuracy (not just ranking) affects decisions. See docs/metrics_and_evaluation.md.
"""

from __future__ import annotations


def reliability_bins(y_true, y_prob, n_bins=10):
    """Bin predictions and return (bin_mean_pred, bin_empirical_rate, bin_count).

    TODO(Day 8): partition [0,1] into n_bins; per bin compute mean predicted prob and
    observed positive rate. Foundation for a reliability diagram.
    """
    raise NotImplementedError("TODO(Day 8): implement reliability_bins")


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE = sum_b (n_b / N) * |mean_pred_b - empirical_rate_b|.

    TODO(Day 8): implement on top of reliability_bins.
    """
    raise NotImplementedError("TODO(Day 8): implement expected_calibration_error")
