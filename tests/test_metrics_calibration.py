import pytest

from bootcamp.metrics.calibration import calibration_bins, expected_calibration_error


def test_calibration_bins_two_bins():
    labels = [0, 0, 1, 1]
    probs = [0.1, 0.2, 0.8, 0.9]

    bins = calibration_bins(labels, probs, n_bins=2)

    assert len(bins) == 2

    low_bin = bins[0]
    high_bin = bins[1]

    assert low_bin["count"] == pytest.approx(2)
    assert low_bin["mean_predicted"] == pytest.approx(0.15)
    assert low_bin["empirical_rate"] == pytest.approx(0.0)

    assert high_bin["count"] == pytest.approx(2)
    assert high_bin["mean_predicted"] == pytest.approx(0.85)
    assert high_bin["empirical_rate"] == pytest.approx(1.0)


def test_expected_calibration_error_two_bins():
    labels = [0, 0, 1, 1]
    probs = [0.1, 0.2, 0.8, 0.9]

    # low bin:  weight 0.5, gap |0.0 - 0.15| = 0.15
    # high bin: weight 0.5, gap |1.0 - 0.85| = 0.15
    # ECE = 0.5 * 0.15 + 0.5 * 0.15 = 0.15
    assert expected_calibration_error(labels, probs, n_bins=2) == pytest.approx(0.15)


def test_perfect_calibration_ece_zero():
    labels = [0, 1, 0, 1]
    probs = [0.5, 0.5, 0.5, 0.5]

    # Single bin: mean predicted = 0.5, empirical rate = 0.5
    assert expected_calibration_error(labels, probs, n_bins=1) == pytest.approx(0.0)


def test_probability_one_goes_into_last_bin():
    labels = [1]
    probs = [1.0]

    bins = calibration_bins(labels, probs, n_bins=10)

    assert len(bins) == 1
    assert bins[0]["bin_lower"] == pytest.approx(0.9)
    assert bins[0]["bin_upper"] == pytest.approx(1.0)
    assert bins[0]["count"] == pytest.approx(1)
    assert bins[0]["mean_predicted"] == pytest.approx(1.0)
    assert bins[0]["empirical_rate"] == pytest.approx(1.0)


def test_calibration_rejects_length_mismatch():
    with pytest.raises(ValueError):
        calibration_bins([0, 1], [0.2], n_bins=10)


def test_calibration_rejects_empty_input():
    with pytest.raises(ValueError):
        calibration_bins([], [], n_bins=10)


def test_calibration_rejects_invalid_label():
    with pytest.raises(ValueError):
        calibration_bins([0, 2], [0.1, 0.9], n_bins=10)


def test_calibration_rejects_probability_below_zero():
    with pytest.raises(ValueError):
        calibration_bins([0, 1], [-0.1, 0.9], n_bins=10)


def test_calibration_rejects_probability_above_one():
    with pytest.raises(ValueError):
        calibration_bins([0, 1], [0.1, 1.1], n_bins=10)


def test_calibration_rejects_non_positive_bins():
    with pytest.raises(ValueError):
        calibration_bins([0, 1], [0.1, 0.9], n_bins=0)