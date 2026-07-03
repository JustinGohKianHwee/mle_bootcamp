"""Calibration metrics for probability predictions.

Day 8 manual implementation.

Calibration asks whether predicted probabilities match observed frequencies.
Example: among examples predicted around 0.30, do roughly 30% actually have label 1?
"""

from __future__ import annotations

from collections.abc import Sequence


def calibration_bins(
    labels: Sequence[int],
    probabilities: Sequence[float],
    n_bins: int = 10,
) -> list[dict[str, float]]:
    """Compute reliability/calibration bins.

    Args:
        labels: Binary labels, each 0 or 1.
        probabilities: Predicted probabilities in [0, 1].
        n_bins: Number of equal-width bins over [0, 1].

    Returns:
        List of non-empty bin records. Each record has:
        - "bin_lower"
        - "bin_upper"
        - "count"
        - "mean_predicted"
        - "empirical_rate"

    Raises:
        ValueError: If inputs are invalid.
    """
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have the same length")

    if len(labels) == 0:
        raise ValueError("labels and probabilities must be non-empty")

    if n_bins <= 0:
        raise ValueError("n_bins must be positive")

    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary: 0 or 1")

    if any(prob < 0.0 or prob > 1.0 for prob in probabilities):
        raise ValueError("probabilities must be in [0, 1]")

    bins: list[dict[str, list[float] | list[int]]] = [
        {"labels": [], "probabilities": []} for _ in range(n_bins)
    ]

    for label, probability in zip(labels, probabilities):
        bin_index = min(int(probability * n_bins), n_bins - 1)
        bins[bin_index]["labels"].append(label)
        bins[bin_index]["probabilities"].append(probability)

    results: list[dict[str, float]] = []

    for bin_index, bucket in enumerate(bins):
        bucket_labels = bucket["labels"]
        bucket_probabilities = bucket["probabilities"]

        count = len(bucket_labels)

        if count == 0:
            continue

        mean_predicted = sum(bucket_probabilities) / count
        empirical_rate = sum(bucket_labels) / count

        results.append(
            {
                "bin_lower": bin_index / n_bins,
                "bin_upper": (bin_index + 1) / n_bins,
                "count": float(count),
                "mean_predicted": mean_predicted,
                "empirical_rate": empirical_rate,
            }
        )

    return results


def expected_calibration_error(
    labels: Sequence[int],
    probabilities: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error.

    ECE = sum over bins:
        (bin_count / total_count) * abs(empirical_rate - mean_predicted)

    Args:
        labels: Binary labels, each 0 or 1.
        probabilities: Predicted probabilities in [0, 1].
        n_bins: Number of equal-width bins over [0, 1].

    Returns:
        Expected calibration error.

    Raises:
        ValueError: If inputs are invalid.
    """
    bins = calibration_bins(labels, probabilities, n_bins=n_bins)

    total_count = len(labels)
    ece = 0.0

    for bucket in bins:
        weight = bucket["count"] / total_count
        gap = abs(bucket["empirical_rate"] - bucket["mean_predicted"])
        ece += weight * gap

    return ece