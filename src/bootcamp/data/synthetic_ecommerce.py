"""Synthetic e-commerce data generator (Days 4–9).

Generates fully synthetic users, items, and interaction events with controllable signal
(popularity skew, per-user preference consistency, category/brand affinity, price
sensitivity) so models can learn something real and metrics actually move.

SAFETY: This module fabricates data from RNGs only. It must never read real datasets,
production logs, or any confidential source.

See docs/recsys_architecture.md for the entity/event model.
"""

from __future__ import annotations

from dataclasses import dataclass

# Action vocabulary used to derive CTR/CVR/GMV labels.
ACTIONS = ("impression", "click", "add_to_cart", "purchase")


@dataclass
class EcommerceConfig:
    """Knobs for the synthetic generator.

    TODO(Day 4): flesh out and use these.
    """

    n_users: int = 1_000
    n_items: int = 5_000
    n_categories: int = 50
    n_brands: int = 200
    n_price_buckets: int = 10
    avg_events_per_user: int = 30
    popularity_skew: float = 1.0  # higher → longer tail
    seed: int = 42


def generate(config: EcommerceConfig):
    """Generate synthetic users, items, and events.

    Returns (planned): a small bundle of tables/arrays:
        users, items (with category/brand/price_bucket), events (user, item, action, ts).

    TODO(Day 4): implement. Start simple (uniform), then add popularity skew and
    per-user preference vectors so click/purchase labels carry signal.
    """
    raise NotImplementedError("TODO(Day 4): implement synthetic e-commerce generation")
