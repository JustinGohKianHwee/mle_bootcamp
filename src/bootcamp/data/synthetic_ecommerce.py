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

def generate_synthetic_sessions(
    config: EcommerceConfig,
    min_len: int | None = None,
    max_len: int | None = None,
    preferred_category_prob: float = 0.8,
) -> list[list[int]]:
    """Generate synthetic item-id sessions for next-item training.

    Conventions:
    - 0 is reserved for PAD.
    - Real item IDs are 1..config.n_items.
    - Each session has a preferred category so the sequence has learnable signal.

    Returns:
        sessions: list of item-id sequences, one per synthetic user/session.
    """
    import random

    if config.n_users <= 0:
        raise ValueError("n_users must be positive")
    if config.n_items <= 0:
        raise ValueError("n_items must be positive")
    if config.n_categories <= 0:
        raise ValueError("n_categories must be positive")
    if config.n_categories > config.n_items:
        raise ValueError("n_categories cannot exceed n_items")
    if not 0.0 <= preferred_category_prob <= 1.0:
        raise ValueError("preferred_category_prob must be between 0 and 1")

    if min_len is None:
        min_len = max(2, config.avg_events_per_user // 2)
    if max_len is None:
        max_len = max(min_len, config.avg_events_per_user * 2)

    if min_len < 2:
        raise ValueError("min_len must be at least 2 for next-item prediction")
    if max_len < min_len:
        raise ValueError("max_len must be >= min_len")

    rng = random.Random(config.seed)

    # Item IDs are 1..n_items. Category assignment is deterministic.
    category_to_items: dict[int, list[int]] = {
        category_id: [] for category_id in range(config.n_categories)
    }

    for item_id in range(1, config.n_items + 1):
        category_id = (item_id - 1) % config.n_categories
        category_to_items[category_id].append(item_id)

    all_items = list(range(1, config.n_items + 1))

    sessions: list[list[int]] = []

    for _ in range(config.n_users):
        preferred_category = rng.randrange(config.n_categories)
        preferred_items = category_to_items[preferred_category]
        session_len = rng.randint(min_len, max_len)

        session: list[int] = []

        for _ in range(session_len):
            if rng.random() < preferred_category_prob:
                item_id = rng.choice(preferred_items)
            else:
                item_id = rng.choice(all_items)

            session.append(item_id)

        sessions.append(session)

    return sessions