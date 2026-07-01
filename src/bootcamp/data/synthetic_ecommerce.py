"""Synthetic e-commerce data generator (Days 4–9).

Generates fully synthetic users, items, and interaction events with controllable signal
(popularity skew, per-user preference consistency, category/brand affinity, price
sensitivity) so models can learn something real and metrics actually move.

SAFETY: This module fabricates data from RNGs only. It must never read real datasets,
production logs, or any confidential source.

See docs/recsys_architecture.md for the entity/event model.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass

# Action vocabulary used to derive CTR/CVR/GMV labels.
ACTIONS = ("impression", "click", "add_to_cart", "purchase")


@dataclass
class EcommerceConfig:
    n_users: int = 1_000
    n_items: int = 5_000
    n_categories: int = 50
    n_brands: int = 200
    n_price_buckets: int = 10
    avg_events_per_user: int = 30
    popularity_skew: float = 1.0  # higher → longer tail
    seed: int = 42

@dataclass(frozen=True)
class User:
    user_id: int
    preferred_category: int
    preferred_brand: int
    price_sensitivity: float


@dataclass(frozen=True)
class Item:
    item_id: int
    category_id: int
    brand_id: int
    price_bucket: int
    popularity: float


@dataclass(frozen=True)
class Interaction:
    user_id: int
    item_id: int
    action: str
    timestamp: int


@dataclass(frozen=True)
class EcommerceData:
    users: list[User]
    items: list[Item]
    interactions: list[Interaction]


def generate_users(config: EcommerceConfig) -> list[User]:
    if config.n_users <= 0:
        raise ValueError("n_users must be positive")
    if config.n_categories <= 0:
        raise ValueError("n_categories must be positive")
    if config.n_brands <= 0:
        raise ValueError("n_brands must be positive")
    rng = random.Random(config.seed + 1)

    user_list: list[User] = []

    for i in range(config.n_users):
        user_list.append(
            User(
                user_id=i,
                preferred_category=rng.randrange(config.n_categories),
                preferred_brand=rng.randrange(config.n_brands),
                price_sensitivity=rng.random(),  # float in [0.0, 1.0)
            )
        )

    return user_list


def generate_items(config: EcommerceConfig) -> list[Item]:
    if config.n_items <= 0:
        raise ValueError("n_items must be positive")
    if config.n_categories <= 0:
        raise ValueError("n_categories must be positive")
    if config.n_brands <= 0:
        raise ValueError("n_brands must be positive")
    if config.n_price_buckets <= 0:
        raise ValueError("n_price_buckets must be positive")
    if config.popularity_skew < 0:
        raise ValueError("popularity_skew must be non-negative")
    rng = random.Random(config.seed + 2)

    item_list: list[Item] = []

    for i in range(config.n_items):
        item_id = i + 1
        item_list.append(
            Item(
                item_id=item_id,
                category_id=(item_id - 1) % config.n_categories,
                brand_id = rng.randrange(config.n_brands),
                price_bucket = rng.randrange(config.n_price_buckets),
                popularity=1.0 / (item_id ** config.popularity_skew),
            )
        )

    return item_list


def score_user_item(user: User, item: Item) -> float:
    score = 0.0
    if item.category_id == user.preferred_category:
        score += 2.0
    if item.brand_id == user.preferred_brand:
        score += 1.0
    score += 0.1 * item.popularity
    score -= user.price_sensitivity * item.price_bucket
    return score


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def sample_action(score: float, rng: random.Random) -> str:
    """Sample an action from a relevance score.

    Higher score means stronger user intent:
    impression < click < add_to_cart < purchase
    """

    # Convert score into probabilities.
    p_click = sigmoid(score - 1.0)
    p_cart = sigmoid(score - 2.0)
    p_purchase = sigmoid(score - 3.0)

    # Make stronger actions rarer.
    p_cart *= 0.5
    p_purchase *= 0.25

    r = rng.random()

    if r < p_purchase:
        return "purchase"
    elif r < p_purchase + p_cart:
        return "add_to_cart"
    elif r < p_purchase + p_cart + p_click:
        return "click"
    else:
        return "impression"


def generate_interactions(
    users: list[User],
    items: list[Item],
    config: EcommerceConfig,
) -> list[Interaction]:
    if not users:
        raise ValueError("users must not be empty")
    if not items:
        raise ValueError("items must not be empty")
    if config.avg_events_per_user <= 0:
        raise ValueError("avg_events_per_user must be positive")
    rng = random.Random(config.seed + 3)
    interactions = []
    timestamp = 0

    for user in users:
        num_events = rng.randint(
            max(2, config.avg_events_per_user // 2),
            config.avg_events_per_user * 2,
        )

        for _ in range(num_events):
            item = sample_item_for_user(user, items, rng)

            score = score_user_item(user, item)
            action = sample_action(score, rng)

            interactions.append(
                Interaction(
                    user_id=user.user_id,
                    item_id=item.item_id,
                    action=action,
                    timestamp=timestamp,
                )
            )

            timestamp += 1

    return interactions

def sample_item_for_user(
    user: User,
    items: list[Item],
    rng: random.Random,
    preferred_category_prob: float = 0.8,
) -> Item:
    """Sample an item for a user.

    Most of the time, pick from the user's preferred category.
    Sometimes, pick a random item for exploration/noise.
    """

    if rng.random() < preferred_category_prob:
        preferred_items = [
            item for item in items
            if item.category_id == user.preferred_category
        ]

        if preferred_items:
            return rng.choice(preferred_items)

    return rng.choice(items)

def generate(config: EcommerceConfig) -> EcommerceData:
    users = generate_users(config)
    items = generate_items(config)
    interactions = generate_interactions(users, items, config)

    return EcommerceData(
        users=users,
        items=items,
        interactions=interactions,
    )


def build_user_sequences(
    interactions: list[Interaction],
    action_filter: set[str] | None = None,
) -> dict[int, list[int]]:
    """Build per-user item-id sequences sorted by timestamp.

    Args:
        interactions: List of interaction events.
        action_filter: If provided, only keep interactions whose action is in this set.

    Returns:
        Dict mapping user_id -> time-ordered list of item_ids.
    """
    user_sequences: dict[int, list[int]] = {}

    sorted_interactions = sorted(interactions, key=lambda x: x.timestamp)

    for interaction in sorted_interactions:
        if action_filter is not None and interaction.action not in action_filter:
            continue

        if interaction.user_id not in user_sequences:
            user_sequences[interaction.user_id] = []

        user_sequences[interaction.user_id].append(interaction.item_id)

    return user_sequences

def leave_one_out_split(
    sequences: dict[int, list[int]],
    min_sequence_length: int = 3,
) -> tuple[dict[int, list[int]], dict[int, int], dict[int, int]]:
    """Split each user's sequence into train history, validation target, and test target.

    For sequence [10, 20, 30, 40]:
        train = [10, 20]
        val = 30
        test = 40
    """
    if min_sequence_length < 3:
        raise ValueError("min_sequence_length must be at least 3")

    train_sequences: dict[int, list[int]] = {}
    val_targets: dict[int, int] = {}
    test_targets: dict[int, int] = {}

    for user_id, sequence in sequences.items():
        if len(sequence) < min_sequence_length:
            continue

        train_sequences[user_id] = sequence[:-2]
        val_targets[user_id] = sequence[-2]
        test_targets[user_id] = sequence[-1]

    return train_sequences, val_targets, test_targets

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

    Generate simple item-id sessions for quick next-item training tests.

    This is a convenience wrapper/helper. The richer Day 6 path is:
    generate() -> interactions -> build_user_sequences() -> leave_one_out_split().
    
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

    rng = random.Random(config.seed+4)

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

