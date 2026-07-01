from bootcamp.data import (
    EcommerceConfig,
    generate,
    build_user_sequences,
    leave_one_out_split,
    NextItemDataset,
    generate_users,
    ACTIONS,
    Interaction,
    generate_items
)

def test_generate_users_valid_ranges():
    config = EcommerceConfig(n_users=10, n_categories=3, n_brands=4)
    users = generate_users(config)

    assert len(users) == 10
    assert [u.user_id for u in users] == list(range(10))
    assert all(0 <= u.preferred_category < config.n_categories for u in users)
    assert all(0 <= u.preferred_brand < config.n_brands for u in users)
    assert all(0.0 <= u.price_sensitivity < 1.0 for u in users)

def test_generate_items_valid_ranges():
    config = EcommerceConfig(n_items=20, n_categories=4, n_brands=5, n_price_buckets=3)
    items = generate_items(config)

    assert len(items) == 20
    assert [item.item_id for item in items] == list(range(1, 21))
    assert all(item.item_id != 0 for item in items)
    assert all(0 <= item.category_id < config.n_categories for item in items)
    assert all(0 <= item.brand_id < config.n_brands for item in items)
    assert all(0 <= item.price_bucket < config.n_price_buckets for item in items)
    assert all(item.popularity > 0 for item in items)

def test_generate_is_deterministic():
    config = EcommerceConfig(
        n_users=5,
        n_items=20,
        n_categories=4,
        n_brands=3,
        n_price_buckets=5,
        avg_events_per_user=4,
        seed=123,
    )

    assert generate(config) == generate(config)

def test_interactions_valid_and_sorted():
    config = EcommerceConfig(
        n_users=5,
        n_items=20,
        n_categories=4,
        n_brands=3,
        n_price_buckets=5,
        avg_events_per_user=4,
        seed=123,
    )
    data = generate(config)

    user_ids = {user.user_id for user in data.users}
    item_ids = {item.item_id for item in data.items}
    timestamps = [event.timestamp for event in data.interactions]

    assert timestamps == sorted(timestamps)
    assert all(event.user_id in user_ids for event in data.interactions)
    assert all(event.item_id in item_ids for event in data.interactions)
    assert all(event.action in ACTIONS for event in data.interactions)

def test_build_user_sequences_sorts_by_time():
    interactions = [
        Interaction(user_id=1, item_id=30, action="click", timestamp=3),
        Interaction(user_id=1, item_id=10, action="click", timestamp=1),
        Interaction(user_id=1, item_id=20, action="impression", timestamp=2),
    ]

    sequences = build_user_sequences(
        interactions,
        action_filter={"click"},
    )

    assert sequences[1] == [10, 30]

def test_leave_one_out_split_no_leakage():
    sequences = {1: [10, 20, 30, 40]}

    train, val, test = leave_one_out_split(sequences)

    assert train[1] == [10, 20]
    assert val[1] == 30
    assert test[1] == 40
