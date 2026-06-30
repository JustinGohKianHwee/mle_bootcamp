import pytest

from bootcamp.data.synthetic_ecommerce import (
    EcommerceConfig,
    generate_synthetic_sessions,
)


def test_generate_synthetic_sessions_returns_one_session_per_user():
    config = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    sessions = generate_synthetic_sessions(
        config,
        min_len=5,
        max_len=8,
    )

    assert len(sessions) == 10


def test_generate_synthetic_sessions_lengths_are_within_bounds():
    config = EcommerceConfig(
        n_users=20,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    sessions = generate_synthetic_sessions(
        config,
        min_len=5,
        max_len=8,
    )

    for session in sessions:
        assert 5 <= len(session) <= 8


def test_generate_synthetic_sessions_uses_valid_item_ids_only():
    config = EcommerceConfig(
        n_users=20,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    sessions = generate_synthetic_sessions(
        config,
        min_len=5,
        max_len=8,
    )

    for session in sessions:
        assert min(session) >= 1
        assert max(session) <= config.n_items
        assert 0 not in session  # 0 is reserved for PAD


def test_generate_synthetic_sessions_is_deterministic_with_same_seed():
    config_a = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=123,
    )
    config_b = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=123,
    )

    sessions_a = generate_synthetic_sessions(
        config_a,
        min_len=5,
        max_len=8,
    )
    sessions_b = generate_synthetic_sessions(
        config_b,
        min_len=5,
        max_len=8,
    )

    assert sessions_a == sessions_b


def test_generate_synthetic_sessions_changes_with_different_seed():
    config_a = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=123,
    )
    config_b = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=456,
    )

    sessions_a = generate_synthetic_sessions(
        config_a,
        min_len=5,
        max_len=8,
    )
    sessions_b = generate_synthetic_sessions(
        config_b,
        min_len=5,
        max_len=8,
    )

    assert sessions_a != sessions_b


def test_preferred_category_prob_one_keeps_each_session_in_one_category():
    config = EcommerceConfig(
        n_users=20,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    sessions = generate_synthetic_sessions(
        config,
        min_len=5,
        max_len=8,
        preferred_category_prob=1.0,
    )

    for session in sessions:
        categories = {(item_id - 1) % config.n_categories for item_id in session}
        assert len(categories) == 1


def test_preferred_category_prob_zero_still_uses_valid_items():
    config = EcommerceConfig(
        n_users=20,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    sessions = generate_synthetic_sessions(
        config,
        min_len=5,
        max_len=8,
        preferred_category_prob=0.0,
    )

    for session in sessions:
        assert min(session) >= 1
        assert max(session) <= config.n_items


def test_generate_synthetic_sessions_rejects_invalid_config():
    config = EcommerceConfig(
        n_users=10,
        n_items=5,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    with pytest.raises(ValueError, match="n_categories cannot exceed n_items"):
        generate_synthetic_sessions(
            config,
            min_len=5,
            max_len=8,
        )


def test_generate_synthetic_sessions_rejects_min_len_less_than_two():
    config = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    with pytest.raises(ValueError, match="min_len must be at least 2"):
        generate_synthetic_sessions(
            config,
            min_len=1,
            max_len=8,
        )


def test_generate_synthetic_sessions_rejects_max_len_smaller_than_min_len():
    config = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    with pytest.raises(ValueError, match="max_len must be >= min_len"):
        generate_synthetic_sessions(
            config,
            min_len=8,
            max_len=5,
        )


def test_generate_synthetic_sessions_rejects_invalid_preference_probability():
    config = EcommerceConfig(
        n_users=10,
        n_items=100,
        n_categories=10,
        avg_events_per_user=20,
        seed=42,
    )

    with pytest.raises(ValueError, match="preferred_category_prob must be between 0 and 1"):
        generate_synthetic_sessions(
            config,
            min_len=5,
            max_len=8,
            preferred_category_prob=1.5,
        )