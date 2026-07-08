"""Tests for the Day-13 scenario-aware synthetic generator.

We do not test model quality here (that is what the comparison script is for).
We test the *generator invariants* that make each scenario meaningful:

- valid schema / actions / timestamps
- durable_preference reproduces a single-phase L==R stream
- non-durable scenarios split older (L-biased) vs recent (R-biased or noisy)
- R is not a function of L (so recent-only cannot invert R->L)
- labels correlate with the intended target category
"""

from __future__ import annotations

from collections import Counter

import pytest

from bootcamp.data.long_history_scenarios import (
    SCENARIOS,
    generate_scenario_interactions,
    make_items_by_id,
    user_categories,
)
from bootcamp.data.rich_sequence_dataset import ACTION_TO_ID, DEFAULT_POSITIVE_ACTIONS


NUM_CATEGORIES = 8
NUM_BRANDS = 16
NUM_PRICE_BUCKETS = 4
NUM_ITEMS = 200


def _items():
    return make_items_by_id(
        num_items=NUM_ITEMS,
        num_categories=NUM_CATEGORIES,
        num_brands=NUM_BRANDS,
        num_price_buckets=NUM_PRICE_BUCKETS,
    )


def _gen(scenario, *, num_users=32, events_per_user=200, recent_phase_len=64, seed=13):
    return generate_scenario_interactions(
        scenario=scenario,
        num_users=num_users,
        events_per_user=events_per_user,
        items_by_id=_items(),
        num_categories=NUM_CATEGORIES,
        seed=seed,
        recent_phase_len=None if scenario == "durable_preference" else recent_phase_len,
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_schema_and_ordering(scenario) -> None:
    events = _gen(scenario)
    assert len(events) == 32 * 200

    per_user_ts: dict[int, list[int]] = {}
    for e in events:
        assert 1 <= e.item_id <= NUM_ITEMS
        assert e.action in ACTION_TO_ID
        per_user_ts.setdefault(e.user_id, []).append(e.timestamp)

    # Each user's events are emitted in strictly increasing timestamp order.
    for ts in per_user_ts.values():
        assert ts == sorted(ts)
        assert len(set(ts)) == len(ts)


def test_determinism() -> None:
    a = _gen("older_preference_matters")
    b = _gen("older_preference_matters")
    assert a == b


def test_durable_is_single_phase_l_equals_r() -> None:
    for user_id in range(1, 40):
        long_term, recent = user_categories(user_id, NUM_CATEGORIES, "durable_preference")
        assert long_term == recent


def test_recent_cat_not_determined_by_long_term() -> None:
    # Group users by recent_cat R; each group should span multiple long_term L,
    # otherwise a recent-only model could invert R -> L and cheat.
    r_to_l: dict[int, set[int]] = {}
    for user_id in range(1, 32 + 1):
        long_term, recent = user_categories(user_id, NUM_CATEGORIES, "older_preference_matters")
        assert recent != long_term
        r_to_l.setdefault(recent, set()).add(long_term)

    assert any(len(ls) > 1 for ls in r_to_l.values())


def _dominant_category(events, items_by_id) -> int:
    counter: Counter[int] = Counter()
    for e in events:
        counter[items_by_id[e.item_id].category_id] += 1
    return counter.most_common(1)[0][0]


def test_older_preference_matters_splits_older_and_recent() -> None:
    items_by_id = _items()
    events_per_user = 200
    recent_phase_len = 64
    events = _gen(
        "older_preference_matters",
        num_users=1,
        events_per_user=events_per_user,
        recent_phase_len=recent_phase_len,
    )
    long_term, recent = user_categories(1, NUM_CATEGORIES, "older_preference_matters")

    recent_start = events_per_user - recent_phase_len + 1
    older = [e for e in events if e.timestamp < recent_start]
    recent_events = [e for e in events if e.timestamp >= recent_start]

    # Older region is dominated by the durable long-term category;
    # recent region by the (different) recent-intent category.
    assert _dominant_category(older, items_by_id) == long_term
    assert _dominant_category(recent_events, items_by_id) == recent


def test_sparse_recent_tail_has_no_dominant_bias() -> None:
    # In sparse_recent the recent tail is drawn uniformly at random, so it should
    # NOT be concentrated on the long-term category the way the older region is.
    items_by_id = _items()
    events_per_user = 400
    recent_phase_len = 100
    events = _gen(
        "sparse_recent",
        num_users=1,
        events_per_user=events_per_user,
        recent_phase_len=recent_phase_len,
    )
    long_term, _ = user_categories(1, NUM_CATEGORIES, "sparse_recent")

    recent_start = events_per_user - recent_phase_len + 1
    older = [e for e in events if e.timestamp < recent_start]
    recent_events = [e for e in events if e.timestamp >= recent_start]

    def frac_long_term(evs):
        n = sum(1 for e in evs if items_by_id[e.item_id].category_id == long_term)
        return n / len(evs)

    # Older region concentrates on L; recent (noise) is near the uniform 1/C rate.
    assert frac_long_term(older) > 0.4
    assert frac_long_term(recent_events) < 0.25


def test_label_target_matches_scenario() -> None:
    # Positive-rate should be higher for candidates whose category matches the
    # scenario's label-driving category than for those that do not.
    items_by_id = _items()

    def positive_rate_by_match(scenario, target_fn):
        events = _gen(scenario)
        match_pos = match_tot = other_pos = other_tot = 0
        for e in events:
            long_term, recent = user_categories(e.user_id, NUM_CATEGORIES, scenario)
            cat = items_by_id[e.item_id].category_id
            is_pos = e.action in DEFAULT_POSITIVE_ACTIONS
            if target_fn(cat, long_term, recent):
                match_tot += 1
                match_pos += int(is_pos)
            else:
                other_tot += 1
                other_pos += int(is_pos)
        return match_pos / match_tot, other_pos / other_tot

    m, o = positive_rate_by_match(
        "older_preference_matters", lambda c, l, r: c == l
    )
    assert m > o

    m, o = positive_rate_by_match(
        "recent_intent_shift", lambda c, l, r: c == r
    )
    assert m > o

    m, o = positive_rate_by_match(
        "mixed_long_short", lambda c, l, r: c in (l, r)
    )
    assert m > o


def test_invalid_scenario_and_phase_len_rejected() -> None:
    items_by_id = _items()
    with pytest.raises(ValueError):
        generate_scenario_interactions(
            scenario="nope",
            num_users=2,
            events_per_user=10,
            items_by_id=items_by_id,
            num_categories=NUM_CATEGORIES,
            seed=1,
        )

    with pytest.raises(ValueError):
        generate_scenario_interactions(
            scenario="older_preference_matters",
            num_users=2,
            events_per_user=10,
            items_by_id=items_by_id,
            num_categories=NUM_CATEGORIES,
            seed=1,
            recent_phase_len=10,  # not < events_per_user
        )
