"""Scenario-aware synthetic generator for Day 13 long-history stress tests.

The Day-13 default generator gives each user a single durable preferred category
that biases *every* timestep. That makes the recent window already contain the
full history signal, so raw-long / compressed-older variants can never beat
``recent_only``. This module adds harder scenarios where the **recent** region and
the **older** region of a user's stream carry *different* signals, so that the
LONGER-style question (is older history worth keeping?) actually has teeth.

Key design (deterministic, pure-Python, synthetic only):

Each user gets two category traits:

    long_term_cat  L  -- durable, revealed only in the OLDER part of the stream
    recent_cat     R  -- session intent, revealed only in the RECENT tail

``R`` is assigned so it is **not** a function of ``L`` (users are grouped so that
many different ``L`` share the same ``R``). This matters: if ``R`` determined
``L``, a recent-only model could invert the mapping and cheat. With the grouped
assignment, a model must actually *see* older history to recover ``L``.

Stream layout per user (length ``events_per_user`` = E):

    older region:  timesteps 1 .. E - recent_phase_len      (biased toward L)
    recent region: last ``recent_phase_len`` timesteps       (biased toward R)

The label for a candidate event is a probabilistic function of the *candidate
item's category* vs the scenario-relevant target(s). Positive context ->
mostly click/add_to_cart/purchase; negative context -> mostly impression (same
weights as the original generator, so ``durable_preference`` reproduces it).

Scenarios
---------
durable_preference
    R = L, single durable signal everywhere. Recent window already reveals it.
    Expected winner: recent_only (baseline; reproduces the easy setup).

older_preference_matters
    Label depends on L. Recent tail is biased to a *different* category R, so the
    recent window hides L; older history reveals it.
    Expected winner: compressed_old_plus_recent (and raw-long if it reaches back
    far enough); recent_only should lose.

recent_intent_shift
    Label depends on R (current session intent). Older history is stale L.
    Expected winner: recent_only; dragging in older L should not help / can hurt.

mixed_long_short
    Label depends on L OR R. Needs both long-term affinity and recent intent.
    Expected winner: raw-long or compressed (see both); recent_only only partial.

sparse_recent
    Label depends on L, but the recent tail is pure noise (no category bias) --
    weak/sparse recent signal. Older history holds the clear durable preference.
    Expected winner: compressed_old_plus_recent recovers L cheaply; recent_only
    should lose.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from bootcamp.data.rich_sequence_dataset import DEFAULT_POSITIVE_ACTIONS


SCENARIOS: tuple[str, ...] = (
    "durable_preference",
    "older_preference_matters",
    "recent_intent_shift",
    "mixed_long_short",
    "sparse_recent",
)

# Scenarios whose positive label is driven by the durable long-term category L.
_LONG_TERM_LABEL = frozenset(
    {"durable_preference", "older_preference_matters", "sparse_recent"}
)


@dataclass(frozen=True)
class SyntheticItem:
    item_id: int
    category_id: int
    brand_id: int
    price_bucket_id: int


@dataclass(frozen=True)
class SyntheticInteraction:
    user_id: int
    item_id: int
    action: str
    timestamp: int


def make_items_by_id(
    *,
    num_items: int,
    num_categories: int,
    num_brands: int,
    num_price_buckets: int,
) -> dict[int, SyntheticItem]:
    """Deterministic item catalog. Category/brand/price cycle over item_id."""
    return {
        item_id: SyntheticItem(
            item_id=item_id,
            category_id=((item_id - 1) % num_categories) + 1,
            brand_id=((item_id - 1) % num_brands) + 1,
            price_bucket_id=((item_id - 1) % num_price_buckets) + 1,
        )
        for item_id in range(1, num_items + 1)
    }


def items_in_category(
    items_by_id: dict[int, SyntheticItem],
    category_id: int,
) -> list[int]:
    return [
        item.item_id
        for item in items_by_id.values()
        if item.category_id == category_id
    ]


def user_categories(user_id: int, num_categories: int, scenario: str) -> tuple[int, int]:
    """Return (long_term_cat L, recent_cat R) for a user.

    L cycles per user with period ``num_categories``. R is grouped so that many
    users sharing an R have different L (R must not determine L). For
    ``durable_preference``, R == L.
    """
    long_term_cat = ((user_id - 1) % num_categories) + 1

    if scenario == "durable_preference":
        return long_term_cat, long_term_cat

    group = (user_id - 1) // num_categories
    recent_cat = (group % num_categories) + 1
    if recent_cat == long_term_cat:
        recent_cat = (recent_cat % num_categories) + 1

    return long_term_cat, recent_cat


def _assign_action(rng: random.Random, positive_context: bool) -> str:
    """Sample an action. Same weights as the original Day-13 generator."""
    if positive_context:
        return rng.choices(
            ["click", "add_to_cart", "purchase", "impression"],
            weights=[0.45, 0.20, 0.15, 0.20],
            k=1,
        )[0]
    return rng.choices(
        ["impression", "click"],
        weights=[0.85, 0.15],
        k=1,
    )[0]


def generate_scenario_interactions(
    *,
    scenario: str,
    num_users: int,
    events_per_user: int,
    items_by_id: dict[int, SyntheticItem],
    num_categories: int,
    seed: int,
    recent_phase_len: int | None = None,
    pref_bias: float = 0.65,
    positive_actions: frozenset[str] = DEFAULT_POSITIVE_ACTIONS,
) -> list[SyntheticInteraction]:
    """Generate a scenario-specific synthetic CTR-style interaction log.

    Args:
        scenario: one of ``SCENARIOS``.
        recent_phase_len: number of trailing timesteps that form the "recent"
            (R-biased / noisy) region. Ignored for ``durable_preference``.
            Defaults to ``events_per_user`` (i.e. single phase) for durable, and
            to ``max(1, events_per_user // 4)`` otherwise. Must satisfy
            ``0 < recent_phase_len < events_per_user`` for non-durable scenarios
            so that both an older and a recent region exist.
        pref_bias: probability a biased timestep draws from its target category.

    Returns:
        Time-ordered (per user) list of SyntheticInteraction.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from {SCENARIOS}.")
    if events_per_user <= 1:
        raise ValueError("events_per_user must be greater than 1.")
    if not 0.0 <= pref_bias <= 1.0:
        raise ValueError("pref_bias must be in [0, 1].")

    if scenario == "durable_preference":
        recent_phase_len = events_per_user  # single phase; L everywhere
    else:
        if recent_phase_len is None:
            recent_phase_len = max(1, events_per_user // 4)
        if not 0 < recent_phase_len < events_per_user:
            raise ValueError(
                "recent_phase_len must satisfy 0 < recent_phase_len < events_per_user "
                f"for scenario {scenario!r}; got {recent_phase_len}."
            )

    rng = random.Random(seed)
    all_item_ids = sorted(items_by_id)
    items_by_category = {
        cat: items_in_category(items_by_id, cat)
        for cat in range(1, num_categories + 1)
    }

    recent_phase_start = events_per_user - recent_phase_len + 1

    interactions: list[SyntheticInteraction] = []

    for user_id in range(1, num_users + 1):
        long_term_cat, recent_cat = user_categories(user_id, num_categories, scenario)

        for t in range(1, events_per_user + 1):
            in_recent_phase = t >= recent_phase_start

            # Which category biases *history composition* at this timestep.
            # bias_cat is None -> draw uniformly at random (pure noise).
            if scenario == "durable_preference":
                bias_cat: int | None = long_term_cat
            elif scenario == "sparse_recent":
                bias_cat = None if in_recent_phase else long_term_cat
            else:  # older_preference_matters / recent_intent_shift / mixed_long_short
                bias_cat = recent_cat if in_recent_phase else long_term_cat

            if bias_cat is not None and rng.random() < pref_bias:
                item_id = rng.choice(items_by_category[bias_cat])
            else:
                item_id = rng.choice(all_item_ids)

            candidate_cat = items_by_id[item_id].category_id

            # Which category match makes this a positive-context event (the label).
            if scenario in _LONG_TERM_LABEL:
                positive_context = candidate_cat == long_term_cat
            elif scenario == "recent_intent_shift":
                positive_context = candidate_cat == recent_cat
            else:  # mixed_long_short
                positive_context = candidate_cat in (long_term_cat, recent_cat)

            action = _assign_action(rng, positive_context)

            interactions.append(
                SyntheticInteraction(
                    user_id=user_id,
                    item_id=item_id,
                    action=action,
                    timestamp=t,
                )
            )

    return interactions


def expected_winner(scenario: str) -> str:
    """Human-readable note on which variant *should* win each scenario."""
    return {
        "durable_preference": "recent_only (recent window already reveals L=R)",
        "older_preference_matters": "compressed / raw-long (older reveals L; recent hides it)",
        "recent_intent_shift": "recent_only (label is recent R; older L is stale)",
        "mixed_long_short": "raw-long / compressed (need both L and R)",
        "sparse_recent": "compressed (recovers L cheaply; recent is noise)",
    }[scenario]
