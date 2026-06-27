from collections import Counter
from .events import Event


def recommend_popular(
    train_sequences: dict[str, list[Event]],
    k: int
) -> list[str]:
    """
    Recommend top-k globally most frequent item_ids from training data.
    """
    item_counts = Counter(
        event.item_id for event_list in train_sequences.values() for event in event_list
    )
    top_k = [item_id for item_id, count in item_counts.most_common(k)]

    return top_k


def recommend_user_recent(
    user_train_sequence: list[Event],
    k: int
) -> list[str]:
    """
    Recommend up to k most recent unique item_ids from this user's history.
    Most recent first.
    """
    seen_items = set()
    recent_items = []

    for event in reversed(user_train_sequence):
        if event.item_id not in seen_items:
            seen_items.add(event.item_id)
            recent_items.append(event.item_id)
        if len(recent_items) == k:
            break
    return recent_items