from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from collections import defaultdict


EventType = Literal["view", "cart", "purchase"]


@dataclass(frozen=True)
class Event:
    user_id: str
    item_id: str
    event_type: EventType
    timestamp: datetime


def sort_events(events: list[Event]) -> list[Event]:
    """
    Return events sorted by timestamp ascending.
    """
    return sorted(events, key=lambda event: event.timestamp)
    


def build_user_sequences(events: list[Event]) -> dict[str, list[Event]]:
    """
    Group events by user_id, sorted by timestamp.
    """
    user_sequences = defaultdict(list)
    for event in events:
        user_sequences[event.user_id].append(event)
    
    for user_id, event_list in user_sequences.items():
        event_list.sort(key= lambda e: e.timestamp)
    
    return dict(user_sequences)


def leave_one_out_split(
    sequences: dict[str, list[Event]]
) -> tuple[dict[str, list[Event]], dict[str, Event]]:
    """
    For each user with at least 2 events:
    - training sequence = all except final event
    - test target = final event

    Users with fewer than 2 events should be skipped.
    """
    train_seq = {}
    test_seq ={}
    for user_id, event_list in sequences.items():
        if len(event_list) >= 2:
            train_seq[user_id] = event_list[:-1]
            test_seq[user_id] = event_list[-1]
    
    return (train_seq,test_seq)