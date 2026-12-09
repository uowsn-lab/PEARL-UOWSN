"""Value-free recovery manifest and first-alert certification."""

from dataclasses import dataclass
from itertools import takewhile

from auv_recovery.replay import Alert, detect


@dataclass(frozen=True, order=True)
class Event:
    timestamp: int
    source: str
    sequence: int

    @property
    def key(self):
        return self.source, self.sequence

    @classmethod
    def from_observation(cls, record):
        return cls(record.timestamp, record.source, record.sequence)


@dataclass(frozen=True)
class Prefix:
    count: int
    next_event: Event | None
    first_alert: Alert | None


class SealedManifest:
    """The complete ordered post-checkpoint event metadata for a fixed horizon.

    The caller establishes completeness and consistency with the checkpoint.
    The planner can use these metadata without seeing observation values.
    """

    def __init__(self, events):
        self.events = tuple(sorted(events))
        self._by_key = {}
        last_sequence = {}
        for event in self.events:
            previous = last_sequence.get(event.source, event.sequence - 1)
            if event.sequence != previous + 1:
                raise ValueError(f"noncontiguous sequence in manifest for {event.source}")
            last_sequence[event.source] = event.sequence
            self._by_key[event.key] = event

    def prefix_length(self, available_keys):
        """Count the events strictly before the first unavailable event."""
        return sum(1 for _ in takewhile(lambda event: event.key in available_keys, self.events))

    def validate_observation(self, observation):
        event = Event.from_observation(observation)
        if event != self._by_key.get(event.key):
            raise ValueError(f"observation disagrees with manifest: {event.key}")
        return event.key

    def index_observations(self, observations):
        """Validate timestamps and deduplicate identical observation keys."""
        records = {}
        for observation in observations:
            key = self.validate_observation(observation)
            if records.setdefault(key, observation) != observation:
                raise ValueError(f"conflicting observation {key}")
        return records

    def replay(self, observations, history):
        """Evaluate only the certified prefix from the checkpoint's window tails."""
        records = self.index_observations(observations)
        length = self.prefix_length(records)
        next_event = self.events[length] if length < len(self.events) else None
        available = (records[event.key] for event in self.events[:length])
        return Prefix(length, next_event, next(detect(available, history), None))
