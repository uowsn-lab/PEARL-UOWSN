"""Slotted directed LED links with retained record copies and half-duplex nodes."""

from collections import deque
from dataclasses import dataclass
from math import floor, isfinite

from auv_recovery.optical import channel_gain


@dataclass(frozen=True)
class LinkBudget:
    transmit_w: float
    sensitivity_w: float
    modulation_bps: float
    payload_efficiency: float
    header_bytes: int

    def __post_init__(self):
        if not all(isfinite(value) and value > 0 for value in
                   (self.transmit_w, self.sensitivity_w, self.modulation_bps)):
            raise ValueError("power, sensitivity and modulation rate must be finite and positive")
        if not 0 < self.payload_efficiency <= 1:
            raise ValueError("payload efficiency must lie in (0, 1]")
        if not isinstance(self.header_bytes, int) or self.header_bytes < 0:
            raise ValueError("header size must be a nonnegative integer")

    def byte_capacity(self, source, target, attenuation, duration):
        return self.capacity_from_gain(channel_gain(source, target, attenuation), duration)

    def capacity_from_gain(self, gain, duration):
        if not isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive")
        power = self.transmit_w * gain
        if power < self.sensitivity_w:
            return 0
        return floor(self.modulation_bps * self.payload_efficiency * duration / 8)


@dataclass(frozen=True)
class StoredRecord:
    key: tuple[str, int]
    origin: str
    payload_bytes: int
    created_at: float
    expires_at: float = float("inf")

    def __post_init__(self):
        if (not isinstance(self.payload_bytes, int) or self.payload_bytes <= 0
                or not isfinite(self.created_at)
                or not self.expires_at > self.created_at):
            raise ValueError("record length or availability interval is invalid")


@dataclass(frozen=True)
class Transfer:
    source: str
    target: str
    keys: tuple[tuple[str, int], ...]
    wire_bytes: int
    finished_at: float


class OpticalNetwork:
    """Ideal scheduled MAC over measured or synthetic fixed-rate optical links.

    Topology uses current heads and availability only. Relay forwarding retains
    copies, uses shortest-hop distances to any active gateway, and prioritizes
    records in the caller's input order. A forced AUV contact reserves both
    endpoints for the whole slot, including slots carrying zero records.
    """

    def __init__(self, heads, gateways, records, budget, *, attenuation):
        self.heads = dict(heads)
        self.gateways = frozenset(gateways)
        records = tuple(records)
        self.records = {record.key: record for record in records}
        if ("auv" in heads or not self.gateways <= heads.keys()
                or len(self.records) != len(records)
                or any(record.origin not in heads for record in records)):
            raise ValueError("invalid gateways, duplicate records or missing source")
        if not isfinite(attenuation) or attenuation < 0:
            raise ValueError("attenuation must be finite and nonnegative")
        self.budget, self.attenuation = budget, attenuation
        self.caches = {name: set() for name in (*heads, "auv")}
        self.delivered = {}
        self.injected = set()
        self.time = float("-inf")
        self._fixed_gains = {(source, target): channel_gain(tx, rx, attenuation)
                             for source, tx in self.heads.items() for target, rx in self.heads.items()
                             if source != target}

    def __deepcopy__(self, memo):
        # Heads, record descriptors and link budget are immutable dataclasses.
        # Search branches copy containers and mutable execution state only.
        duplicate = object.__new__(type(self))
        memo[id(self)] = duplicate
        duplicate.heads = self.heads.copy()
        duplicate.gateways = self.gateways
        duplicate.records = self.records.copy()
        duplicate.budget = self.budget
        duplicate.attenuation = self.attenuation
        duplicate.caches = {node: cache.copy() for node, cache in self.caches.items()}
        duplicate.delivered = self.delivered.copy()
        duplicate.injected = self.injected.copy()
        duplicate.time = self.time
        duplicate._fixed_gains = self._fixed_gains.copy()
        return duplicate

    def step(self, start, duration, *, disabled=frozenset(), blocked=frozenset(),
             occluded=frozenset(), mobile_head=None, contact=None):
        if not isfinite(start) or not isfinite(duration) or duration <= 0 or start < self.time:
            raise ValueError("slots must be finite, positive, and nonoverlapping")
        heads = self.heads | ({"auv": mobile_head} if mobile_head is not None else {})
        if not set(disabled) | set(blocked) <= heads.keys():
            raise ValueError("unknown unavailable node")
        if contact is not None and (len(contact) != 2 or contact[0] == contact[1]
                                    or any(node not in heads for node in contact)):
            raise ValueError("contact requires two distinct known optical heads")
        finished = start + duration
        for record in self.records.values():
            if record.key not in self.injected and record.created_at <= start:
                self.caches[record.origin].add(record.key)
                self.injected.add(record.key)
        for cache in self.caches.values():
            cache.intersection_update(key for key in tuple(cache)
                                      if self.records[key].expires_at > start)
        snapshot = {name: frozenset(cache) for name, cache in self.caches.items()}
        inactive = set(disabled) | set(blocked)
        active_gateways = self.gateways - inactive
        for gateway in active_gateways:
            for key in snapshot[gateway]:
                self.delivered.setdefault(key, start)

        capacities = {}
        for source, tx in heads.items():
            for target, rx in heads.items():
                if source == target or source in inactive or target in inactive or (source, target) in occluded:
                    continue
                if source == "auv" or target == "auv":
                    gain = channel_gain(tx, rx, self.attenuation)
                else:
                    gain = self._fixed_gains[source, target]
                capacity = self.budget.capacity_from_gain(gain, duration)
                if capacity:
                    capacities[source, target] = capacity
        distance = dict.fromkeys(sorted(active_gateways), 0)
        queue = deque(distance)
        while queue:
            target = queue.popleft()
            for source, destination in capacities:
                if destination == target and source != "auv" and target != "auv" and source not in distance:
                    distance[source] = distance[target] + 1
                    queue.append(source)

        transfers = []
        busy = set(inactive)

        def transfer(source, target):
            capacity = capacities.get((source, target), 0)
            selected, used = [], 0
            for key, record in self.records.items():
                if (key not in snapshot[source] or key in snapshot[target]
                        or key in self.delivered or record.expires_at < finished):
                    continue
                size = record.payload_bytes + self.budget.header_bytes
                if used + size <= capacity:
                    selected.append(key)
                    used += size
            if selected:
                transfers.append(Transfer(source, target, tuple(selected), used, finished))
                self.caches[target].update(selected)
                if target in active_gateways:
                    for key in selected:
                        self.delivered.setdefault(key, finished)
            busy.update((source, target))

        if contact is not None:
            if not set(contact) & busy:
                transfer(*contact)
            else:
                busy.update(contact)
        for key in self.records:
            if key in self.delivered:
                continue
            holders = sorted((node for node in distance if key in snapshot[node]),
                             key=lambda node: (distance[node], node))
            for source in holders:
                if source in busy:
                    continue
                targets = sorted(target for left, target in capacities if left == source
                                 and target not in busy and target != "auv"
                                 and distance.get(target) == distance[source] - 1
                                 and key not in snapshot[target])
                if targets:
                    transfer(source, targets[0])
                    break
        self.time = finished
        return tuple(transfers)
