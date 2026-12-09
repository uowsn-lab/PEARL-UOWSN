"""Deterministic first-failover experiment with a persistent cloud checkpoint."""

import json
import sqlite3
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


WINDOW = 3
THRESHOLD = 10


@dataclass(frozen=True)
class Observation:
    source: str
    sequence: int
    timestamp: int
    value: float


@dataclass(frozen=True)
class Alert:
    source: str
    sequence: int
    timestamp: int

    @property
    def id(self):
        return self.source, self.sequence


@dataclass(frozen=True)
class Replay:
    missing: tuple[tuple[str, int], ...] = ()
    alerts: tuple[Alert, ...] = ()


@dataclass(frozen=True)
class Case:
    stored: int
    missing: tuple[tuple[str, int], ...]
    alerts: tuple[Alert, ...]


def event_order(record):
    return record.timestamp, record.source, record.sequence


def detect(records, history):
    """Update per-source windows in event order and yield threshold alerts."""
    windows = defaultdict(lambda: deque(maxlen=WINDOW))
    for source, tail in history.items():
        windows[source].extend(tail)
    for record in sorted(records, key=event_order):
        window = windows[record.source]
        window.append(record.value)
        if len(window) == WINDOW and sum(window) >= WINDOW * THRESHOLD:
            yield Alert(record.source, record.sequence, record.timestamp)


class Cloud:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous = FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoint (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                cursors TEXT NOT NULL,
                history TEXT NOT NULL,
                horizon TEXT
            );
            CREATE TABLE IF NOT EXISTS observations (
                source TEXT NOT NULL, sequence INTEGER NOT NULL,
                timestamp INTEGER NOT NULL, value REAL NOT NULL,
                PRIMARY KEY (source, sequence)
            );
            CREATE TABLE IF NOT EXISTS alerts (
                source TEXT NOT NULL, sequence INTEGER NOT NULL,
                timestamp INTEGER NOT NULL,
                PRIMARY KEY (source, sequence)
            );
        """)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def checkpoint(self, records):
        """Commit the last pre-failure detector state and its source cursors."""
        records = sorted(records, key=event_order)
        cursors = {}
        history = defaultdict(lambda: deque(maxlen=WINDOW - 1))
        for record in records:
            if record.sequence != cursors.get(record.source, 0) + 1:
                raise ValueError("checkpoint requires a contiguous prefix per source")
            cursors[record.source] = record.sequence
            history[record.source].append(record.value)
        with self.db:
            self.db.execute(
                "INSERT INTO checkpoint (id, cursors, history) VALUES (1, ?, ?)",
                (json.dumps(cursors), json.dumps({key: list(tail) for key, tail in history.items()})),
            )
            self._store(records)

    def _store(self, records):
        inserted = 0
        for record in records:
            key = record.source, record.sequence
            existing = self.db.execute(
                "SELECT timestamp, value FROM observations WHERE source = ? AND sequence = ?", key
            ).fetchone()
            payload = record.timestamp, record.value
            if existing is None:
                self.db.execute("INSERT INTO observations VALUES (?, ?, ?, ?)", (*key, *payload))
                inserted += 1
            elif existing != payload:
                raise ValueError(f"conflicting observation {key}")
        return inserted

    def receive(self, records):
        """Acknowledge the batch only after commit, counting newly stored records."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            state = self.db.execute("SELECT horizon FROM checkpoint").fetchone()
            if state is not None and state[0] is not None and isinstance(json.loads(state[0]), list):
                raise ValueError("sealed recovery batches must use recover_prefix")
            inserted = self._store(records)
        return inserted

    def _recovery_state(self, horizon):
        self.db.execute("BEGIN IMMEDIATE")
        state = self.db.execute("SELECT cursors, history, horizon FROM checkpoint").fetchone()
        if state is None:
            raise ValueError("replay requires a checkpoint")
        if state[2] is None:
            self.db.execute("UPDATE checkpoint SET horizon = ?", (json.dumps(horizon),))
        elif horizon != json.loads(state[2]):
            raise ValueError("retries must use the same recovery horizon")
        return (*map(json.loads, state[:2]), state[2] is None)

    def _source_records(self, source, first, last):
        rows = self.db.execute(
            "SELECT sequence, timestamp, value FROM observations "
            "WHERE source = ? AND sequence BETWEEN ? AND ?",
            (source, first, last),
        )
        return {seq: Observation(source, seq, ts, value) for seq, ts, value in rows}

    def _store_alerts(self, alerts):
        published = []
        for alert in alerts:
            inserted = self.db.execute(
                "INSERT INTO alerts VALUES (?, ?, ?) ON CONFLICT (source, sequence) DO NOTHING",
                (*alert.id, alert.timestamp),
            )
            if inserted.rowcount:
                published.append(alert)
        return tuple(published)

    def committed_alerts(self):
        """Read durable alerts even if the gateway failed before observing its reply."""
        rows = self.db.execute(
            "SELECT source, sequence, timestamp FROM alerts ORDER BY timestamp, source, sequence"
        )
        return tuple(Alert(*row) for row in rows)

    def recover_prefix(self, manifest, records):
        """Commit a sealed recovery batch and its first certified alert atomically.

        Missing contains at most the first gap. Alerts contains only a newly
        committed alert. Retries with the same seal never insert that alert twice.
        """
        horizon = [[event.timestamp, event.source, event.sequence] for event in manifest.events]
        with self.db:
            cursors, history, new_horizon = self._recovery_state(horizon)
            limits = cursors.copy()
            for event in manifest.events:
                if event.sequence != limits.get(event.source, 0) + 1:
                    raise ValueError("manifest does not continue checkpoint sequences")
                limits[event.source] = event.sequence
            if new_horizon and manifest.events and cursors:
                cutoff = max(
                    event_order(self._source_records(source, seq, seq)[seq])
                    for source, seq in cursors.items()
                )
                if tuple(horizon[0]) <= cutoff:
                    raise ValueError("manifest contains events at or before the checkpoint")

            def validated_batch():
                for record in records:
                    manifest.validate_observation(record)
                    yield record

            self._store(validated_batch())
            observations = (
                record for source, last in limits.items()
                for record in self._source_records(source, cursors.get(source, 0) + 1, last).values()
            )
            result = manifest.replay(observations, history)
            missing = (result.next_event.key,) if result.next_event else ()
            alerts = self._store_alerts((result.first_alert,)) if result.first_alert else ()
            return Replay(missing, alerts)

    def replay(self, horizon):
        """Recover one fixed horizon identified by inclusive per-source sequences."""
        with self.db:
            cursors, history, _ = self._recovery_state(horizon)

            records = []
            missing = []
            for source, last in sorted(horizon.items()):
                first = cursors.get(source, 0) + 1
                by_sequence = self._source_records(source, first, last)
                records.extend(by_sequence.values())
                missing.extend((source, seq) for seq in range(first, last + 1)
                               if seq not in by_sequence)
            if missing:
                return Replay(missing=tuple(missing))

            return Replay(alerts=self._store_alerts(detect(records, history)))


def run_experiment():
    before_failure = (
        Observation("east", 1, 1, 8), Observation("deep", 1, 1, 6),
        Observation("east", 2, 2, 10), Observation("deep", 2, 2, 9),
    )
    buffered = (
        Observation("east", 3, 3, 12), Observation("deep", 3, 4, 15),
        Observation("east", 4, 5, 0),
    )
    horizon = {"east": 4, "deep": 3}
    reference = next(alert for alert in detect(before_failure + buffered, {})
                     if alert.timestamp > 2)
    reverse_delivery = buffered[::-1]
    cases = {}
    with TemporaryDirectory() as directory:
        for name, delivery in (
            ("complete", reverse_delivery),
            ("missing", reverse_delivery[:-1]),
            ("duplicate", reverse_delivery + buffered),
        ):
            path = Path(directory) / f"{name}.db"
            with Cloud(path) as primary_cloud:
                primary_cloud.checkpoint(before_failure)
            # After the primary gateway fails, the backup uses the same cloud store.
            with Cloud(path) as backup_cloud:
                stored = backup_cloud.receive(delivery)
                replay = backup_cloud.replay(horizon)
                cases[name] = Case(stored, replay.missing, replay.alerts)
    return reference, cases


def main():
    reference, cases = run_experiment()
    print(f"Uninterrupted first alert: {reference}")
    for name, case in cases.items():
        first = case.alerts[0] if case.alerts else None
        print(f"{name:9} stored={case.stored} missing={case.missing} "
              f"alerts={len(case.alerts)} first={first} matches={first == reference}")


if __name__ == "__main__":
    main()
