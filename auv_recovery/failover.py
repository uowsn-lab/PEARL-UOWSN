"""Independent protected checkpoints and simulated standby commit timelines."""

from dataclasses import dataclass
from contextlib import closing
from math import isfinite
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from auv_recovery.replay import Alert, Cloud, Observation


def replicate_checkpoint(primary, destination):
    """Publish a committed SQLite snapshot without overwriting an existing file.

    Backup uses an independent database. A hard-link publication exposes only
    the completed file and rejects racing writers. This is same-host snapshot
    transfer, not a network replication protocol or a power-loss guarantee.
    """
    if primary.db.in_transaction:
        raise ValueError("checkpoint transfer requires a committed transaction")
    if primary.db.execute("SELECT COUNT(*) FROM checkpoint").fetchone()[0] != 1:
        raise ValueError("checkpoint transfer requires a detector checkpoint")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        pending = Path(directory) / "snapshot.db"
        with closing(sqlite3.connect(pending)) as replica:
            primary.db.backup(replica)
            if replica.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("replicated checkpoint failed integrity check")
        os.link(pending, destination)


@dataclass(frozen=True)
class Arrival:
    time: float
    observation: Observation

    def __post_init__(self):
        if not isfinite(self.time):
            raise ValueError("arrival time must be finite")


@dataclass(frozen=True)
class Recovery:
    first_alert: Alert | None
    rto: float | None
    on_time: bool
    missing_at_deadline: int
    prefix_at_deadline: int


def commit_batches(timed_items, *, ready_at, commit_delay, receive_until):
    """Yield serial commit completion times and queued items without their values."""
    if not all(isfinite(value) for value in (ready_at, commit_delay, receive_until)) or commit_delay < 0:
        raise ValueError("commit scheduling requires finite times and nonnegative delay")
    items = tuple(timed_items)
    if any(not isfinite(time) for time, item in items):
        raise ValueError("arrival times must be finite")
    pending = sorted(((time, item) for time, item in items if time <= receive_until), key=lambda row: row[0])
    index, finished = 0, ready_at
    while index < len(pending):
        started = max(finished, pending[index][0])
        batch = []
        while index < len(pending) and pending[index][0] <= started:
            batch.append(pending[index][1])
            index += 1
        finished = started + commit_delay
        yield finished, tuple(batch)


def recover_timeline(checkpoint, manifest, arrivals, *, fault_at, takeover_delay,
                     commit_delay, deadline):
    """Replay queued arrivals after standby readiness with serialized commits.

    Arrival.time is a wall-clock simulation time, independent of event time.
    Deadline is an elapsed budget since fault_at. Collection may overlap
    takeover. All arrivals at or before readiness form the first batch. Later
    arrivals queued during a commit form the next batch. RTO is first-alert
    durable completion, even if it finishes after the declared deadline.
    Missing counts uncommitted manifest records at that deadline, not permanent
    loss. This model starts from checkpoint records alone.
    """
    parameters = (fault_at, takeover_delay, commit_delay, deadline)
    if not all(isfinite(value) for value in parameters):
        raise ValueError("timeline parameters must be finite")
    if min(takeover_delay, commit_delay) < 0 or deadline <= 0:
        raise ValueError("delays must be nonnegative and deadline positive")
    stop = fault_at + deadline
    pending = sorted(arrivals, key=lambda arrival: arrival.time)
    # Validate even observations that arrive after the evaluation cutoff.
    manifest.index_observations(arrival.observation for arrival in pending)
    available = set()
    first_alert, rto = None, None
    with Cloud(":memory:") as cloud:
        cloud.checkpoint(checkpoint)
        cloud.recover_prefix(manifest, ())
        schedule = commit_batches(((arrival.time, arrival.observation) for arrival in pending),
                                  ready_at=fault_at + takeover_delay,
                                  commit_delay=commit_delay, receive_until=stop)
        for finished, batch in schedule:
            cloud.recover_prefix(manifest, batch)
            if finished <= stop:
                available.update((record.source, record.sequence) for record in batch)
            durable = cloud.committed_alerts()
            if first_alert is None and durable:
                first_alert = durable[0]
                rto = finished - fault_at
    return Recovery(first_alert, rto, rto is not None and rto <= deadline,
                    len(manifest.events) - len(available), manifest.prefix_length(available))
