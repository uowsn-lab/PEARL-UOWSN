"""Same-host IPC fault injection with separate cloud and gateway processes."""

import argparse
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import sqlite3
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from auv_recovery.prefix import Event, SealedManifest
from auv_recovery.replay import Cloud, Observation, detect


MODES = ("before-upload", "after-commit", "early-gap")
CHECKPOINT = (Observation("east", 1, 1, 8), Observation("east", 2, 2, 10))
BACKLOG = (Observation("deep", 1, 3, 5), Observation("east", 3, 4, 12),
           Observation("east", 4, 5, 0))
MANIFEST = SealedManifest(Event.from_observation(record) for record in BACKLOG)


@dataclass(frozen=True)
class Trial:
    mode: str
    repeat: int
    reference_ns: int
    failover_ns: int
    recovery_ns: int
    backup_cloud_ns: int
    backup_calls: int
    backup_new_alerts: int
    durable_alerts: int
    correct: bool


def cloud_worker(path):
    with Cloud(path) as cloud:
        cloud.checkpoint(CHECKPOINT)
        print("ready", flush=True)
        for line in sys.stdin:
            records = tuple(Observation(**row) for row in json.loads(line))
            started = perf_counter_ns()
            replay = cloud.recover_prefix(MANIFEST, records)
            commit_ns = perf_counter_ns() - started
            reply = {"commit_ns": commit_ns, "missing": replay.missing,
                     "new_alerts": [asdict(alert) for alert in replay.alerts],
                     "durable": [asdict(alert) for alert in cloud.committed_alerts()]}
            print(json.dumps(reply), flush=True)


def gateway_worker():
    print("ready", flush=True)
    for line in sys.stdin:
        command = json.loads(line)
        if command["exit"] == "before":
            os._exit(71)
        print(json.dumps(command["records"]), flush=True)
        response = sys.stdin.readline()
        if not response:
            raise RuntimeError("missing cloud reply")
        if command["exit"] == "after":
            os._exit(72)
        print(response.rstrip("\n"), flush=True)


@contextmanager
def worker(role, *arguments):
    with subprocess.Popen([sys.executable, "-B", "-m", __spec__.name, role,
                           *(str(item) for item in arguments)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)


def dispatch(gateway, records, exit_when=None):
    message = {"records": [asdict(record) for record in records], "exit": exit_when}
    gateway.stdin.write(json.dumps(message) + "\n")
    gateway.stdin.flush()


def read_message(process):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"worker stopped without a reply ({process.poll()})")
    return line


def relay(gateway, cloud):
    """Forward messages over standard I/O pipes without interpreting payloads."""
    cloud.stdin.write(read_message(gateway))
    cloud.stdin.flush()
    gateway.stdin.write(read_message(cloud))
    gateway.stdin.flush()


def request(gateway, cloud, records):
    dispatch(gateway, records)
    relay(gateway, cloud)
    return json.loads(read_message(gateway))


def run_trial(directory, mode, repeat):
    if mode not in MODES:
        raise ValueError(f"unknown fault mode {mode}")
    reference = [asdict(next(alert for alert in detect(CHECKPOINT + BACKLOG, {})
                             if alert.timestamp > CHECKPOINT[-1].timestamp))]
    with ExitStack() as stack:
        normal_cloud = stack.enter_context(worker("cloud", directory / f"{mode}-{repeat}-normal.db"))
        normal = stack.enter_context(worker("gateway"))
        if any(read_message(process).strip() != "ready" for process in (normal_cloud, normal)):
            raise RuntimeError("reference gateway failed to start")
        started = perf_counter_ns()
        normal_reply = request(normal, normal_cloud, BACKLOG)
        reference_ns = perf_counter_ns() - started
        if normal_reply["durable"] != reference or normal_reply["new_alerts"] != reference:
            raise AssertionError("uninterrupted process reference differs from detector")

        cloud = stack.enter_context(worker("cloud", directory / f"{mode}-{repeat}-fault.db"))
        primary = stack.enter_context(worker("gateway"))
        backup = stack.enter_context(worker("gateway"))
        if any(read_message(process).strip() != "ready" for process in (cloud, primary, backup)):
            raise RuntimeError("fault scenario gateway failed to start")

        fault = perf_counter_ns()
        drop = "after" if mode == "after-commit" else "before"
        dispatch(primary, BACKLOG, drop)
        if drop == "after":
            relay(primary, cloud)
        if primary.wait(timeout=7) != (72 if drop == "after" else 71):
            raise RuntimeError("primary missed the requested fault boundary")
        failover_ns = perf_counter_ns() - fault
        if mode == "early-gap":
            blocked = request(backup, cloud, BACKLOG[1:])
            if blocked["durable"] or blocked["new_alerts"] or blocked["missing"] != [["deep", 1]]:
                raise AssertionError("missing earlier observation should block publication")
            reply = request(backup, cloud, BACKLOG[:1])
            backup_cloud_ns = blocked["commit_ns"] + reply["commit_ns"]
            calls = 2
        else:
            reply = request(backup, cloud, BACKLOG)
            backup_cloud_ns = reply["commit_ns"]
            calls = 1
        recovery_ns = perf_counter_ns() - fault
        expected_new = [] if drop == "after" else reference
        correct = (reply["durable"] == reference and reply["new_alerts"] == expected_new
                   and not reply["missing"])
        if not correct:
            raise AssertionError(f"recovery did not match the process reference for {mode}")
        return Trial(mode, repeat, reference_ns, failover_ns, recovery_ns, backup_cloud_ns,
                     calls, len(reply["new_alerts"]), len(reply["durable"]), correct)


def summarize(rows):
    return {
        mode: {
            "trials": len(group), "correct": sum(row.correct for row in group),
            "median_reference_ms": median(row.reference_ns for row in group) / 1e6,
            "median_failover_ms": median(row.failover_ns for row in group) / 1e6,
            "median_recovery_ms": median(row.recovery_ns for row in group) / 1e6,
            "median_backup_cloud_ms": median(row.backup_cloud_ns for row in group) / 1e6,
        }
        for mode in MODES if (group := [row for row in rows if row.mode == mode])
    }


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "cloud":
        cloud_worker(Path(sys.argv[2]))
        return
    if sys.argv[1:] == ["gateway"]:
        gateway_worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        rows = [run_trial(Path(temporary), mode, repeat)
                for repeat in range(args.repeats) for mode in MODES]
    with (args.output / "trials.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    report = {"platform": platform.platform(), "python": sys.version.split()[0],
              "sqlite": sqlite3.sqlite_version, "transport": "same-host standard I/O pipes",
              "modes": summarize(rows)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(report["modes"], indent=2))


if __name__ == "__main__":
    main()
