"""Paired environmental replay for shore-checkpoint experiments."""
import csv
from functools import lru_cache
from hashlib import md5, sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from .observed_relay import BER_FILES, BLOCK, jitter, loss_table, read_station, warming
from .prepared_study import pose_choice
from .relay_prefix import UNKNOWN, layout
from .relay_turn_study import target_of


OUTPUT = Path(__file__).resolve().parents[1] / "output"
ROOT = OUTPUT / "shore-checkpoint"
YEARS = (2022, 2023, 2024)
BLOCKS = 26
STRIDE = 1024
COHORTS = {
    "development": (("41009", "41013"), OUTPUT / "relay-turn" / "sources", 101_000_000),
    "test": (("42002", "42040"), ROOT / "sources", 102_000_000),
}
BER_ROOT = OUTPUT / "observed-relay" / "sources"
NOAA_URL = "https://www.ndbc.noaa.gov/data/historical/stdmet/"


@lru_cache(maxsize=12)
def station_bits(path, year):
    return warming(read_station(path, year))


@lru_cache(maxsize=1)
def laboratory_ber():
    """Preserve the original archive's CSV and modulation ordering."""
    rates = []
    for name, checksum in BER_FILES.items():
        path = BER_ROOT / name
        if md5(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Unexpected BER dataset checksum for {name}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                rates.extend(float(row[key]) for key in ("64QAM", "128QAM", "256QAM"))
    if len(rates) != 54:
        raise ValueError("Expected 54 laboratory BER measurements")
    return tuple(rates)


def worlds(cohort, topology, *, repeats=4):
    """Yield (seed, year, zero-based block, layout, inputs, oracle target).

    Each block has 14 contiguous days starting January 1. The six-hour
    antecedent of the first observation lies inside that same block. Repeats
    share block weather and use distinct seeds. The final one or two days
    of the year fall outside the 26 full blocks.
    """
    if cohort == "dev":
        cohort = "development"
    if cohort not in COHORTS:
        raise ValueError("cohort must be development or test")
    if topology == "ring":
        topology = "standard"
    if topology not in ("standard", "chain", "branch"):
        raise ValueError("topology must be ring, standard, chain, or branch")
    if type(repeats) is not int or not 1 <= repeats <= STRIDE:
        raise ValueError(f"repeats must be an integer from 1 through {STRIDE}")
    stations, source_dir, base = COHORTS[cohort]
    for year_index, year in enumerate(YEARS):
        history = [station_bits(source_dir / f"{s}h{year}.txt.gz", year) for s in stations]
        for block in range(BLOCKS):
            for rep in range(repeats):
                seed = base + STRIDE * (BLOCKS * year_index + block) + rep
                poses = (layout(seed, topology, y_read_fraction=f) for f in (0, .25, .5))
                g = max(poses, key=pose_choice)
                rng = Random(seed * 100 + 92)
                start = BLOCK * block + rng.randrange(6, BLOCK - g.n + 1)
                obs = {hub: series[start:start + g.n].tolist()
                       for hub, series in zip("XY", history, strict=True)}
                losses = loss_table(rng.choice(laboratory_ber()))
                calendar = jitter(g.deadline, rng)
                noise = [rng.random() for _ in range(g.deadline)]
                yield seed, year, block, g, (obs, noise, losses, calendar), target_of(g, obs)


def source_manifest():
    files = {}
    archived_stations = [(cohort, stations, source_dir)
                         for cohort, (stations, source_dir, _) in COHORTS.items()]
    archived_stations.append(("excluded", ("42035",), ROOT / "sources"))
    for cohort, stations, source_dir in archived_stations:
        for station in stations:
            for year in YEARS:
                name = f"{station}h{year}.txt.gz"
                path = source_dir / name
                raw = read_station(path, year)
                files[name] = dict(cohort=cohort, station=station, year=year,
                                   path=path.relative_to(OUTPUT.parent).as_posix(),
                                   url=NOAA_URL + name, sha256=sha256(path.read_bytes()).hexdigest(),
                                   hours=len(raw), valid_temperature_hours=int(np.isfinite(raw).sum()),
                                   valid_change_hours=int((warming(raw) != UNKNOWN).sum()))
                if cohort == "excluded":
                    files[name]["reason"] = (
                        "Original test station 42035 had zero valid WTMP hours in 2022. "
                        "Station 42002 replaced it for all three years before scoring. "
                        "Partial gaps in included station-years remain unknown.")
    laboratory_ber()
    for name in BER_FILES:
        path = BER_ROOT / name
        files[name] = dict(cohort="both", path=path.relative_to(OUTPUT.parent).as_posix(),
                           url="https://zenodo.org/records/17256508/files/" + name,
                           sha256=sha256(path.read_bytes()).hexdigest())
    return files


if __name__ == "__main__":
    manifest = source_manifest()
    path = ROOT / "sources.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Source data differ from {path}")
        print(f"Verified {len(manifest)} files against {path}.")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Recorded {len(manifest)} files in {path}.")
