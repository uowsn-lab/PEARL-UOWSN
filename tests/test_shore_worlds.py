from collections import Counter
from itertools import islice
from random import Random
from unittest import TestCase

from auv_recovery.observed_relay import BLOCK
from auv_recovery.relay_turn_study import target_of
from auv_recovery.shore_worlds import BLOCKS, COHORTS, YEARS, station_bits, worlds


class ShoreWorldTests(TestCase):
    def test_repeats_preserve_existing_missions_in_every_block(self):
        expected = {(year, block): 4 for year in YEARS for block in range(BLOCKS)}
        base = {row[0]: row for row in worlds("development", "chain")}
        self.assertEqual(Counter((r[1], r[2]) for r in base.values()), expected)
        matched = 0
        for row in worlds("development", "chain", repeats=8):
            if row[0] in base:
                self.assertEqual(base[row[0]], row)
                matched += 1
        self.assertEqual(matched, 312)

    def test_replay_aligns_paired_stations_and_preserves_block_boundary(self):
        stations, path, _ = COHORTS["development"]
        for seed, year, block, g, inputs, target in worlds("development", "branch", repeats=1):
            start = BLOCK * block + Random(seed * 100 + 92).randrange(6, BLOCK - g.n + 1)
            self.assertGreaterEqual(start - 6, block * BLOCK)
            self.assertLessEqual(start + g.n, (block + 1) * BLOCK)
            obs, noise, losses, calendar = inputs
            for hub, station in zip("XY", stations, strict=True):
                bits = station_bits(path / f"{station}h{year}.txt.gz", year)
                self.assertEqual(obs[hub], bits[start:start + g.n].tolist())
            self.assertEqual(target, target_of(g, obs))
            self.assertEqual((len(noise), len(calendar), len(losses)), (g.deadline, g.deadline, 41))

    def test_topology_shares_exogenous_inputs(self):
        missions = [list(islice(worlds("dev", topology), 5))
                    for topology in ("chain", "ring", "branch")]
        for chain, ring, branch in zip(*missions, strict=True):
            for other in (ring, branch):
                self.assertEqual(chain[:3], other[:3])
                self.assertEqual(chain[4:], other[4:])
