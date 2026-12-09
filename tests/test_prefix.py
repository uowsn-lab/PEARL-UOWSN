from itertools import combinations
import unittest

from auv_recovery.prefix import Event, SealedManifest
from auv_recovery.replay import Alert, Observation, detect


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.history = {"east": (8, 10), "deep": (9, 9)}
        self.observations = (
            Observation("east", 3, 4, 12),
            Observation("deep", 3, 4, 12),
            Observation("east", 4, 5, 0),
            Observation("deep", 4, 6, 0),
        )
        self.manifest = SealedManifest(
            Event.from_observation(record) for record in self.observations
        )

    def test_earlier_tied_event_missing_blocks_first_alert(self):
        prefix = self.manifest.replay([self.observations[0]], self.history)
        self.assertEqual(prefix.next_event, Event(4, "deep", 3))
        self.assertIsNone(prefix.first_alert)

    def test_later_gap_allows_first_alert(self):
        record = self.observations[1]
        prefix = self.manifest.replay([record, record], self.history)
        self.assertEqual(prefix.next_event, Event(4, "east", 3))
        self.assertEqual(prefix.first_alert, Alert("deep", 3, 4))
        self.assertEqual(prefix.count, 1)

    def test_every_delivery_subset_agrees_with_uninterrupted_reference(self):
        reference = next(detect(self.observations, self.history))
        for count in range(len(self.observations) + 1):
            for delivered in combinations(self.observations, count):
                with self.subTest(delivered=delivered):
                    prefix = self.manifest.replay(reversed(delivered), self.history)
                    self.assertEqual(prefix.first_alert, reference if self.observations[1]
                                     in delivered else None)

    def test_manifest_rejects_an_internal_sequence_gap(self):
        with self.assertRaises(ValueError):
            SealedManifest([Event(2, "east", 3), Event(3, "east", 5)])

    def test_replay_rejects_a_timestamp_that_disagrees_with_manifest(self):
        with self.assertRaises(ValueError):
            self.manifest.replay([Observation("east", 3, 3, 12)], self.history)
