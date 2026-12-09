import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from auv_recovery.prefix import Event, SealedManifest

from auv_recovery.replay import Alert, Cloud, Observation, run_experiment


class ReplayTests(unittest.TestCase):
    def test_durable_alert_remains_visible_when_gateway_dies_before_reply(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.db"
            with Cloud(path) as cloud:
                cloud.checkpoint([Observation("east", 1, 1, 8), Observation("east", 2, 2, 10)])
            gateway = """
import os
import sys
from auv_recovery.prefix import Event, SealedManifest
from auv_recovery.replay import Cloud, Observation

cloud = Cloud(sys.argv[1])
manifest = SealedManifest([Event(3, "east", 3), Event(4, "deep", 1)])
cloud.recover_prefix(manifest, [Observation("east", 3, 3, 12)])
os._exit(73)
"""
            crashed = subprocess.run([sys.executable, "-B", "-c", gateway, str(path)],
                                     capture_output=True, check=False)
            self.assertEqual(crashed.returncode, 73, crashed.stderr)
            manifest = SealedManifest([Event(3, "east", 3), Event(4, "deep", 1)])
            with Cloud(path) as cloud:
                self.assertEqual(cloud.recover_prefix(manifest, []).alerts, ())
                self.assertEqual(cloud.committed_alerts(), (Alert("east", 3, 3),))

    def test_durable_prefix_emits_before_later_gap_and_deduplicates_on_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.db"
            manifest = SealedManifest([Event(3, "east", 3), Event(4, "deep", 1)])
            record = Observation("east", 3, 3, 12)
            with Cloud(path) as cloud:
                cloud.checkpoint([Observation("east", 1, 1, 8), Observation("east", 2, 2, 10)])
                outcome = cloud.recover_prefix(manifest, [record])
                self.assertEqual(outcome.missing, (("deep", 1),))
                self.assertEqual(outcome.alerts, (Alert("east", 3, 3),))
            with Cloud(path) as cloud:
                self.assertEqual(cloud.recover_prefix(manifest, [record]).alerts, ())
                self.assertEqual(cloud.recover_prefix(
                    manifest, [Observation("deep", 1, 4, 5)]
                ).missing, ())

    def test_early_gap_blocks_durable_prefix_until_filled(self):
        with Cloud(":memory:") as cloud:
            cloud.checkpoint([Observation("east", 1, 1, 8), Observation("east", 2, 2, 10)])
            manifest = SealedManifest([Event(3, "deep", 1), Event(4, "east", 3)])
            outcome = cloud.recover_prefix(manifest, [Observation("east", 3, 4, 12)])
            self.assertEqual(outcome.missing, (("deep", 1),))
            self.assertEqual(outcome.alerts, ())
            self.assertEqual(cloud.recover_prefix(
                manifest, [Observation("deep", 1, 3, 5)]
            ).alerts, (Alert("east", 3, 4),))

    def test_prefix_rejects_changed_manifest_and_inconsistent_checkpoint_boundary(self):
        with Cloud(":memory:") as cloud:
            cloud.checkpoint([Observation("east", 1, 2, 8)])
            for invalid in (Event(1, "deep", 1), Event(3, "east", 3)):
                with self.assertRaises(ValueError):
                    cloud.recover_prefix(SealedManifest([invalid]), [])
            cloud.recover_prefix(SealedManifest([Event(3, "east", 2)]), [])
            with self.assertRaises(ValueError):
                cloud.recover_prefix(SealedManifest([Event(4, "east", 2)]), [])

    def test_mismatched_prefix_batch_rolls_back_preceding_observation(self):
        with Cloud(":memory:") as cloud:
            cloud.checkpoint([])
            manifest = SealedManifest([Event(1, "east", 1), Event(2, "east", 2)])
            with self.assertRaises(ValueError):
                cloud.recover_prefix(manifest, [Observation("east", 1, 1, 10),
                                                Observation("east", 2, 3, 10)])
            self.assertEqual(cloud.recover_prefix(manifest, []).missing, (("east", 1),))
    def test_complete_and_duplicate_replays_match_uninterrupted_alert(self):
        reference, cases = run_experiment()
        self.assertEqual(reference, Alert("east", 3, 3))
        for name in ("complete", "duplicate"):
            with self.subTest(case=name):
                self.assertEqual(cases[name].alerts[0], reference)
                self.assertEqual(cases[name].alerts, (reference, Alert("deep", 3, 4)))
                self.assertEqual(cases[name].missing, ())
        self.assertEqual(cases["duplicate"].stored, cases["complete"].stored)

    def test_missing_observation_blocks_later_alert(self):
        _, cases = run_experiment()
        self.assertEqual(cases["missing"].missing, (("east", 3),))
        self.assertEqual(cases["missing"].alerts, ())

    def test_retry_after_reopen_uses_committed_observations_and_deduplicates_alerts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.db"
            with Cloud(path) as cloud:
                cloud.checkpoint([Observation("east", 1, 1, 8), Observation("east", 2, 2, 10)])
                self.assertEqual(cloud.receive([Observation("east", 4, 4, 0)]), 1)
                self.assertEqual(cloud.replay({"east": 4}).missing, (("east", 3),))
            with Cloud(path) as cloud:
                self.assertEqual(cloud.receive([Observation("east", 3, 3, 12)]), 1)
                self.assertEqual(cloud.replay({"east": 4}).alerts, (Alert("east", 3, 3),))
            with Cloud(path) as cloud:
                self.assertEqual(cloud.receive([Observation("east", 3, 3, 12)]), 0)
                self.assertEqual(cloud.replay({"east": 4}).alerts, ())

    def test_conflicting_duplicate_rolls_back_the_batch(self):
        with Cloud(":memory:") as cloud:
            cloud.checkpoint([])
            cloud.receive([Observation("east", 1, 1, 8)])
            with self.assertRaises(ValueError):
                cloud.receive([Observation("east", 2, 2, 10), Observation("east", 1, 1, 9)])
            self.assertEqual(cloud.replay({"east": 2}).missing, (("east", 2),))
