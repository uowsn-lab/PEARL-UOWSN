from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from auv_recovery.gateway import run_trial


class GatewayTests(unittest.TestCase):
    def test_process_fault_cases_recover_reference_without_duplicate_alert(self):
        with TemporaryDirectory() as directory:
            for mode in ("before-upload", "after-commit", "early-gap"):
                with self.subTest(mode=mode):
                    result = run_trial(Path(directory), mode, 0)
                    self.assertTrue(result.correct)
                    self.assertEqual(result.durable_alerts, 1)
                    self.assertGreaterEqual(result.recovery_ns, result.failover_ns)
                    if mode == "after-commit":
                        self.assertEqual(result.backup_new_alerts, 0)
                    else:
                        self.assertEqual(result.backup_new_alerts, 1)
