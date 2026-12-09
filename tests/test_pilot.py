import unittest

from auv_recovery.pilot import run


class PilotTests(unittest.TestCase):
    def test_only_3d_recovery_first_recovers_in_reference_case(self):
        result = run()
        self.assertEqual([key for key, value in result.items() if value.recovered],
                         ["3d/recovery"])

    def test_return_trip_counts_against_deadline(self):
        self.assertFalse(run(deadline=7)["3d/recovery"].recovered)

    def test_insufficient_deep_capacity_prevents_recovery(self):
        self.assertFalse(run(deep_capacity=2)["3d/recovery"].recovered)


if __name__ == "__main__":
    unittest.main()

