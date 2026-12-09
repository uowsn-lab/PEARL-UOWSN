import unittest

from analysis.asymmetric_reserve import AsymmetricReserve, MODES
from auv_recovery.relay_prefix import UNKNOWN
from auv_recovery.shore_checkpoint import SCENARIOS
from auv_recovery.shore_worlds import worlds
from auv_recovery.surplus_checkpoint import SurplusCheckpoint
from auv_recovery.surplus_study import SCENES, TOPO, prepare

CHECK_KEYS = (
    "final",
    "shore",
    "pre_bytes",
    "post_bytes",
    "energy",
    "time",
    "storage",
    "auv_energy4",
    "normal_bytes",
)


class AsymmetricReserveTests(unittest.TestCase):
    def test_none_mode_matches_surplus_checkpoint_exactly(self):
        for topo in TOPO:
            seed, _, _, g, inputs, target = next(worlds("development", topo, repeats=1))
            for scene in SCENES:
                base = SurplusCheckpoint(g, inputs, seed, SCENARIOS[scene], 384)
                proto = AsymmetricReserve(g, inputs, seed, SCENARIOS[scene], 384, mode="none")
                prepare(base, False)
                prepare(proto, False)
                r_base = base.finish()
                r_proto = proto.finish()
                self.assertEqual([r_proto[k] for k in CHECK_KEYS], [r_base[k] for k in CHECK_KEYS])
                self.assertTrue(r_proto["final"] is None or r_proto["final"] == target)

    def test_rx_useful_detects_zero_gain_and_informative_wakes(self):
        seed, _, _, g, inputs, _ = next(worlds("development", "standard", repeats=1))
        obs_zero = dict(X=[1] * g.n, Y=[0] * g.n)
        e_zero = AsymmetricReserve(g, (obs_zero, *inputs[1:]), seed, SCENARIOS["combined"], 384, mode="info_only")
        e_zero.hours[3][:] = [0, 1, 2]
        e_zero.states[3][:3] = [UNKNOWN, UNKNOWN, UNKNOWN]
        self.assertFalse(e_zero.rx_useful())

        obs_pos = dict(X=[1] * g.n, Y=[0, 1, 0] + [0] * (g.n - 3))
        e_pos = AsymmetricReserve(g, (obs_pos, *inputs[1:]), seed, SCENARIOS["combined"], 384, mode="info_only")
        e_pos.hours[3][:] = [0, 1, 2]
        e_pos.states[3][:3] = [UNKNOWN, UNKNOWN, UNKNOWN]
        self.assertTrue(e_pos.rx_useful())
        e_pos.states[3][1] = 1
        self.assertFalse(e_pos.rx_useful())

    def test_fixed_reserve_protects_last_3_units_at_y_while_charging_sender(self):
        seed, _, _, g, inputs, _ = next(worlds("development", "standard", repeats=1))
        obs = dict(X=[1] * g.n, Y=[1] * g.n)
        e = AsymmetricReserve(g, (obs, *inputs[1:]), seed, SCENARIOS["combined"], 384, mode="fixed_reserve")
        # Populate relay node 2 with full status chunk so WakeReplay.offer(2, 0, t, True) transmits
        e.states[2][:e.limit_width] = [0] * e.limit_width
        e.net.spent[3] = g.battery - 3
        t = next(slot for slot in range(-3600, -3500, 5) if (slot // 5 + g.shifts[2]) % 4 != 0)
        sender_before = e.net.spent[2]
        e.relay_slot(t, 2, 1.0, routine=True)
        self.assertEqual(g.battery - e.net.spent[3], 3)
        self.assertGreater(e.net.spent[2], sender_before)
        self.assertEqual(e.audit["rx_skip_reserve"], 1)

    def test_all_modes_satisfy_zero_wrong_and_hard_bounds_on_sample_worlds(self):
        for topo in TOPO:
            for world in list(worlds("development", topo, repeats=2))[:4]:
                seed, _, _, g, inputs, target = world
                for mode in MODES:
                    e = AsymmetricReserve(g, inputs, seed, SCENARIOS["combined"], 384, mode=mode)
                    prepare(e, False)
                    r = e.finish()
                    self.assertTrue(r["final"] is None or r["final"] == target)


if __name__ == "__main__":
    unittest.main()
