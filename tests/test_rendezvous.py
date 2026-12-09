from dataclasses import replace
import unittest

from auv_recovery.optical import OpticalHead
from auv_recovery.optical_network import LinkBudget, OpticalNetwork, StoredRecord
from auv_recovery.rendezvous import Contact, Motion, Sortie, candidates


def head(position, axis):
    return OpticalHead(position, axis, axis, 40, 40, 0.01)


class RendezvousTests(unittest.TestCase):
    def setUp(self):
        self.node = head((0, 0, -3), (1, 0, 0))
        self.mobile = head((0, 0, 0), (-1, 0, 0))
        self.budget = LinkBudget(1, 1e-7, 800, 1, 20)

    def test_candidates_are_3d_and_point_pd_at_source(self):
        actions = candidates("a", self.node, self.mobile, self.budget, 0.1,
                             ranges=(1, 2), dwell_slots=(1,))
        self.assertTrue(actions)
        self.assertTrue(any(action.head.position[2] != self.node.position[2] for action in actions))
        for action in actions:
            self.assertGreater(self.budget.byte_capacity(self.node, action.head, 0.1, 1), 0)
            self.assertLessEqual(action.head.position[2], 0)

    def test_fixed_depth_is_one_plane_and_directional_infeasibility_is_retained(self):
        shallow = head((0, 0, -0.5), (1, 0, 0))
        actions = candidates("a", shallow, self.mobile, self.budget, 0.1,
                             fixed_depth=0, ranges=(1, 2), dwell_slots=(1,))
        self.assertTrue(actions)
        self.assertTrue(all(action.head.position[2] == 0 for action in actions))
        pointing_down = replace(shallow, tx_axis=(0, 0, -1))
        self.assertEqual(candidates("a", pointing_down, self.mobile, self.budget, 0.1,
                                    fixed_depth=0, ranges=(1, 2)), ())

    def test_upload_candidates_use_gateway_pd_not_its_led_axis(self):
        gateway = replace(head((0, 0, 0), (0, 0, -1)), tx_axis=(1, 0, 0))
        actions = candidates("gateway", gateway, self.mobile, self.budget, 0.1,
                             upload=True, ranges=(1,), dwell_slots=(1,))
        self.assertTrue(actions)
        for action in actions:
            self.assertGreater(self.budget.byte_capacity(action.head, gateway, 0.1, 1), 0)

    def test_depth_and_turn_costs_and_budget_rejection(self):
        motion = Motion(horizontal_speed=1, vertical_speed=0.5, horizontal_j_per_m=1,
                        vertical_j_per_m=2, hover_w=0.25, angular_speed_deg=90, setup_slots=1)
        time, energy = motion.travel(self.mobile.position, (2, 0, -2))
        self.assertEqual(time, 6)
        self.assertEqual(energy, 6)
        self.assertEqual(motion.align(self.mobile, replace(self.mobile, tx_axis=(1, 0, 0), rx_axis=(1, 0, 0))), 3)
        network = OpticalNetwork({"a": self.node}, set(),
                                 [StoredRecord(("a", 1), "a", 80, 0)], self.budget, attenuation=0.1)
        state = Sortie(network, self.mobile, motion, 20, 100)
        action = Contact("a", head((1, 0, -3), (-1, 0, 0)), 1)
        advanced = state.visit(action)
        self.assertIsNotNone(advanced)
        self.assertIn(("a", 1), advanced.network.caches["auv"])
        self.assertEqual(state.network.caches["auv"], set())
        self.assertIsNone(replace(state, deadline=1).visit(action))
        self.assertIsNone(replace(state, energy_budget=1).visit(action))

    def test_routing_continues_while_auv_travels(self):
        gateway = head((2, 0, -3), (-1, 0, 0))
        network = OpticalNetwork({"a": self.node, "gateway": gateway}, {"gateway"},
                                 [StoredRecord(("a", 1), "a", 80, 0)], self.budget, attenuation=0.1)
        state = Sortie(network, self.mobile, Motion(), 30, 100)
        advanced = state.visit(Contact("a", head((1, 0, -3), (-1, 0, 0)), 1))
        self.assertEqual(advanced.network.delivered[("a", 1)], 1)
        self.assertEqual(advanced.network.caches["auv"], set())

    def test_pickup_return_upload_and_return_budget_reservation(self):
        gateway = head((0, 0, -0.2), (1, 0, 0))
        network = OpticalNetwork({"a": self.node, "gateway": gateway}, {"gateway"},
                                 [StoredRecord(("a", seq), "a", 80, 0) for seq in (1, 2)],
                                 self.budget, attenuation=0.1)
        state = Sortie(network, self.mobile, Motion(), 30, 100)
        picked = state.visit(Contact("a", head((1, 0, -3), (-1, 0, 0)), 2))
        self.assertEqual(picked.network.caches["auv"], {("a", 1), ("a", 2)})
        self.assertEqual(picked.network.delivered, {})
        returned = picked.return_to_gateway(ranges=(1,))
        self.assertIsNotNone(returned)
        self.assertEqual(set(returned.network.delivered), {("a", 1), ("a", 2)})
        self.assertLessEqual(returned.clock, returned.deadline)
        self.assertLessEqual(returned.energy, returned.energy_budget)
        # Pickup fits, but an insufficient return budget must remain infeasible.
        self.assertIsNone(replace(picked, deadline=picked.clock + 1).return_to_gateway(ranges=(1,)))
        self.assertEqual(state.clock, 0)

    def test_numerical_axis_rounding_does_not_add_spurious_slew_slot(self):
        diagonal = head((0, 0, -1), (1, 1, 1))
        self.assertEqual(Motion().align(diagonal, diagonal), 1)

    def test_return_slots_account_for_indivisible_record_packing(self):
        gateway = head((0, 0, -0.2), (1, 0, 0))
        network = OpticalNetwork({"a": self.node, "gateway": gateway}, {"gateway"},
                                 [StoredRecord(("a", seq), "a", 40, 0) for seq in (1, 2, 3)],
                                 self.budget, attenuation=0.1)
        state = Sortie(network, self.mobile, Motion(), 40, 100)
        picked = state.visit(Contact("a", head((1, 0, -3), (-1, 0, 0)), 3))
        returned = picked.return_to_gateway(ranges=(1,))
        self.assertEqual(returned.actions[-1].dwell_slots, 3)
        self.assertEqual(len(returned.network.delivered), 3)

    def test_return_excludes_a_failed_nearer_gateway(self):
        heads = {"a": self.node, "dead": head((0, 0, -0.2), (1, 0, 0)),
                 "alive": head((3, 0, -0.2), (-1, 0, 0))}
        network = OpticalNetwork(heads, {"dead", "alive"},
                                 [StoredRecord(("a", 1), "a", 80, 0)], self.budget, attenuation=0.1)
        state = Sortie(network, self.mobile, Motion(), 40, 100)
        failed = lambda slot: {"disabled": {"dead"}}
        picked = state.visit(Contact("a", head((1, 0, -3), (-1, 0, 0)), 1), failed)
        returned = picked.return_to_gateway(failed, ranges=(1,))
        self.assertEqual(returned.actions[-1].node, "alive")
        self.assertIn(("a", 1), returned.network.delivered)
        self.assertIsNone(picked.return_to_gateway(lambda slot: {"disabled": {"dead", "alive"}}, ranges=(1,)))
