import unittest
from copy import deepcopy
from dataclasses import replace

from auv_recovery.optical import OpticalHead
from auv_recovery.optical_network import LinkBudget, OpticalNetwork, StoredRecord
from auv_recovery.failover import Arrival, recover_timeline
from auv_recovery.prefix import Event, SealedManifest
from auv_recovery.replay import Alert, Observation


def head(position, axis):
    return OpticalHead(position, axis, axis, 60, 60, 0.01)


class OpticalNetworkTests(unittest.TestCase):
    def test_search_copy_keeps_mutable_caches_and_maps_independent(self):
        network = self.network([StoredRecord(("a", 1), "a", 80, 0)])
        duplicate = deepcopy(network)
        duplicate.step(0, 1)
        duplicate.heads["a"] = replace(duplicate.heads["a"], position=(5, 0, -2))
        duplicate.records.clear()
        self.assertEqual(network.injected, set())
        self.assertEqual(network.caches["a"], set())
        self.assertIn(("a", 1), network.records)
        self.assertEqual(network.heads["a"].position, (0, 0, -2))
    def test_optical_hops_backhaul_takeover_and_replay_share_one_timeline(self):
        checkpoint = (Observation("x", 1, 1, 8), Observation("x", 2, 2, 10))
        backlog = (Observation("x", 3, 3, 12), Observation("x", 4, 4, 5))
        manifest = SealedManifest(Event.from_observation(record) for record in backlog)
        network = self.network([StoredRecord(("x", sequence), "a", 80, 0) for sequence in (3, 4)])
        for slot in range(4):
            network.step(slot, 1)
        lookup = {(record.source, record.sequence): record for record in backlog}
        arrivals = [Arrival(time + 0.5, lookup[key]) for key, time in network.delivered.items()]
        recovery = recover_timeline(checkpoint, manifest, arrivals, fault_at=0,
                                     takeover_delay=3, commit_delay=0.25, deadline=4)
        self.assertEqual(recovery.first_alert, Alert("x", 3, 3))
        self.assertEqual(recovery.rto, 3.25)
        self.assertTrue(recovery.on_time)
        self.assertEqual(recovery.missing_at_deadline, 1)

    def network(self, records):
        heads = {"a": head((0, 0, -2), (1, 0, 0)),
                 "b": head((2, 0, -2), (-1, 0, 0)),
                 "gateway": head((0, 1, -2), (1, 0, 0))}
        return OpticalNetwork(heads, {"gateway"}, records,
                              LinkBudget(1, 1e-6, 800, 1, 20), attenuation=0.1)

    def test_geometric_multihop_retains_copies_and_obeys_capacity(self):
        records = [StoredRecord(("a", seq), "a", 80, 0) for seq in (1, 2)]
        network = self.network(records)
        first = network.step(0, 1)
        self.assertEqual([(t.source, t.target, t.keys) for t in first],
                         [("a", "b", (("a", 1),))])
        self.assertEqual(network.delivered, {})
        self.assertEqual(network.caches["a"], {("a", 1), ("a", 2)})
        network.step(1, 1)
        self.assertEqual(network.delivered, {("a", 1): 2})
        network.step(2, 1)
        network.step(3, 1)
        self.assertEqual(network.delivered, {("a", 1): 2, ("a", 2): 4})

    def test_optical_disconnection_and_auv_uses_relay_cache(self):
        network = self.network([StoredRecord(("a", 1), "a", 80, 0)])
        network.step(0, 1)
        mobile = head((0, 0.5, -2), (1, 0, 0))
        events = network.step(1, 1, disabled={"gateway"}, mobile_head=mobile,
                              contact=("b", "auv"))
        self.assertEqual([(t.source, t.target) for t in events], [("b", "auv")])
        self.assertIn(("a", 1), network.caches["auv"])
        self.assertEqual(network.delivered, {})
        # AUV must face the gateway; a wrong optical orientation delivers zero.
        network.step(2, 1, mobile_head=head((1, 1, -2), (1, 0, 0)),
                     contact=("auv", "gateway"))
        self.assertEqual(network.delivered, {})
        network.step(3, 1, mobile_head=head((1, 1, -2), (-1, 0, 0)),
                     contact=("auv", "gateway"))
        self.assertEqual(network.delivered, {("a", 1): 4})

    def test_generation_expiry_and_blocked_contact(self):
        network = self.network([StoredRecord(("a", 1), "a", 80, 1, 2)])
        self.assertEqual(network.step(0, 1), ())
        self.assertEqual(network.step(1, 1, blocked={"b"}), ())
        self.assertEqual(network.step(2, 1), ())
        self.assertEqual(network.caches["a"], set())
        with self.assertRaises(ValueError):
            network.step(1, 1)

    def test_parallel_edges_respect_node_half_duplex(self):
        network = self.network([StoredRecord(("a", 1), "a", 80, 0),
                                StoredRecord(("b", 1), "b", 80, 0)])
        events = network.step(0, 1)
        endpoints = [node for t in events for node in (t.source, t.target)]
        self.assertEqual(len(endpoints), len(set(endpoints)))
        self.assertTrue(all(t.wire_bytes <= 100 for t in events))

    def test_power_threshold_and_occlusion(self):
        network = self.network([StoredRecord(("a", 1), "a", 80, 0)])
        self.assertEqual(network.step(0, 1, occluded={("a", "b")}), ())
        weak = LinkBudget(1, 1, 800, 1, 20)
        self.assertEqual(weak.byte_capacity(network.heads["a"], network.heads["b"], 0.1, 1), 0)
