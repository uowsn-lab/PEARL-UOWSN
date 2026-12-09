from dataclasses import replace
import unittest

from auv_recovery.relay_prefix import UNKNOWN, frame_cost, layout
from auv_recovery.turn_service import TurnContact, decode_progress, final_proof, progress_packet


class RelayTurnTests(unittest.TestCase):
    def setUp(self):
        self.g = replace(layout(123, "standard"), ids=(3, 7, 11), deadline=150,
                         energy4=1000, battery=1000, copies=1)
        self.noise = [1.] * self.g.deadline
        self.spent = [0] * 4
        self.obs = {"Y": [0] * self.g.n}
        self.obs["Y"][7] = 1

    def offer(self, contact):
        return contact.offer(self.g, "X", 19, 14, 30, [0, UNKNOWN, UNKNOWN],
                             [0, 1, UNKNOWN], self.spent, self.noise, None)

    def test_packet_retains_unknown_suffix(self):
        partial = [0, UNKNOWN, UNKNOWN, 1, UNKNOWN, UNKNOWN, 1]
        local = [0, 1, UNKNOWN, 1, 0, 0, 1]
        packet = progress_packet(partial, local, 11)
        codes = decode_progress(packet, len(partial))
        self.assertEqual(codes, [0, 1, UNKNOWN, 3, 0, UNKNOWN, UNKNOWN])
        self.assertEqual(final_proof(codes, [1, 2], [1, 1]), [0, 1, UNKNOWN, 1, 0, UNKNOWN, UNKNOWN])

    def test_return_deadline_and_erasure(self):
        contact = TurnContact(0, lambda _: True)
        self.g = replace(self.g, deadline=21)
        self.assertEqual(self.offer(contact), 0)
        self.assertEqual(sum(self.spent), 0)
        self.g = replace(self.g, deadline=150)
        self.noise[19] = 0.
        self.assertGreater(self.offer(contact), 0)
        self.assertIsNone(contact.rx)
        self.assertFalse(contact.turned)
        self.assertEqual(self.offer(contact), 0)

    def test_remote_response_requires_received_request(self):
        for erase in (False, True):
            with self.subTest(erase=erase):
                self.spent = [0] * 4
                contact = TurnContact(0, lambda _: True)
                size = self.offer(contact)
                self.assertEqual(self.spent[1], frame_cost(size))
                self.assertTrue(contact.turned)
                self.assertIsNone(contact.result()["output"])
                for slot, (request, length, _, _) in sorted(contact.events.items()):
                    self.assertEqual(slot % 5, 4)
                    self.noise[slot] = 0. if erase and request else 1.
                    wire = contact.step(slot, self.g, self.obs, self.noise, None, self.spent)
                    self.assertEqual(wire, length if request or not erase else 0)
                req_energy = sum(event[0] for event in contact.events.values())
                reply_energy = sum(frame_cost(event[1]) for event in contact.events.values() if not event[0])
                self.assertEqual(self.spent[3], req_energy + (0 if erase else reply_energy))
                self.assertEqual(contact.result()["output"], None if erase else 1)
