from dataclasses import replace
import unittest

from auv_recovery.relay_prefix import layout
from auv_recovery.salvage import WitnessRelay


class WitnessReplayTests(unittest.TestCase):
    def relay(self):
        g=replace(layout(21,"chain"),ids=(1,3),deadline=105,energy4=260,battery=110)
        obs={s:[1]*g.n for s in "XY"}
        r=WitnessRelay(g,obs,"joint",.01,16)
        r.clock=-5
        r.accept(1,bytes((0,1,3)))
        return r

    def test_replay_trigger_requires_delivery(self):
        r=self.relay()
        self.assertIn(0,r.saved)
        r.enqueue(0,1,b"\xff")
        for t in range(30):
            r.grant(t,0,-1,[.1]*41)
        self.assertFalse(r.activated)
        self.assertEqual(r.replays,0)
        r.clock=3
        r.accept(1,b"\xff")
        self.assertTrue(r.activated)
        self.assertEqual(r.replays,1)
        self.assertFalse(r.saved)
        r.accept(1,b"\xff")
        self.assertEqual(r.replays,1)

    def test_no_replay_without_return_slack(self):
        r=self.relay()
        r.clock=r.opportunity_end
        r.accept(1,b"\xff")
        self.assertEqual(r.replays,0)
        self.assertLessEqual(max(r.peak),r.config.storage)
