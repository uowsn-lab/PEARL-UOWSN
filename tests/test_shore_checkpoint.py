from dataclasses import replace
import unittest

from auv_recovery.relay_prefix import UNKNOWN, layout, pack
from auv_recovery.shore_checkpoint import Conditions, POLICIES, Record, Relay, Replay, run


class ShoreCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.g=replace(layout(391,"standard"),ids=(1,7),n=8,deadline=105,battery=110,energy4=260)
        self.obs={h:[0]*8 for h in "XY"}
        self.obs["X"][7]=self.obs["Y"][7]=1
        self.inputs=(self.obs,[1.]*105,[0.]*41,[t%5 for t in range(105)])

    def test_out_of_order_prefix_and_cumulative_ack(self):
        r=Record(3)
        r.apply(("page",bytes((0,2,1))+pack([1],2)))
        self.assertIsNone(r.result)
        self.assertEqual(r.ack(),0)
        r.apply(("page",bytes((1,1,1))+pack([0],2)))
        self.assertEqual(r.result,2)
        self.assertEqual(r.ack(),255)

    def test_ack_requires_two_paid_hops(self):
        e=Replay(self.g,self.inputs,9,Conditions(),96,"frontier")
        p=("page",bytes((1,1,1))+pack([UNKNOWN],2))
        e.rf=("P","S",p,False)
        e.radio(-3)
        self.assertIsNone(e.net.seen_ack)
        e.radio(-2)
        self.assertIsNotNone(e.down)
        self.assertIsNone(e.net.seen_ack)
        e.service(-1,0,False,[False,0])
        self.assertEqual(e.net.seen_ack,1)
        self.assertEqual(e.extra,8+len(p[1])+9+9)

    def test_zero_budget_blocks_return_ack(self):
        e=Replay(self.g,self.inputs,9,Conditions(),0,"frontier")
        e.rf=("P","S",("terminal",bytes((2,1))),True)
        e.radio(-3)
        self.assertEqual(e.shore.result,1)
        e.radio(-2)
        e.service(-1,1,False,[False,0])
        self.assertIsNone(e.net.seen_ack)
        self.assertEqual(e.extra,0)

    def test_one_repair_has_distinct_identity(self):
        r=Relay(self.g,self.obs,"frontier")
        r.released=2
        r.forwarded[1]=0
        r.accept(0,bytes((0,0,0)))
        payload=r.queues[0][0][1]
        self.assertEqual(payload[0],32)
        r.accept(1,payload)
        self.assertTrue(r.queues[1])
        r.accept(3,r.queues[1][0][1])
        self.assertEqual(r.front,1)
        chain=Relay(replace(self.g,return_edge=False),self.obs,"frontier")
        chain.acknowledgment(0)
        self.assertFalse(chain.queues[3])

    def test_failure_drops_inflight_rf(self):
        e=Replay(self.g,self.inputs,2,Conditions(),384,"backup",True)
        e.before_failure()
        self.assertIsNone(e.rf)
        self.assertIsNone(e.down)
        self.assertEqual(e.trace[-1]["event"],"primary_failed")
        self.assertTrue(all(row["t"]<=0 for row in e.trace))

    def test_backup_replay_delays_auv_submission(self):
        early=Replay(self.g,self.inputs,2,Conditions(),384,"backup")
        later=Replay(self.g,self.inputs,2,Conditions(),384,"backup")
        early.net.ready[0]=later.net.ready[0]=1
        t0,e0=early.sortie()
        t2,e2=later.sortie(start=2)
        self.assertEqual(t2,t0+2)
        self.assertEqual(e2,e0)

    def test_budget_and_certification_across_policies(self):
        for policy in POLICIES:
            for budget in (0,96,384):
                r=run(self.g,self.inputs,19,"combined",budget,policy)
                self.assertIn(r["shore"],(None,1))
                self.assertIn(r["final"],(None,1))
                self.assertLessEqual(r["pre_bytes"],budget)
                self.assertLessEqual(r["time"],105)
                self.assertLessEqual(r["energy"],110)
                if r["shore"] is not None:
                    self.assertEqual(r["shore"],r["final"])
