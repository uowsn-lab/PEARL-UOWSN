from dataclasses import replace
import unittest

from auv_recovery.prepared_recovery import Config, Prepared, ideal, paid, release
from auv_recovery.relay_prefix import UNKNOWN, layout
from auv_recovery.prepared_study import pose_choice


class PreparedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.g=replace(layout(307,"chain"),ids=(2,6,8,9),battery=110,energy4=300,deadline=120)
        self.obs={h:[0]*self.g.n for h in "XY"}
        self.loss=[.1]*41
        self.inputs=(self.obs,[1.]*120,self.loss,[t%5 for t in range(120)])

    def test_later_positive_cannot_cross_unreceived_or_unknown_prefix(self):
        self.obs["Y"][6]=self.obs["Y"][2]=1
        s=Prepared(self.g,self.obs,Config(24))
        s.accept(3,bytes((1,6,1)))
        self.assertNotIn(3,s.ready)
        s.accept(3,bytes((0,2,UNKNOWN)))
        self.assertNotIn(3,s.ready)
        other=Prepared(self.g,self.obs,Config(24))
        other.accept(3,bytes((1,6,1)))
        other.accept(3,bytes((0,2,0)))
        self.assertEqual(other.ready[3],1)

    def test_fault_does_not_expose_unreleased_values(self):
        g=self.g
        self.obs["X"][6]=self.obs["Y"][6]=1
        self.assertEqual(release(6,6),3600)
        c=Config(24,2,batch=4)
        result=paid(g,self.inputs,401,6,c)
        for hub in "XY":
            self.obs[hub][6:]=[UNKNOWN]*(g.n-6)
        self.assertEqual(result,paid(g,self.inputs,401,6,c))
        self.assertIsNone(result["output"])
        self.assertIsNone(ideal(g,self.obs,self.inputs[1],self.loss,6))

    def test_record_can_arrive_after_failure_and_be_delivered(self):
        self.obs["X"][2]=self.obs["Y"][2]=1
        r=paid(self.g,self.inputs,23,2,Config(24,2),next_close=1)
        self.assertEqual(r["before"],0)
        self.assertEqual(r["output"],0)
        self.assertLessEqual(r["time"],self.g.deadline)
        self.assertLessEqual(r["energy4"],self.g.energy4)

    def test_erased_hop_cannot_create_a_certificate(self):
        self.obs["X"][2]=self.obs["Y"][2]=1
        obs,_,_,cal=self.inputs
        r=paid(self.g,(obs,[0.]*120,[1.]*41,cal),3,self.g.n,Config(24,2,batch=4))
        self.assertIsNone(r["output"])
        self.assertGreater(r["before"],0)
        self.assertLessEqual(r["node_energy"],self.g.battery)
        self.assertLessEqual(r["storage"],128)

    def test_pose_selection_preserves_task_and_optical_schedule(self):
        for seed in range(25):
            fixed=layout(seed,"chain")
            alternative=layout(seed,"chain",y_read_fraction=.5)
            for key in ("ids","battery","energy4","deadline","capacities","shifts","return_edge","bootstrap"):
                self.assertEqual(getattr(fixed,key),getattr(alternative,key))
            self.assertTrue(2<=alternative.y_standoff<=6)
            best=max((fixed,alternative),key=pose_choice)
            self.assertGreaterEqual(pose_choice(best),pose_choice(fixed))
