import itertools
import unittest
from random import Random
from types import SimpleNamespace

from auv_recovery.anchor_checkpoint import status_items
from auv_recovery.frontier_evidence import choose_frame
from auv_recovery.frontier_oracle import assign, body_size, fits, make_body, movable_witness
from auv_recovery.frontier_evidence import WakeCommit
from auv_recovery.surplus_checkpoint import SurplusCheckpoint
from auv_recovery.shore_checkpoint import SCENARIOS
from auv_recovery.shore_worlds import worlds


class FrontierTests(unittest.TestCase):
    def test_funded_unresolved_positive_uses_real_grant_and_is_sent_only_once(self):
        seed,_,_,g,inputs,_ = next(worlds("development","standard",repeats=1))
        obs = dict(X=[2]*g.n,Y=[1]*g.n)
        data = (obs,*inputs[1:])
        e = SurplusCheckpoint(g,data,seed,SCENARIOS["combined"],384)
        old = WakeCommit(g,data,seed,SCENARIOS["combined"],384,7,0,2)
        # One last local wake, with a previously staged negative prefix.
        hour = e.max_slots-1
        for engine in (e,old):
            engine.hours[3][:] = list(range(hour+1))
            engine.states[3][:hour] = [0]*hour
            engine.y_sent[:hour] = [0]*hour
            engine.primary[:hour] = [0]*hour
        t = (hour-g.n+1)*3600-30
        self.assertFalse(old.transfer(t,False,False))
        self.assertTrue(e.transfer(t,False,False))
        self.assertEqual(e.primary[hour],2)
        self.assertEqual((e.extra,e.net.spent[3],e.external[0]),(9,3,1))
        self.assertFalse(e.transfer(t+1,False,False))
        self.assertEqual(e.batch,5)

    def test_packed_frames_roundtrip_across_aligned_boundaries(self):
        rng = Random(1424)
        for n in (4,8,12,24,35):
            vals = [rng.randrange(3) for _ in range(n)]
            for _ in range(90):
                bits = rng.randrange(1,1<<n)
                body = make_body(bits,vals)
                self.assertEqual(len(body),body_size(bits))
                seen = {i:v for i,v in status_items(body,n) if v!=3}
                self.assertEqual(seen,{i:v for i,v in enumerate(vals) if bits>>i&1})
                for size in (1,2,3,4,8):
                    self.assertEqual(fits(bits,size),len(body)<=size)

    def test_exact_assignment_against_exhaustive_two_hop_packet_enumeration(self):
        rng = Random(774)
        # RF slot 0 can only carry the frame in Y slot 0 (routine credit);
        # RF slot 1 can forward either earlier frame.
        for _ in range(70):
            n = rng.randint(1,4)
            full = (1<<n)-1
            sizes = [rng.randint(1,3) for _ in range(4)]
            release = [rng.randrange(2) for _ in range(n)]
            jobs = {i:[(a,b) for a,b in ((0,0),(0,1),(1,1)) if a>=release[i]] for i in range(n)}
            packets = [[m for m in range(full+1) if not m or len(make_body(m,[0]*n))<=s]
                       for s in sizes]
            exhaustive = False
            for y0,y1,r0,r1 in itertools.product(*packets):
                if any(release[i] and y0>>i&1 for i in range(n)):
                    continue
                if r0 & ~y0 or r1 & ~(y0|y1):
                    continue
                if r0|r1 == full:
                    exhaustive = True
                    break
            self.assertEqual(assign(jobs,sizes[:2],sizes[2:]),exhaustive)

    def test_online_frame_contains_only_observed_values(self):
        rng = Random(480)
        for _ in range(200):
            vals = rng.choices(range(4),k=35)
            previous = [v if rng.random()<.7 else 3 for v in vals]
            space = rng.randint(1,8)
            for chronological in (True,False):
                body,_ = choose_frame(vals,previous,space,chronological)
                self.assertLessEqual(len(body),space)
                if body:
                    self.assertTrue(all(v==3 or vals[i]==v for i,v in status_items(body,len(vals))))

    def test_movable_witness_needs_later_rf_and_actual_evidence(self):
        geometry = SimpleNamespace(battery=9,capacities=[12]*4)
        net = SimpleNamespace(stored=[0]*4,spent=[0]*4,config=SimpleNamespace(storage=128))
        e = SimpleNamespace(g=geometry,net=net,external=[0,0],y_spend=0,primary_spend=0,
                            special_bytes=0,limit=384,extra=0,max_slots=4,
                            radio_ticks=[0,1],offers=[(0,False,None,(2,))])
        self.assertIsNone(movable_witness(e,[0],{0:2},{0:1}))
        plan = movable_witness(e,[0],{0:1},{0:1})
        self.assertEqual(plan[0][:2],[0,1])
        self.assertEqual(plan[0][5:],[3,4,18])
        e.radio_ticks = [0]
        self.assertIsNone(movable_witness(e,[0],{0:1},{0:1}))
