from itertools import product
import unittest

from math import comb
from random import Random
from auv_recovery.anchor_checkpoint import joint_read,joint_return,status_payload,status_items,apply_status
from auv_recovery.anchor_pose import PoseAnchor
from auv_recovery.overlap_checkpoint import mixed_payload, mixed_read
from auv_recovery.cumulative_checkpoint import encode,decode as decode_cumulative
from auv_recovery.checkpoint95_validation import run_world
from auv_recovery.compact_witness import decode,packet
from auv_recovery.pipeline_schedule import prepare
from auv_recovery.placement import PlacementReplay
from auv_recovery.rank_checkpoint import read_wire,wire
from auv_recovery.role_checkpoint import RoleReplay
from auv_recovery.shore_checkpoint import SCENARIOS
from auv_recovery.shore_worlds import worlds
from auv_recovery.witness_words import candidates,layout_words,unpack_word


class Checkpoint95Tests(unittest.TestCase):
    def test_two_source_return_keeps_selector_and_uses_unknown_for_omitted_tail(self):
        rng = Random(513)
        for k in (4, 8, 16, 24):
            scope = k + 11
            indices = sorted(rng.sample(range(scope), k))
            for alphabet in ((0, 1, 3), (0, 1, 2, 3)):
                for _ in range(20):
                    values = rng.choices(alphabet, k=k)
                    body = mixed_payload(indices, scope, values)
                    recovered, decoded = mixed_read(body, scope, k)
                    radix = 4 if 2 in values else 3
                    width = max(i for i in range(k+1) if 2*comb(scope, k)*radix**i <= 1 << 64)
                    self.assertLessEqual(len(body), 8)
                    self.assertEqual(recovered, indices)
                    self.assertEqual(decoded, values[:width] + [3]*(k-width))

    def test_combined_return_frame_never_fabricates_an_unknown(self):
        rng=Random(9813)
        for k in (4,8,16,24):
            for ordinary in (3,6,11):
                n=k+ordinary
                ids=sorted(rng.sample(range(n),k))
                for _ in range(30):
                    values=[rng.randrange(3) for _ in ids]
                    p=joint_return(ids,n,values)
                    self.assertLessEqual(len(p),8)
                    indices,decoded=joint_read(p,n,k)
                    self.assertEqual(indices,ids)
                    self.assertTrue(all(v==2 or v==old for v,old in zip(decoded,values)))
                    m=max(i for i in range(k+1) if 2*comb(n,k)*(3 if 2 in values else 2)**i<=1<<64)
                    self.assertEqual(values[:m],decoded[:m])

    def test_source_coding_and_status_refinement(self):
        for vals in product(range(3),repeat=5):
            for start in (0,16):
                self.assertEqual(decode_cumulative(32,encode(32,start,vals)),(start,vals))
        current=[0,1,2,3]*8
        previous=[3]*32
        for limit in (1,2,4,8):
            p=status_payload(current,previous,limit)
            self.assertLessEqual(len(p),limit)
            for i,v in status_items(p,len(current)):
                self.assertEqual(v,current[i])
        state=[3,2,0,1]
        for i,v in enumerate((2,0,2,3)):
            apply_status(state,i,v)
        self.assertEqual(state,[2,0,0,1])

    def test_pose_search_preserves_capacities_and_deadline(self):
        seed,_,_,g,inputs,_=next(worlds("development","standard",repeats=1))
        e=PoseAnchor(g,inputs,seed,SCENARIOS["combined"],384)
        self.assertEqual(e.g.capacities,g.capacities)
        self.assertEqual(e.g.deadline,g.deadline)
        self.assertEqual(e.g.energy4,g.energy4)
    def test_two_byte_dictionary_is_lossless(self):
        for scope in range(1,36):
            _,_,blocks=layout_words(scope)
            offset,_,size=blocks[-1]
            self.assertLessEqual(offset+3**size,65536)
        for vs in product(range(3),repeat=6):
            for word in candidates(24,vs):
                first,decoded=unpack_word(24,word)
                for i,v in enumerate(decoded,first):
                    if v!=2:
                        self.assertLess(i,len(vs))
                        self.assertEqual(vs[i],v)

    def test_variable_packet_preserves_every_unknown(self):
        for values in product(range(3),repeat=5):
            self.assertEqual(decode(packet(7,values)),(7,list(values)))

    def test_filtered_record_keeps_timestamp_for_unknown(self):
        subset=((0,0),(11,2),(201,1),(0,0))
        self.assertEqual(read_wire(wire(3,subset,256,False),256,False),(3,list(subset)))

    def test_original_traffic_calendar_is_preserved(self):
        for seed,_,_,g,inputs,_ in list(worlds("development","chain",repeats=1))[:6]:
            old=PlacementReplay(g,inputs,seed,SCENARIOS["combined"],384,0,True,0,10)
            audit=PlacementReplay(g,inputs,seed,SCENARIOS["combined"],384,0,True,0,10)
            old.before_failure()
            prepare(audit,False)
            self.assertEqual(old.finish(),audit.finish())

    def test_erased_upstream_proof_cannot_create_a_joint_positive(self):
        seed,_,_,g,inputs,_=next(worlds("development","standard",repeats=1))
        obs={s:[1]*g.n for s in "XY"}
        # Block every optical hop including the mobile pickup. The reliable
        # primary port and the returning manifest retain their normal service.
        e=RoleReplay(g,(obs,inputs[1],[1.]*41,inputs[3]),seed,SCENARIOS["combined"],
                     384,(5,3,8,.7,(1,2)))
        prepare(e,False)
        self.assertEqual(e.hours[0],e.hours[1])
        self.assertEqual(e.hours[1],e.hours[3])
        self.assertIsNone(e.finish()["final"])

    def test_paired_runner_accounts_for_budgets_and_false_outputs(self):
        data=list(worlds("development","branch",repeats=1))
        for w in data[:4]:
            for r in run_world(w,"branch",("direct","paced","role1")):
                for name,(final,_,pre,_,energy,time) in r["arms"].items():
                    d=r["details"][name]
                    self.assertTrue(final is None or final==r["target"])
                    self.assertLessEqual(pre,384)
                    self.assertLessEqual(energy,d["battery"])
                    self.assertLessEqual(time,d["limit"])
                    self.assertLessEqual(d["auv"],d["auv_limit"])
                    self.assertLessEqual(d["storage"],128)
