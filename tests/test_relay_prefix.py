from itertools import product
from unittest import TestCase

from auv_recovery.relay_prefix import (UNKNOWN, conjunction, encode_reply, evaluate_reply,
                                      execute, layout, verdict)


class RelayPrefixTests(TestCase):
    def test_publication_matches_every_binary_completion(self):
        for values in product(range(3),repeat=6):
            local,remote=values[:3],values[3:]
            known=[conjunction(a,b) for a,b in zip(local,remote)]
            possible=set()
            for completion in product(*[(0,1) if v==UNKNOWN else (v,) for v in values]):
                possible.add(next((j for j in range(3) if completion[j] and completion[j+3]),-1))
            self.assertEqual(verdict(known),next(iter(possible)) if len(possible)==1 else None)

    def test_dense_sparse_decode_same_witness(self):
        ids=(4,1,7,6)
        for a in product(range(3),repeat=len(ids)):
            for b in product(range(3),repeat=len(ids)):
                remote=dict(zip(ids,b))
                expected=list(map(conjunction,a,b))
                for adaptive in (False,True):
                    packet=encode_reply(ids,a,adaptive)
                    self.assertEqual(evaluate_reply(packet,4,remote),expected)

    def test_missing_prefix_blocks_later_confirmation(self):
        g=layout(72117711,"standard")
        g.deadline,g.energy4,g.battery=400,2000,1000
        obs={v:[1]*g.n for v in ("X","Y")}
        obs["X"][g.ids[0]]=UNKNOWN
        for m in ("exact","pull","filterfit","raw64"):
            for h in ("X","Y"):
                self.assertIsNone(execute(g,obs,[1.]*400,h,m,4)["output"])
        obs["Y"][g.ids[0]]=0
        for m in ("exact","pull","filterfit","raw64"):
            for h in ("X","Y"):
                self.assertEqual(execute(g,obs,[1.]*400,h,m,4)["output"],1)

    def test_erased_ring_frames_cannot_publish_positive(self):
        g=layout(72117711,"standard")
        obs={s:[1]*g.n for s in ("X","Y")}
        noise=[float(t%5==4) for t in range(g.deadline)]
        for h in ("X","Y"):
            for m in ("filter","exact","pull","raw16"):
                self.assertIsNone(execute(g,obs,noise,h,m,4)["output"])

    def test_open_chain_can_collect_positive_only_at_downstream_site(self):
        g=layout(72117711,"chain")
        g.deadline,g.energy4,g.battery=400,2000,1000
        obs={node:[1]*g.n for node in ("X","Y")}
        noise=[1.]*400
        self.assertIsNone(execute(g,obs,noise,"X","filter",4)["output"])
        self.assertEqual(execute(g,obs,noise,"Y","filter",4)["output"],0)
