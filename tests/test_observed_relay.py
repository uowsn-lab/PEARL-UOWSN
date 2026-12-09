from random import Random
from unittest import TestCase

import numpy as np

from auv_recovery.observed_relay import EAST_START, START, coordinates, jitter, loss_table, warming
from auv_recovery.relay_prefix import UNKNOWN, execute, layout, samples


class ObservedRelayTests(TestCase):
    def test_six_hour_threshold_and_missing_endpoints(self):
        raw=np.array([12.,np.nan,12.2,12.,12.,12.,12.2,13.,12.3,11.8,np.nan])
        self.assertEqual(warming(raw).tolist(),[UNKNOWN]*6+[1,UNKNOWN,0,0,UNKNOWN])

    def test_grant_order_preserves_opportunities_and_mobile_calendar(self):
        slots=jitter(103,Random(1))
        for i in range(0,100,5):
            self.assertEqual(sorted(slots[i:i+4]),list(range(4)))
            self.assertEqual(slots[i+4],4)
        self.assertEqual(len(slots),103)
        self.assertGreater(len({tuple(slots[i:i+4]) for i in range(0,100,5)}),1)

    def test_loss_law_and_legacy_constant_loss_replay(self):
        self.assertAlmostEqual(loss_table(.001)[20],1-.999**160)
        self.assertGreater(loss_table(.001)[21],loss_table(.001)[20])
        g=layout(1234,"standard")
        _,obs,noise=samples(g,12345,"standard")
        old=execute(g,obs,noise,"Y","filter",8)
        new=execute(g,obs,noise,"Y","filter",8,frame_losses=[g.loss]*41,
                    calendar=[t%5 for t in range(g.deadline)])
        self.assertEqual(old,new)

    def test_geographic_holdouts_have_disjoint_layout_seeds(self):
        self.assertEqual(coordinates(START),(2020,0,0))
        self.assertEqual(coordinates(EAST_START+4991),(2025,25,31))
