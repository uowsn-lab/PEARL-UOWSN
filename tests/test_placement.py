from dataclasses import replace
import unittest

from auv_recovery.placement import DATA_COMMAND, PlacementRelay, PlacementReplay
from auv_recovery.placement_stress import blocked_slots
from auv_recovery.relay_prefix import layout, pack
from auv_recovery.shore_checkpoint import SCENARIOS


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.g=replace(layout(21,"chain"),ids=(1,3),battery=110,shifts=(1,1,1,1))
        self.obs={s:[1]*self.g.n for s in "XY"}
        self.command=bytes((DATA_COMMAND,1,3))

    def test_lost_query_cannot_reconstruct(self):
        net=PlacementRelay(self.g,self.obs,0,True,0)
        net.enqueue(0,1,self.command)
        for tick in (1,6):
            net.grant(tick,0,-1,[.1]*41)
        self.assertFalse(net.activated)
        self.assertFalse(net.queues[1])
        net.accept(1,self.command)
        self.assertTrue(net.activated)
        _,frame,_=net.queues[1][0]
        self.assertEqual(frame,self.command+pack([1,1],2))
        net.accept(2,frame)
        net.accept(3,net.queues[2][0][1])
        self.assertEqual(net.ready[3],0)
        self.assertEqual(net.peak_copies,0)

    def test_relay_drains_once_and_avoids_echoing_current_group(self):
        net=PlacementRelay(self.g,self.obs,0,True,32)
        net.clock=-1
        data=bytes((0,1,3))+pack([1,1],2)
        net.accept(2,data)
        self.assertIn(0,net.at_relay[2])
        net.clock=1
        net.accept(2,bytes((DATA_COMMAND,))+data[1:])
        self.assertEqual(len(net.queues[2]),2)
        self.assertFalse(net.at_relay[2])
        net.accept(2,b"\xff")
        self.assertEqual(len(net.queues[2]),2)
        self.assertLessEqual(net.peak_copies,32)

    def test_retry_waits_across_grants(self):
        inputs=(self.obs,[1.]*self.g.deadline,[0.]*41,[4]*self.g.deadline)
        e=PlacementReplay(self.g,inputs,1,SCENARIOS["burst"],384,0,False,0,10)
        e.net.enqueue(0,1,bytes((0,1)))
        e.relay_slot(-20,0,-1)
        self.assertEqual(e.net.wire[0],10)
        e.relay_slot(-15,0,-1)
        self.assertEqual(e.net.wire[0],10)
        e.relay_slot(-10,0,-1)
        self.assertEqual(e.net.wire[0],20)

    def test_markov_channel_reproducible_and_not_block_aligned(self):
        g=replace(self.g,deadline=1000)
        mask=blocked_slots(332,g,10)
        self.assertEqual(mask,blocked_slots(332,g,10))
        self.assertTrue(any(t%10 and (t in mask)!=((t-1) in mask)
                            for t in range(1,g.deadline)))
