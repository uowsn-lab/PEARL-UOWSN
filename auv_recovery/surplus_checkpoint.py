"""Disclose the unresolved Y-positive when a conservative local energy reserve permits."""
from .frontier_evidence import WakeCommit
from .relay_prefix import frame_cost


class SurplusCheckpoint(WakeCommit):
    def __init__(self,g,inputs,seed,conditions,budget):
        super().__init__(g,inputs,seed,conditions,budget,7,0,2)

    def transfer(self,t,background,routine):
        self.observe(3,t)
        if background or routine:
            return super().transfer(t,background,routine)
        values = self.status()
        unresolved = any(v==2 and self.y_sent[i]==3 for i,v in enumerate(values))
        if not unresolved:
            return super().transfer(t,background,routine)
        # Per future wake, reserve one 10-byte telemetry frame, one small
        # evidence frame and one relay reception. This is a pacing rule;
        # all actual transmissions still pass the original hard accounting.
        reserve = (self.max_slots-len(values))*(2*frame_cost(10)+1)
        if self.g.battery-self.net.spent[3] < reserve+frame_cost(24):
            return super().transfer(t,background,routine)
        original = self.batch
        try:
            self.batch = 1
            return super().transfer(t,background,routine)
        finally:
            self.batch = original
