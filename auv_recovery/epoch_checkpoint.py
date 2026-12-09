"""Pace cumulative source snapshots, with an explicit end-of-manifest flush."""
from .cumulative_checkpoint import CumulativeReplay
from .relay_prefix import frame_cost


class EpochCheckpoint(CumulativeReplay):
    def __init__(self,g,inputs,seed,conditions,budget,waves=5,repeats=3):
        super().__init__(g,inputs,seed,conditions,budget,2,0.,repeats)
        self.stride=max(2,(self.max_slots+waves-1)//waves)
        self.flush_at_x=False
        self.final_sends=0
        self.last_final=-10**10
        self.post=False

    def vector(self,node):
        v=super().vector(node)
        if node==1 and not self.flush_at_x and not self.post:
            return v[:len(v)//self.stride*self.stride]
        return v

    def relay_slot(self,t,edge,sample,routine=False):
        if edge!=0:
            return super().relay_slot(t,edge,sample,routine)
        self.observe(0,t)
        if ((t//5+self.g.shifts[0])%4==0 or len(self.announced)!=len(self.g.ids)
                or self.final_sends>=3 or t-self.last_final<10):
            return
        net=self.net
        if (net.spent[0]+frame_cost(9)>self.g.battery or net.spent[1]+1>self.g.battery
                or t<0 and not self.pay(9,routine)):
            return
        net.spent[0]+=frame_cost(9)
        net.spent[1]+=1
        for side in (0,1):
            net.peak[side]=max(net.peak[side],net.stored[side]+9)
        self.final_sends+=1
        self.last_final=t
        if t>=0:
            self.after+=9
        if sample>=self.losses[9]:
            self.flush_at_x=True
            self.versions[1]+=1
