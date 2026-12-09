"""Trigger cumulative checkpoints on positive witnesses and reuse a telemetry grant."""
from .fused_wake import FusedWake
from .wake_checkpoint import trit_frame,unpack_frame
from .relay_prefix import UNKNOWN,frame_cost


class PositiveWake(FusedWake):
    def __init__(self,g,inputs,seed,conditions,budget,batch=6,piggy=True):
        super().__init__(g,inputs,seed,conditions,budget,batch)
        self.positive_seen={}
        self.piggy=piggy
        for n in (1,2,3,4) if g.branch else (1,2,3):
            assert self.net.keep(n,(self.max_slots+7)//8)

    def packet_for(self,node,t,routine,capacity=None):
        cap=capacity or self.g.capacities[2 if node==4 else node]
        step=self.limit_width
        vector=self.vector(node)
        result=None
        for i in range(0,len(vector),step):
            part=vector[i:i+step]
            while part and part[-1]==UNKNOWN:
                part=part[:-1]
            if not part:
                continue
            key=node,i
            positives=sum(1<<j for j,v in enumerate(part) if v==1)
            new_positive=positives & ~self.positive_seen.get(key,0)
            known=sum(v!=UNKNOWN for v in part)
            old=self.snapshots.get(key,0)
            reps=self.repeats.get(key,0)
            gain=known-old
            closed=len(part)==step
            if gain==0 and (node==3 or reps>=2 or t-self.previous_time.get(key,t)<10):
                continue
            if not new_positive and not closed and gain<self.batch and not routine and t<0:
                continue
            if node==3 and not positives and not closed and not routine:
                continue
            frame=trit_frame(0,i,part)
            if len(frame)+8>cap:
                continue
            score=(gain+2*new_positive.bit_count()+old*.30**reps)/(8+len(frame))/(1+i/12)
            if result is None or score>result[0]:
                result=score,frame,known
        return result

    def mark(self,node,t,frame,known):
        super().mark(node,t,frame,known)
        _,i,part=unpack_frame(frame)
        self.positive_seen[node,i]=sum(1<<j for j,v in enumerate(part) if v==1)

    def piggyback(self,t):
        # The two original telemetry bytes and their base energy have already
        # been charged. The data endpoint and physical grant are identical.
        self.observe(3,t)
        if not self.piggy or self.transit:
            return
        offer=self.packet_for(3,t,True,self.g.capacities[3]-2)
        if not offer:
            return
        _,frame,known=offer
        n=10+len(frame)
        delta=frame_cost(n)-frame_cost(10)
        net=self.net
        if (net.spent[3]+delta>self.g.battery or net.stored[3]+n>net.config.storage
                or not self.pay(len(frame),False)):
            return
        net.spent[3]+=delta
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        self.mark(3,t,frame,known)
        self.transit=frame,False
        self.piggybacks+=1
