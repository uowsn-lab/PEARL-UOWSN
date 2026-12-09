"""Role-specific admission and coalescing for the existing checkpoint path."""
from .mobile_checkpoint import MobileCheckpoint
from .relay_prefix import UNKNOWN,frame_cost
from .witness_words import candidates,unpack_word


class RoleReplay(MobileCheckpoint):
    def __init__(self,g,inputs,seed,conditions,budget,setting):
        src,relay,gateway,pace,retries=setting
        super().__init__(g,inputs,seed,conditions,budget,src,pace)
        self.batches={1:src,2:relay,4:relay,3:gateway}
        self.retries=retries
        self.fallback_count=0
        self.side_known=[False]*self.max_slots
        assert self.net.keep(3,(self.max_slots+7)//8)

    def packet_for(self,node,t,routine,capacity=None):
        self.batch=self.batches[node]
        offered=super().packet_for(node,t,routine,capacity)
        if offered and node!=3:
            _,frame,count=offered
            key=node,frame[0]%64
            if count==self.snapshots.get(key,0) and self.repeats.get(key,0)>=self.retries[node==1]:
                return None
        return offered

    def piggyback(self,t):
        super().piggyback(t)
        if self.transit:
            return
        # Reuse the otherwise idle two payload bytes on a narrow port. No
        # transmission beyond the ordinary telemetry slot is granted here.
        vals=tuple(self.vector(3))
        best=None
        gain=0
        for word in candidates(self.max_slots,vals):
            i,vs=unpack_word(self.max_slots,word)
            score=sum((1+(v==1)*3)/(1+j/16) for j,v in enumerate(vs,i)
                      if v!=UNKNOWN and not self.side_known[j])
            if score>gain:
                gain,best=score,word
        if best is not None and self.pay(2,False):
            i,vs=unpack_word(self.max_slots,best)
            for j,v in enumerate(vs,i):
                if v!=UNKNOWN:
                    self.side_known[j]=True
            self.net.peak[3]=max(self.net.peak[3],self.net.stored[3]+12)
            self.transit=best.to_bytes(2,"little"),None
            self.fallback_count+=1

    def radio(self,t):
        if self.transit and self.transit[1] is None:
            raw,_=self.transit
            self.transit=None
            if self.external[0]+frame_cost(10)<=self.g.battery and self.pay(10,False):
                self.external[0]+=frame_cost(10)
                i,vs=unpack_word(self.max_slots,int.from_bytes(raw,"little"))
                for j,v in enumerate(vs,i):
                    if v!=UNKNOWN:
                        assert self.delivered[j] in (v,UNKNOWN)
                        self.delivered[j]=v
            return
        super().radio(t)
