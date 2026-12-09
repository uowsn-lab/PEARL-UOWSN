"""Coalesce optional optical and gateway work within existing 30-second wakes."""
from .anchor_checkpoint import AnchorReplay,status_payload,status_items,apply_status
from .relay_prefix import frame_cost


class WindowReplay(AnchorReplay):
    def __init__(self,g,inputs,seed,conditions,budget,r_limit=1,gate=15,raw_positive=True):
        super().__init__(g,inputs,seed,conditions,budget,0,4,4,3,.0)
        self.r_limit,self.gate,self.raw_positive=r_limit,gate,raw_positive
        self.round_tx={}
        self.y_round=None
        self.rf_round=None
        for node in (2,4) if g.branch else (2,):
            assert self.net.keep(node,2)
        assert self.net.keep(3,1)

    def relay_slot(self,t,edge,sample,routine=False):
        if t>=0 or edge!=2:
            return super().relay_slot(t,edge,sample,routine)
        node=4 if self.g.branch and (t//5)%2 else 2
        epoch=t//30
        previous,count=self.round_tx.get(node,(None,0))
        if previous!=epoch:
            count=0
        if count>=self.r_limit:
            return
        before=self.net.spent[node]
        super().relay_slot(t,edge,sample,routine)
        if self.net.spent[node]>before:
            self.round_tx[node]=(epoch,count+1)

    def transfer(self,t,background,routine):
        self.observe(3,t)
        epoch=t//30
        if not background and (self.y_round==epoch or (t%30<self.gate and not routine)):
            return False
        g,net=self.g,self.net
        base=10 if background else 8
        p=status_payload(self.status(),self.y_sent,min(24,g.capacities[3])-base)
        if not p:
            return False
        changed=[(i,v) for i,v in status_items(p,self.max_slots) if v!=3 and self.y_sent[i]!=v]
        urgent=any(v==1 or (self.raw_positive and v==2) for i,v in changed)
        if not background and not routine and len(changed)<self.batch and not urgent:
            return False
        n=base+len(p)
        dc=frame_cost(n)-(frame_cost(10) if background else 0)
        if (net.stored[3]+n>net.config.storage or net.spent[3]+dc>g.battery
                or self.external[0]+int(not background)>g.battery
                or not self.pay(len(p) if background else n,routine)):
            return False
        net.spent[3]+=dc
        self.external[0]+=int(not background)
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        for i,v in status_items(p,self.max_slots):
            apply_status(self.y_sent,i,v)
            apply_status(self.primary,i,v)
        if not background:
            self.y_round=epoch
        self.rf_dirty=True
        self.last_rf=t
        self.pending_rf=(p,True) if routine else None
        return True
