"""Locally protect the validator's energy for future observation disclosures."""
from .anchor_checkpoint import AnchorReplay
from .relay_prefix import frame_cost


class DutyReplay(AnchorReplay):
    def __init__(self,g,inputs,seed,conditions,budget,rate=2.5,mode="reserve"):
        super().__init__(g,inputs,seed,conditions,budget,0,5,4,3,.55)
        self.rate=rate
        self.mode=mode
        self.slept=0

    def scarce(self,t):
        remaining=max(0,self.max_slots-len(self.hours[3]))
        return self.g.battery-self.net.spent[3]<3+self.rate*remaining

    def relay_slot(self,t,edge,sample,routine=False):
        if edge!=2 or t>=0:
            return super().relay_slot(t,edge,sample,routine)
        hour=self.g.n-1+(t+30)//3600
        # Y can shut its own optional receiver without sending an ACK. The
        # sender and byte budget still pay for the attempted transmission.
        sleep=(self.scarce(t) and (self.mode=="strict" or not routine) and
               (self.mode!="negative" or self.obs["Y"][hour]!=1))
        if not sleep:
            return super().relay_slot(t,edge,sample,routine)
        prior=self.net.spent[3]
        super().relay_slot(t,edge,-1.,routine)
        if self.net.spent[3]>prior:
            assert self.net.spent[3]==prior+1
            self.net.spent[3]=prior
            self.slept+=1

    def transfer(self,t,background,routine):
        if not background and not routine and self.scarce(t):
            self.observe(3,t)
            # A new local positive may be the true target. Admit an explicit
            # report for it even when earlier optional receptions were skipped.
            vals=self.status()
            if not any(v in (1,2) and prev==3 for v,prev in zip(vals,self.y_sent)):
                return False
        return super().transfer(t,background,routine)
