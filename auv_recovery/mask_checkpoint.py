"""Push a paid, causal candidate selector to X before forwarding witnesses."""
from .compact_witness import packet,decode
from .mobile_checkpoint import MobileCheckpoint
from .relay_prefix import UNKNOWN,conjunction,frame_cost


class MaskCheckpoint(MobileCheckpoint):
    def __init__(self,g,inputs,seed,conditions,budget,pace=.7):
        super().__init__(g,inputs,seed,conditions,budget,5,pace)
        self.selector=[UNKNOWN]*self.max_slots
        self.mask_attempts=[0]*self.max_slots
        self.a_last=-10**10
        self.selector_cost=0
        self.confirmed=None
        self.terminal_sent=False
        assert self.net.keep(0,(self.max_slots+1)//2+1)
        assert self.net.keep(1,(self.max_slots+3)//4)

    def vector(self,node):
        if node==1:
            return [conjunction(self.selector[i],self.obs["X"][j])
                    for i,j in enumerate(self.hours[1])]
        return super().vector(node)

    def relay_slot(self,t,edge,sample,routine=False):
        if edge!=0:
            return super().relay_slot(t,edge,sample,routine)
        self.observe(0,t)
        g,net=self.g,self.net
        if (t//5+g.shifts[0])%4==0 or net.spent[0]+3>g.battery:
            return
        vals=[int(j in self.announced) for j in self.hours[0]]
        best=None
        high=0
        for i in range(0,len(vals),8):
            for end in {len(vals),min(len(vals),i+8),min(len(vals),i+16)}:
                sub=vals[i:end]
                if not sub:
                    continue
                p=packet(i,sub)
                if 8+len(p)>g.capacities[0]:
                    continue
                new=sum(self.mask_attempts[j]==0 for j in range(i,end))
                if t<0 and not routine and new<4 and len(self.announced)<len(g.ids):
                    continue
                gain=sum((1 if not self.mask_attempts[j] else .2 if self.mask_attempts[j]==1 and
                          t-self.a_last>=10 else 0)/(1+j/25) for j in range(i,end))
                if gain/(8+len(p))>high:
                    high,best=gain/(8+len(p)),p
        if best is None:
            return
        n=8+len(best)
        if (net.spent[0]+frame_cost(n)>g.battery or net.spent[1]+1>g.battery or
                max(net.stored[0],net.stored[1])+n>net.config.storage or t<0 and not self.pay(n,routine)):
            return
        for node in (0,1):
            net.peak[node]=max(net.peak[node],net.stored[node]+n)
        net.spent[0]+=frame_cost(n)
        net.spent[1]+=1
        self.a_last=t
        if t>=0:
            self.after+=n
        self.selector_cost+=n
        i,vs=decode(best)
        for j,v in enumerate(vs,i):
            self.mask_attempts[j]=min(15,self.mask_attempts[j]+1)
            if sample>=self.losses[n]:
                self.selector[j]=v

    def certificate(self):
        for i,v in enumerate(self.vector(3)):
            if v==UNKNOWN:
                return None
            if v==1:
                return i
        return None

    def service(self,t,sample,routine,attempted):
        self.observe(3,t)
        cert=self.certificate()
        if cert is None:
            if routine:
                return super().service(t,sample,True,attempted)
            return
        if self.terminal_sent or self.transit or self.net.spent[3]+frame_cost(10)>self.g.battery:
            return
        if self.external[0]+1<=self.g.battery and self.pay(10,routine):
            self.net.spent[3]+=frame_cost(10)
            self.external[0]+=1
            self.transit=bytes((255,cert)),routine
            self.terminal_sent=True
            if routine:
                attempted[0]=True

    def radio(self,t):
        if self.transit and self.transit[0][0]==255:
            frame,routine=self.transit
            self.transit=None
            if self.external[0]+frame_cost(10)<=self.g.battery and self.pay(10,routine):
                self.external[0]+=frame_cost(10)
                i=frame[1]
                self.delivered[:i]=[0]*i
                self.delivered[i]=1
            return
        return super().radio(t)
