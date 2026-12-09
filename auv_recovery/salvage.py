"""Local X witness retention, pre-failure repetition and a charged post-failure replay."""
from math import ceil

from .prepared_recovery import geometry
from .relay_prefix import FRAME_HEADER, frame_cost, unpack
from .shore_checkpoint import Relay, Replay


class WitnessRelay(Relay):
    def __init__(self,g,obs,mode,price,cache_bytes):
        super().__init__(g,obs,"priority")
        self.mode,self.price,self.cache_bytes=mode,price,cache_bytes
        self.saved={}
        self.clock=0
        self.activated=False
        self.replays=0
        self.opportunity_end=geometry(g,"Y")[1]

    def value(self,payload):
        first=payload[0]
        n=next(n for n in range(1,self.batch+1) if 1+n+ceil(n/4)==len(payload))
        local=unpack(payload[1+n:],n,2)
        # This batch can discharge n earlier obligations. A local positive can
        # also identify a true event when the other station is positive.
        joint_rate=self.g.rates[0]*self.g.rates[1]
        return (1-joint_rate)**first*(n+self.g.rates[1]*local.count(1))

    def size(self,payload):
        return len(payload)+2  # destination and payload length

    def retain(self,peer,payload):
        size=self.size(payload)
        if payload[0] in self.saved or size>self.cache_bytes:
            return
        score=self.value(payload)/size
        while sum(self.size(p) for _,p in self.saved.values())+size>self.cache_bytes:
            worst=min(self.saved,key=lambda k:self.value(self.saved[k][1])/self.size(self.saved[k][1]))
            if self.mode=="fixed" or self.value(self.saved[worst][1])/self.size(self.saved[worst][1])>=score:
                return
            _,old=self.saved.pop(worst)
            self.stored[1]-=self.size(old)
        if self.keep(1,size):
            self.saved[payload[0]]=(peer,payload)

    def enqueue(self,node,peer,payload):
        count=len(self.queues[node])
        super().enqueue(node,peer,payload)
        if node!=1 or len(self.queues[node])==count or self.clock>=0 or payload[0]>=32:
            return
        if self.mode!="pre_only":
            self.retain(peer,payload)
        if self.mode in ("fixed","post_only"):
            return
        nbytes=FRAME_HEADER+len(payload)
        # A retained group can travel X -> relay -> Y following the recovery
        # command A -> X. Estimate successful delivery on the public calendar.
        windows=max(0,(self.opportunity_end-self.g.bootstrap)//5)
        rescue=(min(1,windows/(4 if self.g.branch else 3))*(1-self.g.loss)**3
                if payload[0] in self.saved and self.mode!="pre_only" else 0.)
        cost=self.price*(nbytes/16)*(1+self.spent[1]/self.g.battery)
        copies=1
        while copies<3 and self.value(payload)*(1-rescue)*(1-self.g.loss)*self.g.loss**copies>cost:
            copies+=1
        self.queues[1][-1][2]=copies

    def accept(self,node,payload):
        if node==1 and payload==b"\xff":
            if self.activated:
                return
            self.activated=True
            slots=max(0,(self.opportunity_end-self.clock-5)//5)
            available=self.g.battery-self.spent[1]
            items=list(self.saved.values())
            if self.mode!="fixed":
                items.sort(key=lambda item:-self.value(item[1])/frame_cost(FRAME_HEADER+len(item[1])))
            for peer,data in items:
                self.stored[1]-=self.size(data)
                cost=frame_cost(FRAME_HEADER+len(data))
                if slots>0 and available>=cost:
                    count=len(self.queues[1])
                    super().enqueue(1,peer,bytes((32+data[0],))+data[1:])
                    if len(self.queues[1])>count:
                        self.queues[1][-1][2]=1
                        slots-=1
                        available-=cost
                        self.replays+=1
            self.saved.clear()
            return
        super().accept(node,payload)

    def grant(self,t,edge,sample,losses):
        self.clock=t
        super().grant(t,edge,sample,losses)


class JointReplay(Replay):
    def __init__(self,g,inputs,seed,conditions,budget,mode,price,cache_bytes):
        super().__init__(g,inputs,seed,conditions,budget,"priority")
        self.net=WitnessRelay(g,inputs[0],mode,price,cache_bytes)

    def sortie(self,start=0):
        net=self.net
        net.clock=start
        if (net.mode!="pre_only" and 0 not in net.ready and
                self.g.bootstrap+start+10<=net.opportunity_end):
            # The AUV is co-located with A at bootstrap. Only A knows it arrived.
            # X sees the recovery command only after a paid, unerased optical hop.
            count=len(net.queues[0])
            net.enqueue(0,1,b"\xff")
            if len(net.queues[0])>count:
                net.queues[0].rotate(1)
        return super().sortie(start)
