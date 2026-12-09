"""Repair requests carrying candidate identifiers and bounded, complementary copies."""
from .prepared_recovery import geometry
from .relay_prefix import FRAME_HEADER, frame_cost, pack
from .salvage import WitnessRelay
from .shore_checkpoint import Relay, Replay

# Ordinary batches have ranks 0..23. Ranks 32..55 mark replay at Y.
# 64..87 denote a repair command carrying evidence for a full batch.
COMMAND=255
DATA_COMMAND=64


class PlacementRelay(WitnessRelay):
    def __init__(self,g,obs,x_bytes,carry,total_bytes=32):
        if not 0<=x_bytes<=total_bytes:
            raise ValueError("invalid witness allocation")
        super().__init__(g,obs,"post_only",0,x_bytes)
        self.carry=carry
        self.at_relay={2:{},4:{}}
        self.relay_cap=(total_bytes-x_bytes)//(2 if g.branch else 1)
        self.total_bytes=total_bytes
        self.peak_copies=0

    def enqueue(self,node,peer,payload):
        prior=len(self.queues[node])
        super().enqueue(node,peer,payload)
        if (node in self.at_relay and self.clock<0 and payload[0]<32
                and len(self.queues[node])>prior):
            items=self.at_relay[node]
            size=self.size(payload)
            if size<=self.relay_cap and payload[0] not in items:
                def density(p):
                    return self.value(p)/self.size(p)
                while items and sum(map(self.size,items.values()))+size>self.relay_cap:
                    worst=min(items,key=lambda k:density(items[k]))
                    if density(items[worst])>=density(payload):
                        break
                    self.stored[node]-=self.size(items.pop(worst))
                if sum(map(self.size,items.values()))+size<=self.relay_cap and self.keep(node,size):
                    items[payload[0]]=payload
        occupied=sum(self.size(p) for _,p in self.saved.values())
        occupied+=sum(self.size(p) for items in self.at_relay.values() for p in items.values())
        assert occupied<=self.total_bytes
        self.peak_copies=max(self.peak_copies,occupied)

    def send_once(self,node,peer,payload):
        q=self.queues[node]
        before=len(q)
        self.enqueue(node,peer,payload)
        if len(q)>before:
            q[-1][2]=1
            return True
        return False

    def accept(self,node,payload):
        if payload[0]<DATA_COMMAND:
            return super().accept(node,payload)
        if node==1:
            if self.activated:
                return
            self.activated=True
            groups=dict(self.saved)
            for _,p in groups.values():
                self.stored[1]-=self.size(p)
            self.saved.clear()
            if payload[0]!=COMMAND:
                rank=payload[0]-DATA_COMMAND
                ids=payload[1:]
                relay=4 if self.g.branch and (rank//self.batch)%2 else 2
                groups[rank]=(relay,bytes((rank,))+ids+pack([self.obs["X"][j] for j in ids],2))
            contacted=set()
            for peer,p in sorted(groups.values(),key=lambda item:-self.value(item[1])/frame_cost(8+len(item[1]))):
                sent=self.send_once(1,peer,bytes((DATA_COMMAND+p[0],))+p[1:])
                if sent:
                    contacted.add(peer)
            for peer in ((2,4) if self.g.branch else (2,)):
                if self.relay_cap and peer not in contacted:
                    self.send_once(1,peer,bytes((COMMAND,)))
            return
        if node not in self.at_relay:
            raise ValueError("received a repair command outside the forward path")
        first=None
        if payload[0]!=COMMAND:
            first=payload[0]-DATA_COMMAND
            self.send_once(node,3,bytes((32+first,))+payload[1:])
        # Draining the cache is the activation marker. A later tagged frame
        # still gets forwarded and consumes its actual bytes and energy.
        items=self.at_relay[node]
        for p in sorted(items.values(),key=lambda p:-self.value(p)/frame_cost(8+len(p))):
            self.stored[node]-=self.size(p)
            if p[0]!=first:
                if self.send_once(node,3,bytes((32+p[0],))+p[1:]):
                    self.replays+=1
        items.clear()


class PlacementReplay(Replay):
    def __init__(self,g,inputs,seed,conditions,budget,x_bytes,carry,total_bytes=32,spacing=0):
        super().__init__(g,inputs,seed,conditions,budget,"priority")
        self.net=PlacementRelay(g,self.obs,x_bytes,carry,total_bytes)
        self.spacing=spacing
        self.last_tx={}
        if spacing:
            # One saturating cooldown byte per transmitter, within node RAM.
            for node in (0,1,2,3,4) if g.branch else (0,1,2,3):
                assert self.net.keep(node,1)

    def relay_slot(self,t,edge,sample,routine=False):
        node=4 if self.g.branch and edge==2 and (t//5)%2 else edge
        queue=self.net.queues[node]
        if t<0 and self.spacing and queue:
            if queue[0][2]==1 and t-self.last_tx.get(node,t-self.spacing)<self.spacing:
                return
            before=self.net.wire[0]
            super().relay_slot(t,edge,sample,routine)
            if self.net.wire[0]>before:
                self.last_tx[node]=t
            return
        super().relay_slot(t,edge,sample,routine)

    def sortie(self,start=0):
        net=self.net
        net.clock=start
        if (net.carry or net.total_bytes) and 0 not in net.ready and self.g.bootstrap+start+10<=geometry(self.g,"Y")[1]:
            # A can regenerate candidate IDs locally. Carry the earliest batch
            # within both A->X and X->relay frame limits; no feedback is assumed.
            ids=self.g.ids[:net.batch]
            command=bytes((DATA_COMMAND,))+bytes(ids) if net.carry else bytes((COMMAND,))
            n=len(net.queues[0])
            net.enqueue(0,1,command)
            if len(net.queues[0])>n:
                net.queues[0].rotate(1)
        return super().sortie(start)
