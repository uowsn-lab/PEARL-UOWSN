"""Causal, charged pre-failure prefix replication and a ready-proof benchmark."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from random import Random

from .relay_prefix import FRAME_HEADER, UNKNOWN, conjunction, frame_cost, pack, unpack, verdict


def release(slot_index, completed, next_close=3600):
    """Hour-close time in seconds relative to the failure at slot zero."""
    return (slot_index-completed)*3600+next_close


def geometry(g, hub):
    travel, outbound = g.origin[hub]
    back, inbound = g.recovery[hub]
    arrival = g.bootstrap+travel
    last = min(g.deadline-back-4, arrival+g.energy4-g.bootstrap-outbound-inbound-2)
    return arrival, last


def choose_hub(g, hubs):
    # Only announced poses/deadlines and public mobile-slot grants enter this choice.
    def key(h):
        arrival, last = geometry(g, h)
        first = arrival+(4-arrival)%5
        return (max(0, (last-first)//5+1), -first)
    return max(hubs, key=key)


def ideal(g, obs, noise, losses, completed, hubs="XY", next_close=3600):
    """Free at both hubs only up to the failure. No future observation is preloaded."""
    hub = choose_hub(g, hubs)
    arrival, last = geometry(g, hub)
    states = [conjunction(obs["X"][j],obs["Y"][j]) if release(j,completed,next_close)<=0
              else UNKNOWN for j in g.ids]
    result = verdict(states)
    # For the standard offset every later observation is beyond the deadline.
    assert next_close>g.deadline
    spent = 0
    for t in range(arrival+(4-arrival)%5,last+1,5):
        if result is None or spent+frame_cost(10)>g.battery:
            break
        spent += frame_cost(10)
        if noise[t]>=losses[10]:
            return result
    return None


@dataclass(frozen=True)
class Config:
    prefix: int
    copies: int = 1
    storage: int = 128
    use_origin: bool = False
    batch: int = 1


class Prepared:
    """A names a released candidate, X adds its state, Y verifies the ordered prefix."""
    def __init__(self, g, obs, config):
        self.g,self.obs,self.config=g,obs,config
        self.queues=[deque() for _ in range(5)]
        self.spent=[0]*5
        # Four persistent control bytes per node cover scope, frontier/result,
        # last forwarded rank and a ready flag. Charge packet buffers separately.
        self.stored=[4]*5
        self.peak=[4]*5
        self.forwarded=[None]*5
        self.ready={}
        self.prefix={}
        self.front=0
        self.pending=[]
        width=min(g.capacities[:3])-FRAME_HEADER
        self.batch=max(n for n in range(1,config.batch+1) if 1+n+(n+3)//4<=width)
        self.wire=[0,0]
        self.drops=0
        self.manifest=len(g.ids)+1+g.bootstrap*FRAME_HEADER
        payload=len(g.ids)+1
        width=g.capacities[0]-FRAME_HEADER
        self.spent[0]=sum(frame_cost(FRAME_HEADER+min(width,payload-off)) for off in range(0,payload,width))

    def keep(self, node, size):
        if self.stored[node]+size>self.config.storage:
            self.drops+=1
            return False
        self.stored[node]+=size
        self.peak[node]=max(self.peak[node],self.stored[node])
        return True

    def enqueue(self, node, peer, payload):
        size=FRAME_HEADER+len(payload)
        assert size<=self.g.capacities[2 if node==4 else node]
        if self.keep(node,size):
            self.queues[node].append([peer,payload,self.config.copies])

    def announce(self, rank, window):
        if 0 not in self.ready and self.keep(0,2):
            self.pending.append((rank,window))
            if len(self.pending)==self.batch or rank==len(self.g.ids)-1:
                self.flush()

    def flush(self):
        if self.pending:
            # Split if a full source buffer previously dropped a candidate.
            group=[]
            for rank,j in self.pending:
                if group and rank!=group[-1][0]+1:
                    self.enqueue(0,1,bytes([group[0][0]]+[v for _,v in group]))
                    group=[]
                group.append((rank,j))
            self.stored[0]-=2*len(self.pending)
            self.enqueue(0,1,bytes([group[0][0]]+[v for _,v in group]))
            self.pending.clear()

    def accept(self, node, payload):
        if node in self.ready:
            return
        if node in (1,2,4):
            if self.forwarded[node]==payload[0]:
                return
            self.forwarded[node]=payload[0]
        if node==1:
            rank=payload[0]
            relay=4 if self.g.branch and (rank//self.batch)%2 else 2
            self.enqueue(1,relay,payload+pack([self.obs["X"][j] for j in payload[1:]],2))
        elif node in (2,4):
            self.enqueue(node,3,payload)
        elif node==3:
            rank=payload[0]
            # Source count is uniquely determined by frame length for this format.
            count=next(n for n in range(1,self.batch+1) if 1+n+(n+3)//4==len(payload))
            values=unpack(payload[1+count:],count,2)
            for i,(j,x) in enumerate(zip(payload[1:1+count],values,strict=True),rank):
                if i>=self.front and i not in self.prefix and self.keep(node,2):
                    self.prefix[i]=conjunction(x,self.obs["Y"][j])
            while self.prefix.get(self.front)==0:
                del self.prefix[self.front]
                self.front+=1
                self.stored[node]-=2
            if self.front==len(self.g.ids) or self.prefix.get(self.front)==1:
                self.ready[node]=-1 if self.front==len(self.g.ids) else self.front
                self.stored[node]-=2*len(self.prefix)
                self.prefix.clear()
                if self.g.return_edge and self.config.use_origin:
                    self.enqueue(3,0,bytes((len(self.g.ids),self.ready[node]%256)))
        elif node==0:
            scope,raw=payload
            assert scope==len(self.g.ids)
            self.ready[node]=-1 if raw==255 else raw

    def grant(self, t, edge, sample, losses):
        if edge==4 or (t//5+self.g.shifts[edge])%4==0:
            return
        node=4 if self.g.branch and edge==2 and (t//5)%2 else edge
        if not self.queues[node]:
            return
        item=self.queues[node][0]
        peer,payload,left=item
        size=FRAME_HEADER+len(payload)
        # Y reserves one terminal transmission. A already reserved its bootstrap.
        reserve=frame_cost(10) if node==3 else 0
        if self.spent[node]+frame_cost(size)+reserve<=self.g.battery and self.spent[peer]+1<=self.g.battery-(frame_cost(10) if peer==3 else 0):
            self.spent[node]+=frame_cost(size)
            self.spent[peer]+=1
            self.wire[int(t>=0)]+=size
            if sample>=losses[size]:
                self.accept(peer,payload)
        if left==1:
            self.queues[node].popleft()
            self.stored[node]-=size
        else:
            item[2]-=1


@lru_cache(8192)
def early_period(seed,period):
    rng=Random(f"{seed}/{period}")
    order=list(range(4))
    rng.shuffle(order)
    return order+[4],[rng.random() for _ in range(5)]


def paid(g, inputs, seed, completed, config, next_close=3600, diagnostics=False, mobile_loss_factor=1):
    obs,noise,losses,calendar=inputs
    sim=Prepared(g,obs,config)
    batches={}
    for rank,j in enumerate(g.ids):
        due=release(j,completed,next_close)
        # A frame may be made only after its candidate and source window exist.
        send=due if rank<config.prefix else max(0,due)
        if send<g.deadline:
            batches.setdefault(send,[]).append((rank,j))
    def announce(t):
        for rank,j in batches.get(t,()):
            sim.announce(rank,j)

    for start in sorted(t for t in batches if t<0):
        announce(start)
        # Candidate releases are one hour or more apart. Deterministic local seed
        # supplies the same pre-failure grants and erasures to every configuration.
        t=start
        while t<0 and any(sim.queues):
            period=t//5
            grants,samples=early_period(seed,period)
            for offset in range(t%5,5):
                slot=5*period+offset
                sim.grant(slot,grants[offset],samples[offset],losses)
            t=5*(period+1)
            assert t-start<3600
    arrival,last=geometry(g,"Y")
    origin_ok=(config.use_origin and 0 in sim.ready and
               g.bootstrap+g.abort_return[0]+3<=g.deadline and
               g.bootstrap+g.abort_return[1]+1<=g.energy4)
    # Piggyback the two certificate bytes only if existing frames have room.
    origin_ok=origin_ok and len(g.ids)+3<=g.bootstrap*(g.capacities[0]-FRAME_HEADER)
    if origin_ok:
        width=g.capacities[0]-FRAME_HEADER
        last_size=FRAME_HEADER+(len(g.ids)%width)+1
        delta=frame_cost(last_size+2)-frame_cost(last_size)
        origin_ok=sim.spent[0]+delta<=g.battery
        if origin_ok:
            sim.spent[0]+=delta
    # Fixed mission scope k is public. Pad unopened window identifiers instead
    # of exposing future candidates in the bootstrap manifest on mixed replays.
    known=[j for j in g.ids if release(j,completed,next_close)<=0]
    bootstrap=bytes([len(known)]+known)+bytes(len(g.ids)-len(known))
    output=None
    if origin_ok:
        bootstrap+=bytes((len(g.ids),sim.ready[0]%256))
        scope,rank=bootstrap[-2:]
        assert scope==len(g.ids) and (rank==255 or rank<bootstrap[0])
        output=-1 if rank==255 else rank
    ready_at_fault=sim.ready.get(3)
    received_at=None
    attempts=0
    for t in range(g.deadline):
        announce(t)
        if t==0 or t in batches:
            sim.flush()
        edge=calendar[t]
        if edge!=4 and t>=g.bootstrap:
            sim.grant(t,edge,noise[t],losses)
        elif (output is None and arrival<=t<=last and 3 in sim.ready
              and sim.spent[3]+frame_cost(10)<=g.battery):
            sim.spent[3]+=frame_cost(10)
            sim.wire[1]+=10
            attempts+=1
            terminal_loss=losses[10] if mobile_loss_factor==1 else 1-(1-losses[10])**mobile_loss_factor
            if noise[t]>=terminal_loss:
                scope,rank=bytes((len(g.ids),sim.ready[3]%256))
                assert scope==len(g.ids)
                output=-1 if rank==255 else rank
                received_at=t
    if received_at is not None:
        time=received_at+1+g.recovery["Y"][0]+3
        energy=g.bootstrap+g.origin["Y"][1]+received_at+1-arrival+g.recovery["Y"][1]+1
    elif origin_ok or arrival>last:
        time=g.bootstrap+g.abort_return[0]+3
        energy=g.bootstrap+g.abort_return[1]+1
    else:
        time=last+1+g.recovery["Y"][0]+3
        energy=g.bootstrap+g.origin["Y"][1]+last+1-arrival+g.recovery["Y"][1]+1
    assert time<=g.deadline and energy<=g.energy4 and max(sim.spent)<=g.battery
    result=dict(output=output, time=time, energy4=energy, origin=origin_ok,
                before=sim.wire[0],after=sim.wire[1]+sim.manifest+2*int(origin_ok)+10,
                storage=max(sim.peak), node_energy=max(sim.spent),drops=sim.drops)
    if diagnostics:
        result.update(y_at_fault=ready_at_fault,y_at_deadline=sim.ready.get(3),attempts=attempts,
                      feasible_y=arrival+(4-arrival)%5<=last)
    return result
