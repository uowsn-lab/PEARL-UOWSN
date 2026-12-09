"""Late binding of a candidate manifest to time-indexed optical checkpoints."""
from math import ceil, comb

from .relay_prefix import FRAME_HEADER, UNKNOWN, conjunction, frame_cost, pack, unpack, verdict
from .shore_checkpoint import Replay


def manifest_prefix(ids,n):
    """One eight-byte payload. The mission scope and window universe are public."""
    k=len(ids)
    m=max(i for i in range(k+1) if comb(n,i)<=1<<64)
    value=sum(comb(j,i+1) for i,j in enumerate(ids[:m]))
    size=max(1,((comb(n,m)-1).bit_length()+7)//8)
    return value.to_bytes(size,"little"),m


def decode_manifest(data,n,m):
    value=int.from_bytes(data,"little")
    ids=[]
    upper=n-1
    for i in range(m,0,-1):
        while comb(upper,i)>value:
            upper-=1
        ids.append(upper)
        value-=comb(upper,i)
        upper-=1
    return ids[::-1]


def encode_page(index,values):
    """Immutable pages. Binary representation when complete, ternary otherwise."""
    if UNKNOWN not in values:
        return bytes((index,))+pack(values,1)
    value=sum(v*3**i for i,v in enumerate(values))
    size=((3**len(values)-1).bit_length()+7)//8
    return bytes((128+index,))+value.to_bytes(size,"little")


def decode_page(packet,count):
    if packet[0]<128:
        return unpack(packet[1:],count,1)
    value=int.from_bytes(packet[1:],"little")
    values=[]
    for _ in range(count):
        value,r=divmod(value,3)
        values.append(r)
    return values


class ArchiveReplay(Replay):
    """X streams dated observations; Y joins against local history, then checkpoints."""
    def __init__(self,g,inputs,seed,conditions,budget,repetitions=2,span=48):
        super().__init__(g,inputs,seed,conditions,budget,"priority")
        self.repetitions=repetitions
        width=min(g.capacities[1:4])-FRAME_HEADER-1
        self.page=min(span,max(i for i in range(1,256) if 3**i<=256**width))
        self.count=ceil(g.n/self.page)
        self.counters={node:[0]*self.count for node in (1,2,3,4)}
        self.last={}
        self.pages={2:{},3:{},4:{}}
        self.durable={}
        self.transit=None
        # Counters and one cooldown clock per participating node. Source
        # histories are the same read-only sensor histories as the baseline.
        for node in (1,2,3,4) if g.branch else (1,2,3):
            assert self.net.keep(node,self.count+1)
        self.net.announce=lambda rank,window: None

    def size_of(self,i):
        return min(self.page,self.g.n-i*self.page)

    def save(self,node,p):
        i=p[0]%128
        if i not in self.pages[node] and self.net.keep(node,len(p)+1):
            self.pages[node][i]=p

    def closed(self,t):
        # Window j closes at (j-n+1)*3600-30 under the original experiment.
        hours=min(self.g.n,max(0,self.g.n+(t+30)//3600))
        return self.count if hours==self.g.n else hours//self.page

    def choose(self,node,available,t):
        counts=self.counters[node]
        return min((i for i in available if counts[i]<self.repetitions and
                    (counts[i]==0 or t-self.last.get(node,-10**9)>=10)),
                   key=lambda i:(i//3,counts[i],i),default=None)

    def relay_slot(self,t,edge,sample,routine=False):
        g,net=self.g,self.net
        if t>=0 or edge not in (1,2) or (t//5+g.shifts[edge])%4==0:
            return
        node=4 if g.branch and edge==2 and (t//5)%2 else edge
        available=range(self.closed(t)) if node==1 else self.pages[node]
        i=self.choose(node,available,t)
        if i is None:
            return
        lo=i*self.page
        if node==1:
            payload=encode_page(i,self.obs["X"][lo:lo+self.size_of(i)])
            dest=4 if g.branch and i%2 else 2
        else:
            payload=self.pages[node][i]
            dest=3
        n=FRAME_HEADER+len(payload)
        assert n<=g.capacities[edge]
        if (net.spent[node]+frame_cost(n)>g.battery or
                net.spent[dest]+1+(frame_cost(10) if dest==3 else 0)>g.battery or
                net.stored[node]+n>net.config.storage or not self.pay(n,routine)):
            return
        net.peak[node]=max(net.peak[node],net.stored[node]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        self.counters[node][i]+=1
        self.last[node]=t
        if sample>=self.losses[n]:
            if dest==3:
                values=decode_page(payload,self.size_of(i))
                payload=encode_page(i,[conjunction(v,self.obs["Y"][lo+j]) for j,v in enumerate(values)])
            self.save(dest,payload)

    def service(self,t,sample,routine,attempted):
        g,net=self.g,self.net
        if self.transit is not None:
            return
        i=next((i for i in sorted(self.pages[3]) if not self.counters[3][i]),None)
        if i is None:
            return
        p=self.pages[3][i]
        n=FRAME_HEADER+len(p)
        # Use the same serialized reliable access port as the primary checkpoint.
        if n>g.capacities[3] or net.spent[3]+frame_cost(n)+frame_cost(10)>g.battery:
            return
        if self.external[0]+1>g.battery or net.stored[3]+n>net.config.storage or not self.pay(n,routine):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=frame_cost(n)
        self.external[0]+=1
        self.transit=(p,routine)
        if routine:
            attempted[0]=True
        # No free shore ACK. Keep the local sent marker even if RF later fails.
        self.counters[3][i]=1

    def radio(self,t):
        if self.transit is None:
            return
        p,routine=self.transit
        self.transit=None
        n=FRAME_HEADER+len(p)
        if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
            self.external[0]+=frame_cost(n)
            self.durable[p[0]%128]=p

    def sortie(self,start=0):
        # Same reliable co-located bootstrap and single <=16-byte backup upload.
        # Return directly from A and bind the independently archived data at shore.
        g=self.g
        raw,m=manifest_prefix(g.ids,g.n)
        size=FRAME_HEADER+len(raw)
        self.after+=self.net.manifest+size
        if self.external[1]+1+frame_cost(size)<=g.battery:
            self.external[1]+=1+frame_cost(size)
            self.after+=size
            states=[UNKNOWN]*len(g.ids)
            for rank,j in enumerate(decode_manifest(raw,g.n,m)):
                i=j//self.page
                if i in self.durable:
                    states[rank]=decode_page(self.durable[i],self.size_of(i))[j%self.page]
            self.shore.states=states
            self.shore.result=verdict(states)
        return start+g.bootstrap+g.abort_return[0]+3,g.bootstrap+g.abort_return[1]+1
