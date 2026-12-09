"""Distributed exact time-range checkpoints, with per-hop recoding and late binding."""
from functools import lru_cache
from math import comb

from .relay_prefix import FRAME_HEADER, UNKNOWN, conjunction, frame_cost, pack, unpack
from .shore_checkpoint import Replay
from .time_archive import ArchiveReplay


@lru_cache(32768)
def compress(values):
    """Choose the shortest exact representation of a power-of-two range."""
    n=len(values)
    if all(v==values[0] for v in values):
        return values[0],b""
    if UNKNOWN not in values:
        options=[(3,pack(values,1))]
        changes=[j for j in range(1,n) if values[j]!=values[j-1]]
        if len(changes)<=8:
            d=len(changes)
            k=sum(comb(j-1,i+1) for i,j in enumerate(changes))
            nb=((comb(n-1,d)-1).bit_length()+7)//8
            options.append((6+2*(d-1)+values[0],k.to_bytes(nb,"little")))
        return min(options,key=lambda pair:len(pair[1]))
    code=sum(v*3**i for i,v in enumerate(values))
    ternary=code.to_bytes(((3**n-1).bit_length()+7)//8,"little")
    runs=bytes((v*64+nrun-1) for v,nrun in runs_of(values))
    return (5,runs) if len(runs)<len(ternary) else (4,ternary)


def runs_of(values):
    value=values[0]
    count=0
    for v in values:
        if v!=value or count==64:
            yield value,count
            value,count=v,0
        count+=1
    yield value,count


def expand(frame):
    start,tag=frame[:2]
    mode,power=divmod(tag,8)
    n=8<<power
    data=frame[2:]
    if mode<3:
        values=[mode]*n
    elif mode==3:
        values=unpack(data,n,1)
    elif mode==4:
        x=int.from_bytes(data,"little")
        values=[]
        for _ in range(n):
            x,v=divmod(x,3)
            values.append(v)
    elif mode==5:
        values=[v//64 for v in data for _ in range(1+v%64)]
    else:
        value=(mode-6)%2
        d=(mode-6)//2+1
        code=int.from_bytes(data,"little")
        flips=set()
        upper=n-2
        for i in range(d,0,-1):
            while comb(upper,i)>code:
                upper-=1
            flips.add(upper+1)
            code-=comb(upper,i)
            upper-=1
        values=[]
        for j in range(n):
            value^=j in flips
            values.append(value)
    assert len(values)==n
    return start*8,values


class RangeReplay(ArchiveReplay):
    def __init__(self,g,inputs,seed,conditions,budget,discount=.32,epoch=24,threshold=.22):
        Replay.__init__(self,g,inputs,seed,conditions,budget,"priority")
        self.discount=discount
        self.epoch=epoch
        self.threshold=threshold
        self.history={node:[UNKNOWN]*g.n for node in (2,3,4)}
        self.sent={node:[(0,0)]*(g.n//8) for node in (1,2,3,4)}
        self.last={}
        self.transit=None
        self.durable=[UNKNOWN]*g.n
        self.net.announce=lambda rank,window:None
        for node in (1,2,3,4) if g.branch else (1,2,3):
            # Two nibbles per group record known count and transmission count.
            storage=g.n//8+1+(0 if node==1 else g.n//4)
            assert self.net.keep(node,storage)
        self.cache={}
        self.version=[0]*5

    def local(self,node,hours):
        if node==1:
            return self.obs["X"][:hours]+[UNKNOWN]*(self.g.n-hours)
        if node==3:
            return [conjunction(a,b) for a,b in zip(self.history[node][:hours],self.obs["Y"][:hours])]+[UNKNOWN]*(self.g.n-hours)
        return self.history[node]

    def select(self,node,t,capacity):
        g=self.g
        hours=min(g.n,max(0,g.n+(t+30)//3600))
        hours=hours//self.epoch*self.epoch if hours<g.n else hours
        recent=t-self.last.get(node,-10**9)<10
        width=min(capacity,24,self.net.config.storage-self.net.stored[node])-FRAME_HEADER
        key=(hours,self.version[node],width,recent)
        if self.cache.get(node,(None,))[0]==key:
            return self.cache[node][1]
        local=self.local(node,hours)
        groups=g.n//8
        counts=[8-local[j:j+8].count(UNKNOWN) for j in range(0,g.n,8)]
        gains=[]
        for i,(available,(old,reps)) in enumerate(zip(counts,self.sent[node])):
            repeat=0 if recent or node==3 or reps>=5 else old*self.discount**reps
            gains.append((available-old+repeat)/(1+3*i/groups))
        best_score=self.threshold
        best=None
        for i,gain in enumerate(gains):
            if gain<=0:
                continue
            # Consider overlapping ranges. An already delivered leading block
            # carries no utility but would consume frame space.
            power=0
            total=0
            while i+(1<<power)<=groups:
                end=i+(1<<power)
                total+=sum(gains[i if not power else i+(1<<(power-1)):end])
                mode,data=compress(tuple(local[i*8:end*8]))
                if 2+len(data)<=width:
                    score=total/(FRAME_HEADER+2+len(data))
                    if score>best_score:
                        best_score=score
                        best=(bytes((i,mode*8+power))+data,counts[i:end])
                power+=1
        self.cache[node]=(key,best)
        return best

    def mark(self,node,t,frame,counts):
        self.last[node]=t
        self.version[node]+=1
        for i,known in enumerate(counts,frame[0]):
            old,reps=self.sent[node][i]
            self.sent[node][i]=(known,1 if known>old else min(15,reps+1))

    @staticmethod
    def merge(target,frame):
        start,values=expand(frame)
        changed=False
        for j,v in enumerate(values,start):
            if v!=UNKNOWN:
                assert target[j] in (UNKNOWN,v)
                changed|=target[j]==UNKNOWN
                target[j]=v
        return changed

    def relay_slot(self,t,edge,sample,routine=False):
        g,net=self.g,self.net
        if t>=0 or edge not in (1,2) or (t//5+g.shifts[edge])%4==0:
            return
        node=4 if g.branch and edge==2 and (t//5)%2 else edge
        if net.spent[node]+frame_cost(10)>g.battery:
            return
        offer=self.select(node,t,g.capacities[edge])
        if offer is None:
            return
        frame,counts=offer
        dest=(4 if g.branch and frame[0]%2 else 2) if node==1 else 3
        n=FRAME_HEADER+len(frame)
        if (net.spent[node]+frame_cost(n)>g.battery or
                net.spent[dest]+1+(frame_cost(10) if dest==3 else 0)>g.battery or
                net.stored[dest]+n>net.config.storage or not self.pay(n,routine)):
            return
        net.peak[node]=max(net.peak[node],net.stored[node]+n)
        net.peak[dest]=max(net.peak[dest],net.stored[dest]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        self.mark(node,t,frame,counts)
        if sample>=self.losses[n] and self.merge(self.history[dest],frame):
            self.version[dest]+=1

    def service(self,t,sample,routine,attempted):
        g,net=self.g,self.net
        if self.transit is not None or net.spent[3]+2*frame_cost(10)>g.battery:
            return
        offer=self.select(3,t,g.capacities[3])
        if offer is None:
            return
        frame,counts=offer
        n=FRAME_HEADER+len(frame)
        if (net.spent[3]+frame_cost(n)+frame_cost(10)>g.battery or self.external[0]+1>g.battery or
                not self.pay(n,routine)):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=frame_cost(n)
        self.external[0]+=1
        self.transit=(frame,routine)
        self.mark(3,t,frame,counts)
        if routine:
            attempted[0]=True

    def radio(self,t):
        if self.transit is not None:
            p,routine=self.transit
            self.transit=None
            n=FRAME_HEADER+len(p)
            if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
                self.external[0]+=frame_cost(n)
                self.merge(self.durable,p)

    def sortie(self,start=0):
        from .time_archive import manifest_prefix,decode_manifest
        from .relay_prefix import verdict
        g=self.g
        raw,m=manifest_prefix(g.ids,g.n)
        n=FRAME_HEADER+len(raw)
        self.after+=self.net.manifest+n
        if self.external[1]+1+frame_cost(n)<=g.battery:
            self.external[1]+=1+frame_cost(n)
            self.after+=n
            ids=decode_manifest(raw,g.n,m)
            self.shore.states=[self.durable[j] for j in ids]+[UNKNOWN]*(len(g.ids)-m)
            self.shore.result=verdict(self.shore.states)
        return start+g.bootstrap+g.abort_return[0]+3,g.bootstrap+g.abort_return[1]+1
