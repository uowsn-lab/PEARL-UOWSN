"""Causal hop-by-hop recoding of ordered candidates and one-sided witnesses."""
from functools import lru_cache
from math import comb

from .relay_prefix import FRAME_HEADER, UNKNOWN, conjunction, frame_cost
from .shore_checkpoint import Replay

WIDTHS=(1,2,3,4,6,8,12,24)


def subset_bytes(ids,n):
    size=((comb(n,len(ids))-1).bit_length()+7)//8
    value=sum(comb(j,i+1) for i,j in enumerate(ids))
    return value.to_bytes(size,"little")


def subset_read(data,n,k):
    value=int.from_bytes(data,"little")
    ids=[]
    for i in range(k,0,-1):
        low,high=i-1,n-1
        while low<high:
            mid=(low+high+1)//2
            if comb(mid,i)<=value:
                low=mid
            else:
                high=mid-1
        ids.append(low)
        value-=comb(low,i)
        n=low
    return ids[::-1]


@lru_cache(32768)
def wire(first,group,n,source):
    count=len(group)
    tag=bytes((first+32*WIDTHS.index(count),))
    if source:
        return tag+subset_bytes(group,n)
    # A zero predicate at X eliminates this rank for every possible Y value.
    # Only positive/unknown entries need the original timestamp at Y.
    mask=sum(v*3**i for i,(_,v) in enumerate(group))
    width=((3**count-1).bit_length()+7)//8
    ids=[j for j,v in group if v]
    return tag+mask.to_bytes(width,"little")+subset_bytes(ids,n)


def read_wire(frame,n,source):
    first=frame[0]%32
    count=WIDTHS[frame[0]//32]
    if source:
        return first,subset_read(frame[1:],n,count)
    width=((3**count-1).bit_length()+7)//8
    code=int.from_bytes(frame[1:1+width],"little")
    states=[]
    for _ in range(count):
        code,v=divmod(code,3)
        states.append(v)
    ids=iter(subset_read(frame[1+width:],n,sum(v!=0 for v in states)))
    return first,[(next(ids) if v else 0,v) for v in states]


class RankReplay(Replay):
    def __init__(self,g,inputs,seed,conditions,budget,copies=3,wait=3):
        super().__init__(g,inputs,seed,conditions,budget,"priority")
        self.copies=copies
        self.wait=wait
        k=len(g.ids)
        self.entries={node:[None]*k for node in (0,1,2,4)}
        self.attempts={node:[0]*k for node in self.entries}
        self.last={}
        self.best={}
        self.rev=[0]*5
        for node in (0,1,2,4) if g.branch else (0,1,2):
            # Timestamp, one trit (includes unreceived), and a 4-bit exposure
            # counter per rank; four existing control bytes cover scope/result.
            assert self.net.keep(node,k+(k+3)//4+(k+1)//2+1)
        self.net.announce=self.announce

    def announce(self,rank,j):
        self.entries[0][rank]=j
        self.rev[0]+=1
        self.net.released=rank+1

    def choose(self,node,t,edge,routine):
        entries=self.entries[node]
        counts=self.attempts[node]
        fresh=t-self.last.get(node,-10**9)>=10
        key=(self.rev[node],fresh,routine,t>=0)
        if self.best.get(node,(None,))[0]==key:
            return self.best[node][1]
        g=self.g
        best_score=0
        best=None
        for i,v in enumerate(entries):
            if v is None:
                continue
            for size in WIDTHS:
                block=entries[i:i+size]
                if len(block)!=size or None in block:
                    break
                frame=wire(i,tuple(block),g.n,node==0)
                if len(frame)+FRAME_HEADER>g.capacities[edge]:
                    break
                gains=[(.38**c if c<self.copies and (not c or fresh) else 0)/(1+j/6)
                       for j,c in enumerate(counts[i:i+size],i)]
                score=sum(gains)/(FRAME_HEADER+len(frame))
                # Delay building very small discretionary frames. Reliable
                # checkpoint grants and the fault-repair phase allow a flush.
                if node==0 and size<self.wait and not routine and t<0 and entries[-1] is None:
                    continue
                if score>best_score:
                    best_score,best=score,(i,size,frame)
        self.best[node]=(key,best)
        return best

    def learn(self,node,frame):
        first,items=read_wire(frame,self.g.n,node==1)
        if node==1:
            items=[(j if self.obs["X"][j] else 0,self.obs["X"][j]) for j in items]
        if node!=3:
            for i,v in enumerate(items,first):
                old=self.entries[node][i]
                assert old is None or old==v
                if old is None:
                    self.entries[node][i]=v
                    self.rev[node]+=1
            return
        net=self.net
        if 3 in net.ready:
            return
        for i,(j,x) in enumerate(items,first):
            if i>=net.front and i not in net.prefix and net.keep(3,2):
                net.prefix[i]=conjunction(x,self.obs["Y"][j]) if x else 0
        while net.prefix.get(net.front)==0:
            del net.prefix[net.front]
            net.front+=1
            net.stored[3]-=2
        if net.front==len(self.g.ids) or net.prefix.get(net.front)==1:
            net.ready[3]=-1 if net.front==len(self.g.ids) else net.front
            net.stored[3]-=2*len(net.prefix)
            net.prefix.clear()
            if self.g.return_edge:
                net.enqueue(3,0,bytes((len(self.g.ids),net.ready[3]%256)))

    def relay_slot(self,t,edge,sample,routine=False):
        if edge==3:
            return super().relay_slot(t,edge,sample,routine)
        g,net=self.g,self.net
        node=4 if g.branch and edge==2 and (t//5)%2 else edge
        if (t//5+g.shifts[edge])%4==0 or node in net.ready:
            return
        if net.spent[node]+frame_cost(10)>g.battery:
            return
        offer=self.choose(node,t,edge,routine)
        if offer is None:
            return
        i,size,frame=offer
        dest=4 if node==1 and g.branch and (i//4)%2 else (3 if node==4 else node+1)
        n=FRAME_HEADER+len(frame)
        if (net.spent[node]+frame_cost(n)>g.battery or
                net.spent[dest]+1+(frame_cost(10) if dest==3 else 0)>g.battery or
                max(net.stored[node],net.stored[dest])+n>net.config.storage or
                (t<0 and not self.pay(n,routine))):
            return
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        if t>=0:
            self.after+=n
        for j in range(i,i+size):
            self.attempts[node][j]=min(15,self.attempts[node][j]+1)
        self.last[node]=t
        self.rev[node]+=1
        if sample>=self.losses[n]:
            self.learn(dest,frame)
