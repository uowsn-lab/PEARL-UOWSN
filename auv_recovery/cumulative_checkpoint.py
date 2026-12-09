"""Transmit whole recent frontiers with self-delimiting binary/ternary coding."""
from functools import lru_cache

from .mobile_checkpoint import MobileCheckpoint
from .relay_prefix import UNKNOWN,frame_cost
from .witness_words import layout_words,unpack_word
from math import comb


@lru_cache(32768)
def encode(scope,start,vals):
    n=len(vals)
    # Low two bits identify the representation; an extra low bit identifies
    # the second segment. Length is implicit in the sentinel for dense modes.
    segment=int(start!=0)
    assert start in (0,16)
    word=3**n+sum(v*3**i for i,v in enumerate(vals))
    options=[(word<<3)|(segment<<2)|1]
    if UNKNOWN not in vals:
        binary=(1<<n)+sum(v<<i for i,v in enumerate(vals))
        options.append((binary<<3)|(segment<<2))
    if not segment:
        exceptions=[(i,v) for i,v in enumerate(vals) if v]
        if len(exceptions)<=2:
            k=len(exceptions)
            offset=next(o for o,length,count in layout_words(scope)[0] if (length,count)==(n,k))
            code=offset+(sum(comb(i,p+1) for p,(i,_) in enumerate(exceptions))<<k)
            code+=sum((v-1)<<p for p,(_,v) in enumerate(exceptions))
            options.append((code<<2)|2)
    x=min(options)
    return x.to_bytes(max(1,(x.bit_length()+7)//8),"little")


@lru_cache(32768)
def decode(scope,p):
    x=int.from_bytes(p,"little")
    mode=x%4
    if mode==2:
        return unpack_word(scope,x>>2)
    start=16*((x>>2)&1)
    number=x>>3
    radix=2 if mode==0 else 3
    vals=[]
    while number!=1:
        number,v=divmod(number,radix)
        if number<1:
            raise ValueError("invalid sentinel")
        vals.append(v)
    return start,tuple(vals)


class CumulativeReplay(MobileCheckpoint):
    def __init__(self,g,inputs,seed,conditions,budget,batch=5,pace=.5,repeats=2):
        super().__init__(g,inputs,seed,conditions,budget,batch,pace)
        self.txcounts={i:[0]*self.max_slots for i in (1,2,3,4)}
        self.repeats=repeats
        self.txclock={}
        self.versions=[0]*5
        self.memo={}
        for n in (1,2,3,4) if g.branch else (1,2,3):
            assert self.net.keep(n,(self.max_slots+1)//2)

    def offer_frontier(self,node,t,width,routine):
        g=self.g
        if t<0 and not routine:
            progress=min(1.,max(0.,(g.n+(t+30)//3600)/g.n))
            if self.net.spent[node]+3>g.battery*(1-self.pace+self.pace*progress):
                return None
        separated=t-self.txclock.get(node,-10**9)>=10
        key=(len(self.hours.get(node,())),self.versions[node],width,routine,separated,t>=0)
        if self.memo.get(node,(None,))[0]==key:
            return self.memo[node][1]
        values=self.vector(node)
        counts=self.txcounts[node]
        best=None
        utility=0
        for start in (0,16):
            data=values[start:]
            for end in range(len(data),0,-1):
                if data[end-1]==UNKNOWN:
                    continue
                vals=tuple(data[:end])
                p=encode(self.max_slots,start,vals)
                if len(p)>width:
                    continue
                fresh=[v for i,v in enumerate(vals,start) if v!=UNKNOWN and not counts[i]]
                if t<0 and not routine and 0<len(fresh)<self.batch and 1 not in fresh:
                    continue
                score=sum((1+2*(v==1))/(1+i/20)*(1 if not counts[i] else
                          .30**counts[i] if separated and node!=3 and counts[i]<self.repeats else 0)
                          for i,v in enumerate(vals,start) if v!=UNKNOWN)/(8+len(p))
                if score>utility:
                    utility,best=score,p
        self.memo[node]=key,best
        return best

    def mark_frontier(self,node,t,p):
        offset,vs=decode(self.max_slots,p)
        for i,v in enumerate(vs,offset):
            if v!=UNKNOWN:
                self.txcounts[node][i]=min(15,self.txcounts[node][i]+1)
        self.txclock[node]=t
        self.versions[node]+=1

    def receive_frontier(self,node,p):
        store=self.delivered if node==-1 else self.states[node]
        i,vs=decode(self.max_slots,p)
        for j,v in enumerate(vs,i):
            if v!=UNKNOWN:
                assert store[j] in (UNKNOWN,v)
                store[j]=v
        if node!=-1:
            self.versions[node]+=1

    def relay_slot(self,t,edge,sample,routine=False):
        self.observe(edge,t)
        if edge not in (1,2) or (t//5+self.g.shifts[edge])%4==0:
            return
        g,net=self.g,self.net
        node=4 if edge==2 and g.branch and (t//5)%2 else edge
        p=self.offer_frontier(node,t,g.capacities[edge]-8,routine)
        if p is None:
            return
        # A full prefix is always recoverable from either relay in a branch.
        dest=(4 if g.branch and (self.versions[node]%2) else 2) if node==1 else 3
        n=8+len(p)
        if (net.spent[node]+frame_cost(n)>g.battery or net.spent[dest]+1>g.battery or
                max(net.stored[node],net.stored[dest])+n>net.config.storage or t<0 and not self.pay(n,routine)):
            return
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        if t>=0:
            self.after+=n
        self.mark_frontier(node,t,p)
        if sample>=self.losses[n]:
            self.receive_frontier(dest,p)

    def gateway(self,t,routine,background):
        self.observe(3,t)
        if self.transit:
            return False
        net,g=self.net,self.g
        base=10 if background else 8
        p=self.offer_frontier(3,t,g.capacities[3]-base,routine or background)
        if p is None:
            return False
        n=base+len(p)
        dc=frame_cost(n)-(frame_cost(10) if background else 0)
        if (net.spent[3]+dc>g.battery or self.external[0]+int(not background)>g.battery
                or net.stored[3]+n>net.config.storage or not self.pay(len(p) if background else n,routine)):
            return False
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=dc
        self.external[0]+=int(not background)
        self.mark_frontier(3,t,p)
        self.transit=p,routine
        return True

    def service(self,t,sample,routine,attempted):
        if self.gateway(t,routine,False) and routine:
            attempted[0]=True

    def piggyback(self,t):
        self.gateway(t,False,True)

    def radio(self,t):
        if self.transit:
            p,routine=self.transit
            self.transit=None
            n=8+len(p)
            if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
                self.external[0]+=frame_cost(n)
                self.receive_frontier(-1,p)
