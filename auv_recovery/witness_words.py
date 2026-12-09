"""Two-byte independently decodable checkpoints for up to 35 sampled hours."""
from functools import lru_cache
from math import comb

from .mobile_checkpoint import MobileCheckpoint
from .rank_checkpoint import subset_read
from .relay_prefix import UNKNOWN,frame_cost


@lru_cache(64)
def layout_words(scope):
    assert 1<=scope<=35
    parts=[]
    offset=0
    for length in range(1,scope+1):
        for exceptions in range(min(2,length)+1):
            parts.append((offset,length,exceptions))
            offset+=comb(length,exceptions)*(1<<exceptions)
    dense=offset
    blocks=[]
    for start in range(0,scope,8):
        size=min(8,scope-start)
        blocks.append((offset,start,size))
        offset+=3**size
    assert offset<=65536
    return parts,dense,blocks


@lru_cache(65536)
def unpack_word(scope,word):
    parts,dense,blocks=layout_words(scope)
    if word>=dense:
        base,start,size=next(item for item in reversed(blocks) if item[0]<=word)
        code=word-base
        assert code<3**size
        vals=[]
        for _ in range(size):
            code,v=divmod(code,3)
            vals.append(v)
        return start,tuple(vals)
    base,size,k=next(item for item in reversed(parts) if item[0]<=word)
    index,types=divmod(word-base,1<<k)
    bits=index.to_bytes((index.bit_length()+7)//8,"little")
    ids=subset_read(bits,size,k)
    vals=[0]*size
    for j,i in enumerate(ids):
        vals[i]=1+((types>>j)&1)
    return 0,tuple(vals)


@lru_cache(32768)
def candidates(scope,values):
    parts,_,blocks=layout_words(scope)
    base={(n,k):offset for offset,n,k in parts}
    words=[]
    special=[]
    for j,v in enumerate(values):
        if v:
            special.append((j,v))
        k=len(special)
        if k>2:
            break
        idx=sum(comb(i,p+1) for p,(i,_) in enumerate(special))
        types=sum((v-1)<<p for p,(_,v) in enumerate(special))
        code=base[j+1,k]+(idx<<k)+types
        if j+1==len(values) or v or j%4==3:
            words.append(code)
    for offset,start,size in blocks:
        vals=values[start:start+size]
        if not vals or all(v==UNKNOWN for v in vals):
            continue
        vals=vals+(UNKNOWN,)*(size-len(vals))
        words.append(offset+sum(v*3**p for p,v in enumerate(vals)))
    return tuple(words)


class WordReplay(MobileCheckpoint):
    def __init__(self,g,inputs,seed,conditions,budget,pace=.50,batch=4):
        super().__init__(g,inputs,seed,conditions,budget,batch,pace)
        self.exposures={node:[0]*self.max_slots for node in (1,2,3,4)}
        self.clock_tx={}
        self.cached_words={}
        self.rev=[0]*5
        for n in (1,2,3,4) if g.branch else (1,2,3):
            assert self.net.keep(n,(self.max_slots+1)//2)

    def offer_words(self,node,t,space,routine):
        if space<2:
            return b""
        if t<0 and not routine and self.pace:
            progress=min(1.,max(0.,(self.g.n+(t+30)//3600)/self.g.n))
            if self.net.spent[node]+3>self.g.battery*(1-self.pace+self.pace*progress):
                return b""
        fresh=t-self.clock_tx.get(node,-10**9)>=10
        key=(len(self.hours.get(node,())),self.rev[node],fresh,t>=0,space,routine)
        if self.cached_words.get(node,(None,))[0]==key:
            return self.cached_words[node][1]
        values=tuple(self.vector(node))
        words=candidates(self.max_slots,values)
        counts=self.exposures[node]
        gains=[(1+3*(v==1))/(1+i/24)*(1 if not counts[i] else
               .28**counts[i] if fresh and node!=3 and counts[i]<2 else 0)
               if v!=UNKNOWN else 0 for i,v in enumerate(values)]
        novel=[v for i,v in enumerate(values) if v!=UNKNOWN and not counts[i]]
        if t<0 and not routine and novel and len(novel)<self.batch and 1 not in novel:
            return b""
        chosen=[]
        for _ in range(space//2):
            score=0
            best=None
            for word in words:
                start,vals=unpack_word(self.max_slots,word)
                gain=sum(gains[i] for i,v in enumerate(vals,start) if v!=UNKNOWN)
                if gain>score:
                    best,score=word,gain
            if best is None or (chosen and score<.35):
                break
            chosen.append(best)
            start,vals=unpack_word(self.max_slots,best)
            for i,v in enumerate(vals,start):
                if v!=UNKNOWN:
                    gains[i]=0
        payload=b"".join(w.to_bytes(2,"little") for w in chosen)
        self.cached_words[node]=key,payload
        return payload

    def entries_in(self,payload):
        for j in range(0,len(payload),2):
            start,vs=unpack_word(self.max_slots,int.from_bytes(payload[j:j+2],"little"))
            for i,v in enumerate(vs,start):
                if v!=UNKNOWN:
                    yield i,v

    def mark_words(self,node,t,payload):
        for i in {i for i,_ in self.entries_in(payload)}:
            self.exposures[node][i]=min(15,1+self.exposures[node][i])
        self.rev[node]+=1
        self.clock_tx[node]=t

    def accept_words(self,node,payload):
        dest=self.delivered if node==-1 else self.states[node]
        for i,v in self.entries_in(payload):
            assert dest[i] in (v,UNKNOWN)
            dest[i]=v
        if node!=-1:
            self.rev[node]+=1

    def relay_slot(self,t,edge,sample,routine=False):
        self.observe(edge,t)
        if edge not in (1,2) or (t//5+self.g.shifts[edge])%4==0:
            return
        g,net=self.g,self.net
        node=4 if edge==2 and g.branch and (t//5)%2 else edge
        p=self.offer_words(node,t,min(g.capacities[edge],24)-8,routine)
        if not p:
            return
        dest=(4 if g.branch and (self.rev[node]%2) else 2) if node==1 else 3
        n=8+len(p)
        if (max(net.stored[node],net.stored[dest])+n>net.config.storage or
                net.spent[node]+frame_cost(n)>g.battery or net.spent[dest]+1>g.battery or
                t<0 and not self.pay(n,routine)):
            return
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        self.mark_words(node,t,p)
        if t>=0:
            self.after+=n
        if sample>=self.losses[n]:
            self.accept_words(dest,p)

    def gateway(self,t,routine,background):
        self.observe(3,t)
        if self.transit:
            return False
        g,net=self.g,self.net
        header=10 if background else 8
        p=self.offer_words(3,t,min(g.capacities[3],24)-header,routine or background)
        if not p:
            return False
        n=header+len(p)
        charge=frame_cost(n)-(frame_cost(10) if background else 0)
        if (net.spent[3]+charge>g.battery or self.external[0]+(0 if background else 1)>g.battery
                or net.stored[3]+n>net.config.storage or not self.pay(len(p) if background else n,routine)):
            return False
        net.spent[3]+=charge
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        self.external[0]+=0 if background else 1
        self.mark_words(3,t,p)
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
                self.accept_words(-1,p)
