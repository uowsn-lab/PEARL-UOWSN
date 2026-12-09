"""Exact variable-length interval coding with cumulative positive checkpoints."""
from functools import lru_cache
from math import comb

from .positive_checkpoint import PositiveWake
from .rank_checkpoint import subset_bytes,subset_read
from .relay_prefix import UNKNOWN,frame_cost,pack,unpack,verdict,conjunction
from .shore_checkpoint import variate


@lru_cache(32768)
def encoded(values):
    n=len(values)
    code=sum(v*3**i for i,v in enumerate(values))
    options=[(3,code.to_bytes(((3**n-1).bit_length()+7)//8,"little"))]
    if all(v==values[0] for v in values):
        return values[0],b""
    if UNKNOWN not in values:
        options.append((4,pack(values,1)))
        for symbol,base in ((1,5),(0,10)):
            ids=tuple(i for i,v in enumerate(values) if v==symbol)
            if 1<=len(ids)<=5:
                options.append((base+len(ids)-1,subset_bytes(ids,n)))
    return min(options,key=lambda opt:len(opt[1]))


def packet(start,values):
    mode,data=encoded(tuple(values))
    tag=(start<<10)|((len(values)-1)<<4)|mode
    return tag.to_bytes(2,"little")+data


def decode(p):
    tag=int.from_bytes(p[:2],"little")
    start,n,mode=tag>>10,1+((tag>>4)&63),tag%16
    data=p[2:]
    if mode<3:
        vals=[mode]*n
    elif mode==3:
        x=int.from_bytes(data,"little")
        vals=[]
        for _ in range(n):
            x,v=divmod(x,3)
            vals.append(v)
    elif mode==4:
        vals=unpack(data,n,1)
    else:
        symbol=int(mode<10)
        k=mode-(5 if symbol else 10)+1
        ids=set(subset_read(data,n,k))
        vals=[symbol if j in ids else 1-symbol for j in range(n)]
    return start,vals


class CompactWake(PositiveWake):
    def __init__(self,g,inputs,seed,conditions,budget,threshold=4,mobile=True):
        super().__init__(g,inputs,seed,conditions,budget,threshold,True)
        self.mobile=mobile
        self.shore_y=[UNKNOWN]*self.max_slots
        self.counts={n:[0]*self.max_slots for n in (1,2,3,4)}
        self.y_sent=[False]*self.max_slots
        self.previous={}
        self.cached={}
        self.revision=[0]*5
        for n in (1,2,3,4) if g.branch else (1,2,3):
            assert self.net.keep(n,(self.max_slots+1)//2)
        assert self.net.keep(3,(self.max_slots+7)//8)

    def select_frame(self,node,t,width,routine=False):
        vector=self.vector(node)
        n=len(vector)
        fresh=t-self.previous.get(node,-10**9)>=15
        key=(n,self.revision[node],fresh,routine,width)
        if self.cached.get(node,(None,))[0]==key:
            return self.cached[node][1]
        best_score=0
        best=None
        counts=self.counts[node]
        for start in range(0,n,4):
            end=n
            while end>start and vector[end-1]==UNKNOWN:
                end-=1
            if end<=start:
                continue
            sizes={end-start}
            sizes.update(k for k in (4,8,12,16,20,24,28,32) if k<end-start)
            for size in sorted(sizes):
                vals=vector[start:start+size]
                fresh_values=[v for j,v in enumerate(vals,start) if v!=UNKNOWN and not counts[j]]
                gain=sum((3 if v==1 else 1)/(1+j/20)*
                         (1 if not counts[j] else (.25**counts[j] if fresh and counts[j]<3 and node!=3 else 0))
                         for j,v in enumerate(vals,start) if v!=UNKNOWN)
                if not gain:
                    continue
                if (not routine and t<0 and len(fresh_values)<self.batch and 1 not in fresh_values
                        and fresh_values and size<n):
                    continue
                if node==3 and not routine and 1 not in vals and size<n:
                    continue
                p=packet(start,vals)
                if len(p)>width:
                    continue
                score=gain/(8+len(p))
                if score>best_score:
                    best,best_score=p,score
        self.cached[node]=(key,best)
        return best

    def mark_frame(self,node,t,p):
        start,vals=decode(p)
        for j,v in enumerate(vals,start):
            if v!=UNKNOWN:
                self.counts[node][j]=min(15,self.counts[node][j]+1)
        self.previous[node]=t
        self.revision[node]+=1

    @staticmethod
    def absorb(states,frame):
        start,vals=decode(frame)
        changed=False
        for i,v in enumerate(vals,start):
            if v!=UNKNOWN:
                assert states[i] in (UNKNOWN,v)
                changed|=states[i]==UNKNOWN
                states[i]=v
        return changed

    def relay_slot(self,t,edge,sample,routine=False):
        self.observe(edge,t)
        if edge not in (1,2) or (t//5+self.g.shifts[edge])%4==0:
            return
        g,net=self.g,self.net
        node=4 if edge==2 and g.branch and (t//5)%2 else edge
        reserve=frame_cost(16) if self.mobile and node==1 and t<0 else 0
        if net.spent[node]+frame_cost(10)+reserve>g.battery:
            return
        p=self.select_frame(node,t,g.capacities[edge]-8,routine)
        if p is None:
            return
        i,_=decode(p)
        dest=(4 if g.branch and (i//4)%2 else 2) if node==1 else 3
        n=8+len(p)
        if (max(net.stored[node],net.stored[dest])+n>net.config.storage or net.spent[dest]+1>g.battery or
                net.spent[node]+frame_cost(n)+reserve>g.battery or t<0 and not self.pay(n,routine)):
            return
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        self.mark_frame(node,t,p)
        if t>=0:
            self.after+=n
        if sample>=self.losses[n] and self.absorb(self.states[dest],p):
            self.revision[dest]+=1

    def service(self,t,sample,routine,attempted):
        self.observe(3,t)
        if self.transit:
            return
        p=self.select_frame(3,t,self.g.capacities[3]-8,routine)
        if p is None:
            return
        n=len(p)+8
        net=self.net
        if (net.spent[3]+frame_cost(n)>self.g.battery or self.external[0]+1>self.g.battery
                or net.stored[3]+n>net.config.storage or not self.pay(n,routine)):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=frame_cost(n)
        self.external[0]+=1
        self.mark_frame(3,t,p)
        self.transit="joint",p,routine
        if routine:
            attempted[0]=True

    def piggyback(self,t):
        self.observe(3,t)
        if self.transit:
            return
        # A one-byte entry names a local wake index and its actual trit. This
        # fits even the smallest port without replacing either telemetry byte.
        items=[(i,self.obs["Y"][j]) for i,j in enumerate(self.hours[3])
               if not self.y_sent[i] and self.obs["Y"][j]!=UNKNOWN]
        if not items:
            return
        cap=min(self.g.capacities[3]-10,6)
        items=sorted(items,key=lambda item:(item[1]!=1,item[0]))[:cap]
        p=bytes(4*i+v for i,v in items)
        delta=frame_cost(10+len(p))-frame_cost(10)
        if self.net.spent[3]+delta>self.g.battery or not self.pay(len(p),False):
            return
        self.net.spent[3]+=delta
        for i,_ in items:
            self.y_sent[i]=True
        self.transit="local",p,False

    def radio(self,t):
        if self.transit:
            kind,p,routine=self.transit
            self.transit=None
            n=8+len(p)
            if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
                self.external[0]+=frame_cost(n)
                if kind=="joint":
                    self.absorb(self.delivered,p)
                else:
                    for value in p:
                        i,v=divmod(value,4)
                        self.shore_y[i]=v

    def sortie(self,start=0):
        g=self.g
        mask=[int(j in self.announced) for j in self.hours[0]]
        assert sum(mask)==len(g.ids)
        body=bytes((len(mask),))+pack(mask,1)
        assert len(body)<=len(g.ids)+1
        self.after+=self.net.manifest
        frames=[body]
        time=start+g.bootstrap+g.abort_return[0]
        energy=g.bootstrap+g.abort_return[1]
        arrival=start+g.bootstrap+g.origin["X"][0]
        rt,re=g.recovery["X"]
        outbound=g.bootstrap+g.origin["X"][1]
        last=min(g.deadline-rt-6,arrival+g.energy4-outbound-re-3)
        if self.mobile and arrival<=last:
            for t in range(start+g.bootstrap,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                elif t>=arrival:
                    data=self.vector(1)
                    candidates=[packet(i,data[i:j]) for i in range(0,len(data),4)
                                for j in (len(data),min(len(data),i+8),min(len(data),i+16))]
                    valid=[p for p in candidates if 8+len(p)<=min(16,g.capacities[1])]
                    if not valid:
                        continue
                    # Prefer broad coverage; break ties towards recent records.
                    p=max(valid,key=lambda p:(len(decode(p)[1]),decode(p)[0]))
                    n=8+len(p)
                    if self.net.spent[1]+frame_cost(n)>g.battery:
                        continue
                    self.net.spent[1]+=frame_cost(n)
                    self.after+=n
                    angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                    if angle<=25 and sample>=self.losses[n]:
                        frames.append(p)
                        last=t
                        break
            time=last+1+rt
            energy=outbound+last+1-arrival+re
        selected=None
        x=[UNKNOWN]*self.max_slots
        for idx,p in enumerate(frames):
            n=8+len(p)
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(n)>g.battery:
                break
            self.after+=2*n
            self.external[1]+=1+frame_cost(n)
            time+=2
            energy+=1
            if idx==0:
                selected=unpack(p[1:],p[0],1)
            else:
                self.absorb(x,p)
        if selected is not None:
            vals=[]
            for i,b in enumerate(selected):
                if b:
                    v=conjunction(x[i],self.shore_y[i])
                    assert self.delivered[i] in (UNKNOWN,v) or v==UNKNOWN
                    vals.append(self.delivered[i] if v==UNKNOWN else v)
            self.shore.states=vals
            self.shore.result=verdict(vals)
        return time+1,energy
