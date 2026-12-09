"""One position, two directed optical sources, with a charged receiver turn."""
from functools import lru_cache
from math import comb
from random import Random

from .cumulative_checkpoint import encode,decode
from .duty_checkpoint import DutyReplay
from .interactive_recovery import ATTENUATION,FRAME_HEADER,UP,head
from .online_contact import motion
from .optical import OpticalHead,unit
from .optical_network import LinkBudget
from .rank_checkpoint import subset_bytes,subset_read
from .relay_prefix import UNKNOWN,conjunction,frame_cost,verdict
from .shore_checkpoint import variate


@lru_cache(8192)
def common_sites(seed,branch):
    rng=Random(seed)
    n=rng.choice((64,128,256)); k=rng.choice((4,8,16,24)); rng.sample(range(n),k)
    w,h=rng.randint(5,13),rng.randint(4,12)
    caps=[rng.choice((12,16,24,40)) for _ in range(4)]
    origin=OpticalHead((1,0,-3),(-1,0,0),(-1,0,0),25,25,.01)
    upload=head(rng.choice((0,w)),-1,UP,UP)
    ypos=(0,h,-3)
    srcs={2:((w,h,-3),(-1,0,0),caps[2]),3:(ypos,(0,-1,0),caps[3])}
    if branch:
        r=(w-.6,h-.4,-3)
        srcs[4]=(r,unit(tuple(a-b for a,b in zip(ypos,r))),caps[2])
    result=[]
    for offset in sorted({1,max(1,int(h*.25)),max(1,int(h*.5))}):
        loc=(0,h-offset,-3)
        heads={}
        for node,(pos,beam,cap) in srcs.items():
            tx=OpticalHead(pos,beam,beam,25,25,.01)
            look=unit(tuple(b-a for a,b in zip(loc,pos)))
            rx=OpticalHead(loc,look,look,25,25,.01)
            if LinkBudget(1,1e-7,cap*8,1,FRAME_HEADER).byte_capacity(tx,rx,ATTENUATION,1)==cap:
                heads[node]=rx
        for r in (2,4):
            if r in heads and 3 in heads:
                for first,second in ((3,r),(r,3)):
                    result.append((first,second,motion(origin,heads[first]),motion(heads[first],heads[second]),
                                   motion(heads[second],upload),motion(heads[first],upload)))
    return tuple(result)


def mixed_payload(indices,scope,values):
    selector=int.from_bytes(subset_bytes(indices,scope),"little")
    types=comb(scope,len(indices))
    # Four symbols: false, true, unresolved with X-positive, unresolved.
    # Pure joint records use the smaller three-symbol alphabet.
    pure=2 not in values
    radix=3 if pure else 4
    digits=[(2 if v==3 else v) if pure else v for v in values]
    m=max(i for i in range(len(values)+1) if 2*types*radix**i<=1<<64)
    code=2*(selector+types*sum(v*radix**i for i,v in enumerate(digits[:m])))+int(not pure)
    return code.to_bytes(max(1,(code.bit_length()+7)//8),"little")


def mixed_read(p,scope,k):
    word=int.from_bytes(p,"little")
    radix=3+(word&1)
    types=comb(scope,k)
    code,idx=divmod(word>>1,types)
    ids=subset_read(idx.to_bytes((idx.bit_length()+7)//8,"little"),scope,k)
    m=max(i for i in range(k+1) if 2*types*radix**i<=1<<64)
    vals=[]
    for _ in range(m):
        code,v=divmod(code,radix)
        vals.append(3 if radix==3 and v==2 else v)
    return ids,vals+[3]*(k-m)


class OverlapReplay(DutyReplay):
    def __init__(self,g,inputs,seed,conditions,budget,threshold=2.,weight=.7):
        super().__init__(g,inputs,seed,conditions,budget,2.5,"negative")
        self.sites=common_sites(seed,g.branch)
        self.threshold,self.weight=threshold,weight
        self.used_pair=False

    def plan(self,start):
        g=self.g
        t0=start+g.bootstrap
        xt=t0+g.origin["X"][0]
        xl=min(g.deadline-g.recovery["X"][0]-4,xt+g.energy4-g.bootstrap-g.origin["X"][1]-g.recovery["X"][1]-2)
        nx=max(0,1+(xl-(xt+(4-xt)%5))//5)
        best=self.threshold*(1-.42**nx)
        chosen=None
        for a,b,out,turn,back,abort in self.sites:
            arrive=t0+out[0]
            first=arrive+(4-arrive)%5
            second=first+1+turn[0]
            second+=(4-second)%5
            energy=g.bootstrap+out[1]+first-arrive+1+turn[1]+second-(first+1+turn[0])+1+back[1]+1
            slack=min(g.deadline-(second+1+back[0]+3),g.energy4-energy)
            if slack<0:
                continue
            extra=min(10,slack//5)
            for n1 in range(1,extra+2):
                n2=extra+2-n1
                q1,q2=1-.42**n1,1-.42**n2
                score=(q1*(1 if a==3 else self.weight)+q2*(1 if b==3 else self.weight)
                       +.55*q1*q2-.0002*(out[0]+back[0]))
                if score>best:
                    best=score
                    chosen=(a,b,arrive,first+5*(n1-1),second+5*(n1-1),second+5*extra,out,turn,back,abort)
        return chosen

    def sortie(self,start=0):
        plan=self.plan(start)
        if plan is None:
            return super().sortie(start)
        self.used_pair=True
        g=self.g
        a,b,arrival,last1,first2,last2,out,turn,back,abort=plan
        indices=[i for i,j in enumerate(self.hours[0]) if j in self.announced]
        assert len(indices)==len(g.ids)
        # A sends the same paid mask during reliable co-located bootstrap.
        assert 1+(len(self.hours[0])+7)//8<=len(g.ids)+1
        self.after+=self.net.manifest
        x=[UNKNOWN]*self.max_slots
        y=x.copy()
        joint=x.copy()
        sent={}
        terminal=None
        t=start+g.bootstrap
        total_energy=g.bootstrap+out[1]
        for ix,(node,arrive,last) in enumerate(((a,arrival,last1),(b,last1+1+turn[0],last2))):
            if ix:
                total_energy+=turn[1]
            cap=g.capacities[3 if node==3 else 2]
            for tick in range(t,last+1):
                sample=self.noise[tick]
                if self.s.outage and variate(self.seed,tick//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[tick]!=4:
                    self.relay_slot(tick,self.calendar[tick],sample)
                    continue
                if tick<arrive:
                    continue
                options=(("x",self.states[node][:len(self.hours[0])]),) if node!=3 else (
                    ("y",self.local(3,1)),("joint",self.vector(3)))
                best=None
                gain=0
                for kind,values in options:
                    for base in (0,16):
                        for end in range(base+1,len(values)+1):
                            vals=tuple(values[base:end])
                            if vals[-1]==UNKNOWN:
                                continue
                            p=encode(self.max_slots,base,vals)
                            # One explicit type byte on the multi-purpose Y link.
                            n=8+len(p)+int(node==3)
                            if n>cap:
                                continue
                            merit=sum((1+(v==1))/(1+j/25)/(1+sent.get((kind,j),0)) for j,v in
                                      enumerate(vals,base) if v!=UNKNOWN)
                            if kind=="joint":
                                merit*=1.18
                            if merit>gain:
                                gain,best=merit,(kind,p,n)
                if not best:
                    continue
                kind,p,n=best
                if self.net.spent[node]+frame_cost(n)>g.battery:
                    continue
                self.net.spent[node]+=frame_cost(n)
                self.after+=n
                base,vs=decode(self.max_slots,p)
                for j,v in enumerate(vs,base):
                    if v!=UNKNOWN:
                        sent[kind,j]=1+sent.get((kind,j),0)
                angle=self.s.angular_span*abs(2*variate(self.seed,tick//5,3)-1)
                if sample>=self.losses[n] and angle<=25:
                    dest={"x":x,"y":y,"joint":joint}[kind]
                    for j,v in enumerate(vs,base):
                        if v!=UNKNOWN:
                            dest[j]=v
                    rv=verdict([joint[j] if joint[j]!=UNKNOWN else conjunction(x[j],y[j]) for j in indices])
                    return_leg=back if ix else abort
                    if (rv is not None and tick+1+return_leg[0]+3<=g.deadline
                            and total_energy+tick-arrive+1+return_leg[1]+1<=g.energy4):
                        terminal=rv
                        last=tick
                        back=return_leg
                        break
            total_energy+=last-arrive+1
            t=last+1
            if terminal is not None:
                break
        t+=back[0]
        total_energy+=back[1]
        vals=[]
        for i in indices:
            v=joint[i] if joint[i]!=UNKNOWN else conjunction(x[i],y[i])
            vals.append(v if v!=UNKNOWN else 2 if x[i]==1 else 3)
        p=(bytes((len(indices),terminal%256)) if terminal is not None else
           mixed_payload(indices,self.max_slots,vals))
        size=8+len(p)
        assert size<=16 and t+3<=g.deadline and total_energy+1<=g.energy4
        self.after+=size
        if self.external[1]+1+frame_cost(size)<=g.battery:
            self.external[1]+=1+frame_cost(size)
            self.after+=size
            if terminal is not None:
                self.shore.apply(("terminal",p))
            else:
                ids,values=mixed_read(p,self.max_slots,len(g.ids))
                states=[]
                for j,v in zip(ids,values):
                    s=self.durable[j]
                    if v<2 and s<2:
                        assert v==s
                    states.append(v if v<2 else s if s<2 else 1 if s==2 and v==2 else UNKNOWN)
                self.shore.states=states
                self.shore.result=verdict(states)
        return t+3,total_energy+1
