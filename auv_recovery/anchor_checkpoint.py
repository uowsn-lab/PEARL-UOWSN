"""Checkpoint Y-local sufficiency together with fused results; ferry X on demand."""
from math import comb
from .cumulative_checkpoint import encode,decode
from .rank_checkpoint import subset_read
from .mobile_checkpoint import MobileCheckpoint
from .relay_prefix import UNKNOWN,conjunction,frame_cost,pack,unpack,verdict
from .shore_checkpoint import variate


def apply_status(records,i,v):
    # 3 is unobserved, 2 records a positive Y with X still missing.
    old=records[i]
    if v==3 or old in (0,1):
        assert old not in (0,1) or v in (old,2,3)
        return
    records[i]=v


def status_payload(status,previous,space):
    if space<=0:
        return None
    changed=[i for i,(v,old) in enumerate(zip(status,previous)) if v!=3 and v!=old]
    if not changed:
        return None
    def value(i):
        return (4 if status[i]==1 else 2 if status[i]==2 else 1)/(1+i/20)
    ordered=sorted(changed,key=value,reverse=True)
    # Values use indices <=34; first byte >=192 denotes a packed eight-
    # or sixteen-position block. Individual updates use one byte apiece.
    indices=ordered[:space]
    best=bytes(4*i+status[i] for i in indices)
    best_score=sum(value(i) for i in indices)
    for i in range(0,len(status),8):
        for width in (8,16,24,32):
            data=status[i:i+width]
            if len(data)<2:
                continue
            n=(len(data)+3)//4
            if n+1>space:
                continue
            gain=sum(value(j) for j in changed if i<=j<i+len(data))
            if gain>best_score or gain==best_score and n+1<len(best):
                best_score=gain
                padded=data+[3]*(4*n-len(data))
                best=bytes((192+i//8,))+pack(padded,2)
    return best


def status_items(p,scope):
    if p[0]<192:
        return [divmod(b,4) for b in p]
    i=(p[0]-192)*8
    return [(j,v) for j,v in enumerate(unpack(p[1:],(len(p)-1)*4,2),i) if j<scope]


def joint_return(indices,scope,values):
    k=len(indices)
    choices=comb(scope,k)
    selector=sum(comb(j,i+1) for i,j in enumerate(indices))
    binary=UNKNOWN not in values
    base=2 if binary else 3
    m=max(i for i in range(k+1) if 2*choices*base**i<=1<<64)
    digits=sum(v*base**i for i,v in enumerate(values[:m]))
    word=2*(selector+choices*digits)+int(not binary)
    return word.to_bytes(max(1,(word.bit_length()+7)//8),"little")


def joint_read(p,scope,k):
    word=int.from_bytes(p,"little")
    base=2+(word&1)
    choices=comb(scope,k)
    digits,selector=divmod(word>>1,choices)
    raw=selector.to_bytes((selector.bit_length()+7)//8,"little")
    indices=subset_read(raw,scope,k)
    m=max(i for i in range(k+1) if 2*choices*base**i<=1<<64)
    vals=[]
    for _ in range(m):
        digits,v=divmod(digits,base)
        vals.append(v)
    return indices,vals+[UNKNOWN]*(k-m)


class AnchorReplay(MobileCheckpoint):
    def __init__(self,g,inputs,seed,conditions,budget,skip=0,batch=4,reserve=2,rf_wait=3,y_pace=0.):
        super().__init__(g,inputs,seed,conditions,budget,batch,.5)
        self.skip=skip
        self.reserve,self.rf_wait,self.y_pace=reserve,rf_wait,y_pace
        self.y_sent=[3]*self.max_slots
        self.primary=[3]*self.max_slots
        self.rf_sent=[3]*self.max_slots
        self.durable=[3]*self.max_slots
        self.rf_dirty=False
        self.regular_credit=False
        self.last_rf=None
        self.pending_rf=None
        assert self.net.keep(3,(self.max_slots+3)//4)

    def relay_slot(self,t,edge,sample,routine=False):
        if t<0 and edge==2 and self.skip:
            # Skip discretionary forwarding epochs deterministically; X is
            # still directly readable by the same vehicle after the fault.
            h=self.g.n-1+(t+30)//3600
            if not routine and h%self.skip!=0:
                return
        if edge==1 and self.net.spent[1]+self.reserve*frame_cost(16)>self.g.battery:
            self.observe(1,t)
            return
        return super().relay_slot(t,edge,sample,routine)

    def status(self):
        out=[]
        for i,j in enumerate(self.hours[3]):
            y=self.obs["Y"][j]
            v=conjunction(y,self.states[3][i])
            out.append(v if v!=UNKNOWN else 2 if y==1 else 3)
        return out

    def transfer(self,t,background,routine):
        self.observe(3,t)
        net,g=self.net,self.g
        statuses=self.status()
        base=10 if background else 8
        payload=status_payload(statuses,self.y_sent,min(24,g.capacities[3])-base)
        if not payload:
            return False
        changes=[(i,v) for i,v in status_items(payload,self.max_slots) if v!=3 and self.y_sent[i]!=v]
        if not background and not routine:
            progress=min(1.,max(0.,(g.n+(t+30)//3600)/g.n))
            if net.spent[3]+3>g.battery*(1-self.y_pace+self.y_pace*progress):
                return False
            if len(changes)<self.batch and not any(v==1 for i,v in changes):
                return False
        n=base+len(payload)
        extra_energy=frame_cost(n)-(frame_cost(10) if background else 0)
        if (net.spent[3]+extra_energy>g.battery or net.stored[3]+n>net.config.storage
                or self.external[0]+int(not background)>g.battery
                or not self.pay(len(payload) if background else n,routine)):
            return False
        net.spent[3]+=extra_energy
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        self.external[0]+=int(not background)
        for i,v in status_items(payload,self.max_slots):
            apply_status(self.y_sent,i,v)
            apply_status(self.primary,i,v)
        self.rf_dirty=True
        self.last_rf=t
        # Original routine RF credit covers only the packet corresponding to
        # that routine frame. Aggregation is always charged discretionary.
        self.pending_rf=(payload,routine) if routine else None
        return True

    def piggyback(self,t):
        self.transfer(t,True,False)

    def service(self,t,sample,routine,attempted):
        if self.transfer(t,False,routine) and routine:
            attempted[0]=True

    def radio(self,t):
        if not self.rf_dirty:
            return
        if self.pending_rf:
            p,routine=self.pending_rf
            self.pending_rf=None
        else:
            routine=False
            p=status_payload(self.primary,self.rf_sent,8)
            if not p:
                self.rf_dirty=False
                return
            novel=[(i,v) for i,v in status_items(p,self.max_slots) if v!=3 and self.rf_sent[i]!=v]
            if len(novel)<3 and not any(v==1 for i,v in novel) and t-self.last_rf<self.rf_wait:
                return
        n=8+len(p)
        if self.external[0]+frame_cost(n)>self.g.battery or not self.pay(n,routine):
            return
        self.external[0]+=frame_cost(n)
        for i,v in status_items(p,self.max_slots):
            apply_status(self.rf_sent,i,v)
            apply_status(self.durable,i,v)
        self.rf_dirty=self.rf_sent!=self.primary

    def sortie(self,start=0):
        g=self.g
        mask=[int(j in self.announced) for j in self.hours[0]]
        body=bytes((len(mask),))+pack(mask,1)
        assert sum(mask)==len(g.ids) and len(body)<=len(g.ids)+1
        self.after+=self.net.manifest
        time=start+g.bootstrap+g.abort_return[0]
        energy=g.bootstrap+g.abort_return[1]
        arrival=start+g.bootstrap+g.origin["X"][0]
        rt,re=g.recovery["X"]
        outgoing=g.bootstrap+g.origin["X"][1]
        last=min(g.deadline-rt-4,arrival+g.energy4-outgoing-re-2)
        raw=[UNKNOWN]*len(mask)
        txcount=[0]*len(mask)
        if arrival<=last:
            for t in range(start+g.bootstrap,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                    continue
                if t<arrival:
                    continue
                # Sensor sees its own sampled hours but never the candidate mask.
                vals=self.local(1,0)
                best=None
                utility=0
                for i in (0,16):
                    for end in range(i+1,len(vals)+1):
                        part=tuple(vals[i:end])
                        p=encode(self.max_slots,i,part)
                        if 8+len(p)>g.capacities[1]:
                            continue
                        score=sum((1+(v==1))/(1+j/24)/(1+txcount[j]) for j,v in enumerate(part,i) if v!=UNKNOWN)
                        if score>utility:
                            utility,best=score,p
                if best is None:
                    continue
                n=8+len(best)
                if self.net.spent[1]+frame_cost(n)>g.battery:
                    continue
                self.net.spent[1]+=frame_cost(n)
                self.after+=n
                i,part=decode(self.max_slots,best)
                for j in range(i,i+len(part)):
                    txcount[j]+=1
                angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                if angle<=25 and sample>=self.losses[n]:
                    raw[i:i+len(part)]=part
                    if all(v!=UNKNOWN for v,b in zip(raw,mask) if b):
                        last=t
                        break
            time=last+1+rt
            energy=outgoing+last+1-arrival+re
        indices=[i for i,b in enumerate(mask) if b]
        frames=[joint_return(indices,self.max_slots,[raw[j] for j in indices])]
        ranks=[]
        source=[UNKNOWN]*len(g.ids)
        for idx,p in enumerate(frames):
            n=8+len(p)
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(n)>g.battery:
                break
            self.after+=2*n
            self.external[1]+=1+frame_cost(n)
            time+=2
            energy+=1
            ranks,source=joint_read(p,self.max_slots,len(g.ids))
        if ranks:
            self.shore.states=[(self.durable[j] if self.durable[j]<2 else
                                conjunction(source[i],1 if self.durable[j]==2 else UNKNOWN))
                               for i,j in enumerate(ranks)]
            self.shore.result=verdict(self.shore.states)
        return time+1,energy
