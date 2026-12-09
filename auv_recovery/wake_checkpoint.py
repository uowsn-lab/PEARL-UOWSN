"""Checkpoint local sensor predicates on the shared service calendar.

Only A knows which sampled hours are candidates. All sensor messages also
cover ordinary maintenance wakes. Optical erasure removes frames, not the
local MAC wake. The study checks that independently observed hour lists agree.
"""
from .relay_prefix import UNKNOWN,conjunction,frame_cost,pack,unpack,verdict
from .shore_checkpoint import Replay,variate


def trit_frame(kind,first,values):
    n=len(values)
    code=sum(v*3**i for i,v in enumerate(values))
    return bytes((kind*64+first,n))+code.to_bytes(((3**n-1).bit_length()+7)//8,"little")


def unpack_frame(frame):
    kind,first=divmod(frame[0],64)
    code=int.from_bytes(frame[2:],"little")
    vals=[]
    for _ in range(frame[1]):
        code,v=divmod(code,3)
        vals.append(v)
    return kind,first,vals


class WakeReplay(Replay):
    def __init__(self,g,inputs,seed,conditions,budget,batch=4,visit=True):
        super().__init__(g,inputs,seed,conditions,budget,"priority")
        self.batch,self.visit=batch,visit
        self.hours={node:[] for node in (0,1,3)}
        self.announced=set()
        self.net.announce=lambda rank,j:self.announced.add(j)
        # At most K candidate and ceil(n/24) ordinary service hours.
        self.max_slots=len(g.ids)+(g.n+23)//24
        self.states={node:[UNKNOWN]*self.max_slots for node in (2,3,4)}
        self.record=[[UNKNOWN]*self.max_slots for _ in range(2)]
        self.sent={}
        self.last={}
        self.transit=None
        self.mobile_count=0
        self.limit_width=min(36,max(i for i in range(1,41)
                            if 3**i<=256**(min(g.capacities[1:4])-10)))
        self.groups=(self.max_slots+self.limit_width-1)//self.limit_width
        for node in (0,1,2,3,4) if g.branch else (0,1,2,3):
            # Sensor retains one trit per wake. Only A needs the hour-to-mask
            # mapping, sensors can append local samples as their clock fires.
            size=(self.max_slots if node==0 else (self.max_slots+3)//4)
            if node==3:
                size+=(self.max_slots+3)//4
            size+=2+self.groups*(4 if node==3 else 2)
            assert self.net.keep(node,size)

    def observe(self,node,t):
        if t>=0 or node not in self.hours:
            return
        j=self.g.n-1+(t+30)//3600
        hours=self.hours[node]
        if 0<=j<self.g.n and (not hours or j!=hours[-1]):
            assert not hours or j>hours[-1]
            hours.append(j)

    def local(self,node,kind):
        if node==1 or node==3 and kind==1:
            side="X" if node==1 else "Y"
            return [self.obs[side][j] for j in self.hours[node]]
        return self.states[node]

    def offer(self,node,kind,t,routine=False,for_mobile=False):
        values=self.local(node,kind)
        best=None
        step=self.limit_width
        cap=(min(16,self.g.capacities[1]) if for_mobile else
             self.g.capacities[3 if node==3 else (1 if node==1 else 2)])
        step=min(step,max(i for i in range(1,41) if 3**i<=256**(cap-10)))
        for i in range(0,len(values),step):
            part=values[i:i+step]
            while part and part[-1]==UNKNOWN:
                part=part[:-1]
            if not part:
                continue
            known=sum(v!=UNKNOWN for v in part)
            old,reps=self.sent.get((node,kind,i),(0,0))
            novel=known-old
            if for_mobile:
                gain=known
            else:
                if novel<=0 and (node==3 or reps>=3 or t-self.last.get(node,-10**9)<10):
                    continue
                if 0<novel<self.batch and not routine and t<0 and len(part)<step and reps:
                    continue
                if not old and known<min(self.batch,step) and not routine and t<0:
                    continue
                gain=novel+.30**reps*old
            score=gain/((10+(len(part)+4)//5)*(1+i/10))
            if best is None or score>best[0]:
                best=score,trit_frame(kind,i,part),known
        return best

    def mark(self,node,t,frame,known):
        kind,i,_=unpack_frame(frame)
        old,reps=self.sent.get((node,kind,i),(0,0))
        self.sent[node,kind,i]=known,1 if known>old else min(15,reps+1)
        self.last[node]=t

    @staticmethod
    def apply(states,frame):
        _,start,vals=unpack_frame(frame)
        for i,v in enumerate(vals,start):
            if v!=UNKNOWN:
                assert states[i] in (UNKNOWN,v)
                states[i]=v

    def relay_slot(self,t,edge,sample,routine=False):
        self.observe(edge,t)
        if edge not in (1,2) or (t//5+self.g.shifts[edge])%4==0:
            return
        g,net=self.g,self.net
        node=4 if edge==2 and g.branch and (t//5)%2 else edge
        offer=self.offer(node,0,t,routine)
        if not offer:
            return
        _,frame,known=offer
        _,first,_=unpack_frame(frame)
        dest=(4 if g.branch and (first//self.limit_width)%2 else 2) if node==1 else 3
        n=8+len(frame)
        if (net.spent[node]+frame_cost(n)>g.battery or net.spent[dest]+1>g.battery
                or max(net.stored[node],net.stored[dest])+n>net.config.storage
                or (t<0 and not self.pay(n,routine))):
            return
        if t>=0:
            self.after+=n
        for side in (node,dest):
            net.peak[side]=max(net.peak[side],net.stored[side]+n)
        net.spent[node]+=frame_cost(n)
        net.spent[dest]+=1
        self.mark(node,t,frame,known)
        if sample>=self.losses[n]:
            self.apply(self.states[dest],frame)

    def service(self,t,sample,routine,attempted):
        self.observe(3,t)
        if self.transit:
            return
        offers=[v for k in (0,1) if (v:=self.offer(3,k,t,routine))]
        if not offers:
            return
        _,frame,known=max(offers,key=lambda v:v[0])
        n=8+len(frame)
        net=self.net
        if (net.spent[3]+frame_cost(n)>self.g.battery or self.external[0]+1>self.g.battery
                or net.stored[3]+n>net.config.storage or not self.pay(n,routine)):
            return
        net.peak[3]=max(net.peak[3],net.stored[3]+n)
        net.spent[3]+=frame_cost(n)
        self.external[0]+=1
        self.mark(3,t,frame,known)
        self.transit=frame,routine
        if routine:
            attempted[0]=True

    def radio(self,t):
        if self.transit:
            frame,routine=self.transit
            self.transit=None
            n=8+len(frame)
            if self.external[0]+frame_cost(n)<=self.g.battery and self.pay(n,routine):
                self.external[0]+=frame_cost(n)
                self.apply(self.record[frame[0]//64],frame)

    def sortie(self,start=0):
        g=self.g
        # Encode the actual selection bits at A, never infer candidates from
        # their time at a sensor. Ordinary service times may be non-candidates.
        mask=[int(j in self.announced) for j in self.hours[0]]
        assert sum(mask)==len(g.ids)
        body=bytes((len(mask),))+pack(mask,1)
        assert len(body)<=len(g.ids)+1 and 8+len(body)<=16
        self.after+=self.net.manifest
        time=start+g.bootstrap+g.abort_return[0]
        energy=g.bootstrap+g.abort_return[1]
        frames=[body]
        arrival=start+g.bootstrap+g.origin["X"][0]
        rt,re=g.recovery["X"]
        outbound=g.bootstrap+g.origin["X"][1]
        last=min(g.deadline-rt-6,arrival+g.energy4-outbound-re-3)
        if self.visit and arrival<=last:
            for t in range(start+g.bootstrap,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                elif t>=arrival:
                    offer=self.offer(1,0,t,for_mobile=True)
                    if not offer:
                        continue
                    frame=offer[1]
                    n=8+len(frame)
                    if self.net.spent[1]+frame_cost(n)>g.battery:
                        continue
                    self.net.spent[1]+=frame_cost(n)
                    self.after+=n
                    angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                    if angle<=25 and sample>=self.losses[n]:
                        frames.append(frame)
                        self.mobile_count+=1
                        last=t
                        break
            time=last+1+rt
            energy=outbound+last+1-arrival+re
        selected=None
        for idx,p in enumerate(frames):
            n=8+len(p)
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(n)>g.battery:
                break
            self.external[1]+=1+frame_cost(n)
            self.after+=2*n
            energy+=1
            time+=2
            if idx==0:
                selected=unpack(p[1:],p[0],1)
            else:
                self.apply(self.record[0],p)
        if selected is not None:
            self.shore.states=[conjunction(self.record[0][i],self.record[1][i])
                               for i,flag in enumerate(selected) if flag]
            self.shore.result=verdict(self.shore.states)
        return time+1,energy
