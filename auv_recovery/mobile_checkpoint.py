"""A paid Y pickup can complete the same shore checkpoint as the direct courier."""
from .compact_witness import packet,decode
from .positive_checkpoint import PositiveWake
from .relay_prefix import UNKNOWN,frame_cost,pack,unpack,verdict
from .shore_checkpoint import variate


class MobileCheckpoint(PositiveWake):
    def __init__(self,g,inputs,seed,conditions,budget,batch=5,pace=0.,repetitions=2):
        super().__init__(g,inputs,seed,conditions,budget,batch,True)
        self.pace=pace
        self.copies=repetitions
        self.received_flash=False
        self.picked=0

    def packet_for(self,node,t,routine,capacity=None):
        if t<0 and self.pace:
            # Pace proactive sends against elapsed mission hours (public
            # mission scope), using only this transmitter's own energy meter.
            progress=min(1.,max(0.,(self.g.n+(t+30)//3600)/self.g.n))
            allowance=self.g.battery*(1-self.pace+self.pace*progress)
            if self.net.spent[node]+frame_cost(10)>allowance and not routine:
                return None
        proposal=super().packet_for(node,t,routine,capacity)
        if proposal and self.copies==1:
            _,frame,known=proposal
            key=(node,frame[0]%64)
            if known==self.snapshots.get(key,0):
                return None
        return proposal

    def sortie(self,start=0):
        g=self.g
        mask=[int(j in self.announced) for j in self.hours[0]]
        mask_packet=bytes((len(mask),))+pack(mask,1)
        assert len(mask_packet)<=len(g.ids)+1 and sum(mask)==len(g.ids)
        self.after+=self.net.manifest
        time=start+g.bootstrap+g.abort_return[0]
        energy=g.bootstrap+g.abort_return[1]
        arrival=start+g.bootstrap+g.origin["Y"][0]
        rt,re=g.recovery["Y"]
        outbound=g.bootstrap+g.origin["Y"][1]
        last=min(g.deadline-rt-6,arrival+g.energy4-outbound-re-3)
        frames=[("mask",mask_packet)]
        if arrival<=last:
            local=[UNKNOWN]*len(mask)
            reported=set()
            for t in range(start+g.bootstrap,last+1):
                sample=self.noise[t]
                if self.s.outage and variate(self.seed,t//10,1)<self.s.outage:
                    sample=-1
                if self.calendar[t]!=4:
                    self.relay_slot(t,self.calendar[t],sample)
                    continue
                if t<arrival:
                    continue
                data=self.vector(3)
                best=0
                tx=None
                for i in range(0,len(data),4):
                    for end in {len(data),min(len(data),i+8),min(len(data),i+16)}:
                        p=packet(i,data[i:end])
                        if len(p)+8>min(g.capacities[3],16):
                            continue
                        # At the gateway, favor new positive information.
                        score=sum((1+2*(d==1))*(1 if j not in reported else .20)/(1+j/30)
                                  for j,d in enumerate(data[i:end],i) if d!=UNKNOWN)
                        if score>best:
                            best,tx=score,p
                if tx is None:
                    continue
                size=8+len(tx)
                if self.net.spent[3]+frame_cost(size)>g.battery:
                    continue
                self.net.spent[3]+=frame_cost(size)
                self.after+=size
                i,vals=decode(tx)
                reported.update(j for j,v in enumerate(vals,i) if v!=UNKNOWN)
                angle=self.s.angular_span*abs(2*variate(self.seed,t//5,3)-1)
                if angle<=25 and sample>=self.losses[size]:
                    self.picked+=1
                    for j,v in enumerate(vals,i):
                        if v!=UNKNOWN:
                            local[j]=v
                    rv=verdict([local[j] for j,b in enumerate(mask) if b])
                    if rv is not None:
                        frames=[("terminal",bytes((len(g.ids),rv%256)))]
                        last=t
                        break
            if frames[0][0]=="mask":
                evidence=[local[i] for i,b in enumerate(mask) if b]
                if any(v!=UNKNOWN for v in evidence):
                    p=packet(0,evidence)
                    assert 8+len(p)<=16
                    frames.append(("ranks",p))
            time=last+1+rt
            energy=outbound+last+1-arrival+re
        states=[UNKNOWN]*len(g.ids)
        for kind,p in frames:
            n=8+len(p)
            if time+3>g.deadline or energy+1>g.energy4 or self.external[1]+1+frame_cost(n)>g.battery:
                break
            self.after+=2*n
            time+=2
            energy+=1
            self.external[1]+=1+frame_cost(n)
            if kind=="terminal":
                self.shore.apply((kind,p))
            elif kind=="mask":
                states=[self.delivered[i] for i,b in enumerate(unpack(p[1:],p[0],1)) if b]
            else:
                offset,vals=decode(p)
                for j,v in enumerate(vals,offset):
                    if v!=UNKNOWN:
                        assert states[j] in (UNKNOWN,v)
                        states[j]=v
        if self.shore.result is None:
            self.shore.states=states
            self.shore.result=verdict(states)
        return time+1,energy
